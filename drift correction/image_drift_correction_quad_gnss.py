# 用户提供某个架次的无人机图片和GNSS电台观测数据，使用四个GNSS电台进行海冰漂移和旋转改正
import os
import glob
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pyproj import Transformer
from scipy.interpolate import make_interp_spline


# ---------- EXIF helpers (same logic as original) ----------

def convert_to_degrees(value):
    d = float(value[0])
    m = float(value[1]) / 60.0
    s = float(value[2]) / 3600.0
    return round(d + m + s, 8)


def get_exif_data(image_path):
    image = Image.open(image_path)
    exif_data = image._getexif()
    return exif_data


def parse_exif(exif_data):
    lat = None
    lon = None
    alt = None
    yr = mnt = day = hr = mn = sc = None
    lat_ref = None
    lon_ref = None

    if exif_data:
        for tag, value in exif_data.items():
            decoded = TAGS.get(tag, tag)
            if decoded == 'DateTimeOriginal':
                value = value.strip()
                dt = datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
                yr, mnt, day = dt.year, dt.month, dt.day
                hr, mn, sc = dt.hour, dt.minute, dt.second
            elif decoded == 'GPSInfo':
                gps_data = exif_data[tag]
                for key in gps_data.keys():
                    sub_decoded = GPSTAGS.get(key, key)
                    if sub_decoded == 'GPSLatitude':
                        lat = gps_data[key]
                    elif sub_decoded == 'GPSLatitudeRef':
                        lat_ref = gps_data[key]
                    elif sub_decoded == 'GPSLongitude':
                        lon = gps_data[key]
                    elif sub_decoded == 'GPSLongitudeRef':
                        lon_ref = gps_data[key]
                    elif sub_decoded == 'GPSAltitude':
                        alt = gps_data[key]

        if lat and lon:
            lat = convert_to_degrees(lat)
            lon = convert_to_degrees(lon)
            if lat_ref in ['S', 's']:
                lat = -lat
            if lon_ref in ['W', 'w']:
                lon = -lon

    return lat, lon, alt, yr, mnt, day, hr, mn, sc


def resample_bspline(df, freq="1S"):
    # 生成完整时间索引
    start = df.index.min().ceil("S")
    end = df.index.max().floor("S")
    full_index = pd.date_range(start=start, end=end, freq=freq)

    # ==== 先保证输入没有 NaN ====
    df = df.dropna(subset=["longitude", "latitude"])
    if df.empty:
        raise ValueError("输入数据为空，无法插值")
    
    # 时间轴转为秒数
    t = (df.index - df.index[0]).total_seconds().values
    t_new = (full_index - df.index[0]).total_seconds().values

    # 对经纬度分别做 B 样条插值
    lon_spline = make_interp_spline(t, df["longitude"].values, k=3)  # 三次样条
    lat_spline = make_interp_spline(t, df["latitude"].values, k=3)

    lon_new = lon_spline(t_new)
    lat_new = lat_spline(t_new)

    df_new = pd.DataFrame({"longitude": lon_new, "latitude": lat_new}, index=full_index)
    return df_new

# ---------- GNSS loading and interpolation (4 devices) ----------

def load_four_gnss(folder_path):
    files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
    if len(files) != 4:
        raise ValueError("GNSS 文件夹必须包含 4 个 CSV 文件（按设备排序）")

    dfs = []
    for f in files:
        df = pd.read_csv(f, parse_dates=['datetime'])
        df = df.sort_values('datetime').drop_duplicates('datetime')
        df = df.set_index('datetime')
        df = df[['longitude', 'latitude']]

        # === 新增：强制重采样到 1s 间隔 ===
        start = df.index.min().ceil("S")
        end = df.index.max().floor("S")
        full_index = pd.date_range(start=start, end=end, freq="1S")
        df = df.reindex(full_index)  # 对齐到每秒
        df = resample_bspline(df)  # 使用b样条曲线插值
        dfs.append(df)

    # === 确保四个浮标时间轴一致 ===
    common_index = dfs[0].index
    for df in dfs[1:]:
        common_index = common_index.intersection(df.index)

    dfs = [df.loc[common_index] for df in dfs]
    return dfs


def interp_position_at(df, t):
    """
    插值函数现在可简化：
    因为 GNSS 已经预处理成 1s 间隔时间轴，
    所以直接返回该时刻或最近时刻的值
    """
    if t < df.index.min() or t > df.index.max():
        return None
    # 精确匹配或最近 1 秒
    if t in df.index:
        return df.loc[t, ['longitude', 'latitude']].values
    else:
        # 允许 ±0.5s 内的最邻近取值
        nearest = df.index.get_indexer([t], method='nearest')
        return df.iloc[nearest][['longitude', 'latitude']].values[0]


# ---------- Core correction logic ----------

def compute_centroid_lonlat_at(dfs, t):
    pts = []
    for df in dfs:
        p = interp_position_at(df, t)
        if p is None:
            return None
        pts.append(p)
    pts = np.array(pts, dtype=float)  # shape (4,2)
    centroid = pts.mean(axis=0)  # [lon, lat]
    return centroid, pts


def compute_rigid_transform(A, B):
    """
    计算从 B -> A 的最佳刚体变换 (旋转+平移)
    A, B: shape (N,2)，对应点集
    返回 R(2x2), t(2,)
    """
    assert A.shape == B.shape
    N = A.shape[0]

    # 计算质心
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)

    # 去中心化
    AA = A - centroid_A
    BB = B - centroid_B

    # 计算协方差矩阵
    H = BB.T @ AA

    # SVD
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # 确保旋转矩阵 det(R)=+1
    if np.linalg.det(R) < 0:
        Vt[1,:] *= -1
        R = Vt.T @ U.T

    # 平移
    t = centroid_A - R @ centroid_B

    return R, t


def run_correction(images_folder, gnss_folder, output_csv='corrected_image_info_quad_gnss.csv', tz_offset_hours=0):
    # tz_offset_hours: 如果图片时间在本地时间，需要转换为 UTC，可传负数等；example: -8 to subtract 8 hours
    jpg_files = []
    for root, dirs, files in os.walk(images_folder):
        for file in files:
            if file.lower().endswith('.jpg'):
                jpg_files.append(os.path.abspath(os.path.join(root, file)))
    jpg_files = sorted(jpg_files)

    if not jpg_files:
        raise ValueError('未找到任何 JPG 文件')

    dfs = load_four_gnss(gnss_folder)

    # choose transformer lon,lat -> EPSG:3413 and inverse
    to_ps = Transformer.from_crs('EPSG:4326', 'EPSG:3413', always_xy=True)
    to_geo = Transformer.from_crs('EPSG:3413', 'EPSG:4326', always_xy=True)

    # collect image metadata
    rows = []
    image_times = []
    for p in jpg_files:
        exif = get_exif_data(p)
        lat, lon, alt, yr, mnt, day, hr, mn, sc = parse_exif(exif)
        if yr is None:
            raise ValueError(f'图片 {p} 缺少 DateTimeOriginal')
        dt = datetime(int(yr), int(mnt), int(day), int(hr), int(mn), int(sc))
        if tz_offset_hours != 0:
            dt = dt - timedelta(hours=tz_offset_hours)
        image_times.append(dt)
        rows.append({'path': p, 'orig_lon': lon, 'orig_lat': lat, 'orig_alt': alt, 'dt': dt})

    # pick reference time as median image time
    ref_time = sorted(image_times)[len(image_times)//2]
    ref_centroid_lonlat, _ = compute_centroid_lonlat_at(dfs, ref_time)
    if ref_centroid_lonlat is None:
        raise ValueError('参考时刻 GNSS 数据不足')

    # project reference centroid
    ref_x, ref_y = to_ps.transform(ref_centroid_lonlat[0], ref_centroid_lonlat[1])
    # ref_x, ref_y = to_ps.transform(ref_centroid_lonlat[1], ref_centroid_lonlat[0])

    corrected = []
    for r in rows:
        t = r['dt']
        centroid_lonlat, pts = compute_centroid_lonlat_at(dfs, t)
        if centroid_lonlat is None:
            # skip or fill None
            corrected.append({'filename': os.path.basename(r['path']), 'corrected_lat': None, 'corrected_lon': None, 'alt': r['orig_alt'], 'dt': t})
            continue
        # cx, cy = to_ps.transform(centroid_lonlat[0], centroid_lonlat[1])
        # # cx, cy = to_ps.transform(centroid_lonlat[1], centroid_lonlat[0])
        # dx = ref_x - cx
        # dy = ref_y - cy
        #
        # # project original image point
        # if r['orig_lon'] is None or r['orig_lat'] is None:
        #     corrected_lat, corrected_lon = None, None
        # else:
        #     img_x, img_y = to_ps.transform(r['orig_lon'], r['orig_lat'])
        #     # img_x, img_y = to_ps.transform(r['orig_lat'], r['orig_lon'])
        #     img_x_cor = img_x + dx
        #     img_y_cor = img_y + dy
        #     lon_cor, lat_cor = to_geo.transform(img_x_cor, img_y_cor)
        #     corrected_lat, corrected_lon = lat_cor, lon_cor

        # 得到当前时刻和参考时刻的浮标坐标（投影到 EPSG:3413）
        ref_centroid_lonlat, ref_pts = compute_centroid_lonlat_at(dfs, ref_time)
        cur_centroid_lonlat, cur_pts = compute_centroid_lonlat_at(dfs, t)

        # 投影到平面坐标
        ref_pts_xy = np.array([to_ps.transform(lon, lat) for lon, lat in ref_pts])
        cur_pts_xy = np.array([to_ps.transform(lon, lat) for lon, lat in cur_pts])

        # 计算刚体变换
        R, trans = compute_rigid_transform(ref_pts_xy, cur_pts_xy)

        # 校正图像坐标
        if r['orig_lon'] is not None and r['orig_lat'] is not None:
            img_x, img_y = to_ps.transform(r['orig_lon'], r['orig_lat'])
            img_xy_cor = R @ np.array([img_x, img_y]) + trans
            lon_cor, lat_cor = to_geo.transform(img_xy_cor[0], img_xy_cor[1])
            corrected_lat, corrected_lon = lat_cor, lon_cor
        else:
            corrected_lat, corrected_lon = None, None

        corrected.append({'filename': os.path.basename(r['path']), 'corrected_lon': corrected_lat, 'corrected_lat': corrected_lon, 'alt': r['orig_alt'], 'dt': t})

    out_df = pd.DataFrame(corrected)
    out_df.to_csv(output_csv, index=False)
    print(f'已保存校正结果到 {output_csv}')
    return out_df


if __name__ == '__main__':
    # 示例：指定图片文件夹和包含 4 个 GNSS CSV 的文件夹
    images_folder = r'E:\BjImages\ICE06_0906_065_02\IMAGE'  # 填入图片路径
    gnss_folder = r'E:\BjImages\冰上GNSS控制点数据\20240904长期冰站GNSS观测数据\20240904长期冰站定位结果\250'    # 填入包含4个GNSS csv的文件夹
    # 如果图片时间为本地时间（例如东八区），把 tz_offset_hours 设为 +8 或 -8（按需要调整），默认0
    run_correction(images_folder, gnss_folder, tz_offset_hours=8)
