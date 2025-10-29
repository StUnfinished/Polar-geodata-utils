# 用户提供无人机图片和船位数据，使用船位数据对图片进行海冰漂移改正
import os
import numpy as np
import pandas as pd
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from datetime import datetime, timedelta
from osgeo import osr
from tqdm import tqdm


# ----------------------------- 1. 批量读取 JPG -----------------------------
def find_files(path, tp):
    jpg_files = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.lower().endswith(tp):
                jpg_files.append(os.path.abspath(os.path.join(root, file)))
    return jpg_files


def convert_to_degrees(value):
    d = value[0] / 1
    m = value[1] / 60
    s = value[2] / 3600
    return round(d + m + s, 8)


def get_exif_data(image_path):
    image = Image.open(image_path)
    return image._getexif()


def parse_exif(exif_data):
    lat = None
    lon = None
    alt = None
    lat_ref = None
    lon_ref = None
    yr, mnt, day, hr, mn, sc = None, None, None, None, None, None

    if exif_data:
        for tag, value in exif_data.items():
            decoded = TAGS.get(tag, tag)
            if decoded == 'DateTimeOriginal':
                dt = datetime.strptime(value.strip(), "%Y:%m:%d %H:%M:%S")
                yr, mnt, day = dt.year, dt.month, dt.day
                hr, mn, sc = dt.hour, dt.minute, dt.second

            elif decoded == 'GPSInfo':
                gps_data = exif_data[tag]
                for key in gps_data.keys():
                    sub_decoded = GPSTAGS.get(key, key)
                    if sub_decoded == 'GPSLatitude':
                        lat = gps_data[key]
                    elif sub_decoded == 'GPSLongitude':
                        lon = gps_data[key]
                    elif sub_decoded == 'GPSAltitude':
                        alt = gps_data[key]
                    elif sub_decoded == 'GPSLatitudeRef':
                        lat_ref = gps_data[key]
                    elif sub_decoded == 'GPSLongitudeRef':
                        lon_ref = gps_data[key]

    # --- 转换坐标 ---
    if lat and lon:
        lat = convert_to_degrees(lat)
        lon = convert_to_degrees(lon)

        # ✅ 根据方向符号修正正负号
        if lat_ref == 'S':
            lat = -lat
        if lon_ref == 'W':
            lon = -lon

    lat = np.float32(lat) if lat is not None else None
    lon = np.float32(lon) if lon is not None else None
    alt = np.float32(alt) if alt is not None else None

    return lat, lon, alt, yr, mnt, day, hr, mn, sc


# ----------------------------- 2. 读取船位数据 -----------------------------
def load_ship_positions(txt_path):
    """
    读取双点定位船位文件（制表符分隔）
    """
    df = pd.read_csv(
        txt_path,
        sep='\t',
        header=None,
        usecols=[0, 1, 2, 5, 6],
        names=['time', 'lat1', 'lon1', 'lat2', 'lon2']
    )

    df['time'] = pd.to_datetime(df['time'], format='%Y-%m-%d %H:%M:%S')
    # 取两个点的中点作为船位置（只做平移，不用航向）
    df['lat'] = (df['lat1'] + df['lat2']) / 2
    df['lon'] = (df['lon1'] + df['lon2']) / 2
    return df[['time', 'lat', 'lon']]


def query_nearest_ship_position(df_ship, timestamp, tolerance=2):
    """
    从船位表中寻找最接近影像拍摄时间的经纬度（允许误差±tolerance秒）
    """
    diffs = np.abs((df_ship['time'] - timestamp).dt.total_seconds())
    idx_min = diffs.idxmin()
    if diffs.iloc[idx_min] <= tolerance:
        return df_ship.loc[idx_min, ['lat', 'lon']].to_numpy()
    else:
        return None, None


# ----------------------------- 3. 漂移改正（仅平移） -----------------------------
def DriftCorr(ref_lat, ref_lon, loc_gps_lat, loc_gps_lon, loc_img_lat, loc_img_lon):
    """
    仅进行平移漂移改正：以ref时刻为基准，将船漂移量施加到影像位置
    """
    srs_in = osr.SpatialReference()
    srs_in.ImportFromEPSG(4326)
    srs_out = osr.SpatialReference()
    srs_out.ImportFromEPSG(3413)
    ct = osr.CoordinateTransformation(srs_in, srs_out)
    ct_back = osr.CoordinateTransformation(srs_out, srs_in)

    ref_psx, ref_psy, _ = ct.TransformPoint(ref_lat, ref_lon)

    loc_gps_psx, loc_gps_psy, _ = ct.TransformPoint(loc_gps_lat, loc_gps_lon)
    loc_img_psx, loc_img_psy, _ = ct.TransformPoint(loc_img_lat, loc_img_lon)

    dx = ref_psx - loc_gps_psx
    dy = ref_psy - loc_gps_psy

    loc_img_psx_cor = loc_img_psx + dx
    loc_img_psy_cor = loc_img_psy + dy

    lat_cor, lon_cor, _ = ct_back.TransformPoint(loc_img_psx_cor, loc_img_psy_cor)
    return lat_cor, lon_cor


# ----------------------------- 4. 单架次处理函数 -----------------------------
def process_single_flight(path_to_search, path_ship_txt):
    """
    处理单个无人机架次文件夹
    """
    jpg_files = find_files(path_to_search, '.jpg')
    if not jpg_files:
        print(f"⚠️ {path_to_search} 中未找到 JPG 文件，跳过。")
        return

    df_ship = load_ship_positions(path_ship_txt)
    records = []

    for img_path in tqdm(jpg_files, desc=f"读取EXIF - {os.path.basename(path_to_search)}"):
        exif_data = get_exif_data(img_path)
        lat, lon, alt, yr, mnt, day, hr, mn, sc = parse_exif(exif_data)
        if None in (lat, lon, yr, mnt, day, hr, mn, sc):
            continue

        dt_local = datetime(yr, mnt, day, hr, mn, sc)
        dt_utc = dt_local  # 时间已为UTC+0，无需转换
        records.append({
            'file': os.path.basename(img_path),
            'time': dt_utc,
            'lat': lat,
            'lon': lon,
            'alt': alt
        })

    if not records:
        print(f"⚠️ {path_to_search} 无有效EXIF数据，跳过。")
        return

    df_img = pd.DataFrame(records)
    ref = df_img.iloc[len(df_img) // 2]
    ref_ship_lat, ref_ship_lon = query_nearest_ship_position(df_ship, ref['time'])
    ref_lat, ref_lon = ref_ship_lat, ref_ship_lon

    corrected = []
    for _, row in tqdm(df_img.iterrows(), total=len(df_img), desc=f"漂移改正 - {os.path.basename(path_to_search)}"):
        img_lat, img_lon = row['lat'], row['lon']
        ship_lat, ship_lon = query_nearest_ship_position(df_ship, row['time'])
        if None in (ship_lat, ship_lon, ref_lat, ref_lon):
            continue

        lat_cor, lon_cor = DriftCorr(ref_lat, ref_lon, ship_lat, ship_lon, img_lat, img_lon)
        corrected.append([row['file'], lon_cor, lat_cor, row['alt']])

    if not corrected:
        print(f"⚠️ {path_to_search} 无有效漂移改正结果，跳过。")
        return

    df_out = pd.DataFrame(corrected, columns=['filename', 'lon', 'lat', 'alt'])
    output_path = os.path.join(path_to_search, 'corrected_image_pos_info.csv')
    df_out.to_csv(output_path, index=False, float_format='%.8f')
    print(f"✅ {os.path.basename(path_to_search)} 漂移改正完成，结果已保存为 {output_path}")


# ----------------------------- 5. 批处理主流程 -----------------------------
def batch_process_all_flights(root_folder, ship_txt_path):
    """
    遍历总文件夹下的所有子文件夹，逐个进行漂移改正
    """
    subfolders = [os.path.join(root_folder, d) for d in os.listdir(root_folder)
                  if os.path.isdir(os.path.join(root_folder, d))]

    print(f"\n🔍 在 {root_folder} 中找到 {len(subfolders)} 个子文件夹。")

    for sub in sorted(subfolders):
        print(f"\n===============================")
        print(f"开始处理架次：{os.path.basename(sub)}")
        print(f"路径：{sub}")
        print("===============================")
        try:
            process_single_flight(sub, ship_txt_path)
        except Exception as e:
            print(f"❌ 架次 {os.path.basename(sub)} 处理失败：{e}")


# ----------------------------- 6. 主入口 -----------------------------
if __name__ == "__main__":
    root_folder = r"H:\2025bjimages"                     # ✅ 总文件夹路径（含多个架次）
    ship_txt = r"E:\2025Arctic\POS-DP_20250911.txt"      # ✅ 船位txt路径

    batch_process_all_flights(root_folder, ship_txt)


# # ----------------------------- 4. 单架次主流程 -----------------------------
# def main():
#     # 船位文件路径
#     path_ship_txt = r'E:\2025Arctic\POS-DP_20250911.txt'
#     # 图像路径
#     path_to_search = r'H:\2025bjimages\20250809_停船_可见光_M4E'
#
#     jpg_files = find_files(path_to_search, '.jpg')
#     df_ship = load_ship_positions(path_ship_txt)
#
#     records = []
#
#     for img_path in tqdm(jpg_files):
#         exif_data = get_exif_data(img_path)
#         lat, lon, alt, yr, mnt, day, hr, mn, sc = parse_exif(exif_data)
#         if None in (lat, lon, yr, mnt, day, hr, mn, sc):
#             continue
#
#         dt_local = datetime(yr, mnt, day, hr, mn, sc)
#         dt_utc = dt_local
#         # dt_utc = dt_local - timedelta(hours=8)  # convert UTC+8:00 to UTC+0:00
#
#         records.append({
#             'file': os.path.basename(img_path),
#             'time': dt_utc,
#             'lat': lat,
#             'lon': lon,
#             'alt': alt
#         })
#
#     df_img = pd.DataFrame(records)
#
#     # 选取中间时刻影像作为参考帧
#     ref = df_img.iloc[len(df_img) // 2]
#     ref_ship_lat, ref_ship_lon = query_nearest_ship_position(df_ship, ref['time'])
#     ref_lat, ref_lon = ref_ship_lat, ref_ship_lon
#
#     corrected = []
#     for _, row in tqdm(df_img.iterrows(), total=len(df_img)):
#         img_lat, img_lon = row['lat'], row['lon']
#         ship_lat, ship_lon = query_nearest_ship_position(df_ship, row['time'])
#         if None in (ship_lat, ship_lon, ref_lat, ref_lon):
#             continue
#
#         lat_cor, lon_cor = DriftCorr(ref_lat, ref_lon, ship_lat, ship_lon, img_lat, img_lon)
#         corrected.append([row['file'], lat_cor, lon_cor, row['alt']])
#
#     df_out = pd.DataFrame(corrected, columns=['filename', 'lon', 'lat', 'alt'])
#     df_out.to_csv(path_to_search + '\corrected_image_pos_info.csv', index=False, float_format='%.8f')
#     print("✅ 漂移改正完成，结果已保存为 corrected_image_pos_info.csv")
#
#
# if __name__ == "__main__":
#     main()
