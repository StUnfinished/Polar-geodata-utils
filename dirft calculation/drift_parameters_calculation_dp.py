# 用户提供无人机图片和船位数据，计算各架次的海冰漂移速度、漂移距离、漂移方向、航线-漂移方向夹角等信息
import os
import re
import json
import math
import numpy as np
import pandas as pd
from datetime import datetime
from pyproj import Geod, Transformer
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS

# geod for azimuth calculations
geod = Geod(ellps="WGS84")

# Transformer for EPSG:3995 (北极立体投影)
# Use always_xy=True to ensure transform(lon, lat) semantics
proj_transformer_3995 = Transformer.from_crs("EPSG:4326", "EPSG:3995", always_xy=True)


# ---------------------- 读取船位 txt（tab 分隔，双点取中点） ----------------------
def load_ship_txt_tab(txt_path, time_fmt="%Y-%m-%d %H:%M:%S"):
    """
    读取船位 txt（每行以制表符分隔），示例字段位置假设与样例一致：
    [0]=time, [1]=lat1, [2]=lon1, ..., [5]=lat2, [6]=lon2
    返回 DataFrame: columns ['time' (datetime), 'lat', 'lon']
    """
    df = pd.read_csv(txt_path, sep="\t", header=None, dtype=str, engine="python")
    # ensure at least 7 columns
    # attempt to parse by indices; fallback tries
    rows = []
    for idx, row in df.iterrows():
        try:
            time_str = row.iloc[0].strip()
            # parse time
            t = datetime.strptime(time_str, time_fmt)
            # read lat/lon1 & lat/lon2
            lat1 = float(row.iloc[1])
            lon1 = float(row.iloc[2])
            lat2 = float(row.iloc[5])
            lon2 = float(row.iloc[6])
        except Exception:
            # fallback: gather floats from the row after time token
            try:
                tokens = row.tolist()
                # find first token that looks like datetime (contains ':' for time)
                # Already used above; now fallback to scanning floats
                floats = []
                for tok in tokens[1:]:
                    try:
                        floats.append(float(tok))
                    except:
                        continue
                if len(floats) >= 4:
                    lat1, lon1, lat2, lon2 = floats[0], floats[1], floats[2], floats[3]
                    # try parse time from first column anyway
                    try:
                        t = datetime.strptime(tokens[0].strip(), time_fmt)
                    except:
                        # skip if cannot parse time
                        continue
                else:
                    continue
            except Exception:
                continue

        lat = (lat1 + lat2) / 2.0
        lon = (lon1 + lon2) / 2.0
        rows.append((t, lat, lon))

    df_ship = pd.DataFrame(rows, columns=["time", "lat", "lon"]).sort_values("time").reset_index(drop=True)
    return df_ship


# ---------------------- 从图片读取 EXIF 时间/经纬，并尝试提取 XMP drone-dji FlightYawDegree ----------------------
def convert_to_degrees(value):
    # Convert EXIF rational tuple to decimal degrees
    try:
        d = value[0][0] / value[0][1]
        m = value[1][0] / value[1][1]
        s = value[2][0] / value[2][1]
        return d + m / 60.0 + s / 3600.0
    except Exception:
        try:
            # sometimes value already numeric
            return float(value)
        except:
            return None


def extract_xmp_yaw_from_file(path):
    """
    以文本方式查找 XMP 中的 FlightYawDegree：
    - 常见形式 <drone-dji:FlightYawDegree>12.3</drone-dji:FlightYawDegree>
    - 或者 xmp:FlightYawDegree="12.3"
    返回 float yaw (degrees) 或 None
    """
    try:
        with open(path, "rb") as f:
            data = f.read()
    except Exception:
        return None

    try:
        text = data.decode("utf-8", errors="ignore")
    except:
        try:
            text = data.decode("latin1", errors="ignore")
        except:
            return None

    # try XML tag
    m = re.search(r"<(?:drone-dji:)?FlightYawDegree[^>]*>([-\d.+]+)</(?:drone-dji:)?FlightYawDegree>", text, flags=re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except:
            pass

    # try attribute style
    m2 = re.search(r'FlightYawDegree\s*=\s*"(?:\s*)?([-+\d.]+)"', text, flags=re.IGNORECASE)
    if m2:
        try:
            return float(m2.group(1))
        except:
            pass

    # try any numeric following "FlightYawDegree"
    m3 = re.search(r"FlightYawDegree[^0-9+\-\.]*([-+\d.]+)", text, flags=re.IGNORECASE)
    if m3:
        try:
            return float(m3.group(1))
        except:
            pass

    return None


def parse_exif_from_image_with_xmp(img_path):
    """
    返回 (datetime, lat, lon, yaw_or_None)
    时间与 GPS 从 EXIF，yaw 优先从 XMP 字段 FlightYawDegree，再退回到 GPSImgDirection EXIF（如有）
    """
    dt = None
    lat = lon = None
    lat_ref = lon_ref = None
    gps_img_dir = None

    try:
        img = Image.open(img_path)
        exif = img._getexif() or {}
    except Exception:
        exif = {}

    # parse EXIF fields
    for tag, val in exif.items():
        name = TAGS.get(tag, tag)
        if name == "DateTimeOriginal":
            try:
                dt = datetime.strptime(val.strip(), "%Y:%m:%d %H:%M:%S")
            except:
                try:
                    dt = pd.to_datetime(val)
                except:
                    dt = None
        elif name == "GPSInfo":
            gps = val
            for k in gps.keys():
                sub = GPSTAGS.get(k, k)
                if sub == "GPSLatitude":
                    lat = convert_to_degrees(gps[k])
                elif sub == "GPSLongitude":
                    lon = convert_to_degrees(gps[k])
                elif sub == "GPSLatitudeRef":
                    lat_ref = gps[k]
                elif sub == "GPSLongitudeRef":
                    lon_ref = gps[k]
                elif sub == "GPSImgDirection":
                    try:
                        if isinstance(gps[k], tuple):
                            gps_img_dir = gps[k][0] / gps[k][1]
                        else:
                            gps_img_dir = float(gps[k])
                    except:
                        gps_img_dir = None

    if lat is not None and lat_ref in ("S", "s"):
        lat = -abs(lat)
    if lon is not None and lon_ref in ("W", "w"):
        lon = -abs(lon)

    # extract xmp yaw
    yaw = extract_xmp_yaw_from_file(img_path)
    if yaw is None:
        yaw = gps_img_dir

    return dt, lat, lon, yaw


def load_images_folder_with_yaw(images_folder):
    """读取文件夹内图片并解析 time, lat, lon, yaw"""
    rows = []
    files = []
    for root, _, filenames in os.walk(images_folder):
        for fn in filenames:
            if fn.lower().endswith((".jpg", ".jpeg", ".tif", ".tiff")):
                files.append(os.path.join(root, fn))
    files = sorted(files)
    for f in files:
        dt, lat, lon, yaw = parse_exif_from_image_with_xmp(f)
        if dt is None:
            continue
        rows.append((os.path.basename(f), dt, lat, lon, yaw, f))
    df = pd.DataFrame(rows, columns=["file", "time", "lat", "lon", "yaw", "path"])
    df = df.sort_values("time").reset_index(drop=True)
    return df


# ---------------------- 辅助：方位差与最小角差 ----------------------
def geod_azimuth(lat1, lon1, lat2, lon2):
    """返回方位角（deg，0=N, clockwise）以及距离 m"""
    az12, az21, dist = geod.inv(lon1, lat1, lon2, lat2)
    az12 = az12 % 360
    return az12, dist


def minimal_signed_angle_diff(a, b):
    """
    返回 a - b 的有向最小角，范围 -180..180
    """
    diff = (a - b + 180) % 360 - 180
    return diff


# ---------------------- 主分析函数 ----------------------
def analyze_flight_improved(images_folder, ship_txt_path,
                            flight_start=None, flight_end=None,
                            yaw_threshold_deg=10.0,    # 变化阈值，deg
                            min_index_for_change=5,    # N must be > 5
                            default_first_line_count=10):
    """
    images_folder: 图片文件夹
    ship_txt_path: 船位 txt 路径（tab 分隔）
    flight_start/flight_end: 可选 datetime 或字符串，可不提供（将使用图片时间范围）
    yaw_threshold_deg: 当第N张图片的 yaw 相较上一张变化超过该阈值，且 N > min_index_for_change，则前N-1张视为首航带
    返回 result dict
    """
    # load data
    df_ship = load_ship_txt_tab(ship_txt_path)
    df_img = load_images_folder_with_yaw(images_folder)

    if df_img.empty:
        raise ValueError("未找到可用图片或 EXIF 时间丢失。")
    if df_ship.empty:
        raise ValueError("未找到船位数据。")

    # determine flight window
    if flight_start is None:
        t0 = df_img['time'].iloc[0]
    else:
        t0 = pd.to_datetime(flight_start) if not isinstance(flight_start, datetime) else flight_start
    if flight_end is None:
        t1 = df_img['time'].iloc[-1]
    else:
        t1 = pd.to_datetime(flight_end) if not isinstance(flight_end, datetime) else flight_end

    # select records in window
    imgs = df_img[(df_img['time'] >= t0) & (df_img['time'] <= t1)].reset_index(drop=True)
    ship = df_ship[(df_ship['time'] >= t0) & (df_ship['time'] <= t1)].reset_index(drop=True)

    if imgs.empty:
        raise ValueError("在该时间窗口内没有图片。")
    if ship.empty:
        raise ValueError("在该时间窗口内没有船位记录。")

    # ------------------ 计算船漂移（使用 EPSG:3995 投影计算距离） ------------------
    # transform ship lat/lon -> proj x,y
    lons = ship['lon'].to_numpy()
    lats = ship['lat'].to_numpy()
    xs, ys = proj_transformer_3995.transform(lons, lats)  # always_xy -> lon, lat in, x,y out

    # segment distances
    seg_distances = []
    for i in range(1, len(xs)):
        dx = xs[i] - xs[i - 1]
        dy = ys[i] - ys[i - 1]
        seg_distances.append(math.hypot(dx, dy))
    total_dist_m = float(np.sum(seg_distances)) if seg_distances else 0.0

    # overall displacement (geod for azimuth and geod distance)
    start_lat = ship['lat'].iloc[0]
    start_lon = ship['lon'].iloc[0]
    end_lat = ship['lat'].iloc[-1]
    end_lon = ship['lon'].iloc[-1]
    overall_az_deg, overall_dist = geod_azimuth(start_lat, start_lon, end_lat, end_lon)[0:2]

    # duration seconds
    duration_s = (ship['time'].iloc[-1] - ship['time'].iloc[0]).total_seconds()
    avg_speed_m_s = float(total_dist_m / duration_s) if duration_s > 0 else 0.0

    # ------------------ 识别首条航带（基于 yaw 变化阈值） ------------------
    # get yaw series
    yaws = imgs['yaw'].to_list()
    # ensure numeric or None
    yaws_clean = [float(v) if (v is not None and not pd.isna(v)) else None for v in yaws]

    first_line_count = default_first_line_count
    found = False
    # iterate from second image (index 1) and check change from previous
    for i in range(1, len(yaws_clean)):
        prev = yaws_clean[i - 1]
        cur = yaws_clean[i]
        if prev is None or cur is None:
            continue
        # compute minimal absolute angular difference
        diff = abs(minimal_signed_angle_diff(cur, prev))
        N = i + 1  # 1-based index for "第N张"
        if diff > yaw_threshold_deg and N > min_index_for_change:
            first_line_count = N - 1
            found = True
            break

    # ensure at least 2 images for bearing calc
    if first_line_count < 2:
        first_line_count = 2

    # select the images of the first flight line
    first_imgs = imgs.iloc[:min(first_line_count, len(imgs))].reset_index(drop=True)

    # compute UAV first-line azimuth: prefer median yaw if available, else geometric bearing from first -> last of that set
    uav_bearing = None
    valid_yaws_first = [v for v in first_imgs['yaw'].tolist() if v is not None and not pd.isna(v)]
    if len(valid_yaws_first) >= max(1, len(first_imgs) // 3):
        # median yaw
        # handle wraparound: convert to complex unit circle mean then angle to get robust median-like
        angles = np.deg2rad(valid_yaws_first)
        mean_x = np.mean(np.cos(angles))
        mean_y = np.mean(np.sin(angles))
        mean_angle = (math.degrees(math.atan2(mean_y, mean_x))) % 360
        uav_bearing = float(mean_angle)
    else:
        # use geod bearing from first -> furthest in that set
        if len(first_imgs) >= 2:
            first_row = first_imgs.iloc[0]
            maxd = -1
            far_idx = None
            for j in range(1, len(first_imgs)):
                r = first_imgs.iloc[j]
                if pd.isnull(r['lat']) or pd.isnull(r['lon']) or pd.isnull(first_row['lat']) or pd.isnull(first_row['lon']):
                    continue
                az, d = geod_azimuth(first_row['lat'], first_row['lon'], r['lat'], r['lon'])
                if d > maxd:
                    maxd = d
                    far_idx = j
            if far_idx is not None:
                az, _ = geod_azimuth(first_row['lat'], first_row['lon'], first_imgs.iloc[far_idx]['lat'], first_imgs.iloc[far_idx]['lon'])
                uav_bearing = float(az)
            else:
                uav_bearing = None
        else:
            uav_bearing = None

    # ------------------ 计算航线与漂移夹角（有向 -180..180） ------------------
    if uav_bearing is None or overall_az_deg is None:
        angle_diff = None
    else:
        # signed a - b
        angle_diff = minimal_signed_angle_diff(uav_bearing, overall_az_deg)

    # ------------------ 返回并打印结果 ------------------
    result = {
        "flight_start": t0.isoformat() if isinstance(t0, datetime) else str(t0),
        "flight_end": t1.isoformat() if isinstance(t1, datetime) else str(t1),
        "ship_total_drift_m": float(total_dist_m),
        "ship_overall_displacement_m": float(overall_dist),
        "ship_overall_az_deg": float(overall_az_deg),
        "ship_avg_speed_m_s": float(avg_speed_m_s),
        "uav_first_line_az_deg": float(uav_bearing) if uav_bearing is not None else None,
        "uav_minus_ship_angle_deg": float(angle_diff) if angle_diff is not None else None,
        "ship_point_count_in_window": int(len(ship)),
        "image_count_in_window": int(len(imgs)),
        "first_line_count_used": int(first_line_count),
        "yaw_threshold_deg": float(yaw_threshold_deg),
        "detected_change_triggered": bool(found)
    }

    # print summary
    print("----- Flight analysis results-----")
    print(f"Flight window: {result['flight_start']}  →  {result['flight_end']}")
    print(f"Images used: {result['image_count_in_window']}, Ship records: {result['ship_point_count_in_window']}")
    print(f"Ship total drift distance (projection EPSG:3995 sum segments): {result['ship_total_drift_m']:.3f} m")
    print(f"Ship overall displacement (start→end): {result['ship_overall_displacement_m']:.3f} m, azimuth (deg from N cw): {result['ship_overall_az_deg']:.3f}")
    print(f"Ship average drift speed: {result['ship_avg_speed_m_s']:.4f} m/s")
    if result['uav_first_line_az_deg'] is not None:
        print(f"UAV first-line azimuth (deg from N cw): {result['uav_first_line_az_deg']:.3f}")
    else:
        print("UAV first-line azimuth: N/A")
    if result['uav_minus_ship_angle_deg'] is not None:
        print(f"Angle (UAV_first_line - Ship_drift) in [-180,180]: {result['uav_minus_ship_angle_deg']:.3f} deg")
    else:
        print("Angle diff: N/A")
    print(f"First-line image count used: {result['first_line_count_used']}, change_triggered: {result['detected_change_triggered']}")

    return result

# ---------------------- 批处理多个架次 ----------------------
def batch_analyze_all_flights(root_folder, ship_txt_path, output_csv_path,
                              yaw_threshold_deg=10.0,
                              min_index_for_change=5,
                              default_first_line_count=10):
    """
    root_folder: 包含多个架次子文件夹的总目录
    ship_txt_path: 船位txt路径
    output_csv_path: 输出的CSV路径
    """
    all_results = []
    subfolders = [os.path.join(root_folder, d) for d in os.listdir(root_folder)
                  if os.path.isdir(os.path.join(root_folder, d))]

    print(f"🔍 在总文件夹中找到 {len(subfolders)} 个子文件夹。")

    for sub in sorted(subfolders):
        print("\n===============================")
        print(f"开始处理：{sub}")
        print("===============================")
        try:
            res = analyze_flight_improved(
                images_folder=sub,
                ship_txt_path=ship_txt_path,
                yaw_threshold_deg=yaw_threshold_deg,
                min_index_for_change=min_index_for_change,
                default_first_line_count=default_first_line_count
            )
            all_results.append(res)
        except Exception as e:
            print(f"❌ {os.path.basename(sub)} 处理失败：{e}")
            continue

    # 保存总汇结果
    if all_results:
        df = pd.DataFrame(all_results)
        df.to_csv(output_csv_path, index=False, encoding="utf-8-sig")
        print(f"\n✅ 所有架次计算完成，结果已保存至：{output_csv_path}")
    else:
        print("⚠️ 未产生任何结果，请检查子文件夹和数据。")


# ---------------------- 主程序入口 ----------------------
if __name__ == "__main__":
    root_folder = r"H:\2025bjimages"                     # ✅ 包含多个子文件夹的总路径
    ship_txt = r"E:\2025Arctic\POS-DP_20250911.txt"      # ✅ 船位txt路径
    output_csv = os.path.join(root_folder, "all_flights_drift_parameters_summary.csv")

    batch_analyze_all_flights(
        root_folder=root_folder,
        ship_txt_path=ship_txt,
        output_csv_path=output_csv,
        yaw_threshold_deg=10.0,
        min_index_for_change=5,
        default_first_line_count=10
    )


# ---------------------- 单个架次使用 ----------------------
# if __name__ == "__main__":
#     images_folder = r"H:\2025bjimages\20250809_停船_可见光_M4E"   # 替换为你的图片目录
#     ship_txt = r"E:\2025Arctic\POS-DP_20250911.txt"             # 替换为你的船位 txt（tab 分隔）
#     # 可选参数
#     flight_start = None   # 或 "2013-01-17 01:20:00"
#     flight_end = None
#     yaw_threshold_deg = 10.0
#     min_index_for_change = 5
#     default_first_line_count = 10
#
#     res = analyze_flight_improved(
#         images_folder, ship_txt,
#         flight_start=flight_start, flight_end=flight_end,
#         yaw_threshold_deg=yaw_threshold_deg,
#         min_index_for_change=min_index_for_change,
#         default_first_line_count=default_first_line_count
#     )
#
#     # 保存结果
#     with open(images_folder + r"\drift_parameters.json", "w", encoding="utf-8") as fp:
#         json.dump(res, fp, ensure_ascii=False, indent=2)
#
#     print("Result saved to flight_analysis_result_improved.json")
