import pandas as pd
import numpy as np
import pyproj
from datetime import datetime, timedelta

# 计算单点船位数据的漂移速度和方位角
def compute_drift(input_csv, output_csv, interval_seconds):
    # 读取CSV
    df = pd.read_csv(input_csv, sep=",")
    # 合并时间字段
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour", "minute", "second"]])
    df = df.sort_values("datetime").reset_index(drop=True)

    # 坐标转换 WGS84 -> EPSG:3413
    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)
    df["x"], df["y"] = transformer.transform(df["longitude"].values, df["latitude"].values)

    # 定义 WGS84 大地测量对象
    geod = pyproj.Geod(ellps="WGS84")

    results = []
    step = timedelta(seconds=interval_seconds)

    # 遍历，计算间隔漂移
    start_idx = 0
    while start_idx < len(df) - 1:
        start_time = df.loc[start_idx, "datetime"]
        end_time = start_time + step

        # 找到对应的结束点（最接近 end_time 的点）
        subset = df[df["datetime"] >= end_time]
        if subset.empty:
            break
        end_idx = subset.index[0]

        # ---------- 投影坐标位移 ----------
        dx = df.loc[end_idx, "x"] - df.loc[start_idx, "x"]
        dy = df.loc[end_idx, "y"] - df.loc[start_idx, "y"]
        distance = np.sqrt(dx**2 + dy**2)  # 单位：米

        # 时间差（秒）
        dt = (df.loc[end_idx, "datetime"] - df.loc[start_idx, "datetime"]).total_seconds()
        speed = distance / dt if dt > 0 else np.nan

        # 数学角（相对于 X 轴，逆时针为正）
        math_angle = np.degrees(np.arctan2(dy, dx)) % 360
        # 投影航向角（0°=北，顺时针）
        azimuth_proj = (90 - math_angle) % 360

        # ---------- 椭球测地线角度 ----------
        lon1, lat1 = df.loc[start_idx, "longitude"], df.loc[start_idx, "latitude"]
        lon2, lat2 = df.loc[end_idx, "longitude"], df.loc[end_idx, "latitude"]
        azimuth_geod, back_azimuth, geod_dist = geod.inv(lon1, lat1, lon2, lat2)

        # ---------- 找区间中点 ----------
        mid_time = start_time + (df.loc[end_idx, "datetime"] - start_time) / 2
        mid_subset = df.iloc[start_idx:end_idx+1]
        mid_idx = (mid_subset["datetime"] - mid_time).abs().idxmin()

        mid_lon = df.loc[mid_idx, "longitude"]
        mid_lat = df.loc[mid_idx, "latitude"]
        mid_x = df.loc[mid_idx, "x"]
        mid_y = df.loc[mid_idx, "y"]

        results.append({
            "start_time": start_time,
            "end_time": df.loc[end_idx, "datetime"],
            "speed_m_s": speed,
            "math_angle_proj3413": math_angle,
            "azimuth_proj3413": azimuth_proj,
            "azimuth_geodetic": azimuth_geod,
            "mid_lon": mid_lon,
            "mid_lat": mid_lat,
            "mid_x": mid_x,
            "mid_y": mid_y
        })

        start_idx = end_idx

    # 保存结果
    out_df = pd.DataFrame(results)
    out_df.to_csv(output_csv, index=False, float_format="%.6f")

    print(f"结果已保存到 {output_csv}, 共 {len(out_df)} 行数据")

# 示例调用
compute_drift(
    r"E:\BjImages\location_data.csv",
    r"E:\BjImages\2024北极航次船位漂移计算结果\location_velocity_rotation(3).csv",
    interval_seconds=30
)
