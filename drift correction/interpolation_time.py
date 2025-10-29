import sqlite3
import numpy as np
from scipy.interpolate import splrep, splev
import pandas as pd
from datetime import datetime, timedelta

def read_ship_positions(db_path, table_name):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    query = f"SELECT year, month, day, hour, minute, second, LONGITUDE, LATITUDE FROM {table_name}"
    cursor.execute(query)
    rows = cursor.fetchall()

    conn.close()

    rows = np.array(rows)

    # 时间转秒数
    base_datetime = datetime(int(rows[0][0]), int(rows[0][1]), int(rows[0][2]), 0, 0, 0)  # 当天0点
    time_stamps = np.array([
        datetime_to_seconds(int(y), int(m), int(d), int(h), int(minu), int(s), base_datetime)
        for y, m, d, h, minu, s, lon, lat in rows
    ])
    lons = rows[:, 6].astype(np.float64)
    lats = rows[:, 7].astype(np.float64)

    return base_datetime, time_stamps, lons, lats

def datetime_to_seconds(year, month, day, hour, minute, second, base_datetime):
    """
    相对于 base_datetime 的秒数
    """
    dt = datetime(year, month, day, hour, minute, second)
    return (dt - base_datetime).total_seconds()

def seconds_to_datetime(base_datetime, seconds):
    """
    base_datetime 加上 seconds 得到新的 datetime
    """
    return base_datetime + timedelta(seconds=int(seconds))

def bspline_interpolation(time_stamps, lons, lats):
    start = int(np.min(time_stamps))
    end = int(np.max(time_stamps))
    new_time_stamps = np.arange(start, end + 1, 1)

    tck_lon = splrep(time_stamps, lons, s=0)
    tck_lat = splrep(time_stamps, lats, s=0)

    interp_lons = splev(new_time_stamps, tck_lon)
    interp_lats = splev(new_time_stamps, tck_lat)

    return new_time_stamps, interp_lons, interp_lats

def save_to_csv(base_datetime, new_time_stamps, interp_lons, interp_lats, output_csv_path):
    utc_times = [seconds_to_datetime(base_datetime, sec) for sec in new_time_stamps]
    utc_times_str = [dt.strftime("%Y/%m/%d %H:%M:%S") for dt in utc_times]

    df = pd.DataFrame({
        'utc_time': utc_times_str,
        'longitude': interp_lons,
        'latitude': interp_lats
    })
    df.to_csv(output_csv_path, index=False)
    print(f"保存成功：{output_csv_path}")

# ===== 主流程 =====
if __name__ == "__main__":
    db_path = r"E:\BohaiImage\ZHONGSHANDAXUE_JI_DI_20250301.db"
    table_name = "ZHONGSHANDAXUE_JI_DI_20250301"
    output_csv_path = r"E:\BohaiImage\interpolated_ship_positions.csv"

    base_datetime, time_stamps, lons, lats = read_ship_positions(db_path, table_name)
    new_time_stamps, interp_lons, interp_lats = bspline_interpolation(time_stamps, lons, lats)
    save_to_csv(base_datetime, new_time_stamps, interp_lons, interp_lats, output_csv_path)
