# 给定时间段，计算时间段内GNSS电台平均间距
import pandas as pd
import numpy as np
import pyproj
import os
import glob
from itertools import combinations
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline


def spline_interpolate(df, full_index, col="x", s=0):
    """
    使用 B 样条插值（UnivariateSpline）
    :param df: 输入 DataFrame，index 为 datetime
    :param full_index: 需要插值到的时间序列
    :param col: 插值的列名 ("x" 或 "y")
    :param s: 平滑参数 (默认0表示严格插值)
    """
    t = (df.index - df.index[0]).total_seconds().values  # 转换为秒
    vals = df[col].values
    # 建立样条函数
    spline = UnivariateSpline(t, vals, s=s)
    # 新的时间轴
    t_new = (full_index - df.index[0]).total_seconds().values
    return spline(t_new)


def compute_avg_distances(folder_path, start_time, end_time, buffer_seconds=30, use_spline=True):
    """
    计算四个GNSS电台在指定时间段内的平均间距，并绘制六条边随时间变化的曲线
    插值方法支持：线性插值（默认 pandas）、B样条曲线（scipy）
    """
    files = glob.glob(os.path.join(folder_path, "*.csv"))
    if len(files) != 4:
        raise ValueError(f"文件夹必须包含恰好4个CSV文件，目前找到 {len(files)} 个")

    start_time = pd.to_datetime(start_time)
    end_time = pd.to_datetime(end_time)
    end_time_with_buffer = end_time + pd.Timedelta(seconds=buffer_seconds)

    transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3995", always_xy=True)

    dfs = []
    for file in files:
        df = pd.read_csv(file)
        df["datetime"] = pd.to_datetime(df["datetime"])
        mask = (df["datetime"] >= start_time) & (df["datetime"] <= end_time_with_buffer)
        df = df.loc[mask].copy()
        if df.empty:
            raise ValueError(f"{os.path.basename(file)} 在指定时间段内没有数据")

        # 投影
        df["x"], df["y"] = transformer.transform(df["longitude"].values, df["latitude"].values)
        df = df.set_index("datetime")
        dfs.append(df)

    # 公共时间轴
    full_index = pd.date_range(start=start_time, end=end_time, freq="1S")

    # 插值
    resampled = []
    for df in dfs:
        if use_spline:
            new_df = pd.DataFrame(index=full_index)
            new_df["x"] = spline_interpolate(df, full_index, "x")
            new_df["y"] = spline_interpolate(df, full_index, "y")
        else:
            # 线性插值
            df = df.reindex(full_index.union(df.index)).sort_index()
            df = df.interpolate(method="time")
            new_df = df.loc[full_index]
        resampled.append(new_df)

    # 合并
    merged = pd.concat(resampled, axis=1, keys=range(4))

    # 计算六条边
    pair_indices = list(combinations(range(4), 2))
    distances = {pair: [] for pair in pair_indices}
    timestamps = []

    for t, row in merged.iterrows():
        timestamps.append(t)
        for (i, j) in pair_indices:
            xi, yi = row[(i, "x")], row[(i, "y")]
            xj, yj = row[(j, "x")], row[(j, "y")]
            d = np.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)
            distances[(i, j)].append(d)

    avg_distances = {
        f"station{i + 1}-station{j + 1}": np.nanmean(distances[(i, j)])
        for (i, j) in pair_indices
    }

    print(f"\n时间段: {start_time} ~ {end_time}")
    print("六条线段的平均间距 (单位: m):")
    for k, v in avg_distances.items():
        print(f"{k}: {v:.3f}")

    # 绘图
    plt.figure(figsize=(10, 6))
    for (i, j), values in distances.items():
        label = f"station{i+1}-station{j+1}"
        plt.plot(timestamps, values, label=label)

    plt.xlabel("Time")
    plt.ylabel("Distance (m)")
    plt.title("The six distances between the four GNSS stations change over time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return avg_distances


# ===== 使用示例 =====
if __name__ == "__main__":
    folder = r"E:\BjImages\冰上GNSS控制点数据\20240904长期冰站GNSS观测数据\20240904长期冰站定位结果\249"
    compute_avg_distances(folder, "2024/9/5 23:06:19", "2024/9/5 23:15:50",
                          buffer_seconds=30, use_spline=True)
