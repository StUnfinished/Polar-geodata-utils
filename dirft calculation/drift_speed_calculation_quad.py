# 读取指定文件夹下的四个海洋浮标的漂移轨迹数据（csv）格式。并且做以下计算：
# 以用户指定的时间间隔（如1 h），计算四个海洋浮标所组成的四边形的漂移速度大小、漂移速度方向、旋转角速度大小（以四个海洋浮标的组成的四边形的重心为旋转中心）。输出每段时间内的结果。
from drift_utils import *
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def main():
    # folder_path = r"E:\BjImages\冰上GNSS控制点数据\0830_冰基长基线浮标GNSS_O文件转换\解算数据"
    folder_path = r"E:\BjImages\冰上GNSS控制点数据\20240904长期冰站GNSS观测数据\20240904长期冰站定位结果\250"
    interval = '600s'
    
    dfs = load_and_preprocess_data(folder_path)
    time_grid = calculate_common_timeline(dfs, interval)
    polar_dfs = convert_to_polar_coordinates(dfs, time_grid)
    results = calculate_parameters(polar_dfs, time_grid, interval)

    # 新增列 direction_deg_north
    results["direction_deg_north"] = np.where(
        results["direction_deg"] <= 90,
        90 - results["direction_deg"],
        450 - results["direction_deg"]
    )

    print("\n计算结果：")
    print(results.to_string(index=False))
    results.to_csv('polar_results.csv', index=False)
    print("\n结果已保存到 polar_results.csv")


    # 绘图
    # 公共的时间格式和刻度设置
    locator = mdates.HourLocator(interval=1)  # 每 4 小时一个主刻度
    formatter = mdates.DateFormatter("%Y/%m/%d %H:%M")

    fig, axes = plt.subplots(3, 1, figsize=(12, 8))

    # 绘制速度图
    axes[0].plot(results['start_time'], results['speed_mps'], label='Speed (m/s)')
    axes[0].set_ylabel('Speed (m/s)')
    axes[0].set_title('Drift Speed Over Time')
    axes[0].legend()
    axes[0].xaxis.set_major_locator(locator)
    axes[0].xaxis.set_major_formatter(formatter)
    for label in axes[0].get_xticklabels():
        label.set_rotation(0)
        label.set_fontsize(8)

    # 绘制角速度图
    axes[1].plot(results['start_time'], results['angular_speed_degps'], label='Angular Speed (deg/s)', color='orange')
    axes[1].set_ylabel('Angular Speed (deg/s)')
    axes[1].set_title('Angular Speed Over Time')
    axes[1].legend()
    axes[1].xaxis.set_major_locator(locator)
    axes[1].xaxis.set_major_formatter(formatter)
    for label in axes[1].get_xticklabels():
        label.set_rotation(0)
        label.set_fontsize(8)

    # 绘制方向图
    axes[2].plot(results['start_time'], results['direction_deg_north'], label='Direction (deg)', color='green')
    axes[2].set_xlabel('Date')
    axes[2].set_ylabel('Direction (deg)')
    axes[2].set_title('Drift Direction Over Time')
    axes[2].legend()
    axes[2].xaxis.set_major_locator(locator)
    axes[2].xaxis.set_major_formatter(formatter)
    for label in axes[2].get_xticklabels():
        label.set_rotation(0)
        label.set_fontsize(8)

    # 调整子图间距和整体布局
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # rect控制上下边距，避免最后一张被裁剪
    plt.subplots_adjust(hspace=0.35)  # hspace 调整子图间隔


    # 收集所有轨迹坐标
    all_x = np.concatenate([df['x'].iloc[1:].values for df in polar_dfs])
    all_y = np.concatenate([df['y'].iloc[1:].values for df in polar_dfs])

    # 计算显示范围，留一点边距
    margin_x = (all_x.max() - all_x.min()) * 0.02  # 2% margin
    margin_y = (all_y.max() - all_y.min()) * 0.02

    x_min, x_max = all_x.min() - margin_x, all_x.max() + margin_x
    y_min, y_max = all_y.min() - margin_y, all_y.max() + margin_y

    # 绘图
    plt.figure(figsize=(8, 10))

    for df in polar_dfs:
        df = df.iloc[1:]
        plt.scatter(
            df['x'], df['y'],
            c=results['speed_mps'],
            cmap='cividis',
            s=20,
            label='Drift Trajectory',
            edgecolors='none'
        )

    plt.xlabel('X Coordinate (m)', fontsize=12)
    plt.ylabel('Y Coordinate (m)', fontsize=12)
    plt.title('Observation Trajectory Map of GNSS Equipments', fontsize=14)

    cbar = plt.colorbar(label='Speed (m/s)')
    cbar.ax.tick_params(labelsize=10)

    plt.legend(['Drift Trajectory'], loc='best')
    plt.grid(True, linestyle='--', alpha=0.3)

    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)

    plt.axis('equal')  # 保持比例尺一致

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()