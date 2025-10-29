import math
from pyproj import Transformer

# 计算航线方位角
def calculate_azimuth_proj3413(lat1, lon1, lat2, lon2):
    """
    计算基于 EPSG:3413 投影的航线方位角
    0° = 北，顺时针为正
    """
    # 坐标转换器：WGS84 -> EPSG:3413
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3413", always_xy=True)

    # 投影到平面坐标
    x1, y1 = transformer.transform(lon1, lat1)
    x2, y2 = transformer.transform(lon2, lat2)

    dx = x2 - x1
    dy = y2 - y1

    # 基于平面坐标计算 azimuth
    azimuth = math.degrees(math.atan2(dx, dy))  # dx 对应东向，dy 对应北向
    azimuth = (azimuth + 360) % 360  # 转换到 [0,360)

    return azimuth


if __name__ == "__main__":
    # 航线起点 (纬度, 经度)，终点 (纬度, 经度)
    lat1, lon1 = 78.77913349, -176.6252024
    lat2, lon2 = 78.77908011, -176.5972039

    azimuth = calculate_azimuth_proj3413(lat1, lon1, lat2, lon2)
    print(f"航线方位角 (Azimuth EPSG:3413): {azimuth:.2f}°")
