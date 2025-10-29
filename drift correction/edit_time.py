import pandas as pd
from datetime import datetime, timedelta

# 读取原始 CSV 文件
df = pd.read_csv(r'E:\BohaiImage\外方位元素(加时间）.csv', sep=',')  # 如果是逗号分隔符就用 sep=','

# 将 'time' 列转为 datetime，并加上 8 小时
df['time'] = pd.to_datetime(df['time'], format='%Y/%m/%d %H:%M:%S') + timedelta(hours=8)

# 转回原格式（字符串）
df['time'] = df['time'].dt.strftime('%Y/%-m/%-d %H:%M:%S')  # Windows 上用 '%#m/%#d' 代替 '%-m/%-d'

# 保存到新文件
df.to_csv(r'E:\BohaiImage\外方位元素(加时间+8）.csv', index=False, sep=',')
