import pandas as pd

# 读取原始 CSV 文件（假设是以制表符 tab 分隔的）
df = pd.read_csv(r'E:\BohaiImage\interpolated_ship_positions.csv', sep=',', engine='python', encoding='gbk')
print(df.columns.tolist())

df.columns = df.columns.str.strip().str.replace(':', '', regex=False)

# 解析 UPDATETIME 为 datetime 类型
df['UPDATETIME'] = pd.to_datetime(df['utc_time'], format='%Y/%m/%d %H:%M:%S')

# 拆分为六个时间相关的列
df['year'] = df['UPDATETIME'].dt.year
df['month'] = df['UPDATETIME'].dt.month
df['day'] = df['UPDATETIME'].dt.day
df['hour'] = df['UPDATETIME'].dt.hour
df['minute'] = df['UPDATETIME'].dt.minute
df['second'] = df['UPDATETIME'].dt.second
print("done")
# 保存所有列（包括原始的）到新的 CSV 文件
df.to_csv(r'E:\BohaiImage\ZHONGSHANDAXUE_JI_DI_20250301_interpolation.csv', index=False)
