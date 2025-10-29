import csv

def modify_csv_add_last_column(input_csv, output_csv, txt_file):
    # 读取 CSV 文件
    with open(input_csv, 'r', encoding='utf-8-sig') as infile:
        reader = csv.reader(infile)
        rows = [row for row in reader]  # 读取所有行

    # 确保 CSV 不是空的，并添加新列标题
    if rows:
        rows[0].append("DateTimeOriginal")  # 第一行添加列名

    # 读取 TXT 文件的最后一列时间数据（通过固定长度截取）
    last_column_data = []
    with open(txt_file, 'r', encoding='utf-8-sig') as txtfile:
        for i, line in enumerate(txtfile):
            if i < 2:  # 跳过前几行
                continue
            # 截取时间数据，确保时间戳完整
            timestamp = line.strip()[-22:]
            last_column_data.append(timestamp)

    # 确保新列数据与 CSV 行数匹配
    while len(last_column_data) < len(rows):
        last_column_data.append("")  # 用空字符串填充

    # 为 CSV 文件添加从 TXT 文件读取的时间戳列
    for i in range(1, len(rows)):  # 跳过标题
        if i - 1 < len(last_column_data):
            rows[i].append(last_column_data[i - 1])  # 添加时间戳

    # 写入修改后的数据到新的 CSV 文件
    with open(output_csv, 'w', newline='', encoding='utf-8-sig') as outfile:
        writer = csv.writer(outfile)
        writer.writerows(rows)

    print(f"修改完成，结果已保存至 {output_csv}")

# **使用示例**
input_csv = r"E:\BjImages\ICE06_0906_V500_01\解算POS\pos_metashape_nadir_cam5.csv"  # 原 CSV 文件路径
output_csv = r"E:\BjImages\ICE06_0906_V500_01\解算POS\pos_write_time.csv"  # 输出 CSV 文件路径
txt_file = r"E:\BjImages\ICE06_0906_V500_01\解算POS\2024-09-06 09-41-45_cam5_pos.txt"  # 需要读取的 TXT 文件路径

modify_csv_add_last_column(input_csv, output_csv, txt_file)
