
import pandas as pd
from pathlib import Path

# Xác định đường dẫn dự án
ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT_DIR / "data" / "processed" / "beijing_air_quality.csv"
REPORT_DIR = ROOT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Đọc dữ liệu
df = pd.read_csv(DATA_FILE)

print("=" * 65)
print("AIRSENSE AI - DATA QUALITY ANALYSIS")
print("=" * 65)

# 1. Kiểm tra bản ghi trùng lặp
print("\n1. KIỂM TRA BẢN GHI TRÙNG LẶP")

duplicate_count = df.duplicated(
    subset=["station", "datetime"]
).sum()

print("Số bản ghi trùng lặp:", duplicate_count)

# 2. Kiểm tra dữ liệu thiếu theo từng trạm
print("\n2. TỶ LỆ PM2.5 THIẾU THEO TRẠM")

missing_pm25 = (
    df.groupby("station")["PM2.5"]
    .agg(
        Total="size",
        Missing="count"
    )
)

missing_pm25["Missing"] = (
    missing_pm25["Total"] - missing_pm25["Missing"]
)

missing_pm25["Missing_Percent"] = (
    missing_pm25["Missing"] / missing_pm25["Total"] * 100
).round(2)

print(missing_pm25)

# 3. Thống kê biến PM2.5
print("\n3. THỐNG KÊ PM2.5")

print(df["PM2.5"].describe().round(2))

# 4. Kiểm tra giá trị PM2.5 âm
print("\n4. KIỂM TRA PM2.5 ÂM")

negative_count = (df["PM2.5"] < 0).sum()

print("Số giá trị PM2.5 âm:", negative_count)

# 5. Kiểm tra khoảng thời gian của dữ liệu
print("\n5. KHOẢNG THỜI GIAN")

print("Thời gian bắt đầu:", df["datetime"].min())
print("Thời gian kết thúc:", df["datetime"].max())

# 6. Lưu báo cáo dữ liệu thiếu theo trạm
output_file = REPORT_DIR / "pm25_missing_by_station.csv"
missing_pm25.to_csv(output_file)

print("\n" + "=" * 65)
print("HOÀN THÀNH PHÂN TÍCH CHẤT LƯỢNG DỮ LIỆU")
print("=" * 65)
print("Báo cáo đã lưu tại:", output_file)
