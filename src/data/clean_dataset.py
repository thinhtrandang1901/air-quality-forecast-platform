
import pandas as pd
from pathlib import Path

# ============================================================
# 1. KHAI BAO DUONG DAN
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "beijing_air_quality.csv"
)

OUTPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "beijing_air_quality_clean.csv"
)

# ============================================================
# 2. DOC DU LIEU
# ============================================================

print("=" * 65)
print("AIRSENSE AI - DATA CLEANING")
print("=" * 65)

data = pd.read_csv(INPUT_FILE, parse_dates=["datetime"])

print("\nKich thuoc du lieu ban dau:", data.shape)

# ============================================================
# 3. LOAI BO BAN GHI TRUNG LAP
# ============================================================

before = len(data)

data = data.drop_duplicates(
    subset=["station", "datetime"]
).copy()

print("\nSo ban ghi trung lap da loai:", before - len(data))

# ============================================================
# 4. SAP XEP DU LIEU THEO THOI GIAN
# ============================================================

data = data.sort_values(
    ["station", "datetime"]
).reset_index(drop=True)

# ============================================================
# 5. XU LY DU LIEU THIEU
# ============================================================

numeric_columns = [
    "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
    "TEMP", "PRES", "DEWP", "RAIN", "WSPM"
]

# Noi suy theo thoi gian trong tung tram.
# Gioi han limit=3 de tranh dien qua nhieu gia tri lien tiep.
for column in numeric_columns:
    data[column] = data.groupby("station")[column].transform(
        lambda series: series.interpolate(
            method="linear",
            limit=3,
            limit_area="inside"
        )
    )

# Dien gia tri thieu cua huong gio bang gia tri xuat hien nhieu nhat
data["wd"] = data.groupby("station")["wd"].transform(
    lambda series: series.fillna(
        series.mode().iloc[0] if not series.mode().empty else "Unknown"
    )
)

# ============================================================
# 6. MA HOA HUONG GIO
# ============================================================

wind_direction = pd.get_dummies(
    data["wd"],
    prefix="wd",
    dtype=int
)

data = pd.concat(
    [data.drop(columns=["wd"]), wind_direction],
    axis=1
)

# ============================================================
# 7. KIEM TRA KET QUA
# ============================================================

print("\nKICH THUOC SAU KHI LAM SACH:", data.shape)

print("\nSO LUONG DU LIEU THIEU SAU KHI XU LY:")
print(data.isnull().sum()[data.isnull().sum() > 0])

print("\nTY LE DU LIEU THIEU THEO COT:")
print(
    (data.isnull().mean() * 100)
    .round(2)
    .sort_values(ascending=False)
    .head(10)
)

# ============================================================
# 8. LUU DU LIEU
# ============================================================

data.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 65)
print("HOAN THANH LAM SACH DU LIEU")
print("=" * 65)
print("File da luu tai:", OUTPUT_FILE)
