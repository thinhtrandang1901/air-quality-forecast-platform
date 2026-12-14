
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# 1. KHAI BAO DUONG DAN
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "beijing_air_quality.csv"
)

OUTPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "beijing_modeling.csv"
)

print("=" * 65)
print("AIRSENSE AI - FEATURE ENGINEERING")
print("=" * 65)

# ============================================================
# 2. DOC VA SAP XEP DU LIEU
# ============================================================

data = pd.read_csv(INPUT_FILE, parse_dates=["datetime"])

data = data.sort_values(
    ["station", "datetime"]
).reset_index(drop=True)

print("\nKich thuoc du lieu ban dau:", data.shape)

# ============================================================
# 3. XU LY DU LIEU THIEU THEO HUONG QUA KHU
# ============================================================

numeric_columns = [
    "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
    "TEMP", "PRES", "DEWP", "RAIN", "WSPM"
]

# Chi dien gia tri tu cac quan sat truoc do.
# Khong noi suy hai chieu de tranh su dung thong tin tuong lai.
for column in numeric_columns:
    data[column] = data.groupby("station")[column].transform(
        lambda s: s.ffill(limit=3)
    )

data["wd"] = data.groupby("station")["wd"].transform(
    lambda s: s.ffill(limit=3)
)

data["wd"] = data["wd"].fillna("Unknown")

# ============================================================
# 4. TAO BIEN THOI GIAN
# ============================================================

data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)

data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12)
data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12)

data["dayofweek"] = data["datetime"].dt.dayofweek

# ============================================================
# 5. TAO CAC BIEN PM2.5 TRONG QUA KHU
# ============================================================

# Luu gia tri PM2.5 quan sat thuc te de lam muc tieu du bao.
data["target_PM25"] = (
    data.groupby("station")["PM2.5"].shift(-1)
)

# Cac dac trung PM2.5 tai thoi diem hien tai va qua khu.
data["PM25_current"] = data["PM2.5"]

for lag in [1, 3, 6, 12, 24]:
    data[f"PM25_lag_{lag}"] = (
        data.groupby("station")["PM2.5"].shift(lag)
    )

# Trung binh truot: chi su dung du lieu den thoi diem hien tai.
for window in [3, 6, 24]:
    data[f"PM25_rolling_mean_{window}"] = (
        data.groupby("station")["PM2.5"]
        .transform(
            lambda s: s.rolling(
                window=window,
                min_periods=1
            ).mean()
        )
    )

# ============================================================
# 6. MA HOA CAC BIEN PHAN LOAI
# ============================================================

data = pd.get_dummies(
    data,
    columns=["station", "wd"],
    dtype=int
)

# ============================================================
# 7. LOAI CAC DONG KHONG CO MUC TIEU DU BAO
# ============================================================

before = len(data)

# Chi giu dong co PM2.5 thuc te tai gio tiep theo.
data = data.dropna(subset=["target_PM25"]).copy()

print("\nSo dong khong co muc tieu du bao da loai:",
      before - len(data))

# ============================================================
# 8. KIEM TRA VA LUU DU LIEU
# ============================================================

print("\nKICH THUOC DU LIEU SAU FEATURE ENGINEERING:")
print(data.shape)

print("\nTHONG TIN BIEN DU BAO:")
print("Muc tieu: target_PM25")
print("Thoi gian du bao: 1 gio tiep theo")

print("\nCAC BIEN PM2.5 DUOC TAO:")
print([
    col for col in data.columns
    if "PM25" in col
])

print("\nSO LUONG GIA TRI THIEU:")
print(data.isnull().sum().sum())

data.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 65)
print("HOAN THANH FEATURE ENGINEERING")
print("=" * 65)
print("File da luu tai:", OUTPUT_FILE)
