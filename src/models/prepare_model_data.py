
import pandas as pd
from pathlib import Path

# ============================================================
# 1. KHAI BAO DUONG DAN
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "beijing_modeling.csv"
)

OUTPUT_DIR = ROOT_DIR / "data" / "processed"

TRAIN_FILE = OUTPUT_DIR / "train_data.csv"
TEST_FILE = OUTPUT_DIR / "test_data.csv"

print("=" * 65)
print("AIRSENSE AI - TRAIN TEST SPLIT")
print("=" * 65)

# ============================================================
# 2. DOC DU LIEU
# ============================================================

data = pd.read_csv(
    INPUT_FILE,
    parse_dates=["datetime"]
)

data = data.sort_values("datetime").reset_index(drop=True)

print("\nTong so ban ghi:", len(data))

# ============================================================
# 3. XAC DINH CAC BIEN DAU VAO
# ============================================================

target = "target_PM25"

# Khong dua cac cot thoi gian goc va cot ID vao mo hinh.
# datetime chi dung de chia du lieu theo thoi gian.
excluded_columns = [
    "No",
    "year",
    "month",
    "day",
    "hour",
    "datetime",
    "PM2.5",
    target
]

feature_columns = [
    column for column in data.columns
    if column not in excluded_columns
]

# ============================================================
# 4. CHIA DU LIEU THEO MOC THOI GIAN
# ============================================================

unique_times = sorted(data["datetime"].unique())

split_index = int(len(unique_times) * 0.8)
split_time = unique_times[split_index]

train_data = data[
    data["datetime"] < split_time - pd.Timedelta(hours=1)
].copy()

test_data = data[
    data["datetime"] >= split_time
].copy()

# ============================================================
# 5. TAO TAP TRAIN VA TEST
# ============================================================

train_data = train_data[
    feature_columns + [target, "datetime"]
]

test_data = test_data[
    feature_columns + [target, "datetime"]
]

train_data.to_csv(TRAIN_FILE, index=False)
test_data.to_csv(TEST_FILE, index=False)

# ============================================================
# 6. BAO CAO KET QUA
# ============================================================

print("\nMOC THOI GIAN CHIA DU LIEU:")
print("Thoi diem bat dau:", data["datetime"].min())
print("Thoi diem chia:", split_time)
print("Thoi diem ket thuc:", data["datetime"].max())

print("\nKICH THUOC TRAIN:", train_data.shape)
print("KICH THUOC TEST:", test_data.shape)

print("\nTY LE CHIA:")
print("Train:", round(len(train_data) / len(data) * 100, 2), "%")
print("Test:", round(len(test_data) / len(data) * 100, 2), "%")

print("\nSO BIEN DAU VAO:", len(feature_columns))

print("\nSO GIA TRI THIEU TRONG TRAIN:")
print(train_data[feature_columns].isnull().sum().sum())

print("\nSO GIA TRI THIEU TRONG TEST:")
print(test_data[feature_columns].isnull().sum().sum())

print("\nTHONG KE TARGET TRAIN:")
print(train_data[target].describe().round(2))

print("\nTHONG KE TARGET TEST:")
print(test_data[target].describe().round(2))

print("\n" + "=" * 65)
print("HOAN THANH CHIA TRAIN TEST")
print("=" * 65)

print("Train:", TRAIN_FILE)
print("Test:", TEST_FILE)
