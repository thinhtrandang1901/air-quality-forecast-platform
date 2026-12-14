
import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# 1. KHAI BAO DUONG DAN
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

REALTIME_FILE = (
    ROOT_DIR / "data" / "realtime" / "live_observations.csv"
)

HISTORY_FILE = (
    ROOT_DIR / "data" / "processed" / "beijing_air_quality.csv"
)

TRAIN_FILE = (
    ROOT_DIR / "data" / "processed" / "train_data.csv"
)


# ============================================================
# 2. DANH SACH 12 TRAM CHUAN
# ============================================================

EXPECTED_STATIONS = [
    "Aotizhongxin",
    "Changping",
    "Dingling",
    "Dongsi",
    "Guanyuan",
    "Gucheng",
    "Huairou",
    "Nongzhanguan",
    "Shunyi",
    "Tiantan",
    "Wanliu",
    "Wanshouxigong"
]


# ============================================================
# 3. DONG BO 53 DAC TRUNG VOI MO HINH HUAN LUYEN
# ============================================================

if not TRAIN_FILE.exists():
    raise FileNotFoundError(
        f"Khong tim thay file huan luyen: {TRAIN_FILE}"
    )

TRAIN_COLUMNS = pd.read_csv(
    TRAIN_FILE,
    nrows=0
).columns.tolist()

FEATURE_COLUMNS = [
    col for col in TRAIN_COLUMNS
    if col not in ["target_PM25", "datetime"]
]

if len(FEATURE_COLUMNS) != 53:
    raise ValueError(
        f"So dac trung trong train_data khong dung: "
        f"{len(FEATURE_COLUMNS)}"
    )


# ============================================================
# 4. CAC COT DU LIEU GOC
# ============================================================

DATA_COLUMNS = [
    "PM2.5",
    "PM10",
    "SO2",
    "NO2",
    "CO",
    "O3",
    "TEMP",
    "PRES",
    "DEWP",
    "RAIN",
    "wd",
    "WSPM"
]

NUMERIC_COLUMNS = [
    "PM2.5",
    "PM10",
    "SO2",
    "NO2",
    "CO",
    "O3",
    "TEMP",
    "PRES",
    "DEWP",
    "RAIN",
    "WSPM"
]


# ============================================================
# 5. CHUAN HOA DU LIEU REALTIME
# ============================================================

def prepare_realtime_data(data):

    data = data.copy()

    data = data.rename(
        columns={
            "temperature": "TEMP",
            "pressure": "PRES",
            "dew_point": "DEWP",
            "wind_direction": "wd",
            "wind_speed": "WSPM"
        }
    )

    data["datetime"] = (
        pd.to_datetime(
            data["source_datetime"],
            errors="coerce",
            utc=True
        )
        .dt.tz_convert("Asia/Shanghai")
        .dt.tz_localize(None)
    )

    data = data.dropna(
        subset=["datetime", "station"]
    )

    return data


# ============================================================
# 6. CHUAN HOA DU LIEU LICH SU
# ============================================================

def prepare_history_data(data):

    data = data.copy()

    data["datetime"] = pd.to_datetime(
        data["datetime"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["datetime", "station"]
    )

    return data


# ============================================================
# 7. KET HOP DU LIEU LICH SU VA REALTIME
# ============================================================

def merge_history_realtime(history, realtime):

    latest_realtime_time = realtime["datetime"].max()

    # Khong su dung du lieu lich su sau thoi diem du bao
    history = history[
        history["datetime"] <= latest_realtime_time
    ].copy()

    history = history[
        ["station", "datetime"] + DATA_COLUMNS
    ]

    realtime = realtime[
        ["station", "datetime"] + DATA_COLUMNS
    ]

    # Du lieu lich su dung truoc
    # Du lieu realtime dung sau
    combined = pd.concat(
        [history, realtime],
        ignore_index=True
    )

    # Uu tien gia tri realtime khi trung timestamp
    combined = (
        combined
        .sort_values(["station", "datetime"])
        .groupby(
            ["station", "datetime"],
            as_index=False,
            sort=False
        )[DATA_COLUMNS]
        .last()
    )

    combined = combined.sort_values(
        ["station", "datetime"]
    ).reset_index(drop=True)

    return combined


# ============================================================
# 8. TAO CAC DAC TRUNG CHO MO HINH
# ============================================================

def create_features(data):

    data = data.copy()

    # --------------------------------------------------------
    # 8.1. Chuyen cac cot so ve dang numeric
    # --------------------------------------------------------

    for col in NUMERIC_COLUMNS:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    # --------------------------------------------------------
    # 8.2. Xu ly gia tri thieu theo huong qua khu
    # --------------------------------------------------------

    for col in NUMERIC_COLUMNS:

        data[col] = data.groupby("station")[col].transform(
            lambda s: s.ffill(limit=3)
        )

    data["wd"] = data.groupby("station")["wd"].transform(
        lambda s: s.ffill(limit=3)
    )

    data["wd"] = data["wd"].fillna("Unknown")

    # --------------------------------------------------------
    # 8.3. Tao bien thoi gian
    # --------------------------------------------------------

    data["hour"] = data["datetime"].dt.hour

    data["month"] = data["datetime"].dt.month

    data["hour_sin"] = np.sin(
        2 * np.pi * data["hour"] / 24
    )

    data["hour_cos"] = np.cos(
        2 * np.pi * data["hour"] / 24
    )

    data["month_sin"] = np.sin(
        2 * np.pi * data["month"] / 12
    )

    data["month_cos"] = np.cos(
        2 * np.pi * data["month"] / 12
    )

    data["dayofweek"] = (
        data["datetime"].dt.day_of_week
    )

    # --------------------------------------------------------
    # 8.4. PM2.5 hien tai
    # --------------------------------------------------------

    data["PM25_current"] = data["PM2.5"]

    # --------------------------------------------------------
    # 8.5. Tao cac dac trung lag
    # --------------------------------------------------------

    for lag in [1, 3, 6, 12, 24]:

        data[f"PM25_lag_{lag}"] = (
            data.groupby("station")["PM2.5"]
            .shift(lag)
        )

    # --------------------------------------------------------
    # 8.6. Tao cac dac trung rolling mean
    # --------------------------------------------------------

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

    return data


# ============================================================
# 9. XAY DUNG DU LIEU REALTIME HOAN CHINH
# ============================================================

def build_realtime_features(data=None, history=None):

    print("=" * 65)
    print("AIRSENSE AI - REALTIME FEATURE BUILDER")
    print("=" * 65)

    # --------------------------------------------------------
    # 9.1. Doc du lieu realtime
    # --------------------------------------------------------

    if data is None:

        if not REALTIME_FILE.exists():
            raise FileNotFoundError(
                f"Khong tim thay: {REALTIME_FILE}"
            )

        data = pd.read_csv(REALTIME_FILE)

    if data.empty:
        raise ValueError(
            "Du lieu realtime dang rong!"
        )

    realtime = prepare_realtime_data(data)

    if realtime.empty:
        raise ValueError(
            "Khong co ban ghi realtime hop le!"
        )

    # --------------------------------------------------------
    # 9.2. Doc du lieu lich su
    # --------------------------------------------------------

    if history is None:

        if not HISTORY_FILE.exists():
            raise FileNotFoundError(
                f"Khong tim thay: {HISTORY_FILE}"
            )

        history = pd.read_csv(HISTORY_FILE)

    if history.empty:
        raise ValueError(
            "Du lieu lich su dang rong!"
        )

    historical = prepare_history_data(history)

    # --------------------------------------------------------
    # 9.3. Kiem tra cac cot bat buoc
    # --------------------------------------------------------

    required_columns = [
        "station",
        "datetime"
    ] + DATA_COLUMNS

    for col in required_columns:

        if col not in historical.columns:
            raise ValueError(
                f"Du lieu lich su thieu cot: {col}"
            )

        if col not in realtime.columns:
            raise ValueError(
                f"Du lieu realtime thieu cot: {col}"
            )

    # --------------------------------------------------------
    # 9.4. Ket hop du lieu lich su va realtime
    # --------------------------------------------------------

    combined = merge_history_realtime(
        historical,
        realtime
    )

    latest_time = realtime["datetime"].max()

    # --------------------------------------------------------
    # 9.5. Tao dac trung
    # --------------------------------------------------------

    featured_data = create_features(combined)

    # --------------------------------------------------------
    # 9.6. Lay du lieu tai thoi diem realtime moi nhat
    # --------------------------------------------------------

    latest_data = featured_data[
        featured_data["datetime"] == latest_time
    ].copy()

    latest_data = latest_data.sort_values(
        "station"
    ).reset_index(drop=True)

    if latest_data.empty:
        raise ValueError(
            "Khong tim thay du lieu tai thoi diem realtime moi nhat!"
        )

    # --------------------------------------------------------
    # 9.7. KIEM TRA DU 12 TRAM
    # --------------------------------------------------------

    actual_stations = set(
        latest_data["station"]
    )

    missing_stations = (
        set(EXPECTED_STATIONS) - actual_stations
    )

    unexpected_stations = (
        actual_stations - set(EXPECTED_STATIONS)
    )

    if missing_stations or unexpected_stations:

        raise ValueError(
            f"Du lieu tram khong hop le! "
            f"Thieu: {sorted(missing_stations)} | "
            f"Tram la: {sorted(unexpected_stations)}"
        )

    if latest_data["station"].duplicated().any():

        raise ValueError(
            "Phat hien tram bi trung!"
        )

    if len(latest_data) != 12:

        raise ValueError(
            f"So tram khong hop le: {len(latest_data)}"
        )

    # --------------------------------------------------------
    # 9.8. ONE-HOT ENCODING
    # --------------------------------------------------------

    latest_data["station_original"] = (
        latest_data["station"]
    )

    latest_data = pd.get_dummies(
        latest_data,
        columns=["station", "wd"],
        dtype=int
    )

    # --------------------------------------------------------
    # 9.9. DONG BO 53 DAC TRUNG
    # --------------------------------------------------------

    for col in FEATURE_COLUMNS:

        if col not in latest_data.columns:
            latest_data[col] = 0

    X = latest_data[FEATURE_COLUMNS].copy()

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # --------------------------------------------------------
    # 9.10. KIEM TRA DAC TRUNG
    # --------------------------------------------------------

    if X.shape[1] != 53:

        raise ValueError(
            f"So dac trung khong dung: {X.shape[1]}"
        )

    empty_columns = X.columns[
        X.isna().all()
    ].tolist()

    if empty_columns:

        raise ValueError(
            f"Cac dac trung khong co du lieu: {empty_columns}"
        )

    missing_values = X.isnull().sum().sum()

    # --------------------------------------------------------
    # 9.11. THONG TIN CAC TRAM
    # --------------------------------------------------------

    info = latest_data[
        ["station_original", "datetime"]
    ].rename(
        columns={
            "station_original": "station"
        }
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 9.12. KIEM TRA KET QUA
    # --------------------------------------------------------

    print("\nTHONG TIN DU LIEU")

    print(
        "So dong lich su ban dau:",
        len(historical)
    )

    print(
        "So dong realtime:",
        len(realtime)
    )

    print(
        "So dong sau khi ket hop:",
        len(combined)
    )

    print(
        "So tram du bao:",
        len(X)
    )

    print(
        "So dac trung:",
        X.shape[1]
    )

    print(
        "Thoi diem du bao:",
        latest_time
    )

    print(
        "Kich thuoc X:",
        X.shape
    )

    print(
        "So gia tri thieu:",
        missing_values
    )

    print("\nDANH SACH CAC TRAM")

    print(
        info["station"].tolist()
    )

    print("\nKIEM TRA DAC TRUNG LAG")

    lag_columns = [
        "PM25_current",
        "PM25_lag_1",
        "PM25_lag_3",
        "PM25_lag_6",
        "PM25_lag_12",
        "PM25_lag_24",
        "PM25_rolling_mean_3",
        "PM25_rolling_mean_6",
        "PM25_rolling_mean_24"
    ]

    print(
        latest_data[lag_columns].head(12)
    )

    print("\n" + "=" * 65)

    # --------------------------------------------------------
    # 9.13. KIEM TRA TRUNG LAP TRAM
    # --------------------------------------------------------

    if info["station"].nunique() != 12:

        raise ValueError(
            "Du lieu thoi diem moi nhat co tram bi trung!"
        )

    return X, info


# ============================================================
# 10. CHAY KIEM TRA DOC LAP
# ============================================================

if __name__ == "__main__":

    X, info = build_realtime_features()

    print("\n5 DONG DU LIEU DAU TIEN")

    print(X.head())

    print("\nTHONG TIN CAC TRAM")

    print(info)
