
import pandas as pd
import joblib

from pathlib import Path

from feature_builder import build_realtime_features


# ============================================================
# 1. KHAI BAO DUONG DAN
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_FILE = (
    ROOT_DIR
    / "artifacts"
    / "ensemble_pm25.joblib"
)

OUTPUT_FILE = (
    ROOT_DIR
    / "data"
    / "realtime"
    / "realtime_predictions.csv"
)


# ============================================================
# 2. HAM DU BAO PM2.5 REALTIME
# ============================================================

def predict_realtime(save_output=True):

    print("=" * 65)
    print("AIRSENSE AI - REALTIME PM2.5 PREDICTION")
    print("=" * 65)

    # --------------------------------------------------------
    # 2.1. KIEM TRA VA TAI MO HINH
    # --------------------------------------------------------

    if not MODEL_FILE.exists():

        raise FileNotFoundError(
            f"Khong tim thay mo hinh: {MODEL_FILE}"
        )

    print("\nDang tai mo hinh Ensemble...")

    model = joblib.load(MODEL_FILE)

    print("Tai mo hinh thanh cong!")

    # --------------------------------------------------------
    # 2.2. XAY DUNG DU LIEU DAU VAO
    # --------------------------------------------------------

    print("\nDang xay dung realtime features...")

    X, info = build_realtime_features()

    if X.empty:

        print("Khong co du lieu realtime de du bao.")

        return pd.DataFrame()

    print(f"So tram quan trac: {len(X)}")
    print(f"So features: {X.shape[1]}")

    # --------------------------------------------------------
    # 2.3. KIEM TRA SO LUONG FEATURES
    # --------------------------------------------------------

    if hasattr(model, "n_features_in_"):

        expected_features = model.n_features_in_

        actual_features = X.shape[1]

        if actual_features != expected_features:

            raise ValueError(
                "So luong features khong khop!\n"
                f"Model yeu cau: {expected_features}\n"
                f"Dau vao hien tai: {actual_features}"
            )

    # --------------------------------------------------------
    # 2.4. DU BAO PM2.5
    # --------------------------------------------------------

    print("\nDang du bao PM2.5...")

    predictions = model.predict(X)

    # Khong cho phep gia tri du bao am
    predictions = predictions.clip(min=0)

    # --------------------------------------------------------
    # 2.5. TAO BANG KET QUA
    # --------------------------------------------------------

    results = info.copy()

    results = results.rename(
        columns={
            "datetime": "feature_datetime"
        }
    )

    # Thoi diem du bao la gio tiep theo
    results["forecast_datetime"] = (
        pd.to_datetime(results["feature_datetime"])
        + pd.Timedelta(hours=1)
    )

    # PM2.5 hien tai
    results["PM25_current"] = (
        X["PM25_current"].values
    )

    # PM2.5 du bao
    results["PM25_predicted"] = predictions

    # Ten mo hinh
    results["model"] = "Ensemble"

    # Sap xep theo ten tram
    results = results.sort_values(
        by="station"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 2.6. KIEM TRA KET QUA
    # --------------------------------------------------------

    print("\nDa du bao thanh cong!")

    print(
        f"So tram du bao: {len(results)}"
    )

    print(
        f"So features dau vao: {X.shape[1]}"
    )

    print(
        "\nThoi diem du lieu dau vao:"
    )

    print(
        results["feature_datetime"].iloc[0]
    )

    print(
        "\nThoi diem du bao:"
    )

    print(
        results["forecast_datetime"].iloc[0]
    )

    # --------------------------------------------------------
    # 2.7. LUU KET QUA
    # --------------------------------------------------------

    if save_output:

        OUTPUT_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        results.to_csv(
            OUTPUT_FILE,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"\nDa luu ket qua tai: {OUTPUT_FILE}"
        )

    else:

        print(
            "\nBo qua luu file truc tiep. "
            "Pipeline se tu luu ket qua."
        )

    # --------------------------------------------------------
    # 2.8. HIEN THI KET QUA DU BAO
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("KET QUA DU BAO PM2.5")
    print("=" * 65)

    display_columns = [
        "station",
        "feature_datetime",
        "forecast_datetime",
        "PM25_current",
        "PM25_predicted",
        "model"
    ]

    print(
        results[display_columns].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # 2.9. THONG KE KET QUA
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("THONG KE DU BAO")
    print("=" * 65)

    print(
        f"Gia tri PM2.5 du bao trung binh: "
        f"{results['PM25_predicted'].mean():.2f}"
    )

    print(
        f"Gia tri PM2.5 du bao lon nhat: "
        f"{results['PM25_predicted'].max():.2f}"
    )

    print(
        f"Gia tri PM2.5 du bao nho nhat: "
        f"{results['PM25_predicted'].min():.2f}"
    )

    print(
        f"Tong so tram du bao: {len(results)}"
    )

    print("=" * 65)

    return results


# ============================================================
# 3. CHAY DOC LAP
# ============================================================

if __name__ == "__main__":

    predict_realtime()
