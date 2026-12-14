
import time
import requests
import pandas as pd

from pathlib import Path

from data_collector import (
    fetch_latest_event,
    get_last_sequence,
    save_event
)

from predict_realtime import predict_realtime


# ============================================================
# 1. KHAI BAO CAU HINH
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

PREDICTION_FILE = (
    ROOT_DIR
    / "data"
    / "realtime"
    / "realtime_predictions.csv"
)

POLL_INTERVAL = 1

EXPECTED_STATIONS = 12


# ============================================================
# 2. KIEM TRA DU LIEU SU KIEN
# ============================================================

def validate_event(event):

    if not isinstance(event, dict):

        print("[WARNING] Event khong hop le.")

        return False

    observations = event.get(
        "observations",
        []
    )

    stations = [
        item.get("station")
        for item in observations
        if item.get("station")
    ]

    unique_stations = set(stations)

    # Kiem tra so luong tram
    if len(observations) != EXPECTED_STATIONS:

        print(
            f"[WARNING] Event chua du 12 tram: "
            f"{len(observations)}/{EXPECTED_STATIONS}"
        )

        return False

    # Kiem tra tram trung lap
    if len(unique_stations) != EXPECTED_STATIONS:

        print(
            "[WARNING] Event co tram bi trung lap."
        )

        return False

    return True


# ============================================================
# 3. LUU LICH SU DU BAO
# ============================================================

def append_prediction_history(results):

    # Kiem tra ket qua
    if results is None or results.empty:

        print(
            "[WARNING] Khong co ket qua de luu."
        )

        return 0

    PREDICTION_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Cac cot xac dinh mot ket qua du bao duy nhat
    key_columns = [
        "station",
        "feature_datetime",
        "forecast_datetime"
    ]

    # Kiem tra cac cot bat buoc
    missing_columns = [
        col
        for col in key_columns
        if col not in results.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Thieu cot bat buoc: {missing_columns}"
        )

    results = results.copy()

    # Loai bo trung lap trong batch hien tai
    results = results.drop_duplicates(
        subset=key_columns,
        keep="last"
    )

    # --------------------------------------------------------
    # 3.1. KIEM TRA LICH SU DA TON TAI
    # --------------------------------------------------------

    if PREDICTION_FILE.exists():

        history = pd.read_csv(
            PREDICTION_FILE,
            encoding="utf-8-sig"
        )

        if not history.empty:

            missing_history_columns = [
                col
                for col in key_columns
                if col not in history.columns
            ]

            if missing_history_columns:

                raise ValueError(
                    "File lich su thieu cac cot: "
                    f"{missing_history_columns}"
                )

            # Tao khoa du lieu lich su
            existing_keys = pd.MultiIndex.from_frame(
                history[key_columns].astype(str)
            )

            # Tao khoa du lieu moi
            new_keys = pd.MultiIndex.from_frame(
                results[key_columns].astype(str)
            )

            # Chi giu lai cac ket qua chua ton tai
            results = results.loc[
                ~new_keys.isin(existing_keys)
            ]

    # --------------------------------------------------------
    # 3.2. GHI NOI DU LIEU MOI
    # --------------------------------------------------------

    if results.empty:

        print(
            "[INFO] Tat ca ket qua da ton tai. "
            "Khong them dong moi."
        )

        return 0

    file_exists = (
        PREDICTION_FILE.exists()
        and PREDICTION_FILE.stat().st_size > 0
    )

    results.to_csv(
        PREDICTION_FILE,
        mode="a",
        header=not file_exists,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        "[SAVED] Da them",
        len(results),
        "dong vao lich su du bao."
    )

    return len(results)


# ============================================================
# 4. MAIN REALTIME PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("AIRSENSE AI - AUTOMATIC REALTIME PIPELINE")
    print("=" * 70)

    # Lay sequence cuoi cung da luu
    last_sequence = get_last_sequence()

    if last_sequence is None:
        last_sequence = 0

    print(
        "Last saved sequence:",
        last_sequence
    )

    print(
        "Prediction history:",
        PREDICTION_FILE
    )

    print(
        "Polling interval:",
        POLL_INTERVAL,
        "seconds"
    )

    total_events = 0
    total_predictions = 0

    print("\nSTARTING AUTOMATIC PIPELINE...")

    # --------------------------------------------------------
    # 4.1. VONG LAP THU THAP DU LIEU
    # --------------------------------------------------------

    try:

        while True:

            try:

                # Lay su kien moi nhat tu simulator
                event = fetch_latest_event()

                if not event:

                    time.sleep(POLL_INTERVAL)

                    continue

                # Lay sequence cua event
                sequence = int(
                    event.get("sequence", 0)
                )

                # Bo qua event da xu ly
                if sequence <= last_sequence:

                    time.sleep(POLL_INTERVAL)

                    continue

                # Kiem tra event
                if not validate_event(event):

                    print(
                        "[WARNING] Bo qua event khong hop le:",
                        sequence
                    )

                    time.sleep(POLL_INTERVAL)

                    continue

                # Kiem tra sequence gap
                if (
                    last_sequence > 0
                    and sequence > last_sequence + 1
                ):

                    print(
                        "[WARNING] Sequence gap:",
                        last_sequence,
                        "->",
                        sequence
                    )

                # ------------------------------------------------
                # 4.2. LUU DU LIEU QUAN TRAC
                # ------------------------------------------------

                record_count = len(
                    event["observations"]
                )

                print("\n" + "=" * 70)

                print(
                    f"[NEW EVENT] Sequence: {sequence} | "
                    f"Stations: {record_count}"
                )

                print(
                    "Source time:",
                    event["source_datetime"]
                )

                save_event(event)

                # Cap nhat sequence da xu ly
                last_sequence = sequence

                # ------------------------------------------------
                # 4.3. DU BAO PM2.5
                # ------------------------------------------------

                print(
                    "\n[PREDICTION] Dang chay mo hinh..."
                )

                results = predict_realtime(
                    save_output=False
                )

                # ------------------------------------------------
                # 4.4. LUU LICH SU DU BAO
                # ------------------------------------------------

                saved_count = append_prediction_history(
                    results
                )

                total_events += 1

                total_predictions += saved_count

                # ------------------------------------------------
                # 4.5. HIEN THI TRANG THAI PIPELINE
                # ------------------------------------------------

                print("\nPIPELINE STATUS")

                print(
                    "Total events:",
                    total_events
                )

                print(
                    "Total predicted stations:",
                    total_predictions
                )

                print(
                    "Last processed sequence:",
                    last_sequence
                )

                print("=" * 70)

            except requests.RequestException as error:

                print(
                    "[API ERROR]",
                    error
                )

            except Exception as error:

                print(
                    "[PIPELINE ERROR]",
                    type(error).__name__,
                    ":",
                    error
                )

            # Cho den lan kiem tra tiep theo
            time.sleep(POLL_INTERVAL)

    except KeyboardInterrupt:

        print("\n" + "=" * 70)

        print(
            "PIPELINE STOPPED BY USER"
        )

        print(
            "Total events processed:",
            total_events
        )

        print(
            "Total predicted stations:",
            total_predictions
        )

        print("=" * 70)


# ============================================================
# 5. RUN PIPELINE
# ============================================================

if __name__ == "__main__":

    main()
