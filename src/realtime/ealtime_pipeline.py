
import csv
import os
import time
import requests

from pathlib import Path
from datetime import datetime

from data_collector import (
    fetch_latest_event,
    get_last_sequence,
    save_event
)

from predict_realtime import predict_realtime


# ============================================================
# 1. CONFIGURATION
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
# 2. CHECK COMPLETE EVENT
# ============================================================

def validate_event(event):

    observations = event.get("observations", [])

    stations = [
        item.get("station")
        for item in observations
        if item.get("station")
    ]

    unique_stations = set(stations)

    if len(observations) != EXPECTED_STATIONS:
        print(
            f"[WARNING] Event chua du 12 tram: "
            f"{len(observations)}/{EXPECTED_STATIONS}"
        )
        return False

    if len(unique_stations) != EXPECTED_STATIONS:
        print("[WARNING] Event co tram bi trung lap.")
        return False

    return True


# ============================================================
# 3. SAVE PREDICTION HISTORY
# ============================================================

def append_prediction_history(results):

    PREDICTION_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    file_exists = PREDICTION_FILE.exists()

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


# ============================================================
# 4. MAIN PIPELINE
# ============================================================

def main():

    print("=" * 70)
    print("AIRSENSE AI - AUTOMATIC REALTIME PIPELINE")
    print("=" * 70)

    last_sequence = get_last_sequence()

    print("Last saved sequence:", last_sequence)
    print("Prediction history:", PREDICTION_FILE)
    print("Polling interval:", POLL_INTERVAL, "seconds")

    print("\nSTARTING AUTOMATIC PIPELINE...")
    print("Nhan Ctrl + C de dung chuong trinh.\n")

    total_events = 0
    total_predictions = 0

    while True:

        try:

            event = fetch_latest_event()

            sequence = int(event["sequence"])

            # ------------------------------------------------
            # Ignore duplicated events
            # ------------------------------------------------

            if sequence <= last_sequence:
                time.sleep(POLL_INTERVAL)
                continue

            # ------------------------------------------------
            # Validate event
            # ------------------------------------------------

            if not validate_event(event):
                time.sleep(POLL_INTERVAL)
                continue

            # ------------------------------------------------
            # Detect missing events
            # ------------------------------------------------

            if (
                last_sequence >= 0
                and sequence > last_sequence + 1
            ):

                missing = sequence - last_sequence - 1

                print(
                    f"[WARNING] Missing {missing} event(s): "
                    f"{last_sequence} -> {sequence}"
                )

            # ------------------------------------------------
            # Save realtime observations
            # ------------------------------------------------

            record_count = save_event(event)

            last_sequence = sequence
            total_events += 1

            print("\n" + "=" * 70)
            print(
                f"[NEW EVENT] Sequence: {sequence} | "
                f"Stations: {record_count}"
            )
            print(
                "Source time:",
                event["source_datetime"]
            )

            # ------------------------------------------------
            # Run prediction
            # ------------------------------------------------

            print("\n[PREDICTION] Dang chay mo hinh...")

            results = predict_realtime()

            # ------------------------------------------------
            # Append prediction history
            # ------------------------------------------------

            append_prediction_history(results)

            total_predictions += len(results)

            print("\nPIPELINE STATUS")
            print("Total events:", total_events)
            print("Total predicted stations:", total_predictions)

            print("=" * 70)

        except requests.RequestException as error:

            print("[API ERROR]", error)

        except (ValueError, KeyError, RuntimeError) as error:

            print("[DATA ERROR]", error)

        except Exception as error:

            print("[PIPELINE ERROR]", error)

        time.sleep(POLL_INTERVAL)


# ============================================================
# 5. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print("\n" + "=" * 70)
        print("AIRSENSE AI PIPELINE STOPPED")
        print("=" * 70)
