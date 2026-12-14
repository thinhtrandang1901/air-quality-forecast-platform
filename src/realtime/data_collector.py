
import os
import csv
import time
import requests

from datetime import datetime


# ============================================================
# 1. CONFIGURATION
# ============================================================

API_URL = (
    "https://beijing-observation-simulator.onrender.com"
    "/api/v1/live/latest"
)

ROOT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

OUTPUT_DIR = os.path.join(ROOT_DIR, "data", "realtime")
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "live_observations.csv"
)

POLL_INTERVAL = 1
REQUEST_TIMEOUT = 15

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. DATA SCHEMA
# ============================================================

FIELDNAMES = [
    "event_id",
    "sequence",
    "source_datetime",
    "emitted_at",
    "station",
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


# ============================================================
# 3. LOAD LAST SAVED SEQUENCE
# ============================================================

def get_last_sequence():

    if not os.path.exists(OUTPUT_FILE):
        return -1

    try:
        with open(
            OUTPUT_FILE,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            sequences = [
                int(row["sequence"])
                for row in reader
                if row.get("sequence")
            ]

            return max(sequences) if sequences else -1

    except (ValueError, KeyError):
        raise RuntimeError(
            "Khong the doc sequence trong file du lieu cu."
        )


# ============================================================
# 4. FETCH LATEST EVENT
# ============================================================

def fetch_latest_event():

    response = requests.get(
        API_URL,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    event = response.json()

    required_fields = [
        "event_id",
        "sequence",
        "source_datetime",
        "observations"
    ]

    for field in required_fields:
        if field not in event:
            raise ValueError(
                f"API thieu truong bat buoc: {field}"
            )

    return event


# ============================================================
# 5. SAVE EVENT
# ============================================================

def save_event(event):

    file_exists = os.path.exists(OUTPUT_FILE)

    rows = []

    for observation in event["observations"]:

        row = {
            "event_id": event["event_id"],
            "sequence": event["sequence"],
            "source_datetime": event["source_datetime"],
            "emitted_at": event.get("emitted_at"),
            "station": observation.get("station"),
            "PM2.5": observation.get("pm25"),
            "PM10": observation.get("pm10"),
            "SO2": observation.get("so2"),
            "NO2": observation.get("no2"),
            "CO": observation.get("co"),
            "O3": observation.get("o3"),
            "TEMP": observation.get("temperature"),
            "PRES": observation.get("pressure"),
            "DEWP": observation.get("dew_point"),
            "RAIN": observation.get("rain"),
            "wd": observation.get("wind_direction"),
            "WSPM": observation.get("wind_speed")
        }

        rows.append(row)

    with open(
        OUTPUT_FILE,
        "a",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        if not file_exists:
            writer.writeheader()

        writer.writerows(rows)

    return len(rows)


# ============================================================
# 6. MAIN COLLECTION LOOP
# ============================================================

def main():

    print("=" * 65)
    print("AIRSENSE AI - REALTIME DATA COLLECTOR")
    print("=" * 65)

    last_sequence = get_last_sequence()

    print("Last saved sequence:", last_sequence)
    print("Output:", OUTPUT_FILE)
    print("Polling interval:", POLL_INTERVAL, "seconds")

    print("\nSTART COLLECTING DATA...")
    print("Nhan Ctrl + C de dung chuong trinh.\n")

    total_events = 0
    total_records = 0

    while True:

        try:

            event = fetch_latest_event()

            sequence = int(event["sequence"])

            # Ignore old or duplicated events
            if sequence <= last_sequence:
                time.sleep(POLL_INTERVAL)
                continue

            # Detect missing events
            if last_sequence >= 0 and sequence > last_sequence + 1:

                missing = sequence - last_sequence - 1

                print(
                    f"[WARNING] Missing {missing} event(s): "
                    f"{last_sequence} -> {sequence}"
                )

            record_count = save_event(event)

            last_sequence = sequence

            total_events += 1
            total_records += record_count

            print(
                f"[SAVED] Sequence: {sequence} | "
                f"Time: {event['source_datetime']} | "
                f"Stations: {record_count} | "
                f"Total events: {total_events}"
            )

        except requests.RequestException as error:

            print("[API ERROR]", error)

        except (ValueError, KeyError, RuntimeError) as error:

            print("[DATA ERROR]", error)

        except Exception as error:

            print("[UNEXPECTED ERROR]", error)

        time.sleep(POLL_INTERVAL)


# ============================================================
# 7. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print("\n" + "=" * 65)
        print("DATA COLLECTION STOPPED")
        print("=" * 65)
