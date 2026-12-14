
from pathlib import Path
from datetime import datetime
import os

import pandas as pd

from dotenv import load_dotenv

from fastapi import (
    FastAPI,
    Query,
    Depends,
    Request
)

from starlette.middleware.sessions import SessionMiddleware

from fastapi.middleware.cors import CORSMiddleware

from fastapi.responses import (
    FileResponse,
    JSONResponse
)

from api.auth import router as auth_router, require_user

from api.database import (
    init_database,
    get_user_by_id
)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT_DIR / "data" / "processed" /
    "beijing_air_quality.csv"
)

LIVE_FILE = (
    ROOT_DIR / "data" / "realtime" /
    "live_observations.csv"
)

PREDICTION_FILE = (
    ROOT_DIR / "data" / "realtime" /
    "realtime_predictions.csv"
)

METRICS_FILE = (
    ROOT_DIR / "reports" /
    "evaluation_metrics.csv"
)

DASHBOARD_FILE = (
    ROOT_DIR / "dashboard" / "index.html"
)

LOGIN_FILE = (
    ROOT_DIR / "dashboard" / "login.html"
)


# ============================================================
# 2. ENVIRONMENT CONFIGURATION
# ============================================================

load_dotenv(ROOT_DIR / ".env")

SESSION_SECRET_KEY = os.getenv("SESSION_SECRET_KEY")

if not SESSION_SECRET_KEY:
    raise RuntimeError(
        "SESSION_SECRET_KEY chưa được cấu hình trong file .env"
    )

SESSION_HTTPS_ONLY = (
    os.getenv("SESSION_HTTPS_ONLY", "false").lower() == "true"
)


# ============================================================
# 3. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="AirSense AI API",
    description="Air Quality Monitoring and Forecasting Platform",
    version="1.0.0"
)


# ============================================================
# 4. SESSION MIDDLEWARE
# ============================================================

app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET_KEY,
    session_cookie="airsense_session",
    max_age=60 * 60 * 8,
    same_site="lax",
    https_only=SESSION_HTTPS_ONLY
)


# ============================================================
# 5. CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)


# ============================================================
# 6. AUTH ROUTER
# ============================================================

app.include_router(auth_router)


# ============================================================
# 7. INITIALIZE DATABASE
# ============================================================

@app.on_event("startup")
def startup_event():
    init_database()


# ============================================================
# 8. HOME PAGE
# ============================================================

@app.get("/")
def home(request: Request):

    user_id = request.session.get("user_id")

    if user_id:

        user = get_user_by_id(user_id)

        if user:
            return FileResponse(DASHBOARD_FILE)

        request.session.clear()

    return FileResponse(LOGIN_FILE)


# ============================================================
# 9. HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "online",
        "project": "AirSense AI",
        "timestamp": datetime.now().isoformat(),
        "data_available": DATA_FILE.exists(),
        "live_data_available": LIVE_FILE.exists(),
        "prediction_available": PREDICTION_FILE.exists()
    }


# ============================================================
# 10. DATA READING FUNCTIONS
# ============================================================

def read_csv_safe(path):

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except Exception as error:
        print(f"Cannot read {path}: {error}")
        return pd.DataFrame()


def get_observations():

    live = read_csv_safe(LIVE_FILE)

    if not live.empty:

        if "source_datetime" in live.columns:

            live["datetime"] = pd.to_datetime(
                live["source_datetime"],
                errors="coerce"
            )

        return live

    history = read_csv_safe(DATA_FILE)

    if not history.empty and "datetime" in history.columns:

        history["datetime"] = pd.to_datetime(
            history["datetime"],
            errors="coerce"
        )

    return history


def get_predictions():

    df = read_csv_safe(PREDICTION_FILE)

    if not df.empty:

        for column in [
            "feature_datetime",
            "forecast_datetime"
        ]:

            if column in df.columns:

                df[column] = pd.to_datetime(
                    df[column],
                    errors="coerce"
                )

    return df


def clean_records(df):

    if df.empty:
        return []

    result = df.copy()

    result = result.astype(object).where(
        pd.notna(result),
        None
    )

    return result.to_dict(orient="records")


# ============================================================
# 11. API OVERVIEW
# ============================================================

@app.get("/api/overview")
def overview(user=Depends(require_user)):

    observations = get_observations()
    predictions = get_predictions()

    if observations.empty:

        return {
            "status": "no_data",
            "message": "No observation data available",
            "total_stations": 0,
            "avg_pm25": None,
            "avg_pm10": None,
            "latest_time": None,
            "forecast_avg": None
        }

    pm25_col = (
        "PM2.5"
        if "PM2.5" in observations.columns
        else "pm25"
    )

    pm10_col = (
        "PM10"
        if "PM10" in observations.columns
        else "pm10"
    )

    if "datetime" in observations.columns:

        latest_time = observations["datetime"].max()

        latest = observations[
            observations["datetime"] == latest_time
        ].copy()

    else:

        latest_time = None
        latest = observations.copy()

    avg_pm25 = (

        pd.to_numeric(
            latest[pm25_col],
            errors="coerce"
        ).mean()

        if pm25_col in latest.columns
        else None
    )

    avg_pm10 = (

        pd.to_numeric(
            latest[pm10_col],
            errors="coerce"
        ).mean()

        if pm10_col in latest.columns
        else None
    )

    forecast_avg = None
    forecast_time = None

    if (
        not predictions.empty
        and "forecast_datetime" in predictions.columns
    ):

        valid_predictions = predictions.dropna(
            subset=[
                "forecast_datetime",
                "PM25_predicted"
            ]
        ).copy()

        if not valid_predictions.empty:

            forecast_time = (
                valid_predictions["forecast_datetime"].max()
            )

            latest_predictions = valid_predictions[
                valid_predictions["forecast_datetime"]
                == forecast_time
            ]

            forecast_avg = pd.to_numeric(
                latest_predictions["PM25_predicted"],
                errors="coerce"
            ).mean()

    return {

        "status": "success",

        "total_stations": int(
            latest["station"].nunique()
        ) if "station" in latest.columns else 0,

        "avg_pm25": (
            round(float(avg_pm25), 2)
            if pd.notna(avg_pm25)
            else None
        ),

        "avg_pm10": (
            round(float(avg_pm10), 2)
            if pd.notna(avg_pm10)
            else None
        ),

        "latest_time": (
            str(latest_time)
            if pd.notna(latest_time)
            else None
        ),

        "forecast_avg": (
            round(float(forecast_avg), 2)
            if forecast_avg is not None
            and pd.notna(forecast_avg)
            else None
        ),

        "forecast_time": (
            str(forecast_time)
            if pd.notna(forecast_time)
            else None
        )
    }


# ============================================================
# 12. API STATIONS
# ============================================================

@app.get("/api/stations")
def stations(user=Depends(require_user)):

    observations = get_observations()

    if (
        observations.empty
        or "station" not in observations.columns
    ):
        return []

    if "datetime" in observations.columns:

        latest_time = observations["datetime"].max()

        observations = observations[
            observations["datetime"] == latest_time
        ].copy()

    observations = observations.drop_duplicates(
        subset=["station"],
        keep="last"
    )

    return clean_records(observations)


# ============================================================
# 13. API FORECAST
# ============================================================

@app.get("/api/forecast")
def forecast(user=Depends(require_user)):

    predictions = get_predictions()

    if (
        predictions.empty
        or "forecast_datetime" not in predictions.columns
    ):
        return []

    predictions = predictions.dropna(
        subset=[
            "forecast_datetime",
            "PM25_predicted"
        ]
    )

    if predictions.empty:
        return []

    latest_time = predictions["forecast_datetime"].max()

    latest_predictions = predictions[
        predictions["forecast_datetime"] == latest_time
    ].copy()

    return clean_records(latest_predictions)


# ============================================================
# 14. API FORECAST HISTORY
# ============================================================

@app.get("/api/forecast/history")
def forecast_history(
    limit: int = Query(
        default=500,
        ge=1,
        le=5000
    ),
    user=Depends(require_user)
):

    predictions = get_predictions()

    if predictions.empty:
        return []

    predictions = predictions.dropna(
        subset=[
            "forecast_datetime",
            "PM25_predicted"
        ]
    )

    predictions = predictions.sort_values(
        "forecast_datetime"
    )

    return clean_records(
        predictions.tail(limit)
    )


# ============================================================
# 15. API DATA HISTORY
# ============================================================

@app.get("/api/history")
def history(
    station: str = Query(default=None),
    limit: int = Query(
        default=100,
        ge=1,
        le=2000
    ),
    user=Depends(require_user)
):

    observations = get_observations()

    if observations.empty:
        return []

    if station and "station" in observations.columns:

        observations = observations[
            observations["station"] == station
        ]

    if "datetime" in observations.columns:

        observations = observations.sort_values(
            "datetime"
        )

    return clean_records(
        observations.tail(limit)
    )


# ============================================================
# 16. API MODEL METRICS
# ============================================================

@app.get("/api/metrics")
def metrics(user=Depends(require_user)):

    df = read_csv_safe(METRICS_FILE)

    if df.empty:
        return []

    return clean_records(df)


# ============================================================
# 17. API MODEL INFORMATION
# ============================================================

@app.get("/api/model-info")
def model_info(user=Depends(require_user)):

    return {

        "model": "Ensemble Learning",

        "components": [
            "Random Forest Regressor",
            "Extra Trees Regressor",
            "HistGradientBoosting Regressor"
        ],

        "target": "Next-hour PM2.5",

        "features": 53,

        "stations": 12,

        "test_metrics": {
            "MAE": 9.2427,
            "RMSE": 17.8289,
            "R2": 0.9541
        }
    }
