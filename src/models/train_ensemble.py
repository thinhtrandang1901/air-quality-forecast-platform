
import json
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    VotingRegressor
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. DUONG DAN
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT_DIR / "data/processed/train_data.csv"
TEST_FILE = ROOT_DIR / "data/processed/test_data.csv"

ARTIFACT_DIR = ROOT_DIR / "artifacts"
REPORT_DIR = ROOT_DIR / "reports"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = ARTIFACT_DIR / "ensemble_pm25.joblib"
METRICS_FILE = REPORT_DIR / "ensemble_metrics.json"
COMPARISON_FILE = REPORT_DIR / "model_comparison.csv"

TARGET = "target_PM25"

print("=" * 70)
print("AIRSENSE AI - ENSEMBLE LEARNING")
print("=" * 70)

# ============================================================
# 2. DOC DU LIEU
# ============================================================

train_data = pd.read_csv(TRAIN_FILE)
test_data = pd.read_csv(TEST_FILE)

excluded_columns = [TARGET, "datetime"]

feature_columns = [
    col for col in train_data.columns
    if col not in excluded_columns
]

X_train = train_data[feature_columns]
y_train = train_data[TARGET]

X_test = test_data[feature_columns]
y_test = test_data[TARGET]

print("\nTrain:", X_train.shape)
print("Test:", X_test.shape)
print("So bien dau vao:", len(feature_columns))

# ============================================================
# 3. XAY DUNG CAC MO HINH
# ============================================================

rf = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)

extra = ExtraTreesRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)

hist = HistGradientBoostingRegressor(
    max_iter=150,
    max_leaf_nodes=31,
    learning_rate=0.08,
    l2_regularization=1.0,
    random_state=42
)

ensemble = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    (
        "voting",
        VotingRegressor(
            estimators=[
                ("random_forest", rf),
                ("extra_trees", extra),
                ("hist_gradient", hist)
            ],
            n_jobs=-1
        )
    )
])

# ============================================================
# 4. HUAN LUYEN
# ============================================================

print("\nBAT DAU HUAN LUYEN ENSEMBLE...")

start_time = time.time()

ensemble.fit(X_train, y_train)

training_time = time.time() - start_time

print("Hoan thanh huan luyen!")
print("Thoi gian: {:.2f} giay".format(training_time))

# ============================================================
# 5. DU BAO
# ============================================================

print("\nDANG DU BAO...")

y_pred = ensemble.predict(X_test)

# ============================================================
# 6. DANH GIA ENSEMBLE
# ============================================================

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 70)
print("KET QUA ENSEMBLE LEARNING")
print("=" * 70)

print("MAE : {:.4f}".format(mae))
print("RMSE: {:.4f}".format(rmse))
print("R2  : {:.4f}".format(r2))

# ============================================================
# 7. SO SANH VOI RANDOM FOREST
# ============================================================

rf_model_file = ARTIFACT_DIR / "random_forest_pm25.joblib"

rf_model = joblib.load(rf_model_file)

rf_pred = rf_model.predict(X_test)

# Baseline chi danh gia tren cac dong co PM25_current.
# Tat ca cac mo hinh duoi day duoc so sanh tren cung cac dong nay.
valid = test_data["PM25_current"].notna()

baseline_actual = y_test[valid]
baseline_pred = test_data.loc[valid, "PM25_current"]

rf_common = rf_pred[valid.to_numpy()]
ensemble_common = y_pred[valid.to_numpy()]

def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }

rf_metrics = calculate_metrics(
    baseline_actual, rf_common
)

ensemble_metrics = calculate_metrics(
    baseline_actual, ensemble_common
)

baseline_metrics = calculate_metrics(
    baseline_actual, baseline_pred
)

comparison = pd.DataFrame([
    {"Model": "Baseline", **baseline_metrics},
    {"Model": "Random Forest", **rf_metrics},
    {"Model": "Ensemble", **ensemble_metrics}
])

comparison.to_csv(COMPARISON_FILE, index=False)

print("\nSO SANH CAC MO HINH (CUNG TAP DU LIEU):")
print(comparison.round(4).to_string(index=False))

# ============================================================
# 8. LUU METRICS
# ============================================================

metrics = {
    "model": "Voting Regressor",
    "target": TARGET,
    "forecast_horizon": "1 hour",
    "algorithms": [
        "Random Forest",
        "Extra Trees",
        "HistGradientBoosting"
    ],
    "train_samples": len(X_train),
    "test_samples": len(X_test),
    "training_time_seconds": round(training_time, 2),
    "MAE": round(float(mae), 4),
    "RMSE": round(float(rmse), 4),
    "R2": round(float(r2), 4)
}

with open(METRICS_FILE, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4, ensure_ascii=False)

# ============================================================
# 9. LUU MO HINH
# ============================================================

joblib.dump(ensemble, MODEL_FILE)

print("\n" + "=" * 70)
print("HOAN THANH ENSEMBLE LEARNING")
print("=" * 70)

print("Model:", MODEL_FILE)
print("Metrics:", METRICS_FILE)
print("Comparison:", COMPARISON_FILE)
