
import json
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# 1. KHAI BAO DUONG DAN
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

TRAIN_FILE = ROOT_DIR / "data" / "processed" / "train_data.csv"
TEST_FILE = ROOT_DIR / "data" / "processed" / "test_data.csv"

ARTIFACT_DIR = ROOT_DIR / "artifacts"
REPORT_DIR = ROOT_DIR / "reports"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = ARTIFACT_DIR / "random_forest_pm25.joblib"
METRICS_FILE = REPORT_DIR / "random_forest_metrics.json"
IMPORTANCE_FILE = REPORT_DIR / "random_forest_feature_importance.csv"
PREDICTION_FILE = REPORT_DIR / "random_forest_predictions.csv"

TARGET = "target_PM25"

print("=" * 70)
print("AIRSENSE AI - RANDOM FOREST TRAINING")
print("=" * 70)

# ============================================================
# 2. DOC DU LIEU
# ============================================================

train_data = pd.read_csv(TRAIN_FILE)
test_data = pd.read_csv(TEST_FILE)

print("\nKich thuoc Train:", train_data.shape)
print("Kich thuoc Test:", test_data.shape)

# ============================================================
# 3. TACH FEATURES VA TARGET
# ============================================================

excluded_columns = [TARGET, "datetime"]

feature_columns = [
    column for column in train_data.columns
    if column not in excluded_columns
]

X_train = train_data[feature_columns]
y_train = train_data[TARGET]

X_test = test_data[feature_columns]
y_test = test_data[TARGET]

print("\nSo bien dau vao:", len(feature_columns))
print("So mau Train:", len(X_train))
print("So mau Test:", len(X_test))

# ============================================================
# 4. XAY DUNG PIPELINE
# ============================================================

model = Pipeline(steps=[
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "random_forest",
        RandomForestRegressor(
            n_estimators=150,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=42,
            n_jobs=-1
        )
    )
])

# ============================================================
# 5. HUAN LUYEN MO HINH
# ============================================================

print("\nBAT DAU HUAN LUYEN RANDOM FOREST...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("Hoan thanh huan luyen!")
print("Thoi gian huan luyen: {:.2f} giay".format(training_time))

# ============================================================
# 6. DU BAO
# ============================================================

print("\nDANG DU BAO TREN TAP TEST...")

y_pred = model.predict(X_test)

# ============================================================
# 7. DANH GIA MO HINH
# ============================================================

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 70)
print("KET QUA DANH GIA RANDOM FOREST")
print("=" * 70)

print("MAE : {:.4f}".format(mae))
print("RMSE: {:.4f}".format(rmse))
print("R2  : {:.4f}".format(r2))

# ============================================================
# 8. SO SANH VOI BASELINE
# ============================================================

# Baseline: gia tri PM2.5 hien tai duoc dung de du bao gio tiep theo.
baseline_pred = test_data["PM25_current"]

valid_baseline = baseline_pred.notna()

baseline_mae = mean_absolute_error(
    y_test[valid_baseline],
    baseline_pred[valid_baseline]
)

baseline_rmse = np.sqrt(mean_squared_error(
    y_test[valid_baseline],
    baseline_pred[valid_baseline]
))

print("\nKET QUA BASELINE (PM2.5 GIO HIEN TAI):")
print("MAE : {:.4f}".format(baseline_mae))
print("RMSE: {:.4f}".format(baseline_rmse))

# ============================================================
# 9. LUU FEATURE IMPORTANCE
# ============================================================

rf_model = model.named_steps["random_forest"]

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance.to_csv(IMPORTANCE_FILE, index=False)

print("\nTOP 10 BIEN QUAN TRONG:")
print(importance.head(10).to_string(index=False))

# ============================================================
# 10. LUU DU BAO
# ============================================================

predictions = pd.DataFrame({
    "Actual_PM25": y_test,
    "Predicted_PM25": y_pred,
    "Absolute_Error": np.abs(y_test.to_numpy() - y_pred)
})

if "datetime" in test_data.columns:
    predictions.insert(
        0, "datetime", test_data["datetime"].values
    )

predictions.to_csv(PREDICTION_FILE, index=False)

# ============================================================
# 11. LUU METRICS
# ============================================================

metrics = {
    "model": "Random Forest Regressor",
    "target": TARGET,
    "forecast_horizon": "1 hour",
    "n_estimators": 150,
    "max_depth": 20,
    "n_features": len(feature_columns),
    "train_samples": len(X_train),
    "test_samples": len(X_test),
    "training_time_seconds": round(training_time, 2),
    "MAE": round(float(mae), 4),
    "RMSE": round(float(rmse), 4),
    "R2": round(float(r2), 4),
    "baseline_MAE": round(float(baseline_mae), 4),
    "baseline_RMSE": round(float(baseline_rmse), 4)
}

with open(METRICS_FILE, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4, ensure_ascii=False)

# ============================================================
# 12. LUU MO HINH
# ============================================================

joblib.dump(model, MODEL_FILE)

print("\n" + "=" * 70)
print("HOAN THANH RANDOM FOREST TRAINING")
print("=" * 70)

print("Model:", MODEL_FILE)
print("Metrics:", METRICS_FILE)
print("Feature importance:", IMPORTANCE_FILE)
print("Predictions:", PREDICTION_FILE)
