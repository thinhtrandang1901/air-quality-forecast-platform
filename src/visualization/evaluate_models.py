
import os
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. CAU HINH
# ============================================================

ROOT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

TEST_PATH = os.path.join(
    ROOT_DIR, "data/processed/test_data.csv"
)

RF_PATH = os.path.join(
    ROOT_DIR, "artifacts/random_forest_pm25.joblib"
)

ENSEMBLE_PATH = os.path.join(
    ROOT_DIR, "artifacts/ensemble_pm25.joblib"
)

OUTPUT_DIR = os.path.join(ROOT_DIR, "reports/figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. DOC DU LIEU VA MO HINH
# ============================================================

print("=" * 65)
print("AIRSENSE AI - MODEL EVALUATION")
print("=" * 65)

test_data = pd.read_csv(TEST_PATH)

rf_model = joblib.load(RF_PATH)
ensemble_model = joblib.load(ENSEMBLE_PATH)

exclude_cols = ["target_PM25", "datetime"]

feature_cols = [
    col for col in test_data.columns
    if col not in exclude_cols
]

X_test = test_data[feature_cols]
y_test = test_data["target_PM25"]

print("\nSo mau kiem tra:", len(test_data))
print("So bien dau vao:", len(feature_cols))


# ============================================================
# 3. DU BAO
# ============================================================

print("\nDang du bao Random Forest...")
rf_predictions = rf_model.predict(X_test)

print("Dang du bao Ensemble...")
ensemble_predictions = ensemble_model.predict(X_test)

baseline_predictions = test_data["PM25_current"].to_numpy()


# ============================================================
# 4. CHON CAC BAN GHI CHUNG
# ============================================================

valid = (
    y_test.notna()
    & test_data["PM25_current"].notna()
)

actual = y_test.loc[valid].to_numpy()

predictions = {
    "Baseline": baseline_predictions[valid.to_numpy()],
    "Random Forest": rf_predictions[valid.to_numpy()],
    "Ensemble": ensemble_predictions[valid.to_numpy()]
}


# ============================================================
# 5. TINH CAC CHI SO
# ============================================================

results = []

for name, pred in predictions.items():

    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    r2 = r2_score(actual, pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(
        f"{name:15s} | "
        f"MAE: {mae:.4f} | "
        f"RMSE: {rmse:.4f} | "
        f"R2: {r2:.4f}"
    )

metrics_df = pd.DataFrame(results)

metrics_df.to_csv(
    os.path.join(ROOT_DIR, "reports/evaluation_metrics.csv"),
    index=False
)


# ============================================================
# 6. LUU DU LIEU DU BAO
# ============================================================

prediction_df = pd.DataFrame({
    "Actual_PM25": actual,
    "Baseline_Prediction": predictions["Baseline"],
    "RF_Prediction": predictions["Random Forest"],
    "Ensemble_Prediction": predictions["Ensemble"]
})

prediction_df["RF_Error"] = (
    prediction_df["Actual_PM25"]
    - prediction_df["RF_Prediction"]
)

prediction_df["Ensemble_Error"] = (
    prediction_df["Actual_PM25"]
    - prediction_df["Ensemble_Prediction"]
)

prediction_df.to_csv(
    os.path.join(ROOT_DIR, "reports/evaluation_predictions.csv"),
    index=False
)


# ============================================================
# 7. BIEU DO 1: THUC TE VA DU BAO
# ============================================================

plt.figure(figsize=(9, 7))

sample_size = min(5000, len(actual))
rng = np.random.default_rng(42)

sample_indices = rng.choice(
    len(actual),
    size=sample_size,
    replace=False
)

plt.scatter(
    actual[sample_indices],
    predictions["Random Forest"][sample_indices],
    alpha=0.35,
    s=12,
    label="Random Forest"
)

plt.scatter(
    actual[sample_indices],
    predictions["Ensemble"][sample_indices],
    alpha=0.35,
    s=12,
    label="Ensemble"
)

max_value = max(
    actual.max(),
    predictions["Random Forest"].max(),
    predictions["Ensemble"].max()
)

plt.plot(
    [0, max_value],
    [0, max_value],
    linestyle="--",
    linewidth=2,
    label="Duong du bao ly tuong"
)

plt.xlabel("PM2.5 thuc te (µg/m³)")
plt.ylabel("PM2.5 du bao (µg/m³)")
plt.title("Actual vs Predicted PM2.5")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"),
    dpi=300
)
plt.close()


# ============================================================
# 8. BIEU DO 2: PHAN PHOI SAI SO
# ============================================================

plt.figure(figsize=(10, 6))

plt.hist(
    prediction_df["RF_Error"],
    bins=60,
    alpha=0.55,
    label="Random Forest"
)

plt.hist(
    prediction_df["Ensemble_Error"],
    bins=60,
    alpha=0.55,
    label="Ensemble"
)

plt.axvline(0, linestyle="--", linewidth=2)

plt.xlabel("Sai so (µg/m³)")
plt.ylabel("Tan suat")
plt.title("Distribution of Prediction Errors")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "error_distribution.png"),
    dpi=300
)
plt.close()


# ============================================================
# 9. BIEU DO 3: SAI SO THEO GIA TRI THUC TE
# ============================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    actual[sample_indices],
    prediction_df["RF_Error"].to_numpy()[sample_indices],
    alpha=0.35,
    s=12,
    label="Random Forest"
)

plt.scatter(
    actual[sample_indices],
    prediction_df["Ensemble_Error"].to_numpy()[sample_indices],
    alpha=0.35,
    s=12,
    label="Ensemble"
)

plt.axhline(0, linestyle="--", linewidth=2)

plt.xlabel("PM2.5 thuc te (µg/m³)")
plt.ylabel("Sai so du bao (µg/m³)")
plt.title("Prediction Error vs Actual PM2.5")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "error_vs_actual.png"),
    dpi=300
)
plt.close()


# ============================================================
# 10. BIEU DO 4: SO SANH CAC CHI SO
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

metrics = ["MAE", "RMSE", "R2"]
titles = ["MAE (lower is better)",
          "RMSE (lower is better)",
          "R² (higher is better)"]

for ax, metric, title in zip(axes, metrics, titles):

    ax.bar(
        metrics_df["Model"],
        metrics_df[metric]
    )

    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)

    for i, value in enumerate(metrics_df[metric]):
        ax.text(
            i,
            value,
            f"{value:.3f}",
            ha="center",
            va="bottom"
        )

fig.suptitle("AirSense AI - Model Performance Comparison")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "model_comparison.png"),
    dpi=300
)
plt.close()


# ============================================================
# 11. KET THUC
# ============================================================

print("\n" + "=" * 65)
print("HOAN THANH DANH GIA MO HINH")
print("=" * 65)

print("\nCac bieu do da luu tai:")
print(OUTPUT_DIR)

print("\nCac file ket qua:")
print("- reports/evaluation_metrics.csv")
print("- reports/evaluation_predictions.csv")
print("- reports/figures/actual_vs_predicted.png")
print("- reports/figures/error_distribution.png")
print("- reports/figures/error_vs_actual.png")
print("- reports/figures/model_comparison.png")
