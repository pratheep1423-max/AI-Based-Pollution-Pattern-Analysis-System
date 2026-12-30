
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed" / "quality_checked_data.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "processed" / "anomaly_detection_results.csv"
)

MODEL_PATH = (
    BASE_DIR / "models" / "isolation_forest_model.joblib"
)

SUMMARY_PATH = (
    BASE_DIR / "reports" / "anomaly_detection_summary.txt"
)


# --------------------------------------------------
# 2. SETTINGS
# --------------------------------------------------

RANDOM_STATE = 42
CONTAMINATION = 0.05


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(df["Timestamp"])

# Select eight pollutant features.
FEATURE_COLUMNS = [
    "PM2.5 (µg/m³)",
    "PM10 (µg/m³)",
    "NO (µg/m³)",
    "NO2 (µg/m³)",
    "NOx (ppb)",
    "NH3 (µg/m³)",
    "SO2 (µg/m³)",
    "Ozone (µg/m³)"
]

X = df[FEATURE_COLUMNS].copy()


# --------------------------------------------------
# 4. BUILD ISOLATION FOREST PIPELINE
# --------------------------------------------------

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "isolation_forest",
        IsolationForest(
            n_estimators=200,
            contamination=CONTAMINATION,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )
])


# --------------------------------------------------
# 5. TRAIN MODEL AND DETECT ANOMALIES
# --------------------------------------------------

predictions = model.fit_predict(X)

# Isolation Forest:
# -1 = anomaly
#  1 = normal

df["anomaly_prediction"] = predictions

df["anomaly_status"] = np.where(
    predictions == -1,
    "Potential Anomaly",
    "Normal"
)

# Lower decision scores indicate more unusual observations.
df["anomaly_score"] = (
    model.decision_function(X)
)


# --------------------------------------------------
# 6. SAVE MODEL AND RESULTS
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

SUMMARY_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

import joblib

joblib.dump(model, MODEL_PATH)

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# --------------------------------------------------
# 7. GENERATE SUMMARY
# --------------------------------------------------

total_records = len(df)

anomaly_count = int(
    (df["anomaly_prediction"] == -1).sum()
)

normal_count = int(
    (df["anomaly_prediction"] == 1).sum()
)

anomaly_percentage = (
    anomaly_count / total_records * 100
)

summary = [
    "ISOLATION FOREST ANOMALY DETECTION REPORT",
    "=" * 50,

    f"Total records: {total_records}",
    f"Number of pollutant features: {len(FEATURE_COLUMNS)}",
    f"Contamination setting: {CONTAMINATION}",

    "",
    "DETECTION RESULTS",
    "-" * 35,

    f"Potential anomalies: {anomaly_count}",
    f"Normal observations: {normal_count}",
    f"Potential anomaly percentage: {anomaly_percentage:.2f}%",

    "",
    "MODEL CONFIGURATION",
    "-" * 35,

    "Algorithm: Isolation Forest",
    "Number of trees: 200",
    f"Random state: {RANDOM_STATE}",

    "",
    "INTERPRETATION",
    "-" * 35,

    "Potential anomalies are statistically unusual pollutant combinations.",
    "They are not confirmed pollution events or sensor failures.",
    "Contamination is a model setting, not a measured real-world rate."
]

SUMMARY_PATH.write_text(
    "\n".join(summary),
    encoding="utf-8"
)


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\n".join(summary))

print("\nGenerated files:")
print(f"Results: {OUTPUT_PATH}")
print(f"Model: {MODEL_PATH}")
print(f"Report: {SUMMARY_PATH}")
