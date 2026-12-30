
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data" / "processed"
    / "potential_pollution_episodes.csv"
)

OUTPUT_PATH = BASE_DIR / "alerts.csv"

REPORT_PATH = (
    BASE_DIR / "reports"
    / "alert_generation_summary.txt"
)

# Provisional project thresholds, not official health limits.
PM25_THRESHOLD = 60
PM10_THRESHOLD = 100

# --------------------------------------------------
# 2. CHECK INPUT AND LOAD DATA
# --------------------------------------------------

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Episode file not found: {INPUT_PATH}\n"
        "Run the event grouping script first."
    )

df = pd.read_csv(INPUT_PATH)

if df.empty:
    raise ValueError("The episode dataset is empty.")

required_columns = [
    "episode_id",
    "start_time",
    "end_time",
    "anomaly_hours",
    "average_anomaly_score",
    "maximum_pm25",
    "maximum_pm10",
    "statistical_extreme_hours",
    "repeated_profile_hours",
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# --------------------------------------------------
# 3. CLASSIFY POTENTIAL EPISODES
# --------------------------------------------------

def classify_episode(row):

    extreme_hours = int(row["statistical_extreme_hours"])
    repeated_hours = int(row["repeated_profile_hours"])

    max_pm25 = float(row["maximum_pm25"])
    max_pm10 = float(row["maximum_pm10"])

    if repeated_hours > 0:
        return (
            "Sensor/Data Quality Review",
            "Repeated pollutant profiles detected. "
            "Check for possible frozen or repeated readings."
        )

    elif (
        extreme_hours > 0
        and (
            max_pm25 >= PM25_THRESHOLD
            or max_pm10 >= PM10_THRESHOLD
        )
    ):
        return (
            "Extreme Pollution Candidate",
            "Unusual particulate readings detected. "
            "Verify measurements and investigate the surrounding period."
        )

    elif extreme_hours > 0:
        return (
            "Unusual Pollutant Pattern",
            "Statistically unusual pollutant readings detected. "
            "Further investigation is recommended."
        )

    else:
        return (
            "Needs Investigation",
            "An unusual pollutant combination was detected by "
            "Isolation Forest. Additional evidence is required."
        )


classified = df.apply(
    classify_episode,
    axis=1,
    result_type="expand"
)

classified.columns = [
    "alert_category",
    "explanation",
]

df = pd.concat([df, classified], axis=1)

# --------------------------------------------------
# 4. ASSIGN ALERT PRIORITY
# --------------------------------------------------

def assign_priority(row):

    if row["alert_category"] == "Sensor/Data Quality Review":
        return "High"

    if (
        row["anomaly_hours"] >= 6
        and row["statistical_extreme_hours"] > 0
    ):
        return "High"

    if row["anomaly_hours"] >= 3:
        return "Medium"

    return "Low"


df["priority"] = df.apply(
    assign_priority,
    axis=1,
)

# --------------------------------------------------
# 5. ADD REVIEW STATUS
# --------------------------------------------------

df["review_status"] = "Pending Review"

# --------------------------------------------------
# 6. SAVE ALERT DATA
# --------------------------------------------------

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8",
)

# --------------------------------------------------
# 7. GENERATE SUMMARY REPORT
# --------------------------------------------------

category_counts = (
    df["alert_category"]
    .value_counts()
)

priority_counts = (
    df["priority"]
    .value_counts()
)

summary = [
    "AIRWATCH ALERT GENERATION REPORT",
    "=" * 45,
    f"Total potential episodes: {len(df)}",
    "",
    "ALERT CATEGORIES",
    "-" * 35,
]

for category, count in category_counts.items():
    summary.append(f"{category}: {count}")

summary.extend([
    "",
    "ALERT PRIORITIES",
    "-" * 35,
])

for priority in ["High", "Medium", "Low"]:
    count = priority_counts.get(priority, 0)
    summary.append(f"{priority}: {count}")

summary.extend([
    "",
    "REVIEW STATUS",
    "-" * 35,
    f"Pending Review: {len(df)}",
    "",
    "CLASSIFICATION THRESHOLDS",
    "-" * 35,
    f"PM2.5 project threshold: {PM25_THRESHOLD} µg/m³",
    f"PM10 project threshold: {PM10_THRESHOLD} µg/m³",
    "",
    "INTERPRETATION",
    "-" * 35,
    "Alerts represent potential unusual episodes.",
    "They are not confirmed pollution events.",
    "They do not establish sensor failure.",
    "High priority represents internal investigation priority.",
    "Thresholds are provisional project values, not official",
    "public-health warning limits.",
])

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_PATH.write_text(
    "\n".join(summary),
    encoding="utf-8",
)

# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\n".join(summary))

print("\nGenerated files:")
print(f"Alerts CSV: {OUTPUT_PATH}")
print(f"Summary: {REPORT_PATH}")
