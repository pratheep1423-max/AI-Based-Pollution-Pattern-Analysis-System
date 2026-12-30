
from pathlib import Path
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data" / "processed"
    / "anomaly_detection_results.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "data" / "processed"
    / "potential_pollution_episodes.csv"
)

REPORT_PATH = (
    BASE_DIR / "reports"
    / "potential_pollution_episodes.txt"
)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

df["Timestamp"] = pd.to_datetime(df["Timestamp"])

df = df.sort_values("Timestamp").reset_index(drop=True)

# Keep only records identified as anomalies.
anomalies = df[
    df["anomaly_prediction"] == -1
].copy()

anomalies = anomalies.sort_values("Timestamp").reset_index(drop=True)


# --------------------------------------------------
# 3. GROUP CONSECUTIVE ANOMALIES
# --------------------------------------------------

# Start a new episode whenever the gap is not exactly one hour.
time_difference = anomalies["Timestamp"].diff()

anomalies["new_episode"] = (
    time_difference.isna()
    | (time_difference != pd.Timedelta(hours=1))
)

anomalies["episode_id"] = (
    anomalies["new_episode"].cumsum()
)


# --------------------------------------------------
# 4. SUMMARISE EACH EPISODE
# --------------------------------------------------

episodes = anomalies.groupby("episode_id").agg(
    start_time=("Timestamp", "min"),
    end_time=("Timestamp", "max"),
    anomaly_hours=("Timestamp", "count"),
    average_anomaly_score=("anomaly_score", "mean"),
    strongest_anomaly_score=("anomaly_score", "min"),
    maximum_pm25=("PM2.5 (µg/m³)", "max"),
    maximum_pm10=("PM10 (µg/m³)", "max"),
    maximum_no=("NO (µg/m³)", "max"),
    maximum_no2=("NO2 (µg/m³)", "max"),
    maximum_nox=("NOx (ppb)", "max"),
    maximum_nh3=("NH3 (µg/m³)", "max"),
    maximum_so2=("SO2 (µg/m³)", "max"),
    maximum_ozone=("Ozone (µg/m³)", "max"),
    statistical_extreme_hours=(
        "possible_statistical_extreme", "sum"
    ),
    repeated_profile_hours=(
        "possible_repeated_pollutant_profile", "sum"
    )
).reset_index()


# --------------------------------------------------
# 5. CALCULATE EPISODE DURATION
# --------------------------------------------------

episodes["duration_hours"] = (
    (episodes["end_time"] - episodes["start_time"])
    .dt.total_seconds() / 3600 + 1
).astype(int)


# --------------------------------------------------
# 6. ADD INTERPRETATION
# --------------------------------------------------

episodes["episode_status"] = (
    "Potential anomaly episode - requires investigation"
)


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

episodes.to_csv(
    OUTPUT_PATH,
    index=False
)


# --------------------------------------------------
# 8. GENERATE REPORT
# --------------------------------------------------

report = [
    "POTENTIAL POLLUTION EPISODE REPORT",
    "=" * 50,
    f"Total anomalous records: {len(anomalies)}",
    f"Total potential episodes: {len(episodes)}",
    "",
    "EPISODE DETAILS",
    "-" * 50
]

for _, episode in episodes.iterrows():
    report.extend([
        f"Episode ID: {episode['episode_id']}",
        f"Start: {episode['start_time']}",
        f"End: {episode['end_time']}",
        f"Duration: {episode['duration_hours']} hours",
        f"Anomalous hours: {episode['anomaly_hours']}",
        f"Maximum PM2.5: {episode['maximum_pm25']}",
        f"Maximum PM10: {episode['maximum_pm10']}",
        f"Average anomaly score: "
        f"{episode['average_anomaly_score']:.5f}",
        ""
    ])

report.extend([
    "INTERPRETATION",
    "-" * 50,
    "Episodes represent consecutive statistically unusual readings.",
    "They are not confirmed pollution events or sensor failures.",
    "Further investigation using quality checks and domain knowledge is required."
])

REPORT_PATH.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print("\n".join(report[:7]))

print("\nGenerated files:")
print(f"Episodes: {OUTPUT_PATH}")
print(f"Report: {REPORT_PATH}")
