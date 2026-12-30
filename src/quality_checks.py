
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "coimbatore_2025.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "quality_checked_data.csv"
SUMMARY_PATH = BASE_DIR / "reports" / "data_quality_summary.txt"

MIN_RUN_HOURS = 6

# --------------------------------------------------
# 2. LOAD AND PREPARE DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

pollutant_cols = list(df.columns[1:10])

# --------------------------------------------------
# 3. UNCHANGED READING DETECTION
# --------------------------------------------------

def find_long_runs(values):
    run_ids = values.ne(values.shift()).cumsum()
    run_lengths = run_ids.map(run_ids.value_counts())
    return run_lengths >= MIN_RUN_HOURS


individual_flags = []

for col in pollutant_cols:

    flag = find_long_runs(df[col])
    individual_flags.append(flag)

    safe_name = (
        col.lower()
        .replace(" ", "_")
        .replace(".", "")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
        .replace("µ", "u")
    )

    df[f"unchanged_run_{safe_name}"] = flag


df["unchanged_pollutant_count"] = (
    pd.concat(individual_flags, axis=1).sum(axis=1)
)

df["possible_unchanged_pollutant_run"] = (
    df["unchanged_pollutant_count"] >= 1
)

# --------------------------------------------------
# 4. COMPLETE POLLUTANT PROFILE REPETITION
# --------------------------------------------------

profile_changed = df[pollutant_cols].ne(
    df[pollutant_cols].shift()
).any(axis=1)

profile_run_ids = profile_changed.cumsum()

profile_run_lengths = profile_run_ids.map(
    profile_run_ids.value_counts()
)

df["possible_repeated_pollutant_profile"] = (
    profile_run_lengths >= MIN_RUN_HOURS
)

# --------------------------------------------------
# 5. EXTREME VALUE DETECTION USING IQR
# --------------------------------------------------

iqr_15_flags = []
iqr_3_flags = []

for col in pollutant_cols:

    values = df[col]

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    # 1.5 x IQR thresholds
    lower_15 = q1 - 1.5 * iqr
    upper_15 = q3 + 1.5 * iqr

    # 3 x IQR thresholds
    # Lower bound is clamped at zero for pollutant values.
    lower_3 = max(0, q1 - 3 * iqr)
    upper_3 = q3 + 3 * iqr

    flag_15 = (
        (values < lower_15) |
        (values > upper_15)
    )

    flag_3 = (
        (values < lower_3) |
        (values > upper_3)
    )

    safe_name = (
        col.lower()
        .replace(" ", "_")
        .replace(".", "")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
        .replace("µ", "u")
    )

    df[f"iqr_1_5_extreme_{safe_name}"] = flag_15
    df[f"iqr_3_extreme_{safe_name}"] = flag_3

    iqr_15_flags.append(flag_15)
    iqr_3_flags.append(flag_3)


# Count extreme pollutants at each timestamp
df["iqr_1_5_extreme_count"] = (
    pd.concat(iqr_15_flags, axis=1).sum(axis=1)
)

df["iqr_3_extreme_count"] = (
    pd.concat(iqr_3_flags, axis=1).sum(axis=1)
)

df["possible_statistical_extreme"] = (
    df["iqr_1_5_extreme_count"] >= 1
)

# --------------------------------------------------
# 6. OVERALL QUALITY REVIEW
# --------------------------------------------------

# Statistical extremes alone do not prove sensor failure.
# Retain the original complete-profile review definition.

df["requires_quality_review"] = (
    df["possible_repeated_pollutant_profile"]
)

# --------------------------------------------------
# 7. SAVE PROCESSED DATA
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

SUMMARY_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_PATH, index=False)

# --------------------------------------------------
# 8. CALCULATE SUMMARY STATISTICS
# --------------------------------------------------

total_records = len(df)

individual_count = int(
    df["possible_unchanged_pollutant_run"].sum()
)

profile_count = int(
    df["possible_repeated_pollutant_profile"].sum()
)

extreme_15_count = int(
    df["possible_statistical_extreme"].sum()
)

extreme_3_count = int(
    (df["iqr_3_extreme_count"] >= 1).sum()
)

review_count = int(
    df["requires_quality_review"].sum()
)

# --------------------------------------------------
# 9. GENERATE QUALITY REPORT
# --------------------------------------------------

summary = [
    "AIR QUALITY DATA QUALITY AND EXTREME VALUE REPORT",
    "=" * 55,

    f"Total records: {total_records}",
    f"Minimum unchanged run threshold: {MIN_RUN_HOURS} hours",

    "",
    "UNCHANGED READING ANALYSIS",
    "-" * 35,

    f"Records with at least one unchanged pollutant: {individual_count}",
    f"Records with repeated complete pollutant profiles: {profile_count}",

    "",
    "EXTREME VALUE ANALYSIS",
    "-" * 35,

    f"Records with at least one 1.5x IQR extreme: {extreme_15_count}",
    f"Records with at least one 3x IQR extreme: {extreme_3_count}",

    "",
    "OVERALL QUALITY REVIEW",
    "-" * 35,

    f"Records requiring quality review: {review_count}",
    f"Review percentage: {review_count / total_records * 100:.2f}%",

    "",
    "INTERPRETATION",
    "-" * 35,

    "IQR flags identify statistically unusual readings.",
    "Unchanged readings identify possible data repetition.",
    "Extreme readings are not automatically sensor failures.",
    "Flags are investigation candidates, not confirmed events.",
    "Original pollutant readings have not been deleted."
]

SUMMARY_PATH.write_text(
    "\n".join(summary),
    encoding="utf-8"
)

# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("\n".join(summary))

print("\nUpdated quality-checking files successfully.")

print(f"\nProcessed dataset: {OUTPUT_PATH}")
print(f"Summary report: {SUMMARY_PATH}")
