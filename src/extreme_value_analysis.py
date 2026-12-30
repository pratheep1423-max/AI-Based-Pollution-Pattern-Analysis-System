
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "coimbatore_2025.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "quality_checked_data.csv"
SUMMARY_PATH = BASE_DIR / "reports" / "data_quality_summary.txt"

MIN_RUN_HOURS = 6

df = pd.read_csv(DATA_PATH)
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

pollutant_cols = list(df.columns[1:10])


def find_long_runs(values):
    run_ids = values.ne(values.shift()).cumsum()
    run_lengths = run_ids.map(run_ids.value_counts())
    return run_lengths >= MIN_RUN_HOURS


# 1. Individual unchanged-reading diagnostics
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


# 2. Complete pollutant-profile repetition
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


# 3. Statistical extreme-value screening
iqr_15_flags = []
iqr_3_flags = []

for col in pollutant_cols:
    values = df[col]

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower_15 = q1 - 1.5 * iqr
    upper_15 = q3 + 1.5 * iqr

    lower_3 = max(0, q1 - 3 * iqr)
    upper_3 = q3 + 3 * iqr

    flag_15 = (
        (values < lower_15) | (values > upper_15)
    )

    flag_3 = (
        (values < lower_3) | (values > upper_3)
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


df["iqr_1_5_extreme_count"] = (
    pd.concat(iqr_15_flags, axis=1).sum(axis=1)
)

df["iqr_3_extreme_count"] = (
    pd.concat(iqr_3_flags, axis=1).sum(axis=1)
)

df["possible_statistical_extreme"] = (
    df["iqr_1_5_extreme_count"] >= 1
)


# 4. Overall quality review
# Extreme readings alone do not automatically mean sensor failure.
df["requires_quality_review"] = (
    df["possible_repeated_pollutant_profile"]
)


# 5. Save processed data
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)


# 6. Generate summary
review_count = int(df["requires_quality_review"].sum())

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

summary = [
    "AIR QUALITY DATA QUALITY AND EXTREME VALUE REPORT",
    "=" * 55,
    f"Total records: {len(df)}",
    f"Minimum unchanged run threshold: {MIN_RUN_HOURS} hours",
    "",
    "UNCHANGED READING ANALYSIS",
    f"Records with at least one unchanged pollutant: {individual_count}",
    f"Records with repeated complete pollutant profiles: {profile_count}",
    "",
    "EXTREME VALUE ANALYSIS",
    f"Records with at least one 1.5x IQR extreme: {extreme_15_count}",
    f"Records with at least one 3x IQR extreme: {extreme_3_count}",
    "",
    "OVERALL QUALITY REVIEW",
    f"Records requiring quality review: {review_count}",
    f"Review percentage: {review_count / len(df) * 100:.2f}%",
    "",
    "Interpretation:",
    "- IQR flags identify statistically unusual readings.",
    "- Unchanged readings identify possible data repetition.",
    "- Extreme readings are not automatically sensor failures.",
    "- Flags are investigation candidates, not confirmed events.",
    "- Original pollutant readings have not been deleted."
]

SUMMARY_PATH.write_text(
    "\n".join(summary),
    encoding="utf-8"
)

print("\n".join(summary))
print("\nUpdated quality-checking files successfully.")
