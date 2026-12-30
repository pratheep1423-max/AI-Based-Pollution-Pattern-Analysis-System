
from pathlib import Path
import pandas as pd

# ==================================================
# 1. PROJECT SETTINGS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "coimbatore_2025.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "quality_checked_data.csv"
SUMMARY_PATH = BASE_DIR / "reports" / "data_quality_summary.txt"

MIN_RUN_HOURS = 6
EXPECTED_INTERVAL = pd.Timedelta(hours=1)

# Explicit column names: do not depend on CSV column order.
POLLUTANT_COLS = [
    "PM2.5 (µg/m³)",
    "PM10 (µg/m³)",
    "NO (µg/m³)",
    "NO2 (µg/m³)",
    "NOx (ppb)",
    "NH3 (µg/m³)",
    "SO2 (µg/m³)",
    "CO (mg/m³)",
    "Ozone (µg/m³)",
]

REQUIRED_COLS = ["Timestamp"] + POLLUTANT_COLS


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def safe_name(column):
    """Create a safe suffix for generated flag columns."""
    return (
        column.lower()
        .replace(" ", "_")
        .replace(".", "")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
        .replace("µ", "u")
        .replace("³", "3")
    )


def find_consecutive_unchanged_runs(data, column):
    """
    Flag repeated values only when:
    - the pollutant value is unchanged
    - timestamps are exactly one hour apart
    - the run contains at least MIN_RUN_HOURS rows

    Missing values break a run.
    """
    values = data[column]

    same_as_previous = values.eq(values.shift()).fillna(False)

    consecutive_hour = (
        data["Timestamp"].diff() == EXPECTED_INTERVAL
    )

    valid_value = values.notna()

    new_run = ~(
        same_as_previous
        & consecutive_hour
        & valid_value
    )

    run_ids = new_run.cumsum()

    run_lengths = (
        data.groupby(run_ids)[column]
        .transform("size")
    )

    return (
        valid_value
        & run_lengths.ge(MIN_RUN_HOURS)
    )


def percentage(count, total):
    if total == 0:
        return 0.0
    return count / total * 100


# ==================================================
# 3. LOAD DATA
# ==================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

if df.empty:
    raise ValueError("The dataset is empty.")

missing_columns = [
    col for col in REQUIRED_COLS
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Preserve the original row order for traceability.
df["source_row_number"] = range(2, len(df) + 2)

# Parse timestamps. Invalid timestamps become NaT and are flagged.
df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    errors="coerce"
)

df["invalid_timestamp"] = df["Timestamp"].isna()

# Convert pollutant columns to numeric.
# Invalid text becomes NaN and is flagged separately.
for col in POLLUTANT_COLS:
    original = df[col].copy()

    converted = pd.to_numeric(
        original,
        errors="coerce"
    )

    df[f"nonnumeric_{safe_name(col)}"] = (
        original.notna() & converted.isna()
    )

    df[col] = converted

# Sort valid timestamps first, then reset row index.
df = df.sort_values(
    "Timestamp",
    na_position="last"
).reset_index(drop=True)


# ==================================================
# 4. TIMESTAMP QUALITY CHECKS
# ==================================================

df["duplicate_timestamp"] = (
    df["Timestamp"].notna()
    & df["Timestamp"].duplicated(keep=False)
)

# A gap means the previous valid record is not exactly one hour earlier.
timestamp_difference = df["Timestamp"].diff()

df["timestamp_gap"] = (
    df["Timestamp"].notna()
    & timestamp_difference.notna()
    & (timestamp_difference != EXPECTED_INTERVAL)
    & ~df["duplicate_timestamp"]
)

# ==================================================
# 5. MISSING AND INVALID VALUE CHECKS
# ==================================================

df["missing_pollutant_count"] = (
    df[POLLUTANT_COLS].isna().sum(axis=1)
)

df["has_missing_pollutant"] = (
    df["missing_pollutant_count"] > 0
)

nonnumeric_flag_cols = [
    f"nonnumeric_{safe_name(col)}"
    for col in POLLUTANT_COLS
]

df["has_nonnumeric_pollutant"] = (
    df[nonnumeric_flag_cols].any(axis=1)
)

# Negative pollutant values are suspicious.
# They are flagged, not deleted.
negative_flag_cols = []

for col in POLLUTANT_COLS:
    flag_name = f"negative_{safe_name(col)}"

    df[flag_name] = df[col].lt(0).fillna(False)
    negative_flag_cols.append(flag_name)

df["has_negative_pollutant"] = (
    df[negative_flag_cols].any(axis=1)
)


# ==================================================
# 6. UNCHANGED POLLUTANT DETECTION
# ==================================================

individual_flags = []

for col in POLLUTANT_COLS:
    flag = find_consecutive_unchanged_runs(df, col)

    flag_name = f"unchanged_run_{safe_name(col)}"

    df[flag_name] = flag
    individual_flags.append(flag)

df["unchanged_pollutant_count"] = (
    pd.concat(individual_flags, axis=1)
    .sum(axis=1)
)

df["possible_unchanged_pollutant_run"] = (
    df["unchanged_pollutant_count"] > 0
)


# ==================================================
# 7. REPEATED COMPLETE POLLUTANT PROFILE
# ==================================================

profile = df[POLLUTANT_COLS]

same_profile_as_previous = (
    profile.eq(profile.shift()).all(axis=1)
)

consecutive_hour = (
    df["Timestamp"].diff() == EXPECTED_INTERVAL
)

complete_profile = profile.notna().all(axis=1)

profile_continues = (
    same_profile_as_previous
    & consecutive_hour
    & complete_profile
)

profile_starts = ~profile_continues
profile_run_ids = profile_starts.cumsum()

profile_run_lengths = (
    df.groupby(profile_run_ids)["Timestamp"]
    .transform("size")
)

df["possible_repeated_pollutant_profile"] = (
    complete_profile
    & profile_run_lengths.ge(MIN_RUN_HOURS)
)


# ==================================================
# 8. STATISTICAL EXTREME VALUE CHECKS
# ==================================================

iqr_15_flags = []
iqr_3_flags = []

for col in POLLUTANT_COLS:

    values = df[col].dropna()

    if values.empty:
        flag_15 = pd.Series(False, index=df.index)
        flag_3 = pd.Series(False, index=df.index)

    else:
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower_15 = q1 - 1.5 * iqr
        upper_15 = q3 + 1.5 * iqr

        lower_3 = max(0, q1 - 3 * iqr)
        upper_3 = q3 + 3 * iqr

        flag_15 = (
            (df[col] < lower_15)
            | (df[col] > upper_15)
        ).fillna(False)

        flag_3 = (
            (df[col] < lower_3)
            | (df[col] > upper_3)
        ).fillna(False)

    name = safe_name(col)

    df[f"iqr_1_5_extreme_{name}"] = flag_15
    df[f"iqr_3_extreme_{name}"] = flag_3

    iqr_15_flags.append(flag_15)
    iqr_3_flags.append(flag_3)

df["iqr_1_5_extreme_count"] = (
    pd.concat(iqr_15_flags, axis=1).sum(axis=1)
)

df["iqr_3_extreme_count"] = (
    pd.concat(iqr_3_flags, axis=1).sum(axis=1)
)

df["possible_statistical_extreme"] = (
    df["iqr_1_5_extreme_count"] > 0
)


# ==================================================
# 9. OVERALL QUALITY REVIEW FLAG
# ==================================================

# Statistical extremes are kept separate because a high
# pollution value may be real, not a data-entry error.

df["requires_quality_review"] = (
    df["invalid_timestamp"]
    | df["duplicate_timestamp"]
    | df["timestamp_gap"]
    | df["has_missing_pollutant"]
    | df["has_nonnumeric_pollutant"]
    | df["has_negative_pollutant"]
    | df["possible_unchanged_pollutant_run"]
    | df["possible_repeated_pollutant_profile"]
)


# ==================================================
# 10. SAVE PROCESSED DATA
# ==================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

SUMMARY_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_PATH, index=False)


# ==================================================
# 11. GENERATE QUALITY REPORT
# ==================================================

total_records = len(df)

summary = [
    "AIRWATCH - DATA QUALITY REPORT",
    "=" * 55,
    f"Total records: {total_records}",
    f"Pollutant columns checked: {len(POLLUTANT_COLS)}",
    f"Unchanged run threshold: {MIN_RUN_HOURS} consecutive hours",
    "",
    "TIMESTAMP CHECKS",
    "-" * 35,
    f"Invalid timestamps: {int(df['invalid_timestamp'].sum())}",
    f"Duplicate timestamp records: {int(df['duplicate_timestamp'].sum())}",
    f"Timestamp gap records: {int(df['timestamp_gap'].sum())}",
    "",
    "MISSING AND INVALID VALUES",
    "-" * 35,
    f"Records with missing pollutant values: {int(df['has_missing_pollutant'].sum())}",
    f"Records with non-numeric pollutant values: {int(df['has_nonnumeric_pollutant'].sum())}",
    f"Records with negative pollutant values: {int(df['has_negative_pollutant'].sum())}",
    "",
    "UNCHANGED READING CHECKS",
    "-" * 35,
    f"Records with unchanged pollutant runs: {int(df['possible_unchanged_pollutant_run'].sum())}",
    f"Records with repeated complete profiles: {int(df['possible_repeated_pollutant_profile'].sum())}",
    "",
    "STATISTICAL EXTREME CHECKS",
    "-" * 35,
    f"Records with at least one 1.5x IQR extreme: {int(df['possible_statistical_extreme'].sum())}",
    f"Records with at least one 3x IQR extreme: {int((df['iqr_3_extreme_count'] > 0).sum())}",
    "",
    "OVERALL QUALITY REVIEW",
    "-" * 35,
    f"Records requiring review: {int(df['requires_quality_review'].sum())}",
    f"Review percentage: {percentage(df['requires_quality_review'].sum(), total_records):.2f}%",
    "",
    "IMPORTANT NOTES",
    "-" * 35,
    "Original rows are retained; no records were automatically deleted.",
    "Unchanged readings are flagged only across consecutive hourly timestamps.",
    "Statistical extremes may represent genuine pollution events.",
    "All flags are investigation candidates, not confirmed sensor failures.",
]

SUMMARY_PATH.write_text(
    "\n".join(summary),
    encoding="utf-8"
)

print("\n".join(summary))

print("\nData quality checks completed.")
print(f"Processed data: {OUTPUT_PATH}")
print(f"Quality report: {SUMMARY_PATH}")
