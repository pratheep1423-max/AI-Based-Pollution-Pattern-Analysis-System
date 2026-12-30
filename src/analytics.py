"""Reusable, label-safe analysis functions for the AirWatch application."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline


AQI_BANDS = (
    (0, 50, "Good"),
    (51, 100, "Satisfactory"),
    (101, 200, "Moderate"),
    (201, 300, "Poor"),
    (301, 400, "Very Poor"),
    (401, 500, "Severe"),
)

POLLUTANT_COLUMNS = (
    "PM2.5 (µg/m³)",
    "PM10 (µg/m³)",
    "NO (µg/m³)",
    "NO2 (µg/m³)",
    "NOx (ppb)",
    "NH3 (µg/m³)",
    "SO2 (µg/m³)",
    "CO (mg/m³)",
    "Ozone (µg/m³)",
)

FORECAST_CANDIDATES = POLLUTANT_COLUMNS + ("AQI",)
ANOMALY_CONTAMINATION = 0.05
FLATLINE_HOURS = 6
ROLLING_WINDOW_HOURS = 24


def read_dataset(data: bytes) -> pd.DataFrame:
    """Parse and validate the supplied CSV without changing its measurements."""
    if not data:
        raise ValueError("The uploaded CSV is empty.")

    try:
        frame = pd.read_csv(BytesIO(data), encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read this CSV: {exc}") from exc

    frame.columns = [str(column).strip() for column in frame.columns]
    if "Timestamp" not in frame.columns:
        raise ValueError("The CSV must contain a Timestamp column.")
    if frame.empty:
        raise ValueError("The CSV contains a header but no data rows.")

    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce")
    invalid_timestamps = int(frame["Timestamp"].isna().sum())
    if invalid_timestamps:
        raise ValueError(
            f"{invalid_timestamps} row(s) have an invalid or missing Timestamp. "
            "Fix those timestamps and upload the CSV again."
        )

    for column in frame.columns:
        if column != "Timestamp":
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    return frame.sort_values("Timestamp", kind="stable").reset_index(drop=True)


def aqi_category(value: Any) -> str:
    """Categorize a supplied AQI value using CPCB's published India bands."""
    if pd.isna(value) or float(value) < 0 or float(value) > 500:
        return "Unavailable"
    value = float(value)
    for _, upper, label in AQI_BANDS:
        if value <= upper:
            return label
    return "Unavailable"


def _continuous_run_flags(
    frame: pd.DataFrame, columns: list[str], min_hours: int
) -> tuple[pd.DataFrame, pd.Series]:
    """Flag same-valued runs only when records are exactly one hour apart."""
    flags = pd.DataFrame(False, index=frame.index, columns=columns)
    one_hour = frame["Timestamp"].diff().eq(pd.Timedelta(hours=1))

    for column in columns:
        changed = frame[column].ne(frame[column].shift()) | ~one_hour
        run_id = changed.cumsum()
        run_size = run_id.map(run_id.value_counts())
        flags[column] = run_size.ge(min_hours)

    profile_changed = frame[columns].ne(frame[columns].shift()).any(axis=1)
    profile_changed |= ~one_hour
    profile_run_id = profile_changed.cumsum()
    profile_size = profile_run_id.map(profile_run_id.value_counts())
    repeated_profile = profile_size.ge(min_hours)
    return flags, repeated_profile


def _iqr_flags(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    flags = pd.DataFrame(False, index=frame.index, columns=columns)
    for column in columns:
        values = frame[column]
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        flags[column] = (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)
    return flags


def _rolling_spike_flags(
    frame: pd.DataFrame, columns: list[str], window: int = ROLLING_WINDOW_HOURS
) -> pd.DataFrame:
    """Past-only robust rolling spike screen; current values never enter baseline."""
    flags = pd.DataFrame(False, index=frame.index, columns=columns)
    for column in columns:
        values = frame[column]
        past = values.shift(1)
        median = past.rolling(window, min_periods=max(6, window // 2)).median()
        mad = past.rolling(window, min_periods=max(6, window // 2)).apply(
            lambda x: float(np.median(np.abs(x - np.median(x)))), raw=True
        )
        global_iqr = values.quantile(0.75) - values.quantile(0.25)
        floor = max(float(global_iqr) * 0.05, 1e-9)
        robust_threshold = 3.5 * 1.4826 * mad.clip(lower=floor)
        historical_jump_threshold = values.diff().abs().quantile(0.995)
        threshold = robust_threshold.clip(lower=float(historical_jump_threshold))
        flags[column] = (values - median).abs().gt(threshold) & median.notna()
    return flags


def _feature_names_for_row(row: pd.Series, columns: list[str]) -> list[str]:
    names = []
    for column in columns:
        if bool(row.get(f"iqr_extreme__{column}", False)):
            names.append(column)
        elif bool(row.get(f"rolling_spike__{column}", False)):
            names.append(column)
    return names


def analyze_dataset(frame: pd.DataFrame) -> dict[str, Any]:
    """Run quality, AQI, anomaly, and alert analysis on one validated frame."""
    if "Timestamp" not in frame:
        raise ValueError("The dataset must contain a Timestamp column.")
    frame = frame.sort_values("Timestamp", kind="stable").reset_index(drop=True).copy()
    source_column_count = len(frame.columns)
    pollutants = [column for column in POLLUTANT_COLUMNS if column in frame]
    if not pollutants:
        raise ValueError("No supported pollutant columns were found in the CSV.")

    for column in pollutants:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    numeric_columns = [column for column in frame if column != "Timestamp"]

    flatline_flags, repeated_profile = _continuous_run_flags(
        frame, pollutants, FLATLINE_HOURS
    )
    frame["flatline_pollutant_count"] = flatline_flags.sum(axis=1).astype(int)
    frame["flatline_candidate"] = frame["flatline_pollutant_count"].gt(0)
    frame["repeated_profile_candidate"] = repeated_profile

    iqr_flags = _iqr_flags(frame, pollutants)
    for column in pollutants:
        frame[f"iqr_extreme__{column}"] = iqr_flags[column]
    frame["iqr_extreme_count"] = iqr_flags.sum(axis=1).astype(int)
    frame["statistical_extreme"] = frame["iqr_extreme_count"].gt(0)

    rolling_flags = _rolling_spike_flags(frame, pollutants)
    for column in pollutants:
        frame[f"rolling_spike__{column}"] = rolling_flags[column]
    frame["rolling_spike_count"] = rolling_flags.sum(axis=1).astype(int)
    frame["rolling_spike"] = frame["rolling_spike_count"].gt(0)

    duplicate_timestamps = frame["Timestamp"].duplicated(keep=False)
    missing_readings = frame[numeric_columns].isna().any(axis=1)
    pm25 = "PM2.5 (µg/m³)"
    pm10 = "PM10 (µg/m³)"
    if pm25 in frame and pm10 in frame:
        inconsistent_pm = frame[pm25].gt(frame[pm10]) & frame[[pm25, pm10]].notna().all(axis=1)
    else:
        inconsistent_pm = pd.Series(False, index=frame.index)
    frame["duplicate_timestamp"] = duplicate_timestamps
    frame["missing_reading"] = missing_readings
    frame["pm_relationship_issue"] = inconsistent_pm

    feature_columns = [
        column for column in pollutants
        if frame[column].notna().any() and frame[column].nunique(dropna=True) > 1
    ]
    if len(feature_columns) < 2:
        raise ValueError("At least two non-constant pollutant columns are needed for anomaly analysis.")

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        IsolationForest(
            n_estimators=200,
            contamination=ANOMALY_CONTAMINATION,
            random_state=42,
            n_jobs=-1,
        ),
    )
    predictions = model.fit_predict(frame[feature_columns])
    frame["isolation_prediction"] = predictions
    frame["anomaly_score"] = model.decision_function(frame[feature_columns])
    frame["isolation_anomaly"] = predictions == -1

    if "AQI" in frame:
        frame["aqi_category"] = frame["AQI"].map(aqi_category)
        frame["aqi_threshold_alert"] = frame["AQI"].ge(201) & frame["AQI"].le(500)
    else:
        frame["aqi_category"] = "Unavailable"
        frame["aqi_threshold_alert"] = False

    fault_mask = (
        frame["missing_reading"]
        | frame["duplicate_timestamp"]
        | frame["repeated_profile_candidate"]
        | frame["pm_relationship_issue"]
    )
    frame["sensor_fault_candidate"] = fault_mask
    corroborated_pollution = frame["isolation_anomaly"] & (
        frame["statistical_extreme"] | frame["rolling_spike"]
    )
    frame["potential_pollution_event"] = frame["aqi_threshold_alert"] | corroborated_pollution
    frame["requires_verification"] = (
        frame["isolation_anomaly"] | frame["statistical_extreme"] | frame["rolling_spike"]
    ) & ~frame["potential_pollution_event"] & ~fault_mask

    status = np.select(
        [fault_mask, frame["potential_pollution_event"], frame["requires_verification"]],
        ["Suspected sensor fault", "Potential pollution event", "Requires verification"],
        default="Normal",
    )
    frame["observation_status"] = status

    parameter_lists: list[str] = []
    explanations: list[str] = []
    severities: list[str] = []
    for _, row in frame.iterrows():
        parameters = _feature_names_for_row(row, pollutants)
        if bool(row["isolation_anomaly"]) and not parameters:
            parameters = ["Multivariate pollutant profile"]
        parameter_lists.append(", ".join(parameters) if parameters else "—")

        evidence = []
        if bool(row["isolation_anomaly"]):
            evidence.append(f"Isolation Forest score {row['anomaly_score']:.4f}")
        if bool(row["statistical_extreme"]):
            evidence.append(f"{int(row['iqr_extreme_count'])} pollutant(s) outside 1.5× IQR")
        if bool(row["rolling_spike"]):
            evidence.append(f"{int(row['rolling_spike_count'])} rolling spike(s) against prior 24 hours")
        if bool(row["aqi_threshold_alert"]):
            evidence.append(f"provided AQI {row['AQI']:.0f} ({row['aqi_category']})")
        if bool(row["missing_reading"]):
            evidence.append("one or more numeric readings are missing")
        if bool(row["duplicate_timestamp"]):
            evidence.append("timestamp is duplicated")
        if bool(row["repeated_profile_candidate"]):
            evidence.append(f"complete pollutant profile repeated for at least {FLATLINE_HOURS} hourly rows")
        if bool(row["pm_relationship_issue"]):
            evidence.append("PM2.5 exceeds PM10; verify the measurements and units")
        explanations.append("; ".join(evidence) if evidence else "No screening rule flagged this observation.")

        if bool(row["aqi_threshold_alert"]) or int(row["iqr_extreme_count"]) >= 2:
            severities.append("High")
        elif bool(row["isolation_anomaly"]) or bool(row["statistical_extreme"]) or bool(row["rolling_spike"]):
            severities.append("Medium")
        elif bool(row["sensor_fault_candidate"]):
            severities.append("Medium")
        else:
            severities.append("Low")

    frame["detected_parameters"] = parameter_lists
    frame["explanation"] = explanations
    frame["severity"] = severities

    alerts = build_alert_history(frame, pollutants)
    quality = quality_summary(frame, pollutants, source_column_count)
    return {
        "data": frame,
        "pollutants": pollutants,
        "features": feature_columns,
        "alerts": alerts,
        "quality": quality,
        "aqi_method_note": (
            "AQI values are supplied by the source file. This app categorizes the provided values; "
            "it does not recalculate CPCB AQI because source methodology and averaging provenance are absent."
        ),
    }


def quality_summary(
    frame: pd.DataFrame, pollutants: list[str], source_column_count: int | None = None
) -> dict[str, Any]:
    numeric = [column for column in frame if column != "Timestamp"]
    timestamp_diffs = frame["Timestamp"].diff().dropna()
    return {
        "rows": int(len(frame)),
        "columns": int(source_column_count if source_column_count is not None else len(frame.columns)),
        "start": frame["Timestamp"].min(),
        "end": frame["Timestamp"].max(),
        "missing_cells": int(frame[numeric].isna().sum().sum()),
        "missing_rows": int(frame[numeric].isna().any(axis=1).sum()),
        "duplicate_timestamps": int(frame["Timestamp"].duplicated(keep=False).sum()),
        "non_hourly_gaps": int(timestamp_diffs.ne(pd.Timedelta(hours=1)).sum()),
        "flatline_rows": int(frame["flatline_candidate"].sum()),
        "repeated_profile_rows": int(frame["repeated_profile_candidate"].sum()),
        "iqr_rows": int(frame["statistical_extreme"].sum()),
        "rolling_spike_rows": int(frame["rolling_spike"].sum()),
        "fault_candidate_rows": int(frame["sensor_fault_candidate"].sum()),
        "pollutants": pollutants,
        "aqi_available": "AQI" in frame,
    }


def _episodes(frame: pd.DataFrame, mask: pd.Series, key: str) -> list[dict[str, Any]]:
    selected = frame.loc[mask].copy()
    if selected.empty:
        return []
    selected["_new_event"] = (
        selected["Timestamp"].diff().isna()
        | selected["Timestamp"].diff().ne(pd.Timedelta(hours=1))
    )
    selected["_event_id"] = selected["_new_event"].cumsum()
    return [group for _, group in selected.groupby("_event_id", sort=True)]


def build_alert_history(frame: pd.DataFrame, pollutants: list[str]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []

    def add_groups(mask: pd.Series, alert_type: str) -> None:
        groups = _episodes(frame, mask, alert_type)
        for group in groups:
            start, end = group["Timestamp"].min(), group["Timestamp"].max()
            duration = int((end - start).total_seconds() / 3600) + 1
            max_aqi = float(group["AQI"].max()) if "AQI" in group else np.nan
            max_pm25 = (
                float(group["PM2.5 (µg/m³)"].max())
                if "PM2.5 (µg/m³)" in group else np.nan
            )
            max_pm10 = (
                float(group["PM10 (µg/m³)"].max())
                if "PM10 (µg/m³)" in group else np.nan
            )
            evidence = sorted({
                item.strip()
                for value in group["explanation"].tolist()
                for item in str(value).split(";")
                if item.strip() and item != "No screening rule flagged this observation."
            })
            if alert_type == "AQI threshold":
                severity = "High" if max_aqi >= 301 else "Medium"
                explanation = (
                    f"Provided AQI crossed the Poor (201+) band; maximum {max_aqi:.0f} "
                    f"({aqi_category(max_aqi)}). Source AQI calculation is unverified."
                )
            elif alert_type == "Suspected sensor fault":
                severity = "High" if group["repeated_profile_candidate"].any() else "Medium"
                explanation = "Candidate sensor/data issue; inspect source records: " + "; ".join(evidence[:5])
            else:
                signal_count = int(group["isolation_anomaly"].sum())
                corroboration = bool(group["statistical_extreme"].any() or group["rolling_spike"].any())
                severity = "High" if duration >= 6 and corroboration else "Medium"
                explanation = "Unusual pollutant pattern for review: " + "; ".join(evidence[:5])

            records.append({
                "alert_id": f"{alert_type[:3].upper()}-{len(records) + 1:04d}",
                "alert_type": alert_type,
                "start_time": start,
                "end_time": end,
                "duration_hours": duration,
                "severity": severity,
                "maximum_aqi": max_aqi,
                "maximum_pm25": max_pm25,
                "maximum_pm10": max_pm10,
                "evidence_hours": int(len(group)),
                "explanation": explanation,
                "review_status": "Pending review",
            })

    add_groups(frame["aqi_threshold_alert"], "AQI threshold")
    anomaly_mask = (
        frame["isolation_anomaly"] | frame["statistical_extreme"] | frame["rolling_spike"]
    ) & ~frame["aqi_threshold_alert"] & ~frame["sensor_fault_candidate"]
    add_groups(anomaly_mask, "Unusual pollutant pattern")
    add_groups(frame["sensor_fault_candidate"], "Suspected sensor fault")

    if not records:
        return pd.DataFrame(columns=[
            "alert_id", "alert_type", "start_time", "end_time", "duration_hours",
            "severity", "maximum_aqi", "maximum_pm25", "maximum_pm10",
            "evidence_hours", "explanation", "review_status",
        ])
    return pd.DataFrame(records).sort_values("start_time", kind="stable").reset_index(drop=True)


def _forecast_feature_row(history: pd.Series, timestamp: pd.Timestamp) -> dict[str, float]:
    row = {f"lag_{lag}": float(history.iloc[-lag]) for lag in (1, 2, 3, 6, 12, 24, 48, 168)}
    row["mean_24"] = float(history.iloc[-24:].mean())
    row["mean_168"] = float(history.iloc[-168:].mean())
    hour = timestamp.hour
    day = timestamp.day_of_week
    row["hour_sin"] = float(np.sin(2 * np.pi * hour / 24))
    row["hour_cos"] = float(np.cos(2 * np.pi * hour / 24))
    row["weekday_sin"] = float(np.sin(2 * np.pi * day / 7))
    row["weekday_cos"] = float(np.cos(2 * np.pi * day / 7))
    row["year_day_sin"] = float(np.sin(2 * np.pi * timestamp.day_of_year / 365.25))
    row["year_day_cos"] = float(np.cos(2 * np.pi * timestamp.day_of_year / 365.25))
    return row


def _supervised_forecast_frame(series: pd.Series, timestamps: pd.Series) -> pd.DataFrame:
    result = pd.DataFrame({"Timestamp": pd.to_datetime(timestamps), "target": series.astype(float)})
    for lag in (1, 2, 3, 6, 12, 24, 48, 168):
        result[f"lag_{lag}"] = result["target"].shift(lag)
    shifted = result["target"].shift(1)
    result["mean_24"] = shifted.rolling(24, min_periods=24).mean()
    result["mean_168"] = shifted.rolling(168, min_periods=168).mean()
    result["hour_sin"] = np.sin(2 * np.pi * result["Timestamp"].dt.hour / 24)
    result["hour_cos"] = np.cos(2 * np.pi * result["Timestamp"].dt.hour / 24)
    result["weekday_sin"] = np.sin(2 * np.pi * result["Timestamp"].dt.day_of_week / 7)
    result["weekday_cos"] = np.cos(2 * np.pi * result["Timestamp"].dt.day_of_week / 7)
    result["year_day_sin"] = np.sin(2 * np.pi * result["Timestamp"].dt.day_of_year / 365.25)
    result["year_day_cos"] = np.cos(2 * np.pi * result["Timestamp"].dt.day_of_year / 365.25)
    return result.dropna().reset_index(drop=True)


def forecast_series(
    frame: pd.DataFrame, target: str, horizon: int = 24
) -> dict[str, Any]:
    """Evaluate a one-step rolling forecast chronologically, then forecast ahead."""
    if target not in frame or target == "Timestamp":
        raise ValueError(f"Forecast target '{target}' is not present in this dataset.")
    if horizon not in (24, 48, 168):
        raise ValueError("Choose a forecast horizon of 24, 48, or 168 hours.")
    timestamp_gaps = pd.to_datetime(frame["Timestamp"]).diff().dropna()
    if timestamp_gaps.ne(pd.Timedelta(hours=1)).any():
        raise ValueError(
            "Forecasting requires a continuous hourly series with no duplicate timestamps. "
            "Use the data-quality page to review the gaps first."
        )
    series = pd.to_numeric(frame[target], errors="coerce")
    if series.isna().any():
        raise ValueError(
            "Forecasting requires complete target readings. Resolve missing values or choose another target."
        )
    supervised = _supervised_forecast_frame(series, frame["Timestamp"])
    if len(supervised) < 500:
        raise ValueError(
            "At least 500 complete hourly samples are needed after lag preparation "
            "for a chronological forecast evaluation."
        )

    feature_columns = [column for column in supervised if column not in ("Timestamp", "target")]
    test_size = max(1, int(np.ceil(len(supervised) * 0.20)))
    train_end = len(supervised) - test_size
    train = supervised.iloc[:train_end]
    test = supervised.iloc[train_end:]
    if len(train) < 300:
        raise ValueError("Not enough training observations for the selected forecast target.")

    def new_model() -> RandomForestRegressor:
        return RandomForestRegressor(
            n_estimators=180,
            max_depth=14,
            min_samples_leaf=2,
            max_features=0.9,
            random_state=42,
            n_jobs=-1,
        )

    calibration_size = max(48, int(len(train) * 0.15))
    calibration_size = min(calibration_size, max(24, len(train) // 3))
    fit_part = train.iloc[:-calibration_size]
    calibration = train.iloc[-calibration_size:]
    calibration_model = new_model()
    calibration_model.fit(fit_part[feature_columns], fit_part["target"])
    calibration_rf = np.maximum(
        calibration_model.predict(calibration[feature_columns]), 0
    )
    calibration_persistence = np.maximum(calibration["lag_1"].to_numpy(), 0)
    calibration_truth = calibration["target"].to_numpy()
    calibration_rf_rmse = float(np.sqrt(mean_squared_error(calibration_truth, calibration_rf)))
    calibration_persistence_rmse = float(
        np.sqrt(mean_squared_error(calibration_truth, calibration_persistence))
    )
    selected_model = (
        "Random Forest"
        if calibration_rf_rmse < calibration_persistence_rmse
        else "Persistence baseline"
    )
    selected_calibration = (
        calibration_rf if selected_model == "Random Forest" else calibration_persistence
    )
    calibration_errors = np.abs(calibration_truth - selected_calibration)
    interval_radius = float(np.quantile(calibration_errors, 0.90))

    model = new_model()
    model.fit(train[feature_columns], train["target"])
    test_predictions = model.predict(test[feature_columns])
    baseline_predictions = test["lag_1"].to_numpy()
    truth = test["target"].to_numpy()

    test_predictions = np.maximum(test_predictions, 0)
    baseline_predictions = np.maximum(baseline_predictions, 0)
    rmse = float(np.sqrt(mean_squared_error(truth, test_predictions)))
    baseline_rmse = float(np.sqrt(mean_squared_error(truth, baseline_predictions)))
    r2 = float(r2_score(truth, test_predictions)) if np.unique(truth).size > 1 else np.nan
    baseline_r2 = float(r2_score(truth, baseline_predictions)) if np.unique(truth).size > 1 else np.nan

    history = series.dropna().reset_index(drop=True).astype(float)
    last_timestamp = pd.to_datetime(frame.loc[series.last_valid_index(), "Timestamp"])
    future_rows = []
    rf_history = history.copy()
    persistence_value = max(0.0, float(history.iloc[-1]))
    for step in range(1, horizon + 1):
        future_time = last_timestamp + pd.Timedelta(hours=step)
        features = pd.DataFrame([_forecast_feature_row(rf_history, future_time)])[feature_columns]
        rf_prediction = max(0.0, float(model.predict(features)[0]))
        prediction = rf_prediction if selected_model == "Random Forest" else persistence_value
        future_rows.append({
            "Timestamp": future_time,
            "prediction": prediction,
            "random_forest": rf_prediction,
            "persistence_baseline": persistence_value,
        })
        rf_history = pd.concat([rf_history, pd.Series([rf_prediction])], ignore_index=True)

    future = pd.DataFrame(future_rows)
    future["lower"] = np.maximum(0, future["prediction"] - interval_radius)
    future["upper"] = future["prediction"] + interval_radius
    test_results = pd.DataFrame({
        "Timestamp": test["Timestamp"].to_numpy(),
        "actual": truth,
        "random_forest": test_predictions,
        "persistence_baseline": baseline_predictions,
    })
    importance = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    return {
        "target": target,
        "horizon": horizon,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "metrics": {
            "mae": float(mean_absolute_error(truth, test_predictions)),
            "rmse": rmse,
            "r2": r2,
            "baseline_mae": float(mean_absolute_error(truth, baseline_predictions)),
            "baseline_rmse": baseline_rmse,
            "baseline_r2": baseline_r2,
        },
        "selected_model": selected_model,
        "selection_note": (
            f"{selected_model} was selected using RMSE on a chronological calibration slice within the training period "
            f"(Random Forest {calibration_rf_rmse:.4f}; persistence {calibration_persistence_rmse:.4f}). "
            "The final holdout was not used to choose the displayed future forecast."
        ),
        "future": future,
        "test": test_results,
        "importance": importance,
        "interval_radius": interval_radius,
        "evaluation_note": (
            "Chronological 80/20 holdout. Holdout metrics are one-step-ahead rolling predictions "
            "that use prior observed readings; the future forecast is recursive. The displayed "
            "90% band uses absolute residuals from a preceding chronological calibration slice "
            "and is an empirical interval, not a guarantee."
        ),
    }
