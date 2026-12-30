from pathlib import Path

import pandas as pd
import pytest

from src.analytics import aqi_category, analyze_dataset, forecast_series, read_dataset


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def source_frame() -> pd.DataFrame:
    return read_dataset((ROOT / "data" / "coimbatore_2025.csv").read_bytes())


@pytest.fixture(scope="session")
def analysis(source_frame: pd.DataFrame) -> dict:
    return analyze_dataset(source_frame)


def test_aqi_category_uses_cpcb_bands() -> None:
    assert [aqi_category(value) for value in [0, 50, 51, 100, 101, 200, 201, 300, 301, 400, 401, 500]] == [
        "Good", "Good", "Satisfactory", "Satisfactory", "Moderate", "Moderate",
        "Poor", "Poor", "Very Poor", "Very Poor", "Severe", "Severe",
    ]
    assert aqi_category(501) == "Unavailable"
    assert aqi_category(None) == "Unavailable"


def test_dataset_read_and_quality_analysis(source_frame: pd.DataFrame, analysis: dict) -> None:
    assert len(source_frame) == 8745
    assert source_frame["Timestamp"].is_monotonic_increasing
    assert analysis["quality"]["columns"] == 18
    assert analysis["quality"]["missing_cells"] == 0
    assert analysis["quality"]["duplicate_timestamps"] == 0
    assert analysis["quality"]["non_hourly_gaps"] == 0
    assert "observation_status" in analysis["data"]
    assert set(analysis["data"]["observation_status"]).issubset({
        "Normal", "Potential pollution event", "Suspected sensor fault", "Requires verification"
    })
    assert not analysis["alerts"].empty


def test_upload_rejects_invalid_timestamps() -> None:
    with pytest.raises(ValueError, match="invalid or missing Timestamp"):
        read_dataset(b"Timestamp,PM2.5 (ug/m3),PM10 (ug/m3)\nnot-a-date,1,2\n")


def test_forecast_uses_chronological_evaluation_and_returns_interval(source_frame: pd.DataFrame) -> None:
    result = forecast_series(source_frame, "PM2.5 (µg/m³)", horizon=24)
    assert result["train_rows"] > result["test_rows"]
    assert len(result["future"]) == 24
    assert len(result["test"]) == result["test_rows"]
    assert {"mae", "rmse", "r2", "baseline_mae", "baseline_rmse", "baseline_r2"}.issubset(result["metrics"])
    assert (result["future"]["lower"] <= result["future"]["prediction"]).all()
    assert (result["future"]["prediction"] <= result["future"]["upper"]).all()
    assert "one-step-ahead rolling" in result["evaluation_note"]
    assert "final holdout was not used" in result["selection_note"]


def test_forecast_rejects_timestamp_gaps(source_frame: pd.DataFrame) -> None:
    broken = source_frame.drop(index=100).reset_index(drop=True)
    with pytest.raises(ValueError, match="continuous hourly series"):
        forecast_series(broken, "PM2.5 (µg/m³)", horizon=24)

