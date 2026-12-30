from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def test_all_dashboard_pages_render_without_errors() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert len(at.metric) >= 4

    page_files = [
        "app_pages/pollution_analytics.py",
        "app_pages/anomalies.py",
        "app_pages/sensor_validation.py",
        "app_pages/forecasting.py",
        "app_pages/alerts.py",
        "app_pages/reports.py",
    ]
    for page_file in page_files:
        at.switch_page(page_file).run(timeout=60)
        assert not at.exception, f"Page failed to render: {page_file}"

    at.switch_page("app_pages/forecasting.py").run(timeout=60)
    at.button(key="run_forecast").click().run(timeout=120)
    assert not at.exception
    assert len(at.get("plotly_chart")) == 1
    assert any("Selected forecast" in element.value for element in at.subheader)


def test_invalid_uploaded_csv_shows_actionable_error() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.file_uploader(key="dataset_upload").upload(
        "bad.csv", b"Date,PM2.5\n2025-01-01,20\n"
    ).run(timeout=60)
    assert not at.exception
    assert any("Timestamp column" in element.value for element in at.error)


def test_valid_uploaded_csv_is_processed() -> None:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    rows = ["Timestamp,PM2.5 (µg/m³),PM10 (µg/m³),AQI"]
    for hour in range(24):
        rows.append(f"2025-02-01 {hour:02}:00:00,{10 + hour},{20 + 2 * hour},{30 + hour}")
    at.file_uploader(key="dataset_upload").upload(
        "small_valid.csv", "\n".join(rows).encode("utf-8")
    ).run(timeout=60)
    assert not at.exception
    assert not at.error
    assert any("24" in element.value for element in at.metric)

