"""AirWatch Streamlit application entry point."""

from pathlib import Path

import streamlit as st

from src.dashboard_data import cached_analysis


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "coimbatore_2025.csv"

st.set_page_config(
    page_title="AirWatch | Environmental intelligence",
    page_icon="🌿",
    layout="wide",
)

page = st.navigation(
    [
        st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", help="AQI overview, latest available readings, dataset coverage, and quality summary."),
        st.Page("app_pages/pollution_analytics.py", title="Pollution analytics", icon=":material/query_stats:", help="Compare available pollutant readings over daily, weekly, and monthly intervals."),
        st.Page("app_pages/anomalies.py", title="AI anomaly detection", icon=":material/troubleshoot:", help="Review Isolation Forest, IQR, and rolling-window anomaly evidence."),
        st.Page("app_pages/sensor_validation.py", title="Sensor validation", icon=":material/sensors:", help="Inspect missing values, duplicates, flatlines, sudden changes, and consistency flags."),
        st.Page("app_pages/forecasting.py", title="Pollution forecasting", icon=":material/online_prediction:", help="Evaluate a short-term Random Forest forecast against a persistence baseline."),
        st.Page("app_pages/alerts.py", title="Alerts", icon=":material/notifications_active:", help="Filter and export AQI threshold, pollution-pattern, and sensor-review alerts."),
        st.Page("app_pages/reports.py", title="Reports", icon=":material/description:", help="Review data-quality and model summaries, then download CSV and text reports."),
    ],
    position="top",
)

with st.sidebar:
    st.title("AirWatch", icon=":material/air:")
    st.caption("Environmental intelligence for investigation")
    uploaded = st.file_uploader(
        "Analyze a CSV dataset",
        type=["csv"],
        help="CSV needs a Timestamp column and at least two supported pollutant columns.",
        key="dataset_upload",
    )

if uploaded is None:
    if not DATA_PATH.exists():
        st.error(f"Default dataset is missing: {DATA_PATH}", title="Dataset unavailable")
        st.stop()
    data_bytes = DATA_PATH.read_bytes()
    dataset_name = DATA_PATH.name
else:
    data_bytes = uploaded.getvalue()
    dataset_name = uploaded.name

try:
    with st.spinner("Preparing the dataset and analysis…"):
        analysis = cached_analysis(data_bytes)
except (ValueError, KeyError, OSError) as exc:
    st.error(str(exc), title="Could not analyze this dataset")
    st.stop()

st.session_state["airwatch_bundle"] = analysis
st.session_state["airwatch_bytes"] = data_bytes
st.session_state["airwatch_dataset_name"] = dataset_name

page.run()
