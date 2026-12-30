from pathlib import Path

import pandas as pd
import streamlit as st

from app_pages._shared import bundle, display_frame


analysis = bundle()
data = analysis["data"]
quality = analysis["quality"]
evaluation_path = Path(__file__).resolve().parents[1] / "reports" / "model_evaluation_summary.txt"
st.title("Reports and exports", icon=":material/description:")
st.caption("Download the analyzed dataset, anomaly observations, alert history, and a concise summary.")

st.subheader("Dataset summary")
summary = pd.DataFrame([
    {"Measure": "Records", "Value": str(quality["rows"])},
    {"Measure": "Time coverage", "Value": f"{quality['start']} to {quality['end']}"},
    {"Measure": "Missing numeric cells", "Value": str(quality["missing_cells"])},
    {"Measure": "Duplicate timestamp rows", "Value": str(quality["duplicate_timestamps"])},
    {"Measure": "Flatline candidate rows", "Value": str(quality["flatline_rows"])},
    {"Measure": "IQR-screened rows", "Value": str(quality["iqr_rows"])},
    {"Measure": "Rolling-spike rows", "Value": str(quality["rolling_spike_rows"])},
    {"Measure": "Isolation Forest anomalies", "Value": str(int(data["isolation_anomaly"].sum()))},
    {"Measure": "Alert episodes", "Value": str(len(analysis["alerts"]))},
])
display_frame(summary, "AirWatch dataset and analysis summary")

alert_counts = analysis["alerts"]["alert_type"].value_counts().to_dict() if not analysis["alerts"].empty else {}
text = "\n".join([
    "AIRWATCH POLLUTION ANALYSIS SUMMARY",
    "=" * 40,
    f"Rows: {quality['rows']}",
    f"Coverage: {quality['start']} to {quality['end']}",
    f"Missing numeric cells: {quality['missing_cells']}",
    f"Duplicate timestamp rows: {quality['duplicate_timestamps']}",
    f"Isolation Forest anomalies: {int(data['isolation_anomaly'].sum())}",
    f"IQR-screened rows: {quality['iqr_rows']}",
    f"Rolling-spike rows: {quality['rolling_spike_rows']}",
    f"Alert categories: {alert_counts}",
    "",
    analysis["aqi_method_note"],
    "Alerts are screening candidates for human investigation, not confirmed events or official warnings.",
])

csv_analyzed = data.to_csv(index=False).encode("utf-8")
csv_anomalies = data[data["isolation_anomaly"] | data["statistical_extreme"] | data["rolling_spike"]].to_csv(index=False).encode("utf-8")
csv_alerts = analysis["alerts"].to_csv(index=False).encode("utf-8")
col1, col2 = st.columns(2)
with col1:
    st.download_button("Download analyzed dataset", csv_analyzed, "airwatch_analyzed_dataset.csv", "text/csv", width="stretch")
    st.download_button("Download anomaly report CSV", csv_anomalies, "airwatch_anomaly_report.csv", "text/csv", width="stretch")
with col2:
    st.download_button("Download alert history CSV", csv_alerts, "airwatch_alert_history.csv", "text/csv", width="stretch")
    st.download_button("Download summary report", text.encode("utf-8"), "airwatch_summary.txt", "text/plain", width="stretch")

if evaluation_path.exists():
    st.download_button(
        "Download chronological forecast evaluation",
        evaluation_path.read_bytes(),
        file_name="model_evaluation_summary.txt",
        mime="text/plain",
        width="stretch",
    )
else:
    st.caption("Run `python detect.py` to generate the batch forecast evaluation report.")

st.info("No coordinates or station identifiers are present, so this report does not include a map or location comparison.")
