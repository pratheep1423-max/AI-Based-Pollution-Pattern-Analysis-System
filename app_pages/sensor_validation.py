import plotly.express as px
import streamlit as st

from app_pages._shared import bundle, chart_theme, display_frame


analysis = bundle()
data = analysis["data"]
quality = analysis["quality"]
st.title("Sensor validation", icon=":material/sensors:")
st.caption("Screen for gaps, repeated values, duplicate timestamps, jumps, and inconsistent particulate readings.")

with st.container(horizontal=True):
    st.metric("Rows with missing values", f"{quality['missing_rows']:,}", border=True)
    st.metric("Duplicate timestamp rows", f"{quality['duplicate_timestamps']:,}", border=True)
    st.metric("Flatline candidates", f"{quality['flatline_rows']:,}", border=True)
    st.metric("Repeated full profiles", f"{quality['repeated_profile_rows']:,}", border=True)

st.info("These are screening signals. Flat readings and unusual pollutant relationships can be real; no sensor fault is confirmed without independent checks. ‘Normal’ means none of the configured screens flagged the row.", title="Review guidance")
flags = ["missing_reading", "duplicate_timestamp", "flatline_candidate", "repeated_profile_candidate", "rolling_spike", "pm_relationship_issue"]
flag_counts = data[flags].sum().rename_axis("Check").reset_index(name="Flagged rows")
flag_counts["Check"] = flag_counts["Check"].map({
    "missing_reading": "Missing reading", "duplicate_timestamp": "Duplicate timestamp",
    "flatline_candidate": "Flatline candidate", "repeated_profile_candidate": "Repeated profile",
    "rolling_spike": "Sudden change / rolling spike", "pm_relationship_issue": "PM2.5 > PM10",
})
fig = px.bar(flag_counts, x="Flagged rows", y="Check", orientation="h", title="Sensor and quality screening counts")
fig.update_layout(template=chart_theme(), margin=dict(l=20, r=20, t=50, b=20))
st.plotly_chart(fig, width="stretch", alt="Counts of rows flagged by each sensor validation screen")

flagged = data[data["sensor_fault_candidate"] | data["flatline_candidate"] | data["rolling_spike"]].copy()
display_frame(
    flagged[["Timestamp", "observation_status", "flatline_pollutant_count", "repeated_profile_candidate", "missing_reading", "duplicate_timestamp", "pm_relationship_issue", "detected_parameters", "explanation"]].head(1000),
    "Readings that triggered sensor or data quality checks",
)
