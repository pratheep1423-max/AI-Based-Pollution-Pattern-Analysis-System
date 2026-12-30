import plotly.express as px
import streamlit as st

from app_pages._shared import bundle, chart_theme, display_frame


analysis = bundle()
data = analysis["data"]
st.title("AI anomaly detection", icon=":material/troubleshoot:")
st.caption("Isolation Forest, IQR extremes, and past-only 24-hour rolling spike checks.")

anomaly_rows = data[data["observation_status"].isin(["Potential pollution event", "Requires verification"])].copy()
with st.container(horizontal=True):
    st.metric("Isolation Forest", f"{int(data['isolation_anomaly'].sum()):,}", border=True)
    st.metric("IQR-screened rows", f"{int(data['statistical_extreme'].sum()):,}", border=True)
    st.metric("Rolling-spike rows", f"{int(data['rolling_spike'].sum()):,}", border=True)
    st.metric("Candidate observations", f"{len(anomaly_rows):,}", border=True)

st.info("Isolation Forest contamination is set to 5%; its anomaly count is a model setting, not an independently measured event rate.", title="Model context")
st.subheader("Anomaly timeline")
metric = st.selectbox("Vertical axis", [c for c in ["PM2.5 (µg/m³)", "PM10 (µg/m³)", "AQI"] if c in data], key="anomaly_axis")
plot_data = data[data["isolation_anomaly"] | data["statistical_extreme"] | data["rolling_spike"]].copy()
if plot_data.empty:
    st.info("No anomaly candidates were found.")
else:
    fig = px.scatter(
        plot_data, x="Timestamp", y=metric, color="observation_status",
        hover_data=["anomaly_score", "detected_parameters", "explanation"],
        title=f"Candidate observations by {metric}",
    )
    fig.update_layout(template=chart_theme(), margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, width="stretch", alt="Potential anomalies with timestamps, severity status, and detected evidence")

st.subheader("Observation details")
minimum_severity = st.multiselect(
    "Statuses to include",
    ["Potential pollution event", "Requires verification"],
    default=["Potential pollution event", "Requires verification"],
)
visible = anomaly_rows[anomaly_rows["observation_status"].isin(minimum_severity)]
columns = ["Timestamp", "observation_status", "severity", "detected_parameters", "anomaly_score", "explanation"]
display_frame(visible[columns].sort_values("Timestamp", ascending=False).head(500), "Potential pollution and anomaly observations")
