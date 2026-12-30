import plotly.express as px
import streamlit as st

from app_pages._shared import bundle, chart_theme, display_frame


analysis = bundle()
data = analysis["data"]
quality = analysis["quality"]
st.title("Air quality overview", icon=":material/air:")
st.caption("Hourly readings, the provided AQI, and current screening results for this dataset.")

latest = data.iloc[-1]
aqi = float(latest["AQI"]) if "AQI" in data else None
with st.container(horizontal=True):
    st.metric("AQI at latest reading", f"{aqi:.0f}" if aqi is not None else "—", border=True)
    st.metric("AQI category", str(latest["aqi_category"]), border=True)
    st.metric("Potential pollution observations", f"{int(data['potential_pollution_event'].sum()):,}", border=True)
    st.metric("Sensor fault candidates", f"{int(data['sensor_fault_candidate'].sum()):,}", border=True)

st.subheader("AQI trend")
if "AQI" in data:
    period = st.segmented_control(
        "Trend interval", ["Hourly", "Daily", "Weekly", "Monthly"],
        default="Daily", key="overview_aqi_interval",
    )
    interval = {"Hourly": None, "Daily": "D", "Weekly": "W", "Monthly": "MS"}[period]
    trend = data.set_index("Timestamp")["AQI"]
    if interval:
        trend = trend.resample(interval).mean()
    chart_data = trend.rename("AQI").reset_index()
    fig = px.line(chart_data, x="Timestamp", y="AQI", title=f"Provided AQI · {period.lower()} mean")
    fig.update_layout(template=chart_theme(), margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, width="stretch", alt="Provided AQI through the selected time interval")
else:
    st.info("No AQI column is present in this dataset.")

st.subheader("Latest available measurements")
latest_columns = [column for column in [*analysis["pollutants"], "AQI", "AT (°C)", "RH (%)", "WS (m/s)"] if column in data]
latest_table = data[["Timestamp", *latest_columns]].tail(24).sort_values("Timestamp", ascending=False)
display_frame(latest_table, "The latest hourly pollutant and weather readings")

st.subheader("Dataset and data quality")
with st.container(horizontal=True):
    st.metric("Hourly records", f"{quality['rows']:,}", border=True)
    st.metric("Missing numeric cells", f"{quality['missing_cells']:,}", border=True)
    st.metric("Duplicate timestamps", f"{quality['duplicate_timestamps']:,}", border=True)
    st.metric("Non-hourly gaps", f"{quality['non_hourly_gaps']:,}", border=True)
st.caption(f"Coverage: {quality['start']:%d %b %Y %H:%M} to {quality['end']:%d %b %Y %H:%M}. AQI provenance is not supplied by the source file.")
st.info(analysis["aqi_method_note"], title="AQI interpretation")
