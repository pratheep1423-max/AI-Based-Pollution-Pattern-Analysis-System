import plotly.express as px
import streamlit as st

from app_pages._shared import bundle, chart_theme, display_frame


analysis = bundle()
data = analysis["data"]
st.title("Pollution analytics", icon=":material/query_stats:")
st.caption("Compare available pollutants over daily, weekly, or monthly averages.")

period = st.segmented_control(
    "Aggregation", ["Daily", "Weekly", "Monthly"], default="Daily", key="analytics_period"
)
default_metrics = [c for c in ["PM2.5 (µg/m³)", "PM10 (µg/m³)"] if c in analysis["pollutants"]]
selected = st.multiselect(
    "Measurements", analysis["pollutants"], default=default_metrics, key="analytics_measurements"
)
if not selected:
    st.info("Choose at least one measurement to draw a trend.")
else:
    rule = {"Daily": "D", "Weekly": "W", "Monthly": "MS"}[period]
    grouped = data.set_index("Timestamp")[selected].resample(rule).mean().reset_index()
    long_data = grouped.melt("Timestamp", var_name="Measurement", value_name="Concentration")
    fig = px.line(long_data, x="Timestamp", y="Concentration", color="Measurement", title=f"{period} average concentrations")
    fig.update_layout(template=chart_theme(), margin=dict(l=20, r=20, t=50, b=20), legend_title_text="")
    st.plotly_chart(fig, width="stretch", alt="Selected pollutant concentration trends over time")

if "AQI" in data:
    st.subheader("Provided AQI category distribution")
    counts = data["aqi_category"].value_counts().reindex(
        ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"], fill_value=0
    ).rename_axis("Category").reset_index(name="Hourly records")
    fig = px.bar(counts, x="Category", y="Hourly records", color="Category", title="Hours in each CPCB AQI band")
    fig.update_layout(template=chart_theme(), showlegend=False, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, width="stretch", alt="Count of provided hourly AQI readings in each CPCB category")
    st.caption("The category bands describe the AQI values in the CSV; they do not verify how those values were calculated.")

st.subheader("Location coverage")
st.info("This dataset contains no latitude, longitude, or station identifier. A pollution map or hotspot comparison cannot be derived from these records.")

summary_columns = ["Timestamp", *selected] if selected else ["Timestamp", *analysis["pollutants"]]
with st.expander("Show aggregated values"):
    display_frame(grouped if selected else data[summary_columns].head(100), "Aggregated pollutant readings")
