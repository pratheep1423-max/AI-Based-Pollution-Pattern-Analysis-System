
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

ALERTS_PATH = BASE_DIR / "alerts.csv"

st.set_page_config(
    page_title="AirWatch | Pollution Analysis",
    page_icon="🌍",
    layout="wide",
)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_alerts():
    if not ALERTS_PATH.exists():
        return pd.DataFrame()

    data = pd.read_csv(ALERTS_PATH)

    data["start_time"] = pd.to_datetime(
        data["start_time"], errors="coerce"
    )

    data["end_time"] = pd.to_datetime(
        data["end_time"], errors="coerce"
    )

    return data


df = load_alerts()

# --------------------------------------------------
# 3. HEADER
# --------------------------------------------------

st.title("🌍 AirWatch")
st.subheader("AI-Based Pollution Pattern Analysis System")

st.markdown(
    """
    Monitor unusual air-quality patterns, investigate potential
    pollution episodes, and review automated alerts.
    """
)

st.divider()

if df.empty:
    st.error(
        "No alert data found. Run src/alert_generation.py first."
    )
    st.stop()

# --------------------------------------------------
# 4. SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Alert Filters")

categories = sorted(df["alert_category"].dropna().unique())

selected_categories = st.sidebar.multiselect(
    "Alert Category",
    categories,
    default=categories,
)

priorities = ["High", "Medium", "Low"]

selected_priorities = st.sidebar.multiselect(
    "Priority",
    priorities,
    default=priorities,
)

filtered = df[
    df["alert_category"].isin(selected_categories)
    & df["priority"].isin(selected_priorities)
].copy()

st.sidebar.metric("Filtered Episodes", len(filtered))

# --------------------------------------------------
# 5. OVERVIEW METRICS
# --------------------------------------------------

st.header("Pollution Episode Overview")

total = len(filtered)

extreme = (
    filtered["alert_category"]
    == "Extreme Pollution Candidate"
).sum()

unusual = (
    filtered["alert_category"]
    == "Unusual Pollutant Pattern"
).sum()

high_priority = (
    filtered["priority"] == "High"
).sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Potential Episodes", total)
col2.metric("Extreme Candidates", int(extreme))
col3.metric("Unusual Patterns", int(unusual))
col4.metric("High Priority", int(high_priority))

st.divider()

# --------------------------------------------------
# 6. ALERT CATEGORY CHART
# --------------------------------------------------

st.header("Alert Classification")

if not filtered.empty:

    category_data = (
        filtered["alert_category"]
        .value_counts()
        .rename_axis("Category")
        .reset_index(name="Episodes")
    )

    fig_category = px.pie(
        category_data,
        names="Category",
        values="Episodes",
        hole=0.45,
        title="Distribution of Alert Categories",
    )

    st.plotly_chart(
        fig_category,
        use_container_width=True,
    )

# --------------------------------------------------
# 7. PRIORITY CHART
# --------------------------------------------------

st.header("Alert Priority Distribution")

priority_data = (
    filtered["priority"]
    .value_counts()
    .reindex(priorities, fill_value=0)
    .rename_axis("Priority")
    .reset_index(name="Episodes")
)

fig_priority = px.bar(
    priority_data,
    x="Priority",
    y="Episodes",
    title="Episodes by Investigation Priority",
    text="Episodes",
)

st.plotly_chart(
    fig_priority,
    use_container_width=True,
)

# --------------------------------------------------
# 8. EPISODE TIMELINE
# --------------------------------------------------

st.header("Potential Pollution Episode Timeline")

if not filtered.empty:

    timeline = filtered.sort_values("start_time")

    fig_timeline = px.scatter(
        timeline,
        x="start_time",
        y="maximum_pm25",
        color="alert_category",
        size="anomaly_hours",
        hover_data=[
            "episode_id",
            "maximum_pm10",
            "priority",
            "end_time",
        ],
        title="Episode Start Time vs Maximum PM2.5",
        labels={
            "start_time": "Episode Start",
            "maximum_pm25": "Maximum PM2.5 (µg/m³)",
        },
    )

    st.plotly_chart(
        fig_timeline,
        use_container_width=True,
    )

# --------------------------------------------------
# 9. ALERT TABLE
# --------------------------------------------------

st.header("Generated Alert Records")

display_columns = [
    "episode_id",
    "start_time",
    "end_time",
    "anomaly_hours",
    "maximum_pm25",
    "maximum_pm10",
    "alert_category",
    "priority",
    "explanation",
    "review_status",
]

st.dataframe(
    filtered[display_columns],
    use_container_width=True,
    hide_index=True,
)

# --------------------------------------------------
# 10. EPISODE DETAILS
# --------------------------------------------------

st.header("Investigate an Episode")

if not filtered.empty:

    episode_ids = filtered["episode_id"].tolist()

    selected_id = st.selectbox(
        "Select Episode ID",
        episode_ids,
    )

    episode = filtered[
        filtered["episode_id"] == selected_id
    ].iloc[0]

    st.write(
        f"**Category:** {episode['alert_category']}"
    )

    st.write(
        f"**Priority:** {episode['priority']}"
    )

    st.write(
        f"**Start:** {episode['start_time']}"
    )

    st.write(
        f"**End:** {episode['end_time']}"
    )

    st.write(
        f"**Anomaly hours:** {episode['anomaly_hours']}"
    )

    st.write(
        f"**Maximum PM2.5:** {episode['maximum_pm25']} µg/m³"
    )

    st.write(
        f"**Maximum PM10:** {episode['maximum_pm10']} µg/m³"
    )

    st.info(episode["explanation"])

# --------------------------------------------------
# 11. DOWNLOAD ALERTS
# --------------------------------------------------

st.header("Export Alert Data")

csv_data = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Alerts CSV",
    data=csv_data,
    file_name="airwatch_alerts.csv",
    mime="text/csv",
)

# --------------------------------------------------
# 12. DISCLAIMER
# --------------------------------------------------

st.divider()

st.caption(
    """
    AirWatch identifies statistically unusual pollution patterns.
    Alerts are candidates for further investigation, not confirmed
    pollution events, sensor failures, or official health warnings.
    """
)
