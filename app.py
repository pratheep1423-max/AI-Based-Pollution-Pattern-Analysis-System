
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
    page_title="AirWatch | Environmental Alert Center",
    page_icon="🌍",
    layout="wide",
)

# --------------------------------------------------
# 2. LOAD ALERT DATA
# --------------------------------------------------

@st.cache_data(ttl=60)
def load_alerts():
    if not ALERTS_PATH.exists():
        return pd.DataFrame()

    data = pd.read_csv(ALERTS_PATH)

    required_columns = [
        "episode_id",
        "start_time",
        "end_time",
        "alert_category",
        "priority",
        "explanation",
        "review_status",
        "maximum_pm25",
        "maximum_pm10",
        "anomaly_hours",
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in alerts.csv: {missing}"
        )

    data["start_time"] = pd.to_datetime(
        data["start_time"], errors="coerce"
    )

    data["end_time"] = pd.to_datetime(
        data["end_time"], errors="coerce"
    )

    data["priority"] = data["priority"].str.title()

    return data


# --------------------------------------------------
# 3. HEADER
# --------------------------------------------------

st.title("🌍 AirWatch")
st.subheader("Environmental Alert Center")

st.markdown(
    """
    AI-powered monitoring of unusual pollution patterns.
    View detected episodes, investigate potential pollution
    events, and review environmental alerts.
    """
)

# Refresh control
if st.button("🔄 Refresh Alert Data"):
    load_alerts.clear()
    st.rerun()

try:
    df = load_alerts()
except Exception as error:
    st.error(f"Unable to load alerts: {error}")
    st.stop()

if df.empty:
    st.warning(
        "No alerts available. Run `python detect.py` "
        "to generate alert data."
    )
    st.stop()

st.caption(
    f"Last dashboard data load: {pd.Timestamp.now():%d-%m-%Y %H:%M:%S}"
)

st.divider()

# --------------------------------------------------
# 4. SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.title("Alert Controls")

categories = sorted(
    df["alert_category"].dropna().unique().tolist()
)

priorities = ["High", "Medium", "Low"]

selected_categories = st.sidebar.multiselect(
    "Alert Category",
    categories,
    default=categories,
)

selected_priorities = st.sidebar.multiselect(
    "Priority Level",
    priorities,
    default=priorities,
)

statuses = sorted(
    df["review_status"].dropna().unique().tolist()
)

selected_statuses = st.sidebar.multiselect(
    "Review Status",
    statuses,
    default=statuses,
)

filtered = df[
    df["alert_category"].isin(selected_categories)
    & df["priority"].isin(selected_priorities)
    & df["review_status"].isin(selected_statuses)
].copy()

filtered = filtered.sort_values(
    "start_time",
    ascending=False,
)

st.sidebar.metric(
    "Filtered Alerts",
    len(filtered),
)

# --------------------------------------------------
# 5. ALERT OVERVIEW
# --------------------------------------------------

st.header("📊 Alert Overview")

total = len(filtered)

high = (filtered["priority"] == "High").sum()
medium = (filtered["priority"] == "Medium").sum()
low = (filtered["priority"] == "Low").sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Alerts", total)
col2.metric("High Priority", int(high))
col3.metric("Medium Priority", int(medium))
col4.metric("Low Priority", int(low))

st.divider()

# --------------------------------------------------
# 6. ALERT CENTER
# --------------------------------------------------

st.header("🚨 Latest Pollution Alerts")

if filtered.empty:
    st.info("No alerts match the selected filters.")

else:
    latest_alerts = filtered.head(6)

    for _, alert in latest_alerts.iterrows():

        priority = alert["priority"]

        if priority == "High":
            alert_function = st.error
            icon = "🔴"

        elif priority == "Medium":
            alert_function = st.warning
            icon = "🟠"

        else:
            alert_function = st.info
            icon = "🔵"

        message = (
            f"{icon} **{priority} PRIORITY** | "
            f"Episode #{alert['episode_id']}\n\n"
            f"**{alert['alert_category']}**\n\n"
            f"Detected: {alert['start_time']}\n\n"
            f"PM2.5: {alert['maximum_pm25']} µg/m³ | "
            f"PM10: {alert['maximum_pm10']} µg/m³\n\n"
            f"Duration: {alert['anomaly_hours']} anomaly hour(s)\n\n"
            f"Status: {alert['review_status']}"
        )

        alert_function(message)

st.divider()

# --------------------------------------------------
# 7. ALERT DISTRIBUTION
# --------------------------------------------------

st.header("📈 Alert Analytics")

if not filtered.empty:

    chart_col1, chart_col2 = st.columns(2)

    category_data = (
        filtered["alert_category"]
        .value_counts()
        .rename_axis("Category")
        .reset_index(name="Alerts")
    )

    with chart_col1:

        fig_category = px.pie(
            category_data,
            names="Category",
            values="Alerts",
            hole=0.45,
            title="Alert Categories",
        )

        st.plotly_chart(
            fig_category,
            use_container_width=True,
        )

    priority_data = (
        filtered["priority"]
        .value_counts()
        .reindex(priorities, fill_value=0)
        .rename_axis("Priority")
        .reset_index(name="Alerts")
    )

    with chart_col2:

        fig_priority = px.bar(
            priority_data,
            x="Priority",
            y="Alerts",
            text="Alerts",
            title="Priority Distribution",
        )

        st.plotly_chart(
            fig_priority,
            use_container_width=True,
        )

# --------------------------------------------------
# 8. POLLUTION ALERT TIMELINE
# --------------------------------------------------

st.header("🕒 Pollution Event Timeline")

if not filtered.empty:

    timeline = filtered.dropna(
        subset=["start_time"]
    )

    if not timeline.empty:

        fig_timeline = px.scatter(
            timeline,
            x="start_time",
            y="maximum_pm25",
            color="priority",
            size="anomaly_hours",
            hover_data=[
                "episode_id",
                "maximum_pm10",
                "alert_category",
            ],
            title="Detected Events Over Time",
            labels={
                "start_time": "Detection Time",
                "maximum_pm25": "Maximum PM2.5 (µg/m³)",
            },
        )

        st.plotly_chart(
            fig_timeline,
            use_container_width=True,
        )

# --------------------------------------------------
# 9. INVESTIGATE AN ALERT
# --------------------------------------------------

st.divider()
st.header("🔍 Investigate Pollution Alert")

if not filtered.empty:

    episode_options = filtered["episode_id"].astype(str).tolist()

    selected_episode = st.selectbox(
        "Select an Episode",
        episode_options,
    )

    episode = filtered[
        filtered["episode_id"].astype(str)
        == selected_episode
    ].iloc[0]

    st.subheader(
        f"Episode #{episode['episode_id']}"
    )

    detail_col1, detail_col2, detail_col3 = st.columns(3)

    detail_col1.metric(
        "Priority",
        episode["priority"],
    )

    detail_col2.metric(
        "Maximum PM2.5",
        f"{episode['maximum_pm25']} µg/m³",
    )

    detail_col3.metric(
        "Maximum PM10",
        f"{episode['maximum_pm10']} µg/m³",
    )

    st.write("**Alert Category:**", episode["alert_category"])
    st.write("**Start Time:**", episode["start_time"])
    st.write("**End Time:**", episode["end_time"])
    st.write("**Anomaly Hours:**", episode["anomaly_hours"])
    st.write("**Review Status:**", episode["review_status"])

    st.info(
        f"**Alert Explanation:** {episode['explanation']}"
    )

# --------------------------------------------------
# 10. COMPLETE ALERT TABLE
# --------------------------------------------------

st.divider()
st.header("📋 All Generated Alerts")

display_columns = [
    "episode_id",
    "start_time",
    "end_time",
    "alert_category",
    "priority",
    "maximum_pm25",
    "maximum_pm10",
    "anomaly_hours",
    "review_status",
]

st.dataframe(
    filtered[display_columns],
    use_container_width=True,
    hide_index=True,
)

# --------------------------------------------------
# 11. DOWNLOAD ALERTS
# --------------------------------------------------

st.header("📥 Export Alert Records")

csv_data = filtered.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Alert Report",
    data=csv_data,
    file_name="airwatch_environmental_alerts.csv",
    mime="text/csv",
)

# --------------------------------------------------
# 12. DISCLAIMER
# --------------------------------------------------

st.divider()

st.caption(
    """
    AirWatch detects potential unusual pollution patterns.
    These alerts require further investigation and are not
    confirmed pollution events or official health warnings.
    Project thresholds are provisional.
    """
)
