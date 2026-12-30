import streamlit as st

from app_pages._shared import bundle, display_frame


analysis = bundle()
alerts = analysis["alerts"]
st.title("Alert management", icon=":material/notifications_active:")
st.caption("Review AQI threshold periods, unusual pollutant patterns, and potential sensor issues.")

if alerts.empty:
    st.success("No alert candidates were generated for this dataset.")
else:
    types = st.multiselect("Alert type", sorted(alerts["alert_type"].unique()), default=sorted(alerts["alert_type"].unique()))
    severities = st.multiselect("Severity", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    statuses = sorted(alerts["review_status"].dropna().unique().tolist())
    selected_statuses = st.multiselect("Review status", statuses, default=statuses)
    visible = alerts[
        alerts["alert_type"].isin(types)
        & alerts["severity"].isin(severities)
        & alerts["review_status"].isin(selected_statuses)
    ].sort_values("start_time", ascending=False)
    with st.container(horizontal=True):
        st.metric("Visible alerts", f"{len(visible):,}", border=True)
        st.metric("High severity", f"{int((visible['severity'] == 'High').sum()):,}", border=True)
        st.metric("Pending review", f"{int((visible['review_status'] == 'Pending review').sum()):,}", border=True)
    st.subheader("Latest alerts")
    for _, alert in visible.head(6).iterrows():
        message = (
            f"**{alert['severity']} · {alert['alert_type']}**  \n"
            f"{alert['start_time']} — {alert['end_time']} · {alert['duration_hours']} hour(s)  \n"
            f"{alert['explanation']}"
        )
        if alert["severity"] == "High":
            st.error(message, title="High-priority review")
        elif alert["severity"] == "Medium":
            st.warning(message, title="Review recommended")
        else:
            st.info(message, title="Review candidate")
    display_frame(visible.sort_values("start_time", ascending=False), "Filterable AirWatch alert history with severity and supporting evidence")
    st.download_button(
        "Download filtered alert history",
        visible.to_csv(index=False).encode("utf-8"),
        file_name="airwatch_alert_history.csv",
        mime="text/csv",
        width="stretch",
    )
    with st.expander("How severity is assigned"):
        st.write("High marks a higher-priority review candidate, including provided AQI ≥ 301 or a sustained anomaly corroborated by another screen. Medium marks a candidate that needs review. Severity is an internal ranking, not a public health warning.")
