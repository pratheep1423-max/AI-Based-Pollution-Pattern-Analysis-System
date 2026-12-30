import hashlib

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages._shared import bundle, chart_theme, display_frame
from src.dashboard_data import cached_forecast


analysis = bundle()
data = analysis["data"]
st.title("Pollution forecasting", icon=":material/online_prediction:")
st.caption("Random Forest forecasting with chronological holdout evaluation and a persistence baseline.")

targets = [column for column in (*analysis["pollutants"], "AQI") if column in data]
target = st.selectbox("Forecast target", targets, key="forecast_target")
horizon = st.selectbox("Future horizon", [24, 48, 168], format_func=lambda value: {24: "24 hours", 48: "48 hours", 168: "7 days"}[value], key="forecast_horizon")
dataset_bytes = st.session_state["airwatch_bytes"]
forecast_key = (target, int(horizon), hashlib.sha256(dataset_bytes).hexdigest())

if st.button("Evaluate and forecast", type="primary", key="run_forecast"):
    try:
        result = cached_forecast(dataset_bytes, target, int(horizon))
        st.session_state["forecast_result"] = result
        st.session_state["forecast_key"] = forecast_key
        st.session_state["forecast_error"] = None
    except (ValueError, KeyError) as exc:
        st.session_state["forecast_error"] = str(exc)
        st.session_state["forecast_key"] = forecast_key

if st.session_state.get("forecast_key") != forecast_key:
    st.info("Choose a target and horizon, then run chronological evaluation.")
else:
    if st.session_state.get("forecast_error"):
        st.error(st.session_state["forecast_error"])
    result = st.session_state.get("forecast_result")
    if result and st.session_state.get("forecast_error") is None:
        metrics = result["metrics"]
        st.subheader(f"Selected forecast: {result['selected_model']}")
        if metrics["rmse"] >= metrics["baseline_rmse"]:
            st.warning(
                "On the final chronological holdout, Random Forest had higher RMSE than persistence. "
                "The future selection used the earlier calibration slice, so inspect this model-shift warning before relying on its forecast.",
                title="Holdout warning",
            )
        with st.container(horizontal=True):
            st.metric("Random Forest MAE", f"{metrics['mae']:.2f}", border=True)
            st.metric("Persistence MAE", f"{metrics['baseline_mae']:.2f}", border=True)
            st.metric("Random Forest RMSE", f"{metrics['rmse']:.2f}", border=True)
            st.metric("Random Forest R²", f"{metrics['r2']:.3f}" if metrics["r2"] == metrics["r2"] else "Unavailable", border=True)

        test = result["test"].tail(24 * 14)
        future = result["future"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=test["Timestamp"], y=test["actual"], name="Observed holdout", mode="lines"))
        fig.add_trace(go.Scatter(x=test["Timestamp"], y=test["random_forest"], name="Random Forest holdout", mode="lines"))
        fig.add_trace(go.Scatter(x=test["Timestamp"], y=test["persistence_baseline"], name="Persistence holdout", mode="lines"))
        fig.add_trace(go.Scatter(x=future["Timestamp"], y=future["upper"], name="Empirical upper band", line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=future["Timestamp"], y=future["lower"], name="90% empirical interval", fill="tonexty", line=dict(width=0)))
        fig.add_trace(go.Scatter(x=future["Timestamp"], y=future["prediction"], name="Future forecast", mode="lines+markers"))
        fig.update_layout(title=f"{target}: holdout evaluation and next {horizon} hours", template=chart_theme(), margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, width="stretch", alt=f"Chronological holdout and future forecast for {target}, with empirical residual interval")
        st.caption(result["selection_note"])

        st.subheader("Compared with the baseline")
        baseline_table = [
            {"Model": "Random Forest", "MAE": metrics["mae"], "RMSE": metrics["rmse"], "R²": metrics["r2"]},
            {"Model": "Persistence (last observed value)", "MAE": metrics["baseline_mae"], "RMSE": metrics["baseline_rmse"], "R²": metrics["baseline_r2"]},
        ]
        display_frame(pd.DataFrame(baseline_table), "Chronological forecast metrics compared with a persistence baseline")
        st.subheader("Largest model feature importances")
        display_frame(result["importance"].head(10), "Random Forest feature importances for the selected forecast target")
        st.caption(result["evaluation_note"])
