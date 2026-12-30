"""Cached data preparation shared by the Streamlit pages."""

import streamlit as st

from src.analytics import analyze_dataset, forecast_series, read_dataset


@st.cache_data(show_spinner="Preparing quality checks and anomaly analysis…", max_entries=3)
def cached_analysis(data: bytes) -> dict:
    return analyze_dataset(read_dataset(data))


@st.cache_data(show_spinner="Evaluating the forecast chronologically…", max_entries=9)
def cached_forecast(data: bytes, target: str, horizon: int) -> dict:
    bundle = cached_analysis(data)
    return forecast_series(bundle["data"], target, horizon)

