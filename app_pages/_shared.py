"""Small display helpers shared by AirWatch pages."""

import pandas as pd
import streamlit as st


def bundle() -> dict:
    return st.session_state["airwatch_bundle"]


def chart_theme() -> str:
    return "plotly_dark" if st.context.theme.type == "dark" else "plotly_white"


def display_frame(frame: pd.DataFrame, alt: str, **kwargs) -> None:
    st.dataframe(frame, hide_index=True, width="stretch", alt=alt, **kwargs)

