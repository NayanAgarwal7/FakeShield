import pandas as pd
import streamlit as st

from ui.components import divider, page_header

_ROW_COLORS = {"REAL": "background-color: rgba(15,157,88,0.12)", "FAKE": "background-color: rgba(217,48,37,0.12)"}


def _highlight_prediction(row: pd.Series) -> list[str]:
    color = _ROW_COLORS.get(row["Prediction"], "")
    return [color] * len(row)


def render():
    page_header(
        "🕘", "Prediction History",
        "Everything analyzed during this session. History clears when the app restarts or you clear it below.",
    )

    history = st.session_state.get("prediction_history", [])

    if not history:
        st.info("No predictions yet — head to **Analyze Text** or **Analyze URL** to get started.")
        return

    real_count = sum(1 for h in history if h["prediction"] == "REAL")
    fake_count = sum(1 for h in history if h["prediction"] == "FAKE")

    cols = st.columns(3)
    cols[0].metric("Total Analyzed", len(history))
    cols[1].metric("Predicted Real", real_count)
    cols[2].metric("Predicted Fake", fake_count)

    divider()

    df = pd.DataFrame(history).rename(columns={
        "title": "Title", "prediction": "Prediction", "confidence": "Confidence", "source": "Source",
    })
    df["Confidence"] = (df["Confidence"] * 100).round(1).astype(str) + "%"

    st.dataframe(
        df.style.apply(_highlight_prediction, axis=1),
        width="stretch",
        hide_index=True,
    )

    if st.button("🗑️ Clear History"):
        st.session_state.prediction_history = []
        st.rerun()
