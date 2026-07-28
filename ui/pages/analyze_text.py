import streamlit as st

from src.models.model_registry import artifacts_exist
from src.utils.inference import analyze_article
from ui.components import divider, page_header, render_prediction_result

_SAMPLE_ARTICLE = (
    "Local Health Officials Report Steady Decline in Seasonal Flu Cases",
    "Health officials in several districts said flu cases have dropped for the third "
    "consecutive week, attributing the trend to widespread vaccination drives and "
    "seasonal weather changes. Hospitals reported fewer admissions related to "
    "respiratory illness compared to the same period last year, and doctors urged "
    "residents to continue basic precautions during the remaining winter months.",
)


def render():
    page_header(
        "📝", "Analyze Text",
        "Paste an article's headline and body to get a REAL / FAKE verdict, a confidence "
        "score, and a word-level explanation of why the model decided what it decided.",
    )

    if not artifacts_exist():
        st.error("No trained model found. Run `python scripts/train_model.py` first.")
        return

    st.session_state.setdefault("analyze_text_title", "")
    st.session_state.setdefault("analyze_text_body", "")
    # The last result is kept in session_state (not just a local variable) so it
    # survives reruns triggered by unrelated widgets, like toggling dark mode.
    st.session_state.setdefault("analyze_text_last_result", None)

    with st.form("analyze_text_form"):
        title = st.text_input("Headline (optional)", value=st.session_state.analyze_text_title)
        body = st.text_area("Article text", value=st.session_state.analyze_text_body, height=220)
        char_count = len(body)
        st.caption(f"{char_count:,} characters")
        col1, col2 = st.columns([1, 1])
        submitted = col1.form_submit_button("🔍 Analyze", width="stretch")
        load_sample = col2.form_submit_button("Try a sample article", width="stretch")

    if load_sample:
        st.session_state.analyze_text_title, st.session_state.analyze_text_body = _SAMPLE_ARTICLE
        st.session_state.analyze_text_last_result = None
        st.rerun()

    if submitted:
        st.session_state.analyze_text_title, st.session_state.analyze_text_body = title, body

        if not body.strip():
            st.warning("Paste some article text first.")
            return

        with st.spinner("Analyzing article..."):
            try:
                result = analyze_article(title, body)
            except ValueError as exc:
                st.warning(str(exc))
                return

        st.session_state.analyze_text_last_result = result
        st.session_state.setdefault("prediction_history", []).insert(0, {
            "title": title or "(untitled)",
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "source": "text",
        })

    last_result = st.session_state.analyze_text_last_result
    if last_result:
        divider()
        render_prediction_result(last_result)
