import streamlit as st

from config.settings import APP_TAGLINE, APP_TITLE
from ui.pages import about, analyze_text, analyze_url, history, home, insights, metrics
from ui.theme import inject_theme

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

inject_theme(st.session_state.dark_mode)

PAGES = {
    "🏠 Home": home,
    "📝 Analyze Text": analyze_text,
    "🔗 Analyze URL": analyze_url,
    "🕘 Prediction History": history,
    "📊 Dataset Insights": insights,
    "📈 Model Metrics": metrics,
    "ℹ️ About": about,
}

with st.sidebar:
    st.markdown(f"### 🛡️ {APP_TITLE}")
    st.caption(APP_TAGLINE)
    st.write("")

    selection = st.radio("Navigate", list(PAGES.keys()), label_visibility="collapsed")

    st.write("")
    st.session_state.dark_mode = st.toggle("🌙 Dark mode", value=st.session_state.dark_mode)

    st.write("")
    st.markdown("---")
    st.caption("Built with classical ML · scikit-learn · Streamlit")

PAGES[selection].render()
