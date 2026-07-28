import streamlit as st

from src.models.model_registry import artifacts_exist
from src.scraping.article_extractor import ArticleExtractionError, extract_article
from src.utils.inference import analyze_article
from ui.components import divider, page_header, render_prediction_result


def render():
    page_header(
        "🔗", "Analyze URL",
        "Paste a news article link and FakeShield will download, extract, clean, "
        "and classify it automatically.",
    )

    if not artifacts_exist():
        st.error("No trained model found. Run `python scripts/train_model.py` first.")
        return

    st.session_state.setdefault("analyze_url_last_article", None)
    st.session_state.setdefault("analyze_url_last_result", None)

    url = st.text_input("Article URL", placeholder="https://example.com/news/some-article")
    analyze_clicked = st.button("🔍 Fetch & Analyze")

    if analyze_clicked:
        if not url.strip():
            st.warning("Paste a URL first.")
        else:
            with st.spinner("Fetching and extracting article..."):
                try:
                    article = extract_article(url.strip())
                except ArticleExtractionError as exc:
                    st.error(f"Couldn't extract this article: {exc}")
                    article = None
                except Exception as exc:  # noqa: BLE001 - surface any scraping failure to the user
                    st.error(f"Something went wrong while fetching this page: {exc}")
                    article = None

            if article:
                with st.spinner("Analyzing article..."):
                    try:
                        result = analyze_article(article["title"], article["text"])
                    except ValueError as exc:
                        st.warning(str(exc))
                        result = None

                if result:
                    st.session_state.analyze_url_last_article = article
                    st.session_state.analyze_url_last_result = result
                    st.session_state.setdefault("prediction_history", []).insert(0, {
                        "title": article["title"] or article["source"],
                        "prediction": result["prediction"],
                        "confidence": result["confidence"],
                        "source": f"url ({article['source']})",
                    })

    article = st.session_state.analyze_url_last_article
    result = st.session_state.analyze_url_last_result

    if article:
        st.success(f"Extracted article from **{article['source']}**")
        with st.expander("Show extracted title & text"):
            st.markdown(f"**Title:** {article['title'] or '(no title found)'}")
            preview = article["text"][:2000]
            st.write(preview + ("..." if len(article["text"]) > 2000 else ""))

    if result:
        divider()
        render_prediction_result(result, extra_stat=("Source", article["source"]))
