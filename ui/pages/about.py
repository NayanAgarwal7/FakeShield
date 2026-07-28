import streamlit as st

from ui.components import divider, page_header

_TECH_STACK = [
    "Python 3.11", "Streamlit", "scikit-learn", "Pandas", "NumPy",
    "NLTK", "Plotly", "Matplotlib", "WordCloud", "newspaper3k", "BeautifulSoup4",
]


def render():
    page_header("ℹ️", "About FakeShield", "What this project is, how it works, and where it falls short.")

    st.markdown(
        """
        **FakeShield** is a fake news detection platform built entirely on classical
        machine learning — no LLMs, no cloud inference, no external APIs at prediction
        time. Everything runs locally once the model is trained.

        #### Why classical ML instead of an LLM
        A TF-IDF + linear model pipeline is small, fast, fully inspectable, and cheap
        to retrain on new data. It also makes explainability straightforward: every
        prediction can be traced back to specific words with specific weights, instead
        of relying on an opaque, hard-to-audit black box.
        """
    )

    divider()
    st.markdown("#### Pipeline")
    steps = [
        ("1. Collect & clean", "Public fake/real news datasets are merged, deduplicated, and balanced."),
        ("2. Engineer features", "Articles are lemmatized and converted into TF-IDF unigram/bigram vectors."),
        ("3. Train & compare", "Five classical models are trained on identical features and scored on the same split."),
        ("4. Select the best", "Only the top performer by F1 score is saved and shipped with the app."),
        ("5. Explain every prediction", "The app surfaces the exact words that drove a verdict, not just the verdict."),
    ]
    for title, desc in steps:
        st.markdown(f"**{title}** — {desc}")

    divider()
    st.markdown("#### Tech stack")
    badge_html = "".join(f'<span class="fs-pill neutral">{lib}</span>' for lib in _TECH_STACK)
    st.markdown(badge_html, unsafe_allow_html=True)
    st.caption("No TensorFlow, PyTorch, LangChain, or LLM/cloud APIs anywhere in this project.")

    divider()
    st.markdown("#### Dataset & generalization")
    st.markdown(
        """
        Articles are pulled from public real/fake news datasets, deduplicated,
        cleaned (HTML/URL/boilerplate stripped, lemmatized, stopwords removed), and
        balanced so neither class dominates training. The cleaning and feature
        pipeline are designed to generalize across regions rather than hardcoding
        rules for any single country's news style — new datasets (including
        India-focused ones) can be added by registering them in
        `config/settings.py` and `src/data/loader.py` without touching the rest of
        the pipeline.
        """
    )

    divider()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Limitations")
        st.markdown(
            """
            - Judges *writing style and word choice*, not real-world fact-checking —
              a well-written fabrication can slip through, and a clumsily-written
              true story can be flagged.
            - Quality depends on how representative the training data is; regions
              or topics underrepresented in training are classified less reliably.
            - A media-literacy and explainability tool, not a standalone arbiter of truth.
            """
        )
    with col2:
        st.markdown("#### Future work")
        st.markdown(
            """
            - Curated Indian-language and Indian-English news datasets.
            - LIME/SHAP explanations alongside the current coefficient-based approach.
            - A feedback loop so user-flagged misclassifications inform retraining.
            - Persistent (cross-session) prediction history.
            """
        )
