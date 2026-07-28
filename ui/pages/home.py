import streamlit as st

from src.models.model_registry import artifacts_exist, load_metrics, load_model_card
from ui.components import divider, feature_card, hero, stat_card


def render():
    hero(
        badges=["Classical ML", "Explainable AI", "Runs Fully Offline", "International + Indian News"],
    )

    st.write("")
    cols = st.columns(4)

    if artifacts_exist():
        metrics = load_metrics()
        card = load_model_card()
        best_metrics = metrics["candidates"][metrics["selected_model"]]
        with cols[0]:
            stat_card(f"{best_metrics['accuracy'] * 100:.1f}%", "Model Accuracy")
        with cols[1]:
            stat_card(f"{best_metrics['f1_score'] * 100:.1f}%", "F1 Score")
        with cols[2]:
            stat_card(card["selected_model"].replace("_", " ").title(), "Best Model")
        with cols[3]:
            stat_card(f"{card['tfidf_max_features']:,}", "TF-IDF Features")
    else:
        st.warning(
            "No trained model found yet. Run `python scripts/train_model.py` "
            "to train and generate the model before using the analyzer pages."
        )

    st.write("")
    st.subheader("What FakeShield does")

    row1 = st.columns(3)
    with row1[0]:
        feature_card("📝", "Analyze Text", "Paste any article and get an instant Real / Fake verdict with a confidence score.")
    with row1[1]:
        feature_card("🔗", "Analyze URL", "Drop in a news link — FakeShield fetches, cleans, and classifies the article for you.")
    with row1[2]:
        feature_card("🔍", "Explainability", "See exactly which words pushed the prediction toward Real or Fake.")

    st.write("")
    row2 = st.columns(3)
    with row2[0]:
        feature_card("📊", "Dataset Insights", "Explore class balance, word clouds, and article length distributions.")
    with row2[1]:
        feature_card("📈", "Model Metrics", "Compare every candidate model on accuracy, precision, recall, F1, and ROC-AUC.")
    with row2[2]:
        feature_card("🌍", "Built to Generalize", "TF-IDF features and balanced training data — not hardcoded to one country's news.")

    divider()
    st.subheader("How it works")
    st.markdown(
        """
        1. **Collect & clean** — public fake/real news datasets are merged, deduplicated, and balanced.
        2. **Engineer features** — articles are lemmatized and converted into TF-IDF unigram/bigram vectors.
        3. **Train & compare** — five classical ML models are trained on identical features and scored on the same held-out split.
        4. **Select the best** — only the top-performing model (by F1 score) is saved and shipped with the app.
        5. **Explain every prediction** — the app surfaces the exact words that drove a verdict, not just the verdict itself.
        """
    )
