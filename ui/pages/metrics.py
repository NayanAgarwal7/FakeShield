import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.models.model_registry import artifacts_exist, load_metrics, load_model_card
from ui.components import divider, page_header, stat_card


def render():
    page_header(
        "📈", "Model Metrics",
        "How every candidate model performed on an identical held-out test split.",
    )

    if not artifacts_exist():
        st.error("No trained model found. Run `python scripts/train_model.py` first.")
        return

    metrics = load_metrics()
    card = load_model_card()
    candidates = metrics["candidates"]
    best_name = metrics["selected_model"]
    best = candidates[best_name]
    training_summary = card.get("training_summary") or {}

    st.markdown(f"**Selected model:** `{best_name}` &nbsp;·&nbsp; highest F1 score across all candidates")

    cols = st.columns(5)
    for col, (label, value) in zip(cols, [
        ("Accuracy", best["accuracy"]), ("Precision", best["precision"]),
        ("Recall", best["recall"]), ("F1 Score", best["f1_score"]), ("ROC-AUC", best["roc_auc"]),
    ]):
        with col:
            stat_card(f"{value * 100:.1f}%", label)

    if training_summary:
        divider()
        st.markdown("**Training summary**")
        cols = st.columns(4)
        with cols[0]:
            stat_card(f"{training_summary['total_articles']:,}", "Total Articles")
        with cols[1]:
            stat_card(f"{training_summary['train_articles']:,} / {training_summary['test_articles']:,}", "Train / Test Split")
        with cols[2]:
            stat_card(f"{training_summary['vocabulary_size']:,}", "TF-IDF Vocabulary")
        with cols[3]:
            stat_card(f"{training_summary['test_size_ratio'] * 100:.0f}%", "Held Out For Testing")

    divider()
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("**Confusion matrix**")
        cm = best["confusion_matrix"]
        labels = card["classes"]
        fig = px.imshow(
            cm, text_auto=True, x=labels, y=labels,
            color_continuous_scale="Purples",
            labels=dict(x="Predicted", y="Actual", color="Count"),
        )
        fig.update_layout(height=340, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")

    with col2:
        st.markdown("**ROC curve**")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=best["roc_curve"]["fpr"], y=best["roc_curve"]["tpr"],
            mode="lines", name=best_name, line=dict(color="#4338ca", width=3),
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
            line=dict(color="gray", dash="dash"),
        ))
        fig.update_layout(
            xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
            height=340, margin=dict(t=10, b=10), legend=dict(orientation="h", y=-0.25),
        )
        st.plotly_chart(fig, width="stretch")

    divider()
    st.markdown("**All candidate models**")
    rows = [
        {
            "Model": name.replace("_", " ").title(),
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1 Score": m["f1_score"],
            "ROC-AUC": m["roc_auc"],
            "Selected": "⭐" if name == best_name else "",
        }
        for name, m in candidates.items()
    ]
    comparison_df = pd.DataFrame(rows).sort_values("F1 Score", ascending=False)
    st.dataframe(comparison_df, width="stretch", hide_index=True)

    fig = px.bar(
        comparison_df, x="Model", y=["Accuracy", "Precision", "Recall", "F1 Score"],
        barmode="group", color_discrete_sequence=px.colors.qualitative.Bold,
    )
    fig.update_layout(height=380, margin=dict(t=10, b=10), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
