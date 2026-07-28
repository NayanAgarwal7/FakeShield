from collections import Counter

import matplotlib.pyplot as plt
import plotly.express as px
import streamlit as st
from wordcloud import WordCloud

from src.utils.io_utils import load_processed_dataset
from ui.components import divider, page_header, stat_card


@st.cache_data(show_spinner=False)
def _get_dataset():
    return load_processed_dataset()


@st.cache_data(show_spinner=False)
def _word_frequencies(text_series, top_n=25):
    counter = Counter()
    for doc in text_series:
        counter.update(str(doc).split())
    return counter.most_common(top_n)


@st.cache_data(show_spinner=False)
def _wordcloud_image(text: str):
    wc = WordCloud(width=900, height=450, background_color=None, mode="RGBA", colormap="viridis")
    wc.generate(text)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.patch.set_alpha(0)
    return fig


def render():
    page_header(
        "📊", "Dataset Insights",
        "A look at the data the model was trained on — class balance, vocabulary, and article length.",
    )

    try:
        df = _get_dataset()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    df["word_count"] = df["combined_raw"].str.split().str.len()

    cols = st.columns(4)
    with cols[0]:
        stat_card(f"{len(df):,}", "Total Articles")
    with cols[1]:
        stat_card(f"{(df['label'] == 'REAL').sum():,}", "Real Articles")
    with cols[2]:
        stat_card(f"{(df['label'] == 'FAKE').sum():,}", "Fake Articles")
    with cols[3]:
        stat_card(f"{int(df['word_count'].mean())}", "Avg Words / Article")

    divider()
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("**Class distribution**")
        counts = df["label"].value_counts().reset_index()
        counts.columns = ["label", "count"]
        fig = px.pie(
            counts, names="label", values="count", hole=0.6,
            color="label", color_discrete_map={"REAL": "#0f9d58", "FAKE": "#d93025"},
        )
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320, showlegend=True)
        st.plotly_chart(fig, width="stretch")

    with col2:
        st.markdown("**Article length distribution (words)**")
        fig = px.histogram(
            df, x="word_count", color="label", nbins=40, barmode="overlay",
            color_discrete_map={"REAL": "#0f9d58", "FAKE": "#d93025"}, opacity=0.65,
        )
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=320)
        st.plotly_chart(fig, width="stretch")

    divider()
    st.markdown("**Most common words per class**")
    st.caption("Frequencies are computed on cleaned, lemmatized text — stopwords and punctuation already removed.")
    tab_real, tab_fake = st.tabs(["REAL", "FAKE"])

    with tab_real:
        real_text = df.loc[df["label"] == "REAL", "clean_text"]
        top_words = _word_frequencies(real_text)
        fig = px.bar(
            x=[w for w, _ in top_words], y=[c for _, c in top_words],
            labels={"x": "word", "y": "count"}, color_discrete_sequence=["#0f9d58"],
        )
        fig.update_layout(height=340, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.pyplot(_wordcloud_image(" ".join(real_text.tolist())), width="stretch")

    with tab_fake:
        fake_text = df.loc[df["label"] == "FAKE", "clean_text"]
        top_words = _word_frequencies(fake_text)
        fig = px.bar(
            x=[w for w, _ in top_words], y=[c for _, c in top_words],
            labels={"x": "word", "y": "count"}, color_discrete_sequence=["#d93025"],
        )
        fig.update_layout(height=340, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.pyplot(_wordcloud_image(" ".join(fake_text.tolist())), width="stretch")
