"""
Small render functions shared across pages so no page hand-rolls HTML
twice. render_prediction_result() in particular is used by both the
Analyze Text and Analyze URL pages -- previously each page duplicated the
whole verdict/stats/explanation block with slightly different copy, which
made the two pages drift out of sync.
"""
import streamlit as st

from config.settings import APP_TAGLINE, APP_TITLE


def hero(title: str | None = None, subtitle: str | None = None, badges: list[str] | None = None) -> None:
    title = title or APP_TITLE
    subtitle = subtitle or APP_TAGLINE
    badges = badges or []
    badge_html = "".join(f'<span class="fs-badge">{b}</span>' for b in badges)
    st.markdown(
        f"""
        <div class="fs-hero fs-fade-in">
            <div class="fs-hero-title">{title}</div>
            <div class="fs-hero-sub">{subtitle}</div>
            <div class="fs-badge-row">{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(icon: str, title: str, subtitle: str) -> None:
    """Consistent header used by every page except Home (which has the hero)."""
    st.markdown(
        f"""
        <div class="fs-page-header fs-fade-in">
            <div class="fs-kicker">FakeShield</div>
            <div class="fs-page-title">{icon} {title}</div>
            <div class="fs-page-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def feature_card(icon: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="fs-card fs-fade-in">
            <div class="fs-icon-badge">{icon}</div>
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def stat_card(value, label: str) -> None:
    st.markdown(
        f"""
        <div class="fs-stat-card fs-fade-in">
            <div class="fs-stat-value">{value}</div>
            <div class="fs-stat-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def word_pills(words: list[tuple[str, float]], kind: str) -> None:
    css_class = {"pos": "pos", "neg": "neg", "neutral": "neutral"}[kind]
    html = "".join(f'<span class="fs-pill {css_class}">{w} ({s:+.2f})</span>' for w, s in words)
    st.markdown(html or "<i>None found</i>", unsafe_allow_html=True)


def divider() -> None:
    st.markdown('<hr class="fs-divider">', unsafe_allow_html=True)


def _verdict_panel(prediction: str, confidence: float, confidence_kind: str) -> None:
    is_real = prediction == "REAL"
    css_class = "real" if is_real else "fake"
    icon = "✅" if is_real else "🚫"
    caption = "Calibrated probability" if confidence_kind == "calibrated" else "Approximated from decision margin"

    st.markdown(
        f"""
        <div class="fs-verdict-panel fs-fade-in">
            <div class="fs-verdict-left">
                <div class="fs-verdict-icon {css_class}">{icon}</div>
                <div>
                    <div class="fs-verdict-label {css_class}">Predicted {prediction}</div>
                    <div class="fs-verdict-caption">{caption}</div>
                </div>
            </div>
            <div class="fs-verdict-right">
                <div class="fs-meter-row"><span>Confidence</span><span>{confidence * 100:.1f}%</span></div>
                <div class="fs-meter"><div class="fs-meter-fill {css_class}" style="width:{confidence * 100:.1f}%"></div></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_result(result: dict, extra_stat: tuple[str, str] | None = None) -> None:
    """
    Renders the full result panel shared by Analyze Text and Analyze URL:
    verdict card with confidence meter, quick stats row, and the
    word-level explanation. `extra_stat` lets Analyze URL swap in the
    article source where Analyze Text shows sentence count.
    """
    stats = result["stats"]
    explanation = result["explanation"]

    _verdict_panel(result["prediction"], result["confidence"], result["confidence_kind"])

    st.write("")
    cols = st.columns(4)
    with cols[0]:
        stat_card(stats["word_count"], "Words")
    with cols[1]:
        stat_card(f"{stats['reading_time_minutes']:g} min", "Reading Time")
    with cols[2]:
        if extra_stat:
            stat_card(*extra_stat)
        else:
            stat_card(stats["sentence_count"], "Sentences")
    with cols[3]:
        stat_card(f"{result['confidence'] * 100:.1f}%", "Confidence")

    divider()
    st.markdown("#### Why this prediction?")

    if explanation["explanation_kind"] == "signed":
        st.caption("Words are colored by which class they pushed the prediction toward.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Leaning REAL**")
            word_pills(explanation["positive_words"], "pos")
        with c2:
            st.markdown("**Leaning FAKE**")
            word_pills([(w, abs(s)) for w, s in explanation["negative_words"]], "neg")
    else:
        st.caption(
            f"{explanation['model_type']} doesn't expose per-class signed coefficients, "
            "so these are the overall most influential words for this prediction."
        )
        word_pills(explanation["top_words"], "neutral")

    with st.expander("Show cleaned text used by the model"):
        st.code(result["cleaned_text_preview"] + " ...", language=None)
