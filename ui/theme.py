"""
All custom CSS lives here as plain strings rather than scattered
`st.markdown(unsafe_allow_html=True)` calls throughout every page. The
color tokens are duplicated for light/dark instead of relying on
Streamlit's own theme so the two modes never fight with each other.

Design language: one accent color, mostly-flat surfaces, a single soft
gradient reserved for the hero banner. Everything else (buttons, badges,
verdict cards) is solid so the app reads as one consistent product
instead of a gradient-per-component demo.
"""
import streamlit as st

_SHARED_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Sora:wght@600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3, .fs-hero-title, .fs-page-title { font-family: 'Sora', sans-serif; }

#MainMenu, header, footer { visibility: hidden; }
.block-container { padding-top: 2.25rem; padding-bottom: 3rem; max-width: 1160px; }

@keyframes fsFadeInUp {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}
.fs-fade-in { animation: fsFadeInUp 0.35s ease both; }

/* ---------- Hero (home page only) ---------- */
.fs-hero {
    border-radius: 20px;
    padding: 2.75rem 2.5rem;
    margin-bottom: 1.75rem;
    background: linear-gradient(120deg, var(--fs-accent-1), var(--fs-accent-2));
    color: var(--fs-hero-text);
    box-shadow: 0 16px 36px -20px rgba(0,0,0,0.4);
}
.fs-hero-title { font-size: 2.5rem; font-weight: 800; margin: 0 0 0.55rem 0; line-height: 1.12; }
.fs-hero-sub { font-size: 1.05rem; opacity: 0.9; max-width: 640px; line-height: 1.5; }
.fs-badge-row { margin-top: 1.3rem; display: flex; gap: 0.5rem; flex-wrap: wrap; }
.fs-badge {
    display: inline-block; padding: 0.32rem 0.85rem; border-radius: 999px;
    background: rgba(255,255,255,0.16); font-size: 0.78rem; font-weight: 600;
    border: 1px solid rgba(255,255,255,0.22);
}

/* ---------- Page header (every other page) ---------- */
.fs-page-header { margin-bottom: 1.5rem; }
.fs-kicker {
    font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--fs-accent-1); margin-bottom: 0.3rem;
}
.fs-page-title { font-size: 1.65rem; font-weight: 800; margin: 0 0 0.3rem 0; color: var(--fs-text); }
.fs-page-sub { font-size: 0.95rem; color: var(--fs-muted); max-width: 680px; line-height: 1.5; }

/* ---------- Cards ---------- */
.fs-card {
    background: var(--fs-card-bg); border: 1px solid var(--fs-border);
    border-radius: 16px; padding: 1.4rem 1.5rem; height: 100%;
    box-shadow: 0 4px 16px -12px rgba(0,0,0,0.2);
    transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
}
.fs-card:hover { transform: translateY(-2px); box-shadow: 0 12px 26px -14px rgba(0,0,0,0.28); border-color: var(--fs-accent-1); }
.fs-card h4 { margin: 0.5rem 0 0.35rem 0; font-size: 1.02rem; color: var(--fs-text); }
.fs-card p { margin: 0; font-size: 0.88rem; color: var(--fs-muted); line-height: 1.5; }
.fs-icon-badge {
    display: inline-flex; align-items: center; justify-content: center;
    width: 2.4rem; height: 2.4rem; border-radius: 12px; font-size: 1.2rem;
    background: var(--fs-accent-soft);
}

.fs-stat-card {
    background: var(--fs-card-bg); border: 1px solid var(--fs-border);
    border-radius: 14px; padding: 1rem 1.2rem; text-align: left;
}
.fs-stat-value { font-size: 1.55rem; font-weight: 800; font-family: 'Sora', sans-serif; color: var(--fs-text); }
.fs-stat-label { font-size: 0.76rem; color: var(--fs-muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }

/* ---------- Verdict / result panel ---------- */
.fs-verdict-panel {
    display: flex; align-items: center; justify-content: space-between; gap: 1.5rem;
    flex-wrap: wrap; border-radius: 16px; padding: 1.4rem 1.6rem;
    border: 1px solid var(--fs-border); background: var(--fs-card-bg);
}
.fs-verdict-left { display: flex; align-items: center; gap: 1rem; }
.fs-verdict-icon {
    width: 3rem; height: 3rem; border-radius: 12px; display: flex;
    align-items: center; justify-content: center; font-size: 1.5rem; flex-shrink: 0;
}
.fs-verdict-icon.real { background: var(--fs-real-soft); }
.fs-verdict-icon.fake { background: var(--fs-fake-soft); }
.fs-verdict-label { font-family: 'Sora', sans-serif; font-weight: 800; font-size: 1.35rem; }
.fs-verdict-label.real { color: var(--fs-real); }
.fs-verdict-label.fake { color: var(--fs-fake); }
.fs-verdict-caption { font-size: 0.82rem; color: var(--fs-muted); margin-top: 0.1rem; }
.fs-verdict-right { min-width: 220px; flex: 1; max-width: 320px; }

.fs-meter-row { display: flex; justify-content: space-between; font-size: 0.78rem; color: var(--fs-muted); margin-bottom: 0.3rem; font-weight: 600; }
.fs-meter { height: 10px; border-radius: 999px; background: var(--fs-border); overflow: hidden; }
.fs-meter-fill { height: 100%; border-radius: 999px; }
.fs-meter-fill.real { background: var(--fs-real); }
.fs-meter-fill.fake { background: var(--fs-fake); }

/* ---------- Pills ---------- */
.fs-pill {
    display: inline-block; padding: 0.26rem 0.7rem; border-radius: 999px;
    font-size: 0.76rem; font-weight: 700; margin: 0.15rem 0.3rem 0.15rem 0;
    border: 1px solid transparent;
}
.fs-pill.pos { background: var(--fs-real-soft); color: var(--fs-real); }
.fs-pill.neg { background: var(--fs-fake-soft); color: var(--fs-fake); }
.fs-pill.neutral { background: var(--fs-accent-soft); color: var(--fs-accent-1); }

.fs-divider { border: none; border-top: 1px solid var(--fs-border); margin: 1.5rem 0; }

/* ---------- Buttons (flat, not gradient) ---------- */
.stButton > button {
    border-radius: 10px !important; font-weight: 700 !important;
    padding: 0.5rem 1.3rem !important; border: 1px solid transparent !important;
    background: var(--fs-accent-1) !important;
    color: white !important; transition: transform 0.12s ease, box-shadow 0.12s ease, background 0.12s ease !important;
}
.stButton > button:hover { transform: translateY(-1px); background: var(--fs-accent-2) !important; box-shadow: 0 8px 18px -10px rgba(0,0,0,0.35) !important; }

section[data-testid="stSidebar"] { border-right: 1px solid var(--fs-border); }
section[data-testid="stSidebar"] label { font-size: 0.92rem; }
</style>
"""

_LIGHT_TOKENS = """
<style>
:root {
    --fs-accent-1: #4338ca; --fs-accent-2: #6d28d9; --fs-accent-soft: rgba(67,56,202,0.1);
    --fs-hero-text: #ffffff;
    --fs-card-bg: #ffffff; --fs-border: #e5e7eb; --fs-muted: #6b7280; --fs-text: #111827;
    --fs-real: #0f9d58; --fs-real-soft: rgba(15,157,88,0.12);
    --fs-fake: #d93025; --fs-fake-soft: rgba(217,48,37,0.12);
}
</style>
"""

_DARK_TOKENS = """
<style>
:root {
    --fs-accent-1: #818cf8; --fs-accent-2: #a78bfa; --fs-accent-soft: rgba(129,140,248,0.16);
    --fs-hero-text: #ffffff;
    --fs-card-bg: #171923; --fs-border: #2d3142; --fs-muted: #9aa1b1; --fs-text: #f3f4f6;
    --fs-real: #34d399; --fs-real-soft: rgba(52,211,153,0.14);
    --fs-fake: #f87171; --fs-fake-soft: rgba(248,113,113,0.14);
}
</style>
"""


def inject_theme(dark_mode: bool) -> None:
    st.markdown(_SHARED_CSS, unsafe_allow_html=True)
    st.markdown(_DARK_TOKENS if dark_mode else _LIGHT_TOKENS, unsafe_allow_html=True)
