"""
Central configuration for FakeShield.

Keeping every path and tunable constant in one place means the training
scripts and the Streamlit app never disagree about where things live.
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# --- directories -----------------------------------------------------------
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

for d in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, ARTIFACTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- dataset sources ---------------------------------------------------------
# Each entry describes a public CSV that dataset_builder.py knows how to
# normalize into the common schema (title, text, label). Adding a new
# dataset later is just adding another entry here plus a loader function
# in src/data/loader.py -- no other code needs to change.
DATASET_SOURCES = {
    "fake_or_real_news": {
        "url": "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv",
        "filename": "fake_or_real_news.csv",
        "kind": "single_csv",
    },
}

# --- feature engineering -----------------------------------------------------
TFIDF_MAX_FEATURES = 20000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_MAX_DF = 0.9

RANDOM_STATE = 42
TEST_SIZE = 0.2

# --- artifact file names ------------------------------------------------------
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
MODEL_CARD_PATH = ARTIFACTS_DIR / "model_card.json"
PROCESSED_DATASET_PATH = DATA_PROCESSED_DIR / "clean_dataset.csv"

APP_TITLE = "FakeShield"
APP_TAGLINE = "AI-Powered Fake News Detection & Explainability Platform"
