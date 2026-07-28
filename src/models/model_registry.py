"""
Everything about persisting and re-loading trained artifacts lives here so
the Streamlit app and the training script agree on the exact file layout:
one vectorizer, one label encoder, one model -- never more than that on
disk, since only the best-performing model is kept.
"""
import json
from functools import lru_cache

import joblib

from config import settings


def save_artifacts(
    model, vectorizer, label_encoder, metrics: dict, model_name: str, training_summary: dict = None
) -> None:
    joblib.dump(model, settings.BEST_MODEL_PATH)
    joblib.dump(vectorizer, settings.VECTORIZER_PATH)
    joblib.dump(label_encoder, settings.LABEL_ENCODER_PATH)

    settings.METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    model_card = {
        "selected_model": model_name,
        "classes": label_encoder.classes_.tolist(),
        "tfidf_max_features": settings.TFIDF_MAX_FEATURES,
        "tfidf_ngram_range": list(settings.TFIDF_NGRAM_RANGE),
        "training_summary": training_summary or {},
    }
    settings.MODEL_CARD_PATH.write_text(json.dumps(model_card, indent=2))


@lru_cache(maxsize=1)
def load_artifacts():
    """Cached so the Streamlit app only touches disk once per process."""
    model = joblib.load(settings.BEST_MODEL_PATH)
    vectorizer = joblib.load(settings.VECTORIZER_PATH)
    label_encoder = joblib.load(settings.LABEL_ENCODER_PATH)
    return model, vectorizer, label_encoder


def load_metrics() -> dict:
    return json.loads(settings.METRICS_PATH.read_text())


def load_model_card() -> dict:
    return json.loads(settings.MODEL_CARD_PATH.read_text())


def artifacts_exist() -> bool:
    return (
        settings.BEST_MODEL_PATH.exists()
        and settings.VECTORIZER_PATH.exists()
        and settings.LABEL_ENCODER_PATH.exists()
    )
