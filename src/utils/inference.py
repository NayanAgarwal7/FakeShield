"""
The single function the UI calls to go from raw article text to a full
prediction result. Centralizing this means "Analyze Text" and "Analyze
URL" can't accidentally drift into cleaning or scoring text differently.
"""
import math

from src.explainability.explainer import explain_prediction
from src.models.model_registry import load_artifacts
from src.preprocessing.text_cleaner import basic_stats, clean_text


def _class_probabilities(model, vector, label_encoder) -> tuple[dict, str]:
    """
    Returns ({label: probability}, kind) where kind is "calibrated" for
    models with real predict_proba output (Logistic Regression, Multinomial
    NB, Random Forest) or "approximated" for margin-based models (Linear
    SVM, Passive Aggressive) that have no notion of probability at all.
    The UI uses `kind` to label the confidence honestly instead of
    presenting a squashed decision margin as if it were a calibrated
    probability.
    """
    classes = label_encoder.classes_

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vector)[0]
        return {cls: float(p) for cls, p in zip(classes, probs)}, "calibrated"

    if hasattr(model, "decision_function"):
        # Squash the raw margin through a logistic function so it lands in
        # (0, 1) for display purposes. This is NOT a calibrated probability
        # -- it's a monotonic transform of "how far over the decision
        # boundary" the article landed -- so it's always labeled as such.
        margin = float(model.decision_function(vector)[0])
        positive_prob = 1 / (1 + math.exp(-margin))
        # classes_[1] is the positive class the model was trained against.
        probs = {classes[1]: positive_prob, classes[0]: 1 - positive_prob}
        return probs, "approximated"

    # Fallback for any model exposing neither interface.
    return {cls: 0.5 for cls in classes}, "approximated"


def analyze_article(raw_title: str, raw_body: str) -> dict:
    model, vectorizer, label_encoder = load_artifacts()

    combined_raw = f"{raw_title or ''} {raw_body or ''}".strip()
    cleaned = clean_text(combined_raw)

    if not cleaned:
        raise ValueError("There isn't enough readable text in this article to analyze.")

    vector = vectorizer.transform([cleaned])
    prediction_encoded = model.predict(vector)[0]
    prediction_label = label_encoder.inverse_transform([prediction_encoded])[0]
    probabilities, confidence_kind = _class_probabilities(model, vector, label_encoder)
    confidence = probabilities[prediction_label]
    explanation = explain_prediction(model, vectorizer, vector)

    return {
        "prediction": prediction_label,
        "confidence": round(confidence, 4),
        "confidence_kind": confidence_kind,
        "probabilities": {k: round(v, 4) for k, v in probabilities.items()},
        "explanation": explanation,
        "stats": basic_stats(raw_body or ""),
        "cleaned_text_preview": cleaned[:400],
    }
