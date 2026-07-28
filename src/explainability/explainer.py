"""
Model-agnostic-ish explainability. Linear models (Logistic Regression,
Linear SVM, Passive Aggressive) expose per-feature coefficients, which is
the cleanest and fastest way to say "these words pushed the prediction
toward FAKE / REAL". For Multinomial NB we use log-probability
differences between classes, which serves the same purpose. Random
Forest falls back to global feature_importances_ since it has no signed,
per-class coefficients -- the UI clearly labels which kind of explanation
is being shown.
"""
from src.preprocessing.feature_engineering import top_features_for_document

LINEAR_MODELS = ("LogisticRegression", "LinearSVC", "PassiveAggressiveClassifier")


def _linear_word_scores(model, vectorizer, feature_indices):
    coefs = model.coef_[0]
    return {idx: coefs[idx] for idx in feature_indices}


def _naive_bayes_word_scores(model, feature_indices):
    # feature_log_prob_ has shape (n_classes, n_features); the difference
    # between class 1 and class 0 log-probabilities tells us which class a
    # word leans toward, in the same spirit as a linear coefficient.
    log_prob_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    return {idx: log_prob_diff[idx] for idx in feature_indices}


def explain_prediction(model, vectorizer, doc_vector, top_n: int = 12) -> dict:
    model_type = type(model).__name__
    present_words = top_features_for_document(vectorizer, doc_vector, top_n=200)
    feature_names = vectorizer.get_feature_names_out()
    name_to_index = {name: i for i, name in enumerate(feature_names)}
    indices = [name_to_index[word] for word, _ in present_words]

    if model_type in LINEAR_MODELS:
        scores = _linear_word_scores(model, vectorizer, indices)
        explanation_kind = "signed"
    elif model_type == "MultinomialNB":
        scores = _naive_bayes_word_scores(model, indices)
        explanation_kind = "signed"
    else:
        importances = model.feature_importances_
        scores = {idx: importances[idx] for idx in indices}
        explanation_kind = "magnitude_only"

    ranked = sorted(
        ((feature_names[idx], scores[idx]) for idx in indices),
        key=lambda pair: abs(pair[1]),
        reverse=True,
    )[:top_n]

    if explanation_kind == "signed":
        positive = [(w, s) for w, s in ranked if s > 0]
        negative = [(w, s) for w, s in ranked if s <= 0]
    else:
        positive, negative = ranked, []

    return {
        "model_type": model_type,
        "explanation_kind": explanation_kind,
        "top_words": ranked,
        "positive_words": positive,
        "negative_words": negative,
    }
