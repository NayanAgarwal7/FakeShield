"""
Scores each fitted model on a held-out test split and reports the metrics
a fake-news classifier is actually judged on: accuracy is easy to game
with an imbalanced set, so precision/recall/F1 and the confusion matrix
matter just as much.
"""
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _decision_scores(model, x_test):
    """
    Returns a probability-like score for the positive class regardless of
    whether the model exposes predict_proba (NB, LR, RF) or only
    decision_function (LinearSVC, PassiveAggressive).
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x_test)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x_test)
        # min-max normalize decision_function output into a [0, 1] range so
        # it can be plotted on the same axis as predict_proba-based curves.
        return (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    raise AttributeError(f"{type(model).__name__} exposes neither predict_proba nor decision_function")


def evaluate_model(model, x_test, y_test, positive_label: int = 1) -> dict:
    predictions = model.predict(x_test)
    scores = _decision_scores(model, x_test)

    fpr, tpr, _ = roc_curve(y_test, scores, pos_label=positive_label)

    return {
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "precision": round(precision_score(y_test, predictions, pos_label=positive_label), 4),
        "recall": round(recall_score(y_test, predictions, pos_label=positive_label), 4),
        "f1_score": round(f1_score(y_test, predictions, pos_label=positive_label), 4),
        "roc_auc": round(roc_auc_score(y_test, scores), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }


def evaluate_all(models: dict, x_test, y_test) -> dict:
    return {name: evaluate_model(model, x_test, y_test) for name, model in models.items()}


def select_best_model(results: dict, metric: str = "f1_score") -> str:
    return max(results, key=lambda name: results[name][metric])
