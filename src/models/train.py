"""
Trains every candidate model on the same TF-IDF features and hands back a
dict of {model_name: fitted_estimator} so evaluate.py can score them all
under identical conditions. Adding a new candidate model is a one-line
addition to CANDIDATE_MODELS.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from config import settings

CANDIDATE_MODELS = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, random_state=settings.RANDOM_STATE
    ),
    "linear_svm": LinearSVC(random_state=settings.RANDOM_STATE),
    "passive_aggressive": PassiveAggressiveClassifier(
        max_iter=1000, random_state=settings.RANDOM_STATE
    ),
    "multinomial_nb": MultinomialNB(),
    "random_forest": RandomForestClassifier(
        n_estimators=200, max_depth=None, n_jobs=-1, random_state=settings.RANDOM_STATE
    ),
}


def train_all(x_train, y_train) -> dict:
    fitted = {}
    for name, estimator in CANDIDATE_MODELS.items():
        print(f"[train] fitting {name} ...")
        estimator.fit(x_train, y_train)
        fitted[name] = estimator
    return fitted
