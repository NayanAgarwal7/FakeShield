"""
TF-IDF feature construction. Wrapping scikit-learn's vectorizer in a thin
class (instead of using it directly everywhere) gives us one place to
change ngram ranges or swap in a different vectorizer later without
touching the training script or the app.
"""
from sklearn.feature_extraction.text import TfidfVectorizer

from config import settings


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=settings.TFIDF_MAX_FEATURES,
        ngram_range=settings.TFIDF_NGRAM_RANGE,
        min_df=settings.TFIDF_MIN_DF,
        max_df=settings.TFIDF_MAX_DF,
        sublinear_tf=True,
    )


def top_features_for_document(vectorizer: TfidfVectorizer, doc_vector, top_n: int = 15):
    """
    Return the (word, tfidf_score) pairs that contributed most to a single
    document's vector. Used by the explainability page to show "why this
    word mattered" independent of which model made the final prediction.
    """
    feature_names = vectorizer.get_feature_names_out()
    row = doc_vector.tocoo()
    scored = sorted(zip(row.col, row.data), key=lambda pair: pair[1], reverse=True)
    return [(feature_names[col], round(float(score), 4)) for col, score in scored[:top_n]]
