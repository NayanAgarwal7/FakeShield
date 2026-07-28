"""
Offline training entry point.

    python scripts/train_model.py

Builds the processed dataset (downloading + cleaning + balancing raw
sources if needed), trains every candidate model on identical TF-IDF
features, evaluates all of them on the same held-out split, and saves
only the best-performing model to models/. The Streamlit app never
trains anything at runtime -- it just loads whatever this script produced.
"""
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import settings
from src.data.dataset_builder import build_processed_dataset
from src.models import evaluate as evaluate_mod
from src.models import train as train_mod
from src.models.model_registry import save_artifacts
from src.preprocessing.feature_engineering import build_vectorizer


def main():
    start = time.time()

    print("=" * 70)
    print("STEP 1/5  Building processed dataset")
    print("=" * 70)
    dataset = build_processed_dataset(balance=True)

    print("\n" + "=" * 70)
    print("STEP 2/5  Splitting + vectorizing")
    print("=" * 70)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(dataset["label"])  # FAKE -> 0, REAL -> 1
    print(f"Label mapping: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")

    x_train_text, x_test_text, y_train, y_test = train_test_split(
        dataset["clean_text"],
        y,
        test_size=settings.TEST_SIZE,
        random_state=settings.RANDOM_STATE,
        stratify=y,
    )

    vectorizer = build_vectorizer()
    x_train = vectorizer.fit_transform(x_train_text)
    x_test = vectorizer.transform(x_test_text)
    print(f"Vocabulary size: {len(vectorizer.get_feature_names_out())}")

    print("\n" + "=" * 70)
    print("STEP 3/5  Training candidate models")
    print("=" * 70)
    fitted_models = train_mod.train_all(x_train, y_train)

    print("\n" + "=" * 70)
    print("STEP 4/5  Evaluating candidates")
    print("=" * 70)
    results = evaluate_mod.evaluate_all(fitted_models, x_test, y_test)
    for name, metrics in results.items():
        print(
            f"{name:22s} acc={metrics['accuracy']:.4f}  "
            f"precision={metrics['precision']:.4f}  recall={metrics['recall']:.4f}  "
            f"f1={metrics['f1_score']:.4f}  roc_auc={metrics['roc_auc']:.4f}"
        )

    best_name = evaluate_mod.select_best_model(results)
    best_model = fitted_models[best_name]
    print(f"\nBest model: {best_name} (f1={results[best_name]['f1_score']})")

    print("\n" + "=" * 70)
    print("STEP 5/5  Saving artifacts")
    print("=" * 70)
    all_metrics = {"selected_model": best_name, "candidates": results}
    training_summary = {
        "total_articles": int(len(dataset)),
        "train_articles": int(len(x_train_text)),
        "test_articles": int(len(x_test_text)),
        "vocabulary_size": int(len(vectorizer.get_feature_names_out())),
        "test_size_ratio": settings.TEST_SIZE,
    }
    save_artifacts(best_model, vectorizer, label_encoder, all_metrics, best_name, training_summary)
    print(f"Saved model      -> {settings.BEST_MODEL_PATH}")
    print(f"Saved vectorizer -> {settings.VECTORIZER_PATH}")
    print(f"Saved metrics    -> {settings.METRICS_PATH}")

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
