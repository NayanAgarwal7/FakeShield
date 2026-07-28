"""
Combines every registered dataset into a single, cleaned, class-balanced
CSV that the training script consumes. This is deliberately separate from
loader.py: loader.py knows how to fetch and normalize one dataset at a
time, this file knows how to merge many of them into one training set.
"""
import pandas as pd

from config import settings
from src.data.loader import DATASET_LOADERS
from src.preprocessing.text_cleaner import clean_text


def combine_datasets() -> pd.DataFrame:
    frames = [loader_fn() for loader_fn in DATASET_LOADERS.values()]
    combined = pd.concat(frames, ignore_index=True)
    return combined


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset=["title", "text"])
    df = df.drop_duplicates(subset=["text"])
    after = len(df)
    print(f"[dataset_builder] removed {before - after} duplicate rows ({before} -> {after})")
    return df


def drop_missing(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.strip().str.len() > 20]
    after = len(df)
    print(f"[dataset_builder] dropped {before - after} rows with missing/short text")
    return df


def balance_classes(df: pd.DataFrame, random_state: int = settings.RANDOM_STATE) -> pd.DataFrame:
    """
    Downsamples the majority class so REAL and FAKE are represented evenly.
    Undersampling (rather than oversampling) keeps every training example a
    genuine article instead of a duplicated one, which matters for a
    linear/TF-IDF model that can otherwise overweight repeated phrasing.
    """
    counts = df["label"].value_counts()
    minority_count = counts.min()
    samples = [
        group.sample(n=minority_count, random_state=random_state)
        for _, group in df.groupby("label")
    ]
    balanced = pd.concat(samples, ignore_index=True)
    print(f"[dataset_builder] balanced classes to {minority_count} rows each -> {counts.to_dict()}")
    return balanced


def add_cleaned_text_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["combined_raw"] = (df["title"].fillna("") + " " + df["text"].fillna("")).str.strip()
    df["clean_text"] = df["combined_raw"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0]
    return df


def build_processed_dataset(balance: bool = True) -> pd.DataFrame:
    df = combine_datasets()
    df = drop_missing(df)
    df = deduplicate(df)
    df = add_cleaned_text_column(df)
    if balance:
        df = balance_classes(df)
    df = df.sample(frac=1, random_state=settings.RANDOM_STATE).reset_index(drop=True)
    df.to_csv(settings.PROCESSED_DATASET_PATH, index=False)
    print(f"[dataset_builder] wrote {len(df)} rows -> {settings.PROCESSED_DATASET_PATH}")
    return df
