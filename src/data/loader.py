"""
Handles fetching raw datasets and reading them off disk. Network access is
isolated to `download_dataset` so the rest of the pipeline can be re-run
offline once the CSVs are cached in data/raw/.
"""
import pandas as pd
import requests

from config import settings


def download_dataset(name: str, force: bool = False) -> str:
    """Download a configured dataset into data/raw/ if it isn't there yet."""
    source = settings.DATASET_SOURCES[name]
    destination = settings.DATA_RAW_DIR / source["filename"]

    if destination.exists() and not force:
        return str(destination)

    response = requests.get(source["url"], timeout=60)
    response.raise_for_status()
    destination.write_bytes(response.content)
    return str(destination)


def load_fake_or_real_news() -> pd.DataFrame:
    """
    Loads the fake_or_real_news CSV and normalizes it to the common schema:
    columns = [title, text, label] where label is one of {FAKE, REAL}.
    """
    path = download_dataset("fake_or_real_news")
    df = pd.read_csv(path)

    # The source file ships with an unnamed index column plus title/text/label.
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})
    df = df[["title", "text", "label"]].copy()
    df["label"] = df["label"].str.upper().str.strip()
    df = df[df["label"].isin(["FAKE", "REAL"])]
    return df.reset_index(drop=True)


# Registry mapping a dataset name to the function that loads + normalizes it.
# combine_datasets() in dataset_builder.py iterates over this, so adding a
# second or third dataset later is a two-line change: one entry here, one
# entry in settings.DATASET_SOURCES.
DATASET_LOADERS = {
    "fake_or_real_news": load_fake_or_real_news,
}
