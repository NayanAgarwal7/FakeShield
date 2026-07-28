"""
Downloads every registered raw dataset into data/raw/ without running the
full training pipeline. Useful when you just want to inspect the raw data
first, or when adding a new dataset source and testing the loader.

    python scripts/download_data.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from config import settings
from src.data.loader import download_dataset


def main():
    for name in settings.DATASET_SOURCES:
        path = download_dataset(name)
        print(f"[download_data] {name} -> {path}")


if __name__ == "__main__":
    main()
