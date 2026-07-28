"""Small shared helpers that don't belong to any single page."""
import pandas as pd

from config import settings


def load_processed_dataset() -> pd.DataFrame:
    if not settings.PROCESSED_DATASET_PATH.exists():
        raise FileNotFoundError(
            "Processed dataset not found. Run `python scripts/train_model.py` first."
        )
    return pd.read_csv(settings.PROCESSED_DATASET_PATH)


def format_percentage(value: float) -> str:
    return f"{value * 100:.1f}%"


def truncate(text: str, max_chars: int = 220) -> str:
    text = text.strip()
    return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + "..."
