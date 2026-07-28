"""
Text normalization used everywhere a raw article has to become model-ready
text: during training, during the "Analyze Text" page, and during URL
extraction. Keeping one function for this means the model never sees text
cleaned a different way at inference time than it did during training.
"""
import re
import unicodedata

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def ensure_nltk_data() -> None:
    """Download required NLTK data if missing."""

    packages = [
        "stopwords",
        "wordnet",
        "omw-1.4",
        "punkt",
        "punkt_tab",
    ]

    for package in packages:
        try:
            nltk.download(package, quiet=True)
        except Exception:
            pass


ensure_nltk_data()

_lemmatizer = WordNetLemmatizer()
_stopwords = set(stopwords.words("english"))

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
_HTML_TAG_PATTERN = re.compile(r"<.*?>")
_EMAIL_PATTERN = re.compile(r"\S+@\S+\.\S+")
_NON_ALPHA_PATTERN = re.compile(r"[^a-zA-Z\s]")
_MULTISPACE_PATTERN = re.compile(r"\s+")

# Common wire-service / byline boilerplate that adds noise rather than signal
# ("(Reuters) -", "Image copyright", "click here to subscribe" etc). Stripping
# these keeps the model focused on the actual claims in the article instead
# of memorizing which outlet's formatting quirks correlate with a label.
_BOILERPLATE_PATTERNS = [
    re.compile(r"^\s*\(?reuters\)?\s*[-–—]\s*", re.IGNORECASE),
    re.compile(r"^\s*\(?ap\)?\s*[-–—]\s*", re.IGNORECASE),
    re.compile(r"image copyright.*?caption", re.IGNORECASE),
    re.compile(r"advertisement", re.IGNORECASE),
    re.compile(r"click here to subscribe", re.IGNORECASE),
    re.compile(r"read more:.*", re.IGNORECASE),
]


def strip_boilerplate(text: str) -> str:
    for pattern in _BOILERPLATE_PATTERNS:
        text = pattern.sub(" ", text)
    return text


def normalize_unicode(text: str) -> str:
    """Collapse curly quotes, accented characters, etc. to plain ASCII-ish text."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("utf-8")


def clean_text(raw_text: str, lemmatize: bool = True) -> str:
    """
    Full cleaning pipeline: HTML/URL/email removal, boilerplate stripping,
    lowercasing, punctuation removal, stopword removal, and optional
    lemmatization. Returns a single space-joined string ready for TF-IDF.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return ""

    text = raw_text
    text = _HTML_TAG_PATTERN.sub(" ", text)
    text = _URL_PATTERN.sub(" ", text)
    text = _EMAIL_PATTERN.sub(" ", text)
    text = strip_boilerplate(text)
    text = normalize_unicode(text)
    text = text.lower()
    text = _NON_ALPHA_PATTERN.sub(" ", text)
    text = _MULTISPACE_PATTERN.sub(" ", text).strip()

    tokens = text.split()
    tokens = [tok for tok in tokens if tok not in _stopwords and len(tok) > 2]

    if lemmatize:
        tokens = [_lemmatizer.lemmatize(tok) for tok in tokens]

    return " ".join(tokens)


_AVERAGE_READING_SPEED_WPM = 200


def basic_stats(raw_text: str) -> dict:
    """Cheap, human-readable stats shown in the UI alongside a prediction."""
    words = raw_text.split()
    sentences = re.split(r"[.!?]+", raw_text)
    sentences = [s for s in sentences if s.strip()]
    word_count = len(words)
    return {
        "word_count": word_count,
        "sentence_count": max(len(sentences), 1),
        "avg_word_length": round(sum(len(w) for w in words) / max(word_count, 1), 2),
        "char_count": len(raw_text),
        "reading_time_minutes": max(round(word_count / _AVERAGE_READING_SPEED_WPM, 1), 0.1),
    }
