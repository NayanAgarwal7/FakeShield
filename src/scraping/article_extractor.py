"""
Given a news article URL, returns a clean {title, text, source} dict.
newspaper3k handles the common case well (byline stripping, main-content
detection); the BeautifulSoup fallback exists for the sites where
newspaper3k's parser comes back empty, which happens often enough on
smaller regional and Indian news sites that it's worth having.
"""
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from newspaper import Article

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}


class ArticleExtractionError(Exception):
    pass


def _extract_with_newspaper(url: str) -> dict:
    article = Article(url)
    article.download()
    article.parse()
    if not article.text or len(article.text.strip()) < 100:
        raise ArticleExtractionError("newspaper3k returned insufficient text")
    return {"title": article.title or "", "text": article.text}


def _extract_with_bs4(url: str) -> dict:
    response = requests.get(url, headers=_HEADERS, timeout=15)
    response.raise_for_status()
    soup = BeautifulSoup(response.content, "html.parser")

    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""

    paragraphs = soup.find_all("p")
    text = " ".join(p.get_text(" ", strip=True) for p in paragraphs)

    if len(text.strip()) < 100:
        raise ArticleExtractionError("Could not find enough article text on this page")

    return {"title": title, "text": text}


def extract_article(url: str) -> dict:
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        raise ArticleExtractionError("That doesn't look like a valid URL")

    try:
        result = _extract_with_newspaper(url)
    except Exception:
        result = _extract_with_bs4(url)

    result["source"] = parsed.netloc.replace("www.", "")
    result["url"] = url
    return result
