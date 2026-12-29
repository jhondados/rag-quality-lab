"""Turn text into search terms."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

_STOPWORDS = """
a about after am an and any are as at be been before but by can could did do does each every for from get got
had has have he how i if in into is it its long many may me much must my need no not of often on one or our out
please she should so some somebody someone something than that the their them then there these they this those to
up us was we were what when where which who whom why will with without would you your
"""
STOPWORDS = frozenset(_STOPWORDS.split())


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


def stem(word: str) -> str:
    """Remove common English endings, so "purchases" and "purchase" match."""
    if word.isdigit():
        return word
    for ending, replacement in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(ending) and not word.endswith("ss") and len(word) - len(ending) >= 3:
            word = word[: -len(ending)] + replacement
            break
    return word[:-1] if word.endswith("e") and len(word) > 3 else word


def terms(text: str, stemming: bool = True) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", normalize(text)) if w not in STOPWORDS]
    return [stem(w) for w in words] if stemming else words


def trigrams(text: str) -> Counter[str]:
    grams: Counter[str] = Counter()
    for word in terms(text, stemming=False):
        padded = f" {word} "
        grams.update(padded[i : i + 3] for i in range(len(padded) - 2))
    return grams


def similarity(a: str, b: str) -> float:
    """1.0 for equal terms, a lower value for a likely typo, 0.0 for different words."""
    if a == b:
        return 1.0
    if a.isdigit() or b.isdigit() or min(len(a), len(b)) < 4:
        return 0.0
    ratio = SequenceMatcher(None, a, b).ratio()
    return ratio if ratio >= 0.8 else 0.0


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
