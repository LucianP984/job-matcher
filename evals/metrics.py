from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class HitLike:
    title: str
    snippet: str


def _text(hit) -> str:
    # Prefer full description when available; fall back to snippet.
    body = getattr(hit, "description", None) or getattr(hit, "snippet", "") or ""
    return f"{getattr(hit, 'title', '') or ''} {body}".lower()


@lru_cache(maxsize=4096)
def _kw_pattern(kw: str) -> re.Pattern[str]:
    # Word-boundary match. Escape the keyword and lowercase it.
    # For multi-word keywords (e.g. "machine learning"), \b still works since
    # the keyword starts/ends with word characters.
    return re.compile(rf"\b{re.escape(kw.lower())}\b")


def _matches(hit, keywords: set[str], threshold: int) -> bool:
    text = _text(hit)
    n = 0
    for kw in keywords:
        if _kw_pattern(kw).search(text):
            n += 1
            if n >= threshold:
                return True
    return False


def keyword_hit_rate(hits: Sequence, keywords: set[str], threshold: int = 2) -> float:
    if not hits:
        return 0.0
    n = sum(1 for h in hits if _matches(h, keywords, threshold))
    return n / len(hits)


def recall_at_k(hits: Sequence, keywords: set[str], threshold: int = 2) -> int:
    return 1 if any(_matches(h, keywords, threshold) for h in hits) else 0


def mrr(hits: Sequence, keywords: set[str], threshold: int = 2) -> float:
    for i, h in enumerate(hits, 1):
        if _matches(h, keywords, threshold):
            return 1.0 / i
    return 0.0
