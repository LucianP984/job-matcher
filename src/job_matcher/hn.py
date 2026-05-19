"""Fetch the latest HN 'Who is hiring?' thread and extract one job per top-level comment."""
from __future__ import annotations

from datetime import UTC, datetime

import requests
from bs4 import BeautifulSoup

ALGOLIA = "https://hn.algolia.com/api/v1"


def latest_whoshiring_story_id() -> int:
    r = requests.get(
        f"{ALGOLIA}/search",
        params={"query": "Ask HN: Who is hiring", "tags": "story,author_whoishiring"},
        timeout=30,
    )
    r.raise_for_status()
    hits = r.json()["hits"]
    if not hits:
        raise RuntimeError("No 'Who is hiring?' thread found")
    return int(hits[0]["objectID"])


def fetch_top_level_comments(story_id: int) -> list[dict]:
    r = requests.get(
        f"{ALGOLIA}/search_by_date",
        params={"tags": f"comment,story_{story_id}", "hitsPerPage": 1000},
        timeout=30,
    )
    r.raise_for_status()
    hits = r.json()["hits"]
    return [c for c in hits if c.get("parent_id") == story_id]


def parse_comment(comment: dict, story_id: int) -> dict:
    """Convert one HN comment into our jobs-table schema."""
    html = comment.get("comment_text") or ""
    text = BeautifulSoup(html, "html.parser").get_text("\n", strip=True)
    first_line = text.split("\n", 1)[0] if text else ""
    parts = [p.strip() for p in first_line.split("|")]
    company = parts[0] if len(parts) >= 1 and parts[0] else None
    location = parts[2] if len(parts) >= 3 and parts[2] else None

    posted_at = None
    if comment.get("created_at_i"):
        posted_at = datetime.fromtimestamp(comment["created_at_i"], tz=UTC)

    return {
        "id": f"hn_{comment['objectID']}",
        "source": "hn",
        "title": first_line[:200] or None,
        "company": company,
        "location": location,
        "description": text,
        "url": f"https://news.ycombinator.com/item?id={comment['objectID']}",
        "posted_at": posted_at,
    }


def fetch() -> list[dict]:
    story_id = latest_whoshiring_story_id()
    comments = fetch_top_level_comments(story_id)
    return [parse_comment(c, story_id) for c in comments if c.get("comment_text")]
