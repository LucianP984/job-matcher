"""Fetch and parse job postings from the RemoteOK public API."""
from __future__ import annotations

from datetime import datetime

import requests
from bs4 import BeautifulSoup

API_URL = "https://remoteok.com/api"
USER_AGENT = "job-matcher-portfolio/0.1 (https://github.com/LucianP984/job-matcher)"


def strip_html(html: str | None) -> str:
    if not html:
        return ""
    return BeautifulSoup(html, "html.parser").get_text(" ", strip=True)


def parse_job(raw: dict) -> dict:
    """Convert one RemoteOK API job into our jobs-table schema."""
    posted_at = None
    if raw.get("date"):
        try:
            posted_at = datetime.fromisoformat(raw["date"].replace("Z", "+00:00"))
        except (ValueError, TypeError):
            posted_at = None
    return {
        "id": f"remoteok_{raw['id']}",
        "source": "remoteok",
        "title": raw.get("position"),
        "company": raw.get("company"),
        "location": raw.get("location") or None,
        "description": strip_html(raw.get("description")),
        "url": raw.get("url"),
        "posted_at": posted_at,
    }


def fetch() -> list[dict]:
    """Fetch RemoteOK feed (one HTTP request) and parse to jobs schema."""
    r = requests.get(API_URL, headers={"User-Agent": USER_AGENT}, timeout=30)
    r.raise_for_status()
    payload = r.json()
    # First element is a legal notice; jobs follow.
    raw_jobs = [item for item in payload if "id" in item and "position" in item]
    return [parse_job(j) for j in raw_jobs]
