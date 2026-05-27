"""Postgres helpers for the jobs table."""
from __future__ import annotations

import psycopg

UPSERT_SQL = """
INSERT INTO jobs (id, source, title, company, location, description, url, posted_at)
VALUES (%(id)s, %(source)s, %(title)s, %(company)s, %(location)s,
        %(description)s, %(url)s, %(posted_at)s)
ON CONFLICT (id) DO UPDATE SET
    title = EXCLUDED.title,
    company = EXCLUDED.company,
    location = EXCLUDED.location,
    description = EXCLUDED.description,
    url = EXCLUDED.url,
    posted_at = EXCLUDED.posted_at,
    scraped_at = NOW()
"""


def upsert_jobs(jobs: list[dict], dsn: str) -> int:
    """Bulk upsert jobs into Postgres. Returns row count."""
    if not jobs:
        return 0
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.executemany(UPSERT_SQL, jobs)
    return len(jobs)


def fetch_all_jobs(dsn: str) -> list[dict]:
    sql = "SELECT id, title, company, description, url FROM jobs WHERE description IS NOT NULL"
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(sql)
        cols = [d.name for d in cur.description]
        return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]
