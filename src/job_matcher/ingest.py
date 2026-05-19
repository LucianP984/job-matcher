"""Run all scrapers and load jobs into Postgres."""
from __future__ import annotations

import os

from dotenv import load_dotenv

from job_matcher import hn, remoteok
from job_matcher.db import upsert_jobs


def main() -> None:
    load_dotenv()
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        raise SystemExit("DATABASE_URL not set; copy .env.example to .env")

    print("Fetching RemoteOK...")
    ro_jobs = remoteok.fetch()
    print(f"  parsed {len(ro_jobs)} jobs; upserting...")
    upsert_jobs(ro_jobs, dsn)

    print("Fetching HN 'Who is hiring?'...")
    hn_jobs = hn.fetch()
    print(f"  parsed {len(hn_jobs)} jobs; upserting...")
    upsert_jobs(hn_jobs, dsn)

    print(f"Done. Total upserted: {len(ro_jobs) + len(hn_jobs)}")


if __name__ == "__main__":
    main()
