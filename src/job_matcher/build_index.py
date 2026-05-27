from __future__ import annotations

import argparse
import os

import pandas as pd
from dotenv import load_dotenv

from job_matcher.config import INDEX_PATH, META_PATH
from job_matcher.db import fetch_all_jobs
from job_matcher.embed import Embedder
from job_matcher.index import JobIndex


def _doc(job: dict) -> str:
    return f"{job.get('title') or ''}\n\n{job.get('description') or ''}"


def main() -> None:
    # Load .env before reading DATABASE_URL so a value in .env actually wins.
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dsn",
        default=os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/jobs"),
    )
    args = parser.parse_args()

    rows = fetch_all_jobs(args.dsn)
    if not rows:
        raise SystemExit("no jobs in database; run `python -m job_matcher.ingest` first")
    print(f"loaded {len(rows)} jobs from db")

    docs = [_doc(r) for r in rows]
    embedder = Embedder()
    print("embedding...")
    vectors = embedder.encode(docs, batch_size=32)

    ids = [r["id"] for r in rows]
    meta = pd.DataFrame(rows)
    idx = JobIndex.build(ids, vectors, meta)
    idx.save(INDEX_PATH, META_PATH)
    print(f"wrote {INDEX_PATH} and {META_PATH}")


if __name__ == "__main__":
    main()
