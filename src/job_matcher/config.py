from __future__ import annotations

import os
from pathlib import Path

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/jobs"
)
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"
ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))
INDEX_PATH = ARTIFACTS_DIR / "jobs.faiss"
META_PATH = ARTIFACTS_DIR / "jobs_meta.parquet"
