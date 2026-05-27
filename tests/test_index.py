from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from job_matcher.index import JobIndex


def _toy_data() -> tuple[list[str], np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(0)
    raw = rng.standard_normal((5, 8)).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    ids = [f"j{i}" for i in range(5)]
    meta = pd.DataFrame(
        {
            "title": [f"title {i}" for i in range(5)],
            "company": [f"co{i}" for i in range(5)],
            "url": [f"https://x/{i}" for i in range(5)],
            "description": [f"desc {i} " * 5 for i in range(5)],
        }
    )
    return ids, raw, meta


def test_build_and_search() -> None:
    ids, vecs, meta = _toy_data()
    idx = JobIndex.build(ids, vecs, meta)
    hits = idx.search(vecs[0], k=3)
    assert len(hits) == 3
    assert hits[0].job_id == "j0"
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    ids, vecs, meta = _toy_data()
    idx = JobIndex.build(ids, vecs, meta)
    ip = tmp_path / "x.faiss"
    mp = tmp_path / "x.parquet"
    idx.save(ip, mp)
    loaded = JobIndex.load(ip, mp)
    hits = loaded.search(vecs[2], k=2)
    assert hits[0].job_id == "j2"
    assert "desc 2" in hits[0].snippet
