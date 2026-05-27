from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Hit:
    job_id: str
    score: float
    title: str
    company: str | None
    url: str | None
    snippet: str


def _snippet(text: str, n: int = 280) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text[:n] + ("..." if len(text) > n else "")


class JobIndex:
    def __init__(self, index: faiss.Index, meta: pd.DataFrame) -> None:
        self._index = index
        self._meta = meta.reset_index(drop=True)

    @classmethod
    def build(cls, ids: list[str], vectors: np.ndarray, meta: pd.DataFrame) -> JobIndex:
        if len(ids) != len(vectors) or len(ids) != len(meta):
            raise ValueError("ids, vectors, and meta must have equal length")
        if vectors.dtype != np.float32:
            vectors = vectors.astype(np.float32)
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        meta = meta.copy()
        meta["id"] = ids
        return cls(index, meta)

    def save(self, index_path: Path, meta_path: Path) -> None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(index_path))
        self._meta.to_parquet(meta_path, index=False)

    @classmethod
    def load(cls, index_path: Path, meta_path: Path) -> JobIndex:
        index = faiss.read_index(str(index_path))
        meta = pd.read_parquet(meta_path)
        return cls(index, meta)

    def search(self, query_vec: np.ndarray, k: int = 10) -> list[Hit]:
        if query_vec.ndim == 1:
            query_vec = query_vec[None, :]
        if query_vec.dtype != np.float32:
            query_vec = query_vec.astype(np.float32)
        scores, idxs = self._index.search(query_vec, k)
        hits: list[Hit] = []
        for score, idx in zip(scores[0], idxs[0], strict=True):
            if idx < 0:
                continue
            row = self._meta.iloc[int(idx)]
            hits.append(
                Hit(
                    job_id=str(row["id"]),
                    score=float(score),
                    title=str(row.get("title") or ""),
                    company=row.get("company") if pd.notna(row.get("company")) else None,
                    url=row.get("url") if pd.notna(row.get("url")) else None,
                    snippet=_snippet(str(row.get("description") or "")),
                )
            )
        return hits
