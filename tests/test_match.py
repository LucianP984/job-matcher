import numpy as np
import pandas as pd

from job_matcher.index import JobIndex
from job_matcher.llm.base import JobSnippet
from job_matcher.match import match_cv


class FakeEmbedder:
    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(texts[0])) % (2**32))
        v = rng.standard_normal((len(texts), 8)).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v


class FakeLLM:
    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def explain(self, cv: str, job: JobSnippet) -> str:
        self.calls += 1
        return f"match {job.job_id}"


def _toy_index() -> JobIndex:
    rng = np.random.default_rng(42)
    n = 6
    vecs = rng.standard_normal((n, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = [f"j{i}" for i in range(n)]
    meta = pd.DataFrame(
        {
            "title": [f"Title {i}" for i in range(n)],
            "company": [f"Co {i}" for i in range(n)],
            "url": [f"https://x/{i}" for i in range(n)],
            "description": [f"desc {i}" for i in range(n)],
        }
    )
    return JobIndex.build(ids, vecs, meta)


def test_match_cv_returns_hits_with_explanations() -> None:
    idx = _toy_index()
    llm = FakeLLM()
    hits = match_cv(
        "python ml engineer with pytorch",
        llm=llm,
        embedder=FakeEmbedder(),
        index=idx,
        k=3,
    )
    assert len(hits) == 3
    assert llm.calls == 3
    for h in hits:
        assert h.explanation.startswith("match ")
        assert h.title.startswith("Title")
