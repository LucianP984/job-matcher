import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from job_matcher import api as api_module
from job_matcher.index import JobIndex
from job_matcher.llm.base import JobSnippet


class FakeEmbedder:
    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(texts[0])) % (2**32))
        v = rng.standard_normal((len(texts), 8)).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v


class FakeLLM:
    name = "fake"

    def explain(self, cv: str, job: JobSnippet) -> str:
        return f"explanation:{job.job_id}"


def _toy_index() -> JobIndex:
    rng = np.random.default_rng(1)
    n = 8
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


def _setup_state() -> None:
    api_module._state["embedder"] = FakeEmbedder()
    api_module._state["index"] = _toy_index()
    api_module._state["llm_factory"] = lambda provider, api_key, model: FakeLLM()


def test_health() -> None:
    client = TestClient(api_module.app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_match_endpoint() -> None:
    _setup_state()
    client = TestClient(api_module.app)
    r = client.post(
        "/match",
        json={"cv_text": "I am a machine learning engineer.", "provider": "ollama", "top_k": 5},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["hits"]) == 5
    assert all(h["explanation"].startswith("explanation:") for h in body["hits"])
    assert body["elapsed_ms"] >= 0


def test_match_validates_short_cv() -> None:
    _setup_state()
    client = TestClient(api_module.app)
    r = client.post("/match", json={"cv_text": "short"})
    assert r.status_code == 422
