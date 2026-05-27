from __future__ import annotations

import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from job_matcher.config import INDEX_PATH, META_PATH
from job_matcher.embed import Embedder
from job_matcher.index import JobIndex
from job_matcher.llm.base import LLMError
from job_matcher.llm.factory import get_llm
from job_matcher.match import match_cv


class MatchRequest(BaseModel):
    # Upper bound prevents an unbounded body from DoSing the embedder.
    cv_text: str = Field(min_length=20, max_length=50_000)
    provider: Literal["ollama", "openai", "anthropic"] = "ollama"
    api_key: str | None = Field(default=None, max_length=500, repr=False)
    model: str | None = Field(default=None, max_length=100)
    top_k: int = Field(default=10, ge=1, le=25)


class MatchHit(BaseModel):
    job_id: str
    title: str
    company: str | None
    url: str | None
    score: float
    explanation: str


class MatchResponse(BaseModel):
    hits: list[MatchHit]
    elapsed_ms: int


app = FastAPI(title="job-matcher")

_state: dict = {"embedder": None, "index": None, "llm_factory": get_llm}


def _get_embedder() -> Embedder:
    if _state["embedder"] is None:
        _state["embedder"] = Embedder()
    return _state["embedder"]


def _get_index() -> JobIndex:
    if _state["index"] is None:
        if not INDEX_PATH.exists() or not META_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="index not built; run `python -m job_matcher.build_index`",
            )
        _state["index"] = JobIndex.load(INDEX_PATH, META_PATH)
    return _state["index"]


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "index_loaded": _state["index"] is not None,
        "embedder_loaded": _state["embedder"] is not None,
    }


@app.post("/match", response_model=MatchResponse)
def match(req: MatchRequest) -> MatchResponse:
    t0 = time.perf_counter()
    try:
        llm = _state["llm_factory"](req.provider, req.api_key, req.model)
    except LLMError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    embedder = _get_embedder()
    index = _get_index()
    hits = match_cv(req.cv_text, llm=llm, embedder=embedder, index=index, k=req.top_k)
    return MatchResponse(
        hits=[
            MatchHit(
                job_id=h.job_id,
                title=h.title,
                company=h.company,
                url=h.url,
                score=h.score,
                explanation=h.explanation,
            )
            for h in hits
        ],
        elapsed_ms=int((time.perf_counter() - t0) * 1000),
    )
