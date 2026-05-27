from __future__ import annotations

from dataclasses import dataclass

from job_matcher.embed import Embedder
from job_matcher.index import JobIndex
from job_matcher.llm.base import LLM, JobSnippet, LLMError


@dataclass(frozen=True)
class MatchHit:
    job_id: str
    title: str
    company: str | None
    url: str | None
    score: float
    explanation: str


def match_cv(
    cv_text: str,
    llm: LLM,
    embedder: Embedder,
    index: JobIndex,
    k: int = 10,
) -> list[MatchHit]:
    query_vec = embedder.encode([cv_text])
    hits = index.search(query_vec, k=k)

    out: list[MatchHit] = []
    for h in hits:
        snippet = JobSnippet(
            job_id=h.job_id, title=h.title, company=h.company, description=h.snippet
        )
        try:
            explanation = llm.explain(cv_text, snippet)
        except LLMError as e:
            explanation = f"(explanation unavailable: {e})"
        out.append(
            MatchHit(
                job_id=h.job_id,
                title=h.title,
                company=h.company,
                url=h.url,
                score=h.score,
                explanation=explanation,
            )
        )
    return out
