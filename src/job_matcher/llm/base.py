from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class JobSnippet:
    job_id: str
    title: str
    company: str | None
    description: str


class LLMError(Exception):
    pass


@runtime_checkable
class LLM(Protocol):
    name: str

    def explain(self, cv: str, job: JobSnippet) -> str: ...
