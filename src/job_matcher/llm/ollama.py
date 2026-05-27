from __future__ import annotations

import httpx

from job_matcher.llm.base import JobSnippet, LLMError
from job_matcher.llm.prompts import SYSTEM, render_explanation_prompt


class OllamaLLM:
    name = "ollama"

    def __init__(self, model: str = "llama3.1", host: str = "http://localhost:11434") -> None:
        self.model = model
        self.host = host.rstrip("/")

    def explain(self, cv: str, job: JobSnippet) -> str:
        prompt = render_explanation_prompt(cv, job)
        try:
            r = httpx.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                },
                timeout=60.0,
            )
            r.raise_for_status()
            data = r.json()
            return (data.get("message") or {}).get("content", "").strip()
        except httpx.HTTPError as e:
            raise LLMError(f"ollama request failed: {e}") from e
