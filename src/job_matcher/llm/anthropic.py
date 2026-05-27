from __future__ import annotations

from anthropic import Anthropic, AnthropicError

from job_matcher.llm.base import JobSnippet, LLMError
from job_matcher.llm.prompts import SYSTEM, render_explanation_prompt


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, api_key: str, model: str = "claude-haiku-4-5") -> None:
        self.model = model
        self._client = Anthropic(api_key=api_key)

    def explain(self, cv: str, job: JobSnippet) -> str:
        prompt = render_explanation_prompt(cv, job)
        try:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=400,
                system=SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
            parts = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
            return "\n".join(parts).strip()
        except AnthropicError as e:
            raise LLMError(f"anthropic request failed: {e}") from e
