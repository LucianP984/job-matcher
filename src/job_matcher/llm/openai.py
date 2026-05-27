from __future__ import annotations

from openai import OpenAI, OpenAIError

from job_matcher.llm.base import JobSnippet, LLMError
from job_matcher.llm.prompts import SYSTEM, render_explanation_prompt


class OpenAILLM:
    name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.model = model
        self._client = OpenAI(api_key=api_key)

    def explain(self, cv: str, job: JobSnippet) -> str:
        prompt = render_explanation_prompt(cv, job)
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            return (resp.choices[0].message.content or "").strip()
        except OpenAIError as e:
            raise LLMError(f"openai request failed: {e}") from e
