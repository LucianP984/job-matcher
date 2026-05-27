from __future__ import annotations

from job_matcher.llm.base import LLM, LLMError


def get_llm(provider: str, api_key: str | None = None, model: str | None = None) -> LLM:
    if provider == "ollama":
        from job_matcher.llm.ollama import OllamaLLM

        return OllamaLLM(model=model or "llama3.1")
    if provider == "openai":
        if not api_key:
            raise LLMError("openai provider requires api_key")
        from job_matcher.llm.openai import OpenAILLM

        return OpenAILLM(api_key=api_key, model=model or "gpt-4o-mini")
    if provider == "anthropic":
        if not api_key:
            raise LLMError("anthropic provider requires api_key")
        from job_matcher.llm.anthropic import AnthropicLLM

        return AnthropicLLM(api_key=api_key, model=model or "claude-haiku-4-5")
    raise LLMError(f"unknown provider: {provider}")
