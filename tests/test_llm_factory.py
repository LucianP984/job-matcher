import pytest

from job_matcher.llm.base import JobSnippet, LLMError
from job_matcher.llm.factory import get_llm


class FakeLLM:
    name = "fake"

    def explain(self, cv: str, job: JobSnippet) -> str:
        return f"fake explanation for {job.job_id}"


def test_unknown_provider_raises() -> None:
    with pytest.raises(LLMError):
        get_llm("nope")


def test_openai_requires_key() -> None:
    with pytest.raises(LLMError):
        get_llm("openai")


def test_anthropic_requires_key() -> None:
    with pytest.raises(LLMError):
        get_llm("anthropic")


def test_ollama_constructs() -> None:
    llm = get_llm("ollama")
    assert llm.name == "ollama"


def test_fake_llm_satisfies_protocol() -> None:
    fake = FakeLLM()
    out = fake.explain("cv", JobSnippet(job_id="j1", title="x", company=None, description="y"))
    assert out == "fake explanation for j1"
