from dataclasses import dataclass

from evals.metrics import keyword_hit_rate, mrr, recall_at_k


@dataclass(frozen=True)
class H:
    title: str
    snippet: str


def test_keyword_hit_rate() -> None:
    hits = [
        H("Python ML Engineer", "PyTorch and TensorFlow"),
        H("Frontend Dev", "React and TypeScript"),
        H("Data Engineer", "Airflow and SQL"),
    ]
    rate = keyword_hit_rate(hits, {"python", "pytorch", "ml"}, threshold=2)
    assert rate == 1 / 3


def test_recall_at_k_hit() -> None:
    hits = [H("frontend", "react"), H("python ml", "pytorch deep learning")]
    assert recall_at_k(hits, {"python", "pytorch", "ml"}, threshold=2) == 1


def test_recall_at_k_miss() -> None:
    hits = [H("frontend", "react"), H("backend", "go grpc")]
    assert recall_at_k(hits, {"python", "pytorch", "ml"}, threshold=2) == 0


def test_mrr() -> None:
    hits = [H("frontend", "react"), H("python ml", "pytorch ml")]
    assert mrr(hits, {"python", "pytorch", "ml"}, threshold=2) == 0.5


def test_mrr_no_match() -> None:
    hits = [H("frontend", "react"), H("backend", "go")]
    assert mrr(hits, {"python", "pytorch"}, threshold=2) == 0.0


def test_empty_hits() -> None:
    assert keyword_hit_rate([], {"x"}, threshold=1) == 0.0
    assert recall_at_k([], {"x"}, threshold=1) == 0
    assert mrr([], {"x"}, threshold=1) == 0.0


def test_keywords_use_word_boundaries() -> None:
    # `ml` must NOT match inside `html` or `xml`; `go` must NOT match inside
    # `google` or `algorithm`. Previously a naive substring search inflated
    # hits for short acronym keywords.
    hits = [H("HTML5 / XML parser", "Google's algorithm work")]
    assert keyword_hit_rate(hits, {"ml", "go"}, threshold=1) == 0.0
    # Surrounded by punctuation/spaces, the same keywords should match.
    hits_real = [H("ML engineer", "We write Go services.")]
    assert keyword_hit_rate(hits_real, {"ml", "go"}, threshold=2) == 1.0


def test_full_description_preferred_over_snippet() -> None:
    # When the hit exposes a `description` attribute (full body), the metric
    # uses it instead of the truncated snippet. This matches the eval pipeline.
    @dataclass(frozen=True)
    class D:
        title: str
        snippet: str
        description: str

    short_snippet = "Python role"
    full = "Python role with PyTorch and TensorFlow experience required."
    hit = D("ML engineer", short_snippet, full)
    # Snippet alone would only match {python}; full description adds pytorch and tensorflow.
    assert keyword_hit_rate([hit], {"python", "pytorch", "tensorflow"}, threshold=3) == 1.0
