import numpy as np
import pytest

from job_matcher.embed import Embedder


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    return Embedder()


def test_encode_shape_and_dtype(embedder: Embedder) -> None:
    vecs = embedder.encode(["hello world", "another text", "python developer"])
    assert vecs.shape == (3, 768)
    assert vecs.dtype == np.float32


def test_encode_l2_normalized(embedder: Embedder) -> None:
    vecs = embedder.encode(["machine learning engineer"])
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_encode_deterministic(embedder: Embedder) -> None:
    a = embedder.encode(["data engineer"])
    b = embedder.encode(["data engineer"])
    assert np.allclose(a, b, atol=1e-6)
