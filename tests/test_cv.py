from pathlib import Path

import pytest

from job_matcher.cv import read_cv


def test_read_txt(tmp_path: Path) -> None:
    p = tmp_path / "cv.txt"
    p.write_text("Hello, I am an ML engineer.", encoding="utf-8")
    assert read_cv(p) == "Hello, I am an ML engineer."


def test_read_md(tmp_path: Path) -> None:
    p = tmp_path / "cv.md"
    p.write_text("# CV\n\nPython, PyTorch.", encoding="utf-8")
    text = read_cv(p)
    assert "Python" in text


def test_unsupported_format(tmp_path: Path) -> None:
    p = tmp_path / "cv.docx"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        read_cv(p)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_cv(tmp_path / "nope.txt")
