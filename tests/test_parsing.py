from job_matcher.hn import parse_comment
from job_matcher.remoteok import parse_job, strip_html


def test_strip_html_removes_tags():
    assert strip_html("<p>hello <b>world</b></p>") == "hello world"


def test_strip_html_handles_none():
    assert strip_html(None) == ""


def test_strip_html_empty():
    assert strip_html("") == ""


def test_parse_remoteok_job_basic():
    raw = {
        "id": "abc123",
        "position": "ML Engineer",
        "company": "ExampleCo",
        "location": "Remote",
        "description": "<p>Build ML systems with us</p>",
        "url": "https://remoteok.com/l/abc123",
        "date": "2026-05-19T12:00:00+00:00",
    }
    job = parse_job(raw)
    assert job["id"] == "remoteok_abc123"
    assert job["source"] == "remoteok"
    assert job["title"] == "ML Engineer"
    assert job["company"] == "ExampleCo"
    assert "Build ML systems" in job["description"]
    assert "<" not in job["description"]  # HTML stripped
    assert job["posted_at"] is not None


def test_parse_remoteok_handles_missing_fields():
    raw = {"id": "x", "position": "X"}
    job = parse_job(raw)
    assert job["id"] == "remoteok_x"
    assert job["company"] is None
    assert job["location"] is None
    assert job["description"] == ""
    assert job["posted_at"] is None


def test_parse_hn_comment_with_pipes():
    comment = {
        "objectID": "12345",
        "comment_text": (
            "<p>Acme Inc | Senior ML Engineer | Berlin, Germany | REMOTE</p>"
            "<p>We're building the future. Looking for Python + PyTorch experts.</p>"
        ),
        "created_at_i": 1716120000,
    }
    job = parse_comment(comment, story_id=99999)
    assert job["id"] == "hn_12345"
    assert job["source"] == "hn"
    assert job["company"] == "Acme Inc"
    assert job["location"] == "Berlin, Germany"
    assert "PyTorch" in job["description"]
    assert "<" not in job["description"]
    assert job["url"] == "https://news.ycombinator.com/item?id=12345"


def test_parse_hn_comment_without_pipes():
    comment = {
        "objectID": "777",
        "comment_text": "<p>Just a plain comment with no structure.</p>",
    }
    job = parse_comment(comment, story_id=99999)
    assert job["id"] == "hn_777"
    assert job["description"]
    assert job["title"] is not None
