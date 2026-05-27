from __future__ import annotations

from job_matcher.llm.base import JobSnippet

SYSTEM = (
    "You are a concise career advisor. Given a candidate CV and a job posting, "
    "explain in 2-3 short sentences why the candidate is or is not a good fit. "
    "Mention specific overlapping skills and any clear gaps. Do not invent facts."
)


def render_explanation_prompt(cv: str, job: JobSnippet) -> str:
    company = f" at {job.company}" if job.company else ""
    return (
        f"CV:\n{cv.strip()}\n\n"
        f"JOB: {job.title}{company}\n"
        f"DESCRIPTION:\n{job.description.strip()}\n\n"
        "Write a 2-3 sentence explanation of fit, plus one specific gap if any."
    )
