from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer

from evals.dataset import CASES, EvalCase
from evals.metrics import keyword_hit_rate, mrr, recall_at_k
from job_matcher.config import INDEX_PATH, META_PATH
from job_matcher.embed import Embedder
from job_matcher.index import Hit, JobIndex
from job_matcher.search import search_jobs

EVAL_DIR = Path(__file__).parent
RESULTS_PATH = EVAL_DIR / "results.json"
REPORT_PATH = EVAL_DIR / "REPORT.md"
K = 10


@dataclass(frozen=True)
class _ScoredDoc:
    """Eval-only hit that exposes the full description for keyword matching.

    The user-facing `Hit` snippet is truncated for display; for an honest
    keyword-overlap metric we want to see the full document body.
    """

    title: str
    snippet: str  # kept for legacy display
    description: str


def _snippet(text: str, n: int = 280) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text[:n] + ("..." if len(text) > n else "")


def _tfidf_baseline(meta: pd.DataFrame, queries: list[str], k: int) -> list[list[Hit]]:
    docs = [f"{r.get('title') or ''} {r.get('description') or ''}" for _, r in meta.iterrows()]
    vec = TfidfVectorizer(stop_words="english", max_features=50000, ngram_range=(1, 2))
    matrix = vec.fit_transform(docs)
    q_mat = vec.transform(queries)
    sims = (q_mat @ matrix.T).toarray()
    out: list[list[Hit]] = []
    for row in sims:
        top = row.argsort()[::-1][:k]
        hits = []
        for idx in top:
            r = meta.iloc[int(idx)]
            hits.append(
                Hit(
                    job_id=str(r["id"]),
                    score=float(row[idx]),
                    title=str(r.get("title") or ""),
                    company=r.get("company") if pd.notna(r.get("company")) else None,
                    url=r.get("url") if pd.notna(r.get("url")) else None,
                    snippet=_snippet(str(r.get("description") or "")),
                )
            )
        out.append(hits)
    return out


def _enrich(hits: list[Hit], meta: pd.DataFrame) -> list[_ScoredDoc]:
    """Attach the full description to each hit so the metric sees real text."""
    by_id = meta.set_index("id")["description"].to_dict()
    out: list[_ScoredDoc] = []
    for h in hits:
        out.append(
            _ScoredDoc(
                title=h.title,
                snippet=h.snippet,
                description=str(by_id.get(h.job_id) or h.snippet or ""),
            )
        )
    return out


def _run_faiss(cases: list[EvalCase], k: int) -> list[list[_ScoredDoc]]:
    embedder = Embedder()
    index = JobIndex.load(INDEX_PATH, META_PATH)
    meta = pd.read_parquet(META_PATH)
    return [
        _enrich(search_jobs(c.cv_text, k=k, embedder=embedder, index=index), meta) for c in cases
    ]


def _run_tfidf(cases: list[EvalCase], k: int) -> list[list[_ScoredDoc]]:
    meta = pd.read_parquet(META_PATH)
    queries = [c.cv_text for c in cases]
    raw = _tfidf_baseline(meta, queries, k)
    return [_enrich(hits, meta) for hits in raw]


def _aggregate(cases: list[EvalCase], all_hits: list[list[_ScoredDoc]]) -> dict:
    per_case = []
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for c, hits in zip(cases, all_hits, strict=True):
        row = {
            "domain": c.domain,
            "cv_text": c.cv_text,
            "keywords": sorted(c.must_match_keywords),
            "hit_rate": keyword_hit_rate(hits, c.must_match_keywords),
            "recall@k": recall_at_k(hits, c.must_match_keywords),
            "mrr": mrr(hits, c.must_match_keywords),
            "top_titles": [h.title for h in hits[:5]],
        }
        per_case.append(row)
        by_domain[c.domain].append(row)

    def avg(rows: list[dict], key: str) -> float:
        return round(statistics.mean(r[key] for r in rows), 3) if rows else 0.0

    domain_summary = {
        d: {
            "n": len(rows),
            "hit_rate": avg(rows, "hit_rate"),
            "recall@k": avg(rows, "recall@k"),
            "mrr": avg(rows, "mrr"),
        }
        for d, rows in by_domain.items()
    }
    overall = {
        "n": len(per_case),
        "hit_rate": avg(per_case, "hit_rate"),
        "recall@k": avg(per_case, "recall@k"),
        "mrr": avg(per_case, "mrr"),
    }
    return {"per_case": per_case, "by_domain": domain_summary, "overall": overall}


def _render_report(faiss_agg: dict, tfidf_agg: dict | None, k: int) -> str:
    lines: list[str] = []
    lines.append("# Job Matcher Eval Report\n")
    n = faiss_agg["overall"]["n"]
    lines.append(f"k = {k}, threshold = 2 keyword matches per hit, n = {n} cases\n")
    lines.append("## Overall\n")
    lines.append("| method | hit_rate | recall@k | mrr |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| faiss | {faiss_agg['overall']['hit_rate']} | "
        f"{faiss_agg['overall']['recall@k']} | {faiss_agg['overall']['mrr']} |"
    )
    if tfidf_agg:
        lines.append(
            f"| tfidf | {tfidf_agg['overall']['hit_rate']} | "
            f"{tfidf_agg['overall']['recall@k']} | {tfidf_agg['overall']['mrr']} |"
        )
    lines.append("\n## By domain\n")
    domains = sorted(faiss_agg["by_domain"].keys())
    if tfidf_agg:
        header = (
            "| domain | n | faiss hit_rate | faiss recall@k | faiss mrr "
            "| tfidf hit_rate | tfidf recall@k | tfidf mrr |"
        )
        lines.append(header)
        lines.append("|---|---|---|---|---|---|---|---|")
        for d in domains:
            f = faiss_agg["by_domain"][d]
            t = tfidf_agg["by_domain"].get(d, {"hit_rate": 0, "recall@k": 0, "mrr": 0})
            lines.append(
                f"| {d} | {f['n']} | {f['hit_rate']} | {f['recall@k']} | {f['mrr']} | "
                f"{t['hit_rate']} | {t['recall@k']} | {t['mrr']} |"
            )
    else:
        lines.append("| domain | n | hit_rate | recall@k | mrr |")
        lines.append("|---|---|---|---|---|")
        for d in domains:
            f = faiss_agg["by_domain"][d]
            lines.append(f"| {d} | {f['n']} | {f['hit_rate']} | {f['recall@k']} | {f['mrr']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", choices=["tfidf"], default=None)
    parser.add_argument("-k", type=int, default=K)
    args = parser.parse_args()

    print(f"running faiss eval on {len(CASES)} cases...")
    faiss_hits = _run_faiss(CASES, args.k)
    faiss_agg = _aggregate(CASES, faiss_hits)

    tfidf_agg = None
    if args.baseline == "tfidf":
        print("running tfidf baseline...")
        tfidf_hits = _run_tfidf(CASES, args.k)
        tfidf_agg = _aggregate(CASES, tfidf_hits)

    results = {"k": args.k, "faiss": faiss_agg, "tfidf": tfidf_agg}
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(_render_report(faiss_agg, tfidf_agg, args.k), encoding="utf-8")
    print(f"wrote {RESULTS_PATH} and {REPORT_PATH}")
    print(f"faiss overall: {faiss_agg['overall']}")
    if tfidf_agg:
        print(f"tfidf overall: {tfidf_agg['overall']}")


if __name__ == "__main__":
    main()
