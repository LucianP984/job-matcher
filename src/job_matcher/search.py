from __future__ import annotations

import argparse

from job_matcher.config import INDEX_PATH, META_PATH
from job_matcher.embed import Embedder
from job_matcher.index import Hit, JobIndex


def search_jobs(
    query: str,
    k: int = 10,
    embedder: Embedder | None = None,
    index: JobIndex | None = None,
) -> list[Hit]:
    embedder = embedder or Embedder()
    index = index or JobIndex.load(INDEX_PATH, META_PATH)
    vec = embedder.encode([query])
    return index.search(vec, k=k)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()

    hits = search_jobs(args.query, k=args.k)
    for i, h in enumerate(hits, 1):
        company = f" @ {h.company}" if h.company else ""
        print(f"{i:>2}. [{h.score:.3f}] {h.title}{company}")
        print(f"    {h.url or ''}")
        print(f"    {h.snippet}")
        print()


if __name__ == "__main__":
    main()
