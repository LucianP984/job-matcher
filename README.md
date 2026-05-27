# Job Matcher

A retrieval-augmented job matcher: scrape job postings, embed them with sentence-transformers, retrieve with FAISS, and use a swappable LLM (Ollama locally, or BYO OpenAI/Anthropic key) to explain why each job fits a given CV.

Built as a portfolio piece for Data / ML engineering roles. The focus is on a measurable retrieval pipeline with an honest eval, not on UI polish.

---

## What this project demonstrates

- **Production-shaped ML pipeline.** Scrape → Postgres → embed → FAISS → API → UI, each layer isolated and individually testable.
- **A real eval.** Synthetic CV cases, a TF-IDF baseline, recall@k / MRR / hit-rate metrics, and a written interpretation of when semantic retrieval beats lexical (and when it doesn't).
- **Provider-abstracted LLM layer.** One `LLM` Protocol with three backends; the API caller picks at request time.
- **Pragmatic security.** Input bounds, no key persistence, non-root containers, documented threat model.
- **Tests that run.** 33 unit tests with FakeLLM injection; no test depends on network or an LLM being up.

## Tech stack

`Python 3.13` · `sentence-transformers` (`all-mpnet-base-v2`) · `FAISS` · `Postgres 16` · `FastAPI` · `Pydantic v2` · `Streamlit` · `Ollama` / `OpenAI` / `Anthropic` SDKs · `Docker Compose` · `pytest` · `ruff` · `GitHub Actions CI`

## Architecture

```
                       +-----------+
            scrape --> | Postgres  |
                       +-----+-----+
                             |
                             v
                     +-------+--------+      +---------------+
                     | build_index    | ---> | FAISS + meta  |
                     +----------------+      +-------+-------+
                                                     |
+----------+        +-----------+        +-----------v-----------+
| Streamlit| -----> | FastAPI   | -----> | search + LLM explain  |
|   UI     | <----- |  /match   | <----- |  (ollama/openai/...)  |
+----------+        +-----------+        +-----------------------+
```

## Quickstart

Requires Docker Desktop and Python 3.11+.

```bash
cp .env.example .env
docker compose up -d db                   # postgres on host port 5433
pip install -e ".[dev]"
python -m job_matcher.ingest              # populate jobs table (~600 jobs)
python -m job_matcher.build_index         # write artifacts/jobs.faiss + jobs_meta.parquet
```

Run the full stack in containers:

```bash
docker compose up --build api ui
# Streamlit UI:  http://localhost:8501
# OpenAPI docs:  http://localhost:8000/docs
```

Or run the services locally:

```bash
uvicorn job_matcher.api:app --reload
streamlit run streamlit_app/app.py
```

## CLI

```bash
python -m job_matcher.search "ML engineer python pytorch"   # top-10 matches
python -m evals.run_eval                                    # writes evals/REPORT.md
python -m evals.run_eval --baseline tfidf                   # compare against TF-IDF
```

## Eval

25 hand-written CV cases across 8 domains (`ml-python`, `data-engineer`, `frontend-react`, `backend-go`, `devops`, `mobile-ios`, `security`, `fullstack`). For each case, retrieve top-K, then count hits whose **full** description (not the display snippet) contains ≥2 of the case's keywords. Keyword matching uses word-boundary regex so `ml` does **not** match `html` and `go` does **not** match `google`.

| method | hit_rate | recall@10 | MRR |
|---|---:|---:|---:|
| FAISS (mpnet) | 0.348 | 0.84 | 0.608 |
| TF-IDF baseline | 0.500 | 0.92 | 0.609 |

### Honest read

TF-IDF wins on coarse retrieval over this specific corpus (mostly short, keyword-dense HN "Who is hiring?" comments); MRR is essentially tied. FAISS wins meaningfully on the more semantic-leaning domains:

| domain | FAISS MRR | TF-IDF MRR |
|---|---:|---:|
| frontend-react | 1.000 | 0.778 |
| backend-go | 0.381 | 0.187 |
| security | (FAISS hit_rate 0.233 vs 0.200) | — |

`all-mpnet-base-v2` caps at 384 tokens and silently truncates ~21% of RemoteOK postings, which bounds its upside. With a richer scraped corpus (longer JD prose, less acronym soup) the gap would be expected to widen in FAISS's favor — and adding a cross-encoder rerank pass on top-50 would close the recall gap further.

The point of the eval isn't to claim a state-of-the-art win; it's to show that the system is measured, the comparison is fair, and the result is interpretable.

## API

```bash
curl -X POST http://localhost:8000/match \
  -H 'content-type: application/json' \
  -d '{
    "cv_text": "Senior Python engineer with 5 years on ML pipelines, PyTorch, Airflow, Spark.",
    "provider": "ollama",
    "top_k": 5
  }'
```

Request schema (`MatchRequest`):

| field | type | constraints |
|---|---|---|
| `cv_text` | string | 20–50,000 chars |
| `provider` | `"ollama" \| "openai" \| "anthropic"` | default `ollama` |
| `api_key` | string \| null | required for cloud providers, never persisted |
| `model` | string \| null | overrides the provider default |
| `top_k` | int | 1–25, default 10 |

Response (`MatchResponse`): `{hits: [{job_id, title, company, url, score, explanation}], elapsed_ms}`.

## BYO LLM keys

The default provider is a local Ollama at `http://localhost:11434` (`llama3.1`). For cloud providers, switch in the UI sidebar and paste your own key:

- `openai` (`gpt-4o-mini` default)
- `anthropic` (`claude-haiku-4-5` default)

Keys are passed per request, held in process memory only for the duration of one `/match` call, and forwarded to the provider SDK. They are never logged, persisted, or echoed back in any response.

## Security caveats

This is a local-development portfolio project, not a hardened service.

- **No authentication.** The `/match` endpoint is open. Don't expose it on a public interface without auth in front of it (reverse proxy + API key check, etc.).
- **API keys travel plain HTTP** from UI to backend. Keep both on localhost / trusted private network.
- **CV text is forwarded to the chosen LLM provider** — same trust model as any prompt sent to that provider.
- **No rate limiting.** `cv_text` is capped at 50k chars to prevent embedder DoS, but compute / quota is otherwise unbounded.
- Scrapers fetch fixed URLs (`remoteok.com`, `hn.algolia.com`); no user-controlled URL ever reaches `requests.get` (no SSRF surface).

## Project layout

```
src/job_matcher/
  config.py            constants (DB URL, model name, paths)
  db.py                psycopg helpers (upsert, fetch_all_jobs)
  remoteok.py          RemoteOK scraper
  hn.py                HN "Who is hiring?" scraper
  ingest.py            CLI: run all scrapers
  embed.py             Embedder wraps sentence-transformers, L2-normalized output
  index.py             JobIndex: FAISS IndexFlatIP + parquet metadata
  build_index.py       CLI: read jobs → embed → write artifacts/
  search.py            CLI + search_jobs() library function
  cv.py                read_cv() for .txt / .md / .pdf
  match.py             orchestrator: embed CV → FAISS top-K → LLM.explain per hit
  api.py               FastAPI: POST /match, GET /health
  llm/
    base.py            LLM Protocol + JobSnippet + LLMError
    prompts.py         render_explanation_prompt()
    ollama.py          local default
    openai.py          BYO key
    anthropic.py       BYO key
    factory.py         get_llm(provider, api_key, model)
streamlit_app/app.py   thin HTTP client UI
evals/                 dataset (25 cases), metrics, runner, REPORT.md
docker/                Dockerfile.api, Dockerfile.ui, init.sql
tests/                 33 unit tests; LLM and embedder are mockable
```

## Tests

```bash
pytest -q          # 33 passed
ruff check .       # clean
```

CI runs both on every push to `main` (see `.github/workflows/ci.yml`).

## What I would do next

- **Bigger corpus.** Scrape Greenhouse / Lever / Ashby boards directly — they have longer prose JDs where mpnet has more to bite into.
- **Cross-encoder rerank.** Add a `cross-encoder/ms-marco-MiniLM-L-12-v2` pass on top-50 → top-10. Expected MRR lift on the order of 10–20 points.
- **pgvector.** Move the FAISS index into Postgres as a `vector(768)` column with an HNSW index, so the API doesn't need to load the index into RAM at startup and the system can scale to 100k+ jobs.
- **Real labels.** Replace synthetic keyword-overlap labels with a small set of human-graded (CV, top-K) judgments to compute proper nDCG.
- **Observability.** Latency / quality dashboards per provider; query → score-distribution histograms; alerts when scores drift after re-indexing.
