# Job Matcher

Retrieval-augmented job matcher: scrapes remote-job listings, embeds them with sentence-transformers, indexes with FAISS, and uses an LLM (Ollama by default, BYO OpenAI/Anthropic key) to explain fit against an uploaded CV.

## What it does

- Pulls jobs from RemoteOK + Hacker News "Who is hiring?" into Postgres.
- Encodes each job with `all-mpnet-base-v2` (768-d, L2-normalized) and stores a FAISS `IndexFlatIP`.
- On match, embeds your CV, retrieves top-K jobs by cosine, and asks the LLM for a 2-3 sentence fit explanation per job.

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
docker compose up -d db                  # postgres on host port 5433
pip install -e ".[dev]"
python -m job_matcher.ingest             # populate jobs table
python -m job_matcher.build_index        # write artifacts/jobs.faiss + jobs_meta.parquet
```

Then either run the full stack in containers:

```bash
docker compose up --build api ui
# open http://localhost:8501 for the Streamlit UI
# open http://localhost:8000/docs for the API
```

or run the services locally:

```bash
uvicorn job_matcher.api:app --reload
streamlit run streamlit_app/app.py
```

## CLI examples

```bash
python -m job_matcher.search "ML engineer python pytorch"
python -m evals.run_eval                  # writes evals/REPORT.md
python -m evals.run_eval --baseline tfidf # compare against tfidf
```

## Eval

25 hand-written CV cases across 8 domains (ml-python, data-engineer, frontend-react, backend-go, devops, mobile-ios, security, fullstack). Metrics: keyword hit rate, recall@k, MRR. Keyword matching uses word-boundary regex (so `ml` does not match `html` and `go` does not match `google`) and is evaluated against the **full** job description, not the displayed snippet. See `evals/REPORT.md` for the latest numbers (regenerated on each `python -m evals.run_eval`).

Latest run (`k=10`, threshold = 2 keyword matches):

| method | hit_rate | recall@k | mrr |
|---|---|---|---|
| faiss (mpnet) | 0.348 | 0.84 | 0.608 |
| tfidf | 0.500 | 0.92 | 0.609 |

**Honest read.** The current corpus is mostly old Hacker News "Who is hiring?" comments, which are short and keyword-dense; TF-IDF wins on coarse retrieval (`hit_rate`, `recall@k`) while MRR is a tie. FAISS does meaningfully better on a few semantic-leaning domains (`backend-go`, `frontend-react`, `security`), confirming the embeddings add value once retrieval is in the right neighbourhood. With a richer scraped corpus (longer JD prose, less acronym soup) we'd expect the semantic gap to widen — the `all-mpnet-base-v2` model also has a 384-token cap and silently truncates ~20% of remoteok postings, capping its upside on this corpus.

## BYO LLM keys

By default the API calls a local Ollama at `http://localhost:11434` with `llama3.1`. Switch in the UI sidebar:

- `openai` (`gpt-4o-mini` default) — needs an API key.
- `anthropic` (`claude-haiku-4-5` default) — needs an API key.

Keys are passed per request, never persisted to disk and never logged. They are held in process memory only for the duration of one `/match` call and forwarded to the chosen provider's SDK.

## Security caveats

This is a local-development portfolio project, not a hardened service. Specifically:

- **No authentication.** The FastAPI `/match` endpoint is open. Do not expose it on a public interface without putting auth (e.g. a reverse proxy with basic auth or an API key check) in front of it.
- **API keys travel over plain HTTP** from the Streamlit UI to the FastAPI backend. Keep both on localhost (or a trusted private network) — do not run the UI on a different machine over an untrusted link.
- **CV text is sent to your chosen LLM provider** (OpenAI / Anthropic / your local Ollama). Treat the CV the same way you treat any prompt to that provider.
- **No rate limiting.** Anyone who can reach the API can submit large CV bodies (capped at 50k chars) and spend your LLM quota.

The scrapers fetch fixed third-party URLs (`remoteok.com`, `hn.algolia.com`); no user-controlled URL is ever passed to `requests.get`.

## Project layout

```
src/job_matcher/   scrapers, embed, FAISS index, LLM adapters, FastAPI
streamlit_app/     thin HTTP client UI
evals/             dataset, metrics, runner with tfidf baseline
docker/            Dockerfiles + Postgres init
tests/             unit tests (LLM is faked)
```

## Tests

```bash
pytest -q
ruff check .
```
