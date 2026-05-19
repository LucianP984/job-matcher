# Job Matcher

RAG-based job recommendation system. Scrapes job listings from public sources, embeds them with sentence-transformers, retrieves top matches against an uploaded CV, and uses an LLM to explain the fit and identify skill gaps.

## Local development

Requires Docker and Python 3.11+.

```bash
cp .env.example .env
docker compose up -d                 # start Postgres (port 5433)
pip install -e ".[dev]"              # install package + dev deps
python -m job_matcher.ingest         # scrape HN Who's Hiring + RemoteOK
pytest
```

## Status

- Week 1: Scaffold + Postgres + scrapers ← *current*
- Week 2: Embeddings + FAISS retrieval
- Week 3: LLM Protocol (Ollama + BYO-key OpenAI/Anthropic) + FastAPI
- Week 4: Eval framework + Streamlit UI + Dockerfile
