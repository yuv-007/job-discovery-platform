# AI-Powered Job Discovery & Matching Platform

End-to-end semantic job discovery, cross-encoder reranking, personalised matching, and RAG-based conversational assistant.

## Architecture Overview

- **Dual Storage**:
  - **SQLite (`data/job_platform.db`)**: Source-of-truth structured records (`jobs`, `candidates`, `conversations`, `messages`, `evaluation_runs`).
  - **Qdrant (`http://localhost:6333`)**: Vector embeddings (`jobs_v1`, 768 dims, Cosine distance) and filterable payloads keyed by `job_id`.
- **Modular Pipeline (`src/job_platform/`)**:
  - `core/`: Centralised configuration (`pydantic-settings`) and logging.
  - `domain/`: Shared Pydantic domain models (`JobPosting`, `CandidateProfile`, `ScoreBreakdown`, `MatchResult`).
  - `db/`: SQLite schema/connection management and Qdrant client helpers.
  - `ingestion/`: Text cleaning, skill normalization, hybrid parsing, live public API fetchers, and SQLite job repository.
  - `retrieval/`: Gemini embeddings (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`), Qdrant indexing, semantic retrieval, and Cross-Encoder reranking.
  - `matching/`, `rag/`, `evaluation/`, `api/`: Upcoming phases (Phases 6–10).

---

## Phase-by-Phase Progress Log

| Phase | Topic | Status | Key Files |
| :--- | :--- | :--- | :--- |
| 1 | Project architecture & environment setup | Done | `core/config.py`, `domain/schemas.py`, `db/sqlite.py`, `db/qdrant.py`, `docker-compose.yml` |
| 2 | Job description ingestion, parsing & live API fetchers | Done | `ingestion/cleaner.py`, `ingestion/parser.py`, `ingestion/fetchers.py`, `ingestion/repository.py`, `ingestion/pipeline.py` |
| 3 | Gemini embeddings & Qdrant indexing | Done | `retrieval/embeddings.py`, `retrieval/qdrant_index.py`, `scripts/index_jobs.py` |
| 4 | Semantic retrieval & metadata filtering | Done | `retrieval/semantic.py`, `scripts/search_demo.py` |
| 5 | Cross-encoder reranking | Done | `retrieval/reranker.py`, `scripts/rerank_demo.py` |
| 6 | Personalised matching algorithm | Next | — |
| 7 | RAG-based conversational assistant | Pending | — |
| 8 | Persistent candidate context | Pending | — |
| 9 | Evaluation (`Recall@K`, `Precision@K`, `NDCG@K`) | Pending | — |
| 10 | FastAPI integration & Dockerisation | Pending | — |

---

## Phase Highlights

### Phase 1: Project Architecture & Environment Setup
- Set up `.venv` (Python 3.14) with `pyproject.toml`, `requirements.txt`, `.env` / `.env.example`, and Qdrant in `docker-compose.yml` (persisted via `./qdrant_storage:/qdrant/storage`).
- Implemented typed `Settings` (`pydantic-settings`), domain contracts (`JobPosting`, `CandidateProfile`, `ScoreBreakdown`, `MatchResult`), SQLite schema (`init_db`), and health checks (`scripts/phase1_smoke_check.py`).

### Phase 2: Job Ingestion, Parsing & Live Job Fetching
- **Cleaning & Normalization (`cleaner.py`)**: Strips HTML tags and EEO footers, normalizes skill aliases (`k8s` → `Kubernetes`, `postgres` → `PostgreSQL`, `sklearn` → `scikit-learn`), and builds deterministic `job_id` hashes.
- **Hybrid Parsing (`parser.py`)**: Supports structured JSON (`parse_structured_record`), offline rule-based extraction (`parse_raw_job_text`), and optional Gemini JSON extraction (`parse_with_gemini`).
- **Live Public APIs (`fetchers.py`)**: Fetches real jobs with no API keys required from **Remotive** and **Arbeitnow**, alongside curated seed jobs (`samples/sample_jobs.json`).
- **SQLite Persistence (`repository.py`)**: Upserts jobs into `data/job_platform.db` with `is_indexed = 0` so indexing stays decoupled and resumable.

### Phase 3: Gemini Embeddings & Qdrant Indexing
- **Embeddings (`embeddings.py`)**: Formats each `JobPosting` into a structured text block (`build_job_embedding_text`), generates 768-dim vectors via `gemini-embedding-001` in batches (`RETRIEVAL_DOCUMENT` for jobs, `RETRIEVAL_QUERY` for queries), and L2-normalizes vectors.
- **Vector Indexing (`qdrant_index.py`)**: Creates the `jobs_v1` Qdrant collection (`Distance.COSINE` + payload filter indexes), maps `job_id` to deterministic UUID5 point IDs, upserts vectors, and flips `is_indexed = 1` in SQLite.

### Phase 4: Semantic Retrieval
- **Query & Filter Engine (`semantic.py`)**: Converts a `CandidateProfile` or free-text query into a semantic query (`build_candidate_query_text`), pushes optional metadata filters (`work_modes`, `experience_levels`, `required_skills_any`, `min_salary`, `max_years_experience`) into Qdrant (`query_points`), and hydrates full `JobPosting` records from SQLite (`get_jobs_by_ids`).

### Phase 5: Cross-Encoder Reranking
- **Stage 2 Pairwise Reranker (`reranker.py`)**: Uses a lightweight ONNX Cross-Encoder (`ms-marco-MiniLM-L-12-v2` via `onnxruntime` + `tokenizers`, no PyTorch bloat) to read the candidate query and each Stage 1 job posting together, re-scoring and reordering the top candidates into the sharpest `top_k` results (`RerankedJob`).

---

## Quick Start Commands

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt -e .

# 3. Copy environment template and add GEMINI_API_KEY in .env
Copy-Item .env.example .env

# 4. Start Qdrant (requires Docker Desktop running)
docker compose up -d qdrant

# 5. Run all unit tests
.\.venv\Scripts\python.exe -m pytest

# 6. Ingest jobs (sample + live Remotive & Arbeitnow) and index into Qdrant
.\.venv\Scripts\python.exe scripts\ingest_sample_jobs.py
.\.venv\Scripts\python.exe scripts\fetch_live_jobs.py
.\.venv\Scripts\python.exe scripts\index_jobs.py

# 7. Run semantic search & cross-encoder rerank demos
.\.venv\Scripts\python.exe scripts\search_demo.py
.\.venv\Scripts\python.exe scripts\rerank_demo.py
```
