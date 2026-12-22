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
  - `matching/`: Hard constraint filtering, exact skill overlap, preference scoring, and unified 3-stage `JobDiscoveryPipeline`.
  - `rag/`: Grounded RAG prompt builder, `JobAssistant`, SQLite candidate/conversation persistence (`context_store.py`), resume parser (`profile_parser.py`), and terminal chat interface.
  - `evaluation/`: Retrieval & ranking evaluation (`Precision@K`, `Recall@K`, `NDCG@K`), stage comparison (`PipelineEvaluator`), and SQLite run logging.
  - `api/`: FastAPI REST server (`schemas.py`, `app.py`) with interactive Swagger UI at `/docs`.

---

## Phase-by-Phase Progress Log

| Phase | Topic | Status | Key Files |
| :--- | :--- | :--- | :--- |
| 1 | Project architecture & environment setup | Done | `core/config.py`, `domain/schemas.py`, `db/sqlite.py`, `db/qdrant.py`, `docker-compose.yml` |
| 2 | Job description ingestion, parsing & live API fetchers | Done | `ingestion/cleaner.py`, `ingestion/parser.py`, `ingestion/fetchers.py`, `ingestion/repository.py`, `ingestion/pipeline.py` |
| 3 | Gemini embeddings & Qdrant indexing | Done | `retrieval/embeddings.py`, `retrieval/qdrant_index.py`, `scripts/index_jobs.py` |
| 4 | Semantic retrieval & metadata filtering | Done | `retrieval/semantic.py`, `scripts/search_demo.py` |
| 5 | Cross-encoder reranking | Done | `retrieval/reranker.py`, `scripts/rerank_demo.py` |
| 6 | Personalised matching algorithm | Done | `matching/scorer.py`, `matching/pipeline.py`, `scripts/match_demo.py` |
| 7 | RAG-based conversational assistant | Done | `rag/prompts.py`, `rag/assistant.py`, `scripts/chat_demo.py` |
| 8 | Persistent candidate context | Done | `rag/context_store.py`, `rag/profile_parser.py`, `rag/assistant.py` (`chat`) |
| 9 | Evaluation (`Recall@K`, `Precision@K`, `NDCG@K`) | Done | `evaluation/metrics.py`, `evaluation/runner.py`, `samples/eval_cases.json`, `scripts/evaluate_pipeline.py` |
| 10 | FastAPI integration & Dockerisation | Done | `api/schemas.py`, `api/app.py`, `Dockerfile`, `docker-compose.yml` |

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

### Phase 6: Personalised Matching Algorithm
- **Hybrid Scorer & Constraints (`matching/scorer.py`)**: Applies hard eligibility rules (`enforce_experience` with stretch buffer, `enforce_salary`, optional `work_mode`/`location`) and combines 4 weighted signals (`rerank_score`, `semantic_score`, `skill_match_score`, `preference_score`) into `MatchResult` with explicit `matched_skills`, `missing_skills`, and human-readable `explanation`.
- **Unified Pipeline (`matching/pipeline.py`)**: `JobDiscoveryPipeline` connects Stage 1 Qdrant retrieval → Stage 2 ONNX reranking → Stage 3 personalised matching in one call (including optional `user_query` focus for chat).

### Phase 7: RAG-Based Conversational Assistant
- **Grounded Prompts (`rag/prompts.py`)**: Formats `CandidateProfile`, recent `ChatTurn` history, and retrieved `MatchResult` evidence with strict anti-hallucination rules (`SYSTEM_INSTRUCTION`).
- **Conversational Assistant (`rag/assistant.py` & `scripts/chat_demo.py`)**: `JobAssistant` retrieves top matched jobs via `JobDiscoveryPipeline`, generates grounded recommendations with `gemini-3.5-flash-lite`, tracks cited `job_id`s, and provides an interactive terminal chat loop.

### Phase 8: Persistent Candidate Context
- **SQLite Context Store (`rag/context_store.py`)**: `CandidateRepository` and `ConversationRepository` persist profiles (`candidates` table) and multi-turn chat logs (`conversations`, `messages` tables) across restarts.
- **Resume / Bio Parser (`rag/profile_parser.py`)**: Extracts `CandidateProfile` fields from unstructured resume/bio text offline (`parse_resume_text`) or via Gemini (`parse_resume_with_gemini`).
- **Stateful Chat (`JobAssistant.chat` & `scripts/chat_demo.py`)**: Loads saved profiles and past conversation history automatically, and saves each turn back into SQLite.

### Phase 9: Evaluation (`Recall@K`, `Precision@K`, `NDCG@K`)
- **IR Metrics (`evaluation/metrics.py`)**: Implements `precision_at_k`, `recall_at_k`, and graded `ndcg_at_k`.
- **Stage Comparison (`evaluation/runner.py`, `samples/eval_cases.json`, `scripts/evaluate_pipeline.py`)**: Compares Stage 1 (Qdrant) vs. Stage 2 (ONNX Cross-Encoder) vs. Stage 3 (`PersonalisedMatcher`) across 5 labeled candidate cases and logs runs into SQLite (`evaluation_runs` table).

### Phase 10: FastAPI Integration & Dockerisation
- **REST API (`api/app.py`, `api/schemas.py`)**: Exposes `/health`, `/jobs`, `/jobs/ingest/raw`, `/jobs/ingest/live`, `/jobs/index`, `/candidates`, `/candidates/parse-resume`, `/candidates/upload-resume` (real `.pdf`/`.txt`/`.md` file picker), `/match`, `/chat`, `/conversations/{id}`, and `/evaluations`, with interactive Swagger docs at `/docs`.
- **Containerisation (`Dockerfile`, `.dockerignore`, `docker-compose.yml`)**: Packages the FastAPI service (`python:3.12-slim`) alongside `qdrant` in one `docker compose up --build` stack sharing `./data` and `./qdrant_storage`.

---

## Live Benchmark Results (35 Indexed Jobs)

### 1. Live Phase 6 Match Results (`scripts\match_demo.py`)

For the 2-year AI/RAG Engineer profile (`Python, FastAPI, RAG, Qdrant, Docker`, `min_salary=$90k`), `PersonalisedMatcher` filtered out **7 ineligible jobs** (such as 8-year `Lead AI Architect`) and ranked the top 5 with plain-English explanations:

1. **`84%` — Generative AI & RAG Engineer @ SynthMind AI** (`final=0.835`, `rerank=0.992`, `sem=0.786`, `skill=0.525`, `pref=1.000`)  
   *Matched 3/6 required skills (`Python`, `RAG`, `FastAPI`); missing `LLMs`, `Embeddings`, `Vector Databases`; matches `remote`.*
2. **`78%` — Machine Learning Engineer (NLP & Search) @ Vektor Labs** (`final=0.776`)
3. **`74%` — Full-Stack AI Application Developer @ CopilotWorks** (`final=0.736`)
4. **`70%` — Backend Python Engineer @ FinLedger** (`final=0.702`)
5. **`68%` — Python API & Automation Engineer @ FlowOps** (`final=0.679`)

### 2. Live Phase 9 Evaluation Scores (`scripts\evaluate_pipeline.py`, `K = 3`)

Measured across all 5 benchmark cases in `samples/eval_cases.json` and logged into SQLite's `evaluation_runs` table:

| Pipeline Stage | `Precision@3` | `Recall@3` | `NDCG@3` |
| :--- | :---: | :---: | :---: |
| **`stage1_semantic`** *(Qdrant only)* | `0.6000` | `0.6667` | `0.8934` |
| **`stage2_reranked`** *(Qdrant + ONNX Cross-Encoder)* | `0.5333` | `0.6000` | `0.7821` |
| **`stage3_personalised`** *(Full 3-Stage Pipeline)* | **`0.7333`** | **`0.8333`** | **`0.9467`** |

- **Why `stage2_reranked` dipped slightly (`0.89` → `0.78`):** `ms-marco-MiniLM-L-12-v2` is a general web-search Cross-Encoder—it promotes senior/lead roles that share lots of buzzwords even when the candidate doesn't have 5–8 years of experience.
- **Why `stage3_personalised` jumped to `0.9467` NDCG@3 and `0.8333` Recall@3:** Phase 6's hard experience/salary filters + exact skill matching weeded out the ineligible roles and pushed the *truly right* jobs straight into the top 3.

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

# 7. Run semantic search, reranking, matching, terminal RAG chat & evaluation
.\.venv\Scripts\python.exe scripts\search_demo.py
.\.venv\Scripts\python.exe scripts\rerank_demo.py
.\.venv\Scripts\python.exe scripts\match_demo.py
.\.venv\Scripts\python.exe scripts\chat_demo.py
.\.venv\Scripts\python.exe scripts\evaluate_pipeline.py

# 8. Run FastAPI locally OR run the full Docker stack (FastAPI + Qdrant)
.\.venv\Scripts\python.exe -m uvicorn job_platform.api.app:app --reload
# Or with Docker Compose:
docker compose up -d --build
# Open http://localhost:8000/docs in your browser
```
