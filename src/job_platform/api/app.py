"""Phase 10: FastAPI application exposing ingestion, indexing, matching, and RAG chat."""

from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile

from job_platform import __version__
from job_platform.api.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationHistoryResponse,
    HealthResponse,
    IndexResponse,
    IngestLiveRequest,
    IngestRawRequest,
    IngestResponse,
    JobListResponse,
    MatchRequest,
    MatchResponse,
    ResumeParseRequest,
)
from job_platform.core.config import Settings, get_settings
from job_platform.core.logging import configure_logging
from job_platform.db.qdrant import check_qdrant_health, get_qdrant_client
from job_platform.db.sqlite import check_sqlite_health, init_db
from job_platform.domain.schemas import CandidateProfile
from job_platform.evaluation.runner import EvaluationRepository
from job_platform.ingestion.pipeline import IngestionPipeline
from job_platform.ingestion.repository import JobRepository
from job_platform.matching.pipeline import JobDiscoveryPipeline
from job_platform.rag.assistant import JobAssistant
from job_platform.rag.context_store import CandidateRepository, ConversationRepository
from job_platform.rag.profile_parser import (
    extract_text_from_resume_bytes,
    parse_resume_text,
    parse_resume_with_gemini,
)
from job_platform.retrieval.embeddings import GeminiEmbedder
from job_platform.retrieval.qdrant_index import QdrantJobIndexer


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""

    def resolve_settings() -> Settings:
        return settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        active_settings = resolve_settings()
        configure_logging(active_settings.log_level)
        init_db(active_settings.sqlite_db_path)
        yield

    app = FastAPI(
        title="AI-Powered Job Discovery & Matching Platform",
        version=__version__,
        description=(
            "Semantic job ingestion, Gemini embeddings, Qdrant search, "
            "ONNX Cross-Encoder reranking, personalised matching, and RAG assistant."
        ),
        lifespan=lifespan,
    )

    def get_job_repo(
        settings: Settings = Depends(resolve_settings),
    ) -> JobRepository:
        return JobRepository(settings.sqlite_db_path)

    def get_candidate_repo(
        settings: Settings = Depends(resolve_settings),
    ) -> CandidateRepository:
        return CandidateRepository(settings.sqlite_db_path)

    def get_conversation_repo(
        settings: Settings = Depends(resolve_settings),
    ) -> ConversationRepository:
        return ConversationRepository(settings.sqlite_db_path)

    def get_eval_repo(
        settings: Settings = Depends(resolve_settings),
    ) -> EvaluationRepository:
        return EvaluationRepository(settings.sqlite_db_path)

    def get_ingestion_pipeline(
        settings: Settings = Depends(resolve_settings),
    ) -> IngestionPipeline:
        return IngestionPipeline(settings)

    def get_indexer(
        settings: Settings = Depends(resolve_settings),
    ) -> QdrantJobIndexer:
        return QdrantJobIndexer(
            client=get_qdrant_client(settings),
            collection_name=settings.qdrant_collection_name,
            vector_size=settings.embedding_dimension,
        )

    def get_embedder(
        settings: Settings = Depends(resolve_settings),
    ) -> GeminiEmbedder:
        return GeminiEmbedder(settings)

    def get_discovery_pipeline(
        settings: Settings = Depends(resolve_settings),
    ) -> JobDiscoveryPipeline:
        return JobDiscoveryPipeline.from_settings(settings)

    def get_assistant(
        settings: Settings = Depends(resolve_settings),
    ) -> JobAssistant:
        return JobAssistant(settings)

    # Expose dependency callables so tests can override them cleanly.
    app.state.deps = {
        "settings": resolve_settings,
        "job_repo": get_job_repo,
        "candidate_repo": get_candidate_repo,
        "conversation_repo": get_conversation_repo,
        "eval_repo": get_eval_repo,
        "ingestion_pipeline": get_ingestion_pipeline,
        "indexer": get_indexer,
        "embedder": get_embedder,
        "discovery_pipeline": get_discovery_pipeline,
        "assistant": get_assistant,
    }

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "app": resolve_settings().app_name,
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health", response_model=HealthResponse)
    def health(settings: Settings = Depends(resolve_settings)) -> HealthResponse:
        sqlite_status = check_sqlite_health(settings.sqlite_db_path)
        qdrant_status = check_qdrant_health(get_qdrant_client(settings))
        overall = (
            "ok"
            if sqlite_status.get("status") == "ok"
            and qdrant_status.get("status") == "ok"
            else "degraded"
        )
        return HealthResponse(
            status=overall, sqlite=sqlite_status, qdrant=qdrant_status
        )

    @app.get("/jobs", response_model=JobListResponse)
    def list_jobs(
        only_unindexed: bool = False,
        limit: int = Query(default=50, ge=1, le=200),
        job_repo: JobRepository = Depends(get_job_repo),
    ) -> JobListResponse:
        jobs = job_repo.list_jobs(only_unindexed=only_unindexed)
        return JobListResponse(total=len(jobs), jobs=jobs[:limit])

    @app.post("/jobs/ingest/raw", response_model=IngestResponse)
    def ingest_raw_jobs(
        payload: IngestRawRequest,
        pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
        indexer: QdrantJobIndexer = Depends(get_indexer),
        embedder: GeminiEmbedder = Depends(get_embedder),
    ) -> IngestResponse:
        items = [item.model_dump() for item in payload.items]
        jobs = pipeline.ingest_raw_texts(items, use_llm=payload.use_llm)
        indexed_count = 0
        if payload.auto_index and jobs:
            indexed_count = indexer.index_unindexed_jobs(pipeline.repository, embedder)
        return IngestResponse(
            ingested_count=len(jobs),
            indexed_count=indexed_count,
            job_ids=[j.job_id for j in jobs],
        )

    @app.post("/jobs/ingest/live", response_model=IngestResponse)
    def ingest_live_jobs(
        payload: IngestLiveRequest,
        pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
        indexer: QdrantJobIndexer = Depends(get_indexer),
        embedder: GeminiEmbedder = Depends(get_embedder),
    ) -> IngestResponse:
        jobs = []
        if payload.source in {"remotive", "both"}:
            jobs.extend(
                pipeline.ingest_from_remotive(
                    search=payload.search,
                    category=None if payload.search else "software-dev",
                    limit=payload.limit,
                )
            )
        if payload.source in {"arbeitnow", "both"}:
            jobs.extend(pipeline.ingest_from_arbeitnow(limit=payload.limit))

        indexed_count = 0
        if payload.auto_index and jobs:
            indexed_count = indexer.index_unindexed_jobs(pipeline.repository, embedder)

        return IngestResponse(
            ingested_count=len(jobs),
            indexed_count=indexed_count,
            job_ids=[j.job_id for j in jobs],
        )

    @app.post("/jobs/index", response_model=IndexResponse)
    def index_pending_jobs(
        job_repo: JobRepository = Depends(get_job_repo),
        indexer: QdrantJobIndexer = Depends(get_indexer),
        embedder: GeminiEmbedder = Depends(get_embedder),
    ) -> IndexResponse:
        newly_indexed = indexer.index_unindexed_jobs(job_repo, embedder)
        return IndexResponse(
            newly_indexed=newly_indexed,
            total_vectors_in_qdrant=indexer.collection_count(),
        )

    @app.post("/candidates", response_model=CandidateProfile)
    def upsert_candidate(
        profile: CandidateProfile,
        candidate_repo: CandidateRepository = Depends(get_candidate_repo),
    ) -> CandidateProfile:
        return candidate_repo.upsert_candidate(profile)

    @app.post("/candidates/parse-resume", response_model=CandidateProfile)
    def parse_and_save_resume(
        payload: ResumeParseRequest,
        settings: Settings = Depends(resolve_settings),
        candidate_repo: CandidateRepository = Depends(get_candidate_repo),
    ) -> CandidateProfile:
        if payload.use_llm:
            profile = parse_resume_with_gemini(
                payload.raw_resume,
                settings=settings,
                candidate_id=payload.candidate_id,
            )
            if payload.name and not profile.name:
                profile.name = payload.name
            if payload.min_salary is not None and profile.min_salary is None:
                profile.min_salary = payload.min_salary
        else:
            profile = parse_resume_text(
                payload.raw_resume,
                candidate_id=payload.candidate_id,
                name=payload.name,
                min_salary=payload.min_salary,
            )
        return candidate_repo.upsert_candidate(profile)

    @app.post("/candidates/upload-resume", response_model=CandidateProfile)
    async def upload_resume_file(
        file: UploadFile = File(...),
        candidate_id: str = Form("default"),
        use_llm: bool = Form(True),
        settings: Settings = Depends(resolve_settings),
        candidate_repo: CandidateRepository = Depends(get_candidate_repo),
    ) -> CandidateProfile:
        """Upload a .pdf, .txt, or .md resume and auto-extract CandidateProfile."""
        raw_bytes = await file.read()
        try:
            extracted_text = extract_text_from_resume_bytes(
                raw_bytes, file.filename or "resume.pdf"
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved_id = candidate_id.strip() or "default"
        if use_llm:
            try:
                profile = parse_resume_with_gemini(
                    extracted_text,
                    settings=settings,
                    candidate_id=resolved_id,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Gemini resume extraction failed: {exc}",
                ) from exc
        else:
            profile = parse_resume_text(
                extracted_text,
                candidate_id=resolved_id,
            )
        return candidate_repo.upsert_candidate(profile)

    @app.get("/candidates/{candidate_id}", response_model=CandidateProfile)
    def get_candidate(
        candidate_id: str,
        candidate_repo: CandidateRepository = Depends(get_candidate_repo),
    ) -> CandidateProfile:
        profile = candidate_repo.get_candidate(candidate_id)
        if profile is None:
            raise HTTPException(
                status_code=404, detail=f"Candidate '{candidate_id}' not found."
            )
        return profile

    @app.post("/match", response_model=MatchResponse)
    def match_jobs(
        payload: MatchRequest,
        settings: Settings = Depends(resolve_settings),
        candidate_repo: CandidateRepository = Depends(get_candidate_repo),
        pipeline: JobDiscoveryPipeline = Depends(get_discovery_pipeline),
    ) -> MatchResponse:
        profile = candidate_repo.get_candidate(payload.candidate_id)
        if profile is None:
            raise HTTPException(
                status_code=404,
                detail=f"Candidate '{payload.candidate_id}' not found. Save a profile first.",
            )
        matches = pipeline.discover_jobs(
            profile,
            user_query=payload.user_query,
            retrieval_top_k=settings.retrieval_top_k,
            rerank_top_k=max(payload.top_k * 3, 15),
            final_top_k=payload.top_k,
            retrieval_filters=payload.retrieval_filters,
            matching_constraints=payload.matching_constraints,
        )
        return MatchResponse(
            candidate_id=payload.candidate_id,
            count=len(matches),
            matches=matches,
        )

    @app.post("/chat", response_model=ChatResponse)
    def chat_with_assistant(
        payload: ChatRequest,
        assistant: JobAssistant = Depends(get_assistant),
    ) -> ChatResponse:
        try:
            result = assistant.chat(
                payload.question,
                candidate_id=payload.candidate_id,
                conversation_id=payload.conversation_id,
                top_k=payload.top_k,
                retrieval_filters=payload.retrieval_filters,
                matching_constraints=payload.matching_constraints,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return ChatResponse(
            conversation_id=result.conversation_id,
            candidate_id=result.candidate_id,
            answer=result.answer,
            cited_job_ids=result.cited_job_ids,
            matches=result.matches,
        )

    @app.get(
        "/conversations/{conversation_id}",
        response_model=ConversationHistoryResponse,
    )
    def get_conversation_history(
        conversation_id: str,
        limit: int = Query(default=20, ge=1, le=100),
        conversation_repo: ConversationRepository = Depends(get_conversation_repo),
    ) -> ConversationHistoryResponse:
        turns = conversation_repo.get_history(conversation_id, limit=limit)
        return ConversationHistoryResponse(conversation_id=conversation_id, turns=turns)

    @app.get("/evaluations")
    def list_evaluation_runs(
        limit: int = Query(default=20, ge=1, le=100),
        eval_repo: EvaluationRepository = Depends(get_eval_repo),
    ) -> dict[str, Any]:
        runs = eval_repo.list_runs(limit=limit)
        return {"count": len(runs), "runs": runs}

    return app


app = create_app()
