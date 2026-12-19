"""Phase 4 demo: runs a live semantic search against Qdrant + SQLite."""

import logging

from job_platform.core.config import get_settings
from job_platform.core.logging import configure_logging
from job_platform.db.qdrant import get_qdrant_client
from job_platform.domain.schemas import CandidateProfile, WorkMode
from job_platform.ingestion.repository import JobRepository
from job_platform.retrieval.embeddings import GeminiEmbedder
from job_platform.retrieval.semantic import RetrievalFilters, SemanticRetriever


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("search_demo")

    retriever = SemanticRetriever(
        qdrant_client=get_qdrant_client(settings),
        collection_name=settings.qdrant_collection_name,
        embedder=GeminiEmbedder(settings),
        repository=JobRepository(settings.sqlite_db_path),
    )

    sample_candidate = CandidateProfile(
        candidate_id="demo-cand-1",
        name="Yuvraj",
        target_roles=["AI Engineer", "Machine Learning Engineer"],
        skills=["Python", "FastAPI", "RAG", "Qdrant", "Docker"],
        years_experience=2.0,
        preferred_work_modes=[WorkMode.REMOTE, WorkMode.HYBRID],
        summary="Looking to build semantic search, embeddings, and RAG backend systems.",
    )

    logger.info("=== Top 5 Semantic Matches for Candidate Profile ===")
    matches = retriever.search_for_candidate(sample_candidate, top_k=5)
    for rank, hit in enumerate(matches, start=1):
        logger.info(
            "#%d [score=%.4f] %s @ %s (%s) | skills=%s",
            rank,
            hit.semantic_score,
            hit.job.title,
            hit.job.company,
            hit.job.work_mode.value if hit.job.work_mode else "unspecified",
            hit.job.required_skills[:5],
        )

    logger.info("=== Top 3 Remote-Only Filtered Matches ===")
    remote_matches = retriever.search_for_candidate(
        sample_candidate,
        top_k=3,
        filters=RetrievalFilters(work_modes=[WorkMode.REMOTE]),
    )
    for rank, hit in enumerate(remote_matches, start=1):
        logger.info(
            "#%d [score=%.4f] %s @ %s (work_mode=%s)",
            rank,
            hit.semantic_score,
            hit.job.title,
            hit.job.company,
            hit.job.work_mode.value if hit.job.work_mode else "unspecified",
        )


if __name__ == "__main__":
    main()
