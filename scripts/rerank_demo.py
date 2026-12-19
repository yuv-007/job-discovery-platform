"""Phase 5 demo: compares Stage 1 Qdrant search vs Stage 2 Cross-Encoder reranking."""

import logging

from job_platform.core.config import get_settings
from job_platform.core.logging import configure_logging
from job_platform.db.qdrant import get_qdrant_client
from job_platform.domain.schemas import CandidateProfile, WorkMode
from job_platform.ingestion.repository import JobRepository
from job_platform.retrieval.embeddings import GeminiEmbedder
from job_platform.retrieval.reranker import CrossEncoderReranker
from job_platform.retrieval.semantic import SemanticRetriever


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("rerank_demo")

    retriever = SemanticRetriever(
        qdrant_client=get_qdrant_client(settings),
        collection_name=settings.qdrant_collection_name,
        embedder=GeminiEmbedder(settings),
        repository=JobRepository(settings.sqlite_db_path),
    )
    reranker = CrossEncoderReranker(model_name=settings.cross_encoder_model)

    candidate = CandidateProfile(
        candidate_id="demo-cand-1",
        name="Yuvraj",
        target_roles=["AI Engineer", "RAG Engineer"],
        skills=["Python", "FastAPI", "RAG", "Qdrant", "Docker"],
        years_experience=2.0,
        preferred_work_modes=[WorkMode.REMOTE, WorkMode.HYBRID],
        summary="Building semantic search, embeddings, and RAG backend systems.",
    )

    stage1 = retriever.search_for_candidate(
        candidate, top_k=settings.retrieval_top_k
    )
    logger.info("=== Stage 1 (Qdrant Bi-Encoder Top 5 of %d) ===", len(stage1))
    for rank, hit in enumerate(stage1[:5], start=1):
        logger.info(
            "Stage1 #%d [semantic=%.4f] %s @ %s",
            rank,
            hit.semantic_score,
            hit.job.title,
            hit.job.company,
        )

    stage2 = reranker.rerank_for_candidate(
        candidate, stage1, top_k=settings.rerank_top_k
    )
    logger.info("=== Stage 2 (Cross-Encoder Reranked Top 5) ===")
    for rank, hit in enumerate(stage2[:5], start=1):
        logger.info(
            "Stage2 #%d [rerank=%.4f | semantic=%.4f] %s @ %s",
            rank,
            hit.rerank_score,
            hit.semantic_score,
            hit.job.title,
            hit.job.company,
        )


if __name__ == "__main__":
    main()
