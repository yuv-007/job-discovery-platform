"""Phase 6 demo: runs the full 3-stage discovery pipeline on live indexed jobs."""

import logging

from job_platform.core.config import get_settings
from job_platform.core.logging import configure_logging
from job_platform.domain.schemas import CandidateProfile, WorkMode
from job_platform.matching.pipeline import JobDiscoveryPipeline


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("match_demo")

    pipeline = JobDiscoveryPipeline.from_settings(settings)

    candidate = CandidateProfile(
        candidate_id="demo-cand-1",
        name="Yuvraj",
        target_roles=["AI Engineer", "RAG Engineer"],
        skills=["Python", "FastAPI", "RAG", "Qdrant", "Docker"],
        years_experience=2.0,
        preferred_work_modes=[WorkMode.REMOTE, WorkMode.HYBRID],
        min_salary=90000,
        summary="Building semantic search, embeddings, and RAG backend systems.",
    )

    matches = pipeline.discover_jobs(
        candidate,
        retrieval_top_k=settings.retrieval_top_k,
        rerank_top_k=15,
        final_top_k=5,
    )

    logger.info("=== Phase 6 Personalised Top %d Matches ===", len(matches))
    for rank, match in enumerate(matches, start=1):
        s = match.scores
        logger.info(
            "#%d [final=%.3f | rerank=%.3f | sem=%.3f | skill=%.3f | pref=%.3f] %s @ %s",
            rank,
            s.final_score,
            s.rerank_score or 0.0,
            s.semantic_score,
            s.skill_match_score or 0.0,
            s.preference_score or 0.0,
            match.job.title,
            match.job.company,
        )
        logger.info("   -> %s", match.explanation)


if __name__ == "__main__":
    main()
