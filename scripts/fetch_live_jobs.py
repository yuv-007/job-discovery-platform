"""Fetches live job postings from free public APIs (Remotive & Arbeitnow) into SQLite."""

import logging

from job_platform.core.config import get_settings
from job_platform.core.logging import configure_logging
from job_platform.ingestion.pipeline import IngestionPipeline


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("fetch_live_jobs")

    pipeline = IngestionPipeline(settings)

    remotive_jobs = pipeline.ingest_from_remotive(category="software-dev", limit=10)
    arbeitnow_jobs = pipeline.ingest_from_arbeitnow(limit=10)

    logger.info(
        "Fetched %d Remotive + %d Arbeitnow live jobs. Total jobs in SQLite: %d.",
        len(remotive_jobs),
        len(arbeitnow_jobs),
        pipeline.repository.count_jobs(),
    )

    for job in (remotive_jobs[:3] + arbeitnow_jobs[:3]):
        logger.info(
            "Sample live job -> [%s] %s @ %s | work_mode=%s | skills=%s",
            job.job_id,
            job.title,
            job.company,
            job.work_mode.value if job.work_mode else "unknown",
            job.required_skills[:6],
        )


if __name__ == "__main__":
    main()
