"""Ingests the sample job dataset into SQLite for local development and testing."""

import logging
from pathlib import Path

from job_platform.core.config import get_settings
from job_platform.core.logging import configure_logging
from job_platform.ingestion.pipeline import IngestionPipeline


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("ingest_sample_jobs")

    sample_path = Path("samples/sample_jobs.json")
    pipeline = IngestionPipeline(settings)
    jobs = pipeline.ingest_json_file(sample_path)

    unindexed = pipeline.repository.list_jobs(only_unindexed=True)
    logger.info(
        "Ingested %d jobs. Total in SQLite: %d. Waiting for Phase 3 indexing: %d.",
        len(jobs),
        pipeline.repository.count_jobs(),
        len(unindexed),
    )


if __name__ == "__main__":
    main()
