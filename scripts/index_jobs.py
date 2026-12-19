"""Embeds unindexed jobs from SQLite using Gemini and indexes them into Qdrant."""

import logging
import sys

from job_platform.core.config import get_settings
from job_platform.core.logging import configure_logging
from job_platform.db.qdrant import get_qdrant_client
from job_platform.ingestion.repository import JobRepository
from job_platform.retrieval.embeddings import GeminiEmbedder
from job_platform.retrieval.qdrant_index import QdrantJobIndexer


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("index_jobs")

    try:
        settings.require_gemini_api_key()
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    repository = JobRepository(settings.sqlite_db_path)
    qdrant_client = get_qdrant_client(settings)
    embedder = GeminiEmbedder(settings)
    indexer = QdrantJobIndexer(
        client=qdrant_client,
        collection_name=settings.qdrant_collection_name,
        vector_size=settings.embedding_dimension,
    )

    indexed = indexer.index_unindexed_jobs(repository, embedder)
    logger.info(
        "Indexed %d new jobs. Total vectors in Qdrant '%s': %d.",
        indexed,
        settings.qdrant_collection_name,
        indexer.collection_count(),
    )


if __name__ == "__main__":
    main()
