"""Qdrant collection management and job vector indexing."""

import logging
from typing import Any
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams

from job_platform.domain.schemas import JobPosting
from job_platform.ingestion.repository import JobRepository
from job_platform.retrieval.embeddings import Embedder, build_job_embedding_text

logger = logging.getLogger(__name__)

_PAYLOAD_INDEX_FIELDS: dict[str, PayloadSchemaType] = {
    "job_id": PayloadSchemaType.KEYWORD,
    "work_mode": PayloadSchemaType.KEYWORD,
    "experience_level": PayloadSchemaType.KEYWORD,
    "required_skills": PayloadSchemaType.KEYWORD,
    "min_years_experience": PayloadSchemaType.FLOAT,
    "salary_min": PayloadSchemaType.INTEGER,
    "salary_max": PayloadSchemaType.INTEGER,
}


def job_point_id(job_id: str) -> str:
    """Convert any string job_id into a deterministic UUID5 accepted by Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"job:{job_id}"))


def build_job_payload(job: JobPosting) -> dict[str, Any]:
    """Build lightweight metadata stored alongside each vector in Qdrant."""
    return {
        "job_id": job.job_id,
        "title": job.title,
        "company": job.company,
        "location": job.location,
        "work_mode": job.work_mode.value if job.work_mode else None,
        "experience_level": (
            job.experience_level.value if job.experience_level else None
        ),
        "min_years_experience": job.min_years_experience,
        "salary_min": job.salary_min,
        "salary_max": job.salary_max,
        "currency": job.currency,
        "required_skills": job.required_skills,
        "preferred_skills": job.preferred_skills,
        "parsed_summary": job.parsed_summary,
        "source": job.source,
    }


class QdrantJobIndexer:
    """Creates the Qdrant jobs collection and upserts job embeddings."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        vector_size: int,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.vector_size = vector_size

    def ensure_collection(self, recreate: bool = False) -> None:
        """Create the Qdrant collection with Cosine distance if it does not exist."""
        exists = self.client.collection_exists(self.collection_name)
        if recreate and exists:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )
            for field_name, schema_type in _PAYLOAD_INDEX_FIELDS.items():
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema_type,
                )
            logger.info(
                "Created Qdrant collection '%s' (dim=%d, distance=Cosine)",
                self.collection_name,
                self.vector_size,
            )

    def index_jobs(
        self,
        jobs: list[JobPosting],
        embedder: Embedder,
        *,
        batch_size: int = 50,
    ) -> int:
        """Embed a list of JobPostings and upsert them into Qdrant."""
        if not jobs:
            return 0

        self.ensure_collection()
        texts = [build_job_embedding_text(job) for job in jobs]
        vectors = embedder.embed_documents(texts)

        points = [
            PointStruct(
                id=job_point_id(job.job_id),
                vector=vector,
                payload=build_job_payload(job),
            )
            for job, vector in zip(jobs, vectors, strict=True)
        ]

        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self.client.upsert(collection_name=self.collection_name, points=batch)

        logger.info(
            "Upserted %d job vectors into Qdrant collection '%s'",
            len(points),
            self.collection_name,
        )
        return len(points)

    def index_unindexed_jobs(
        self,
        repository: JobRepository,
        embedder: Embedder,
    ) -> int:
        """Embed all jobs with is_indexed=0 in SQLite, push to Qdrant, and mark indexed."""
        unindexed = repository.list_jobs(only_unindexed=True)
        if not unindexed:
            logger.info("No unindexed jobs found in SQLite.")
            return 0

        indexed_count = self.index_jobs(unindexed, embedder)
        repository.mark_indexed(
            [job.job_id for job in unindexed],
            embedding_model=embedder.model_name,
        )
        logger.info(
            "Marked %d jobs as is_indexed=1 in SQLite (model=%s)",
            indexed_count,
            embedder.model_name,
        )
        return indexed_count

    def collection_count(self) -> int:
        """Return total number of vectors currently stored in the Qdrant collection."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        result = self.client.count(collection_name=self.collection_name, exact=True)
        return int(result.count)
