"""Phase 3 tests: embedding formatting, GeminiEmbedder batching, and Qdrant indexing."""

import math
from pathlib import Path
from types import SimpleNamespace
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance

from job_platform.core.config import Settings
from job_platform.domain.schemas import ExperienceLevel, JobPosting, WorkMode
from job_platform.ingestion.repository import JobRepository
from job_platform.retrieval.embeddings import (
    GeminiEmbedder,
    build_job_embedding_text,
    l2_normalize,
)
from job_platform.retrieval.qdrant_index import QdrantJobIndexer, job_point_id


class FakeEmbedder:
    """Deterministic local embedder for fast offline testing."""

    model_name = "fake-embed-v1"
    dimension = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for idx, text in enumerate(texts, start=1):
            raw = [float(len(text) % 10 + 1), float(idx), 2.0, 1.0]
            vectors.append(l2_normalize(raw))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return l2_normalize([float(len(text) % 10 + 1), 1.0, 2.0, 1.0])


def _sample_job(job_id: str = "job-1", title: str = "ML Engineer") -> JobPosting:
    return JobPosting(
        job_id=job_id,
        title=title,
        company="Vektor Labs",
        location="Bengaluru",
        work_mode=WorkMode.HYBRID,
        experience_level=ExperienceLevel.MID,
        required_skills=["Python", "Qdrant"],
        preferred_skills=["Docker"],
        parsed_summary="Build vector search pipelines.",
        raw_description="Build semantic search and RAG services in Python.",
    )


def test_build_job_embedding_text_and_max_chars() -> None:
    job = _sample_job()
    text = build_job_embedding_text(job)
    assert "Title: ML Engineer" in text
    assert "Required Skills: Python, Qdrant" in text
    assert "Description:" in text

    clipped = build_job_embedding_text(job, max_chars=80)
    assert len(clipped) <= 80


def test_l2_normalize_unit_length_and_zero_guard() -> None:
    normed = l2_normalize([3.0, 4.0])
    assert math.isclose(normed[0], 0.6, rel_tol=1e-6)
    assert math.isclose(normed[1], 0.8, rel_tol=1e-6)
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]


def test_gemini_embedder_batches_documents_and_sets_task_types(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        sqlite_db_path=tmp_path / "db.sqlite",
        gemini_api_key="test-key",
        embedding_dimension=4,
    )
    calls: list[dict] = []

    class FakeModels:
        def embed_content(self, *, model, contents, config):
            calls.append(
                {
                    "model": model,
                    "contents": contents,
                    "task_type": config.task_type,
                    "dim": config.output_dimensionality,
                }
            )
            return SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[3.0, 4.0, 0.0, 0.0]) for _ in contents
                ]
            )

    embedder = GeminiEmbedder(
        settings, client=SimpleNamespace(models=FakeModels()), batch_size=2
    )
    doc_vecs = embedder.embed_documents(["job one", "job two", "job three"])
    query_vec = embedder.embed_query("python ml engineer")

    assert len(doc_vecs) == 3
    assert len(calls) == 3  # 2 doc batches (size 2 + size 1) + 1 query call
    assert calls[0]["task_type"] == "RETRIEVAL_DOCUMENT"
    assert calls[1]["contents"] == ["job three"]
    assert calls[2]["task_type"] == "RETRIEVAL_QUERY"
    assert math.isclose(sum(v * v for v in query_vec), 1.0, rel_tol=1e-6)


def test_job_point_id_is_valid_deterministic_uuid() -> None:
    p1 = job_point_id("remotive-2069746")
    p2 = job_point_id("remotive-2069746")
    p3 = job_point_id("job-ml-001")
    assert p1 == p2
    assert p1 != p3
    assert uuid.UUID(p1)  # Validates UUID format required by Qdrant


def test_qdrant_indexer_syncs_unindexed_sqlite_jobs_idempotently(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "jobs.db")
    repo.upsert_jobs(
        [
            _sample_job("job-1", "ML Engineer"),
            _sample_job("job-2", "RAG Backend Engineer"),
        ],
        is_indexed=False,
    )

    qdrant = QdrantClient(":memory:")
    embedder = FakeEmbedder()
    indexer = QdrantJobIndexer(
        client=qdrant,
        collection_name="jobs_test",
        vector_size=embedder.dimension,
    )

    # First run indexes both unindexed jobs and flips is_indexed=1 in SQLite.
    indexed_first = indexer.index_unindexed_jobs(repo, embedder)
    assert indexed_first == 2
    assert indexer.collection_count() == 2
    assert repo.list_jobs(only_unindexed=True) == []

    info = qdrant.get_collection("jobs_test")
    assert info.config.params.vectors.size == 4
    assert info.config.params.vectors.distance == Distance.COSINE

    # Second run skips already-indexed jobs.
    indexed_second = indexer.index_unindexed_jobs(repo, embedder)
    assert indexed_second == 0

    # Recreate resets the collection cleanly.
    indexer.ensure_collection(recreate=True)
    assert indexer.collection_count() == 0
