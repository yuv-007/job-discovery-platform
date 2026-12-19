"""Phase 4 tests: query building, Qdrant filtering, and SemanticRetriever."""

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from job_platform.domain.schemas import (
    CandidateProfile,
    ExperienceLevel,
    JobPosting,
    WorkMode,
)
from job_platform.ingestion.repository import JobRepository
from job_platform.retrieval.embeddings import l2_normalize
from job_platform.retrieval.qdrant_index import QdrantJobIndexer
from job_platform.retrieval.semantic import (
    RetrievalFilters,
    SemanticRetriever,
    build_candidate_query_text,
)


class KeywordAxisEmbedder:
    """Deterministic semantic-like embedder mapping topic keywords onto vector axes.

    Axes: [python_backend, rag_llm_vectors, frontend_react, devops_k8s]
    """

    model_name = "keyword-axis-test"
    dimension = 4

    def _vectorize(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [
            float(sum(w in lowered for w in ("python", "fastapi", "sql", "backend"))),
            float(sum(w in lowered for w in ("rag", "llm", "qdrant", "embedding", "vector"))),
            float(sum(w in lowered for w in ("react", "typescript", "css", "frontend"))),
            float(sum(w in lowered for w in ("docker", "kubernetes", "ci/cd", "aws"))),
        ]
        if sum(vec) == 0.0:
            vec = [0.25, 0.25, 0.25, 0.25]
        return l2_normalize(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vectorize(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vectorize(text)


def _seed_jobs_and_retriever(tmp_path: Path) -> SemanticRetriever:
    repo = JobRepository(tmp_path / "jobs.db")
    jobs = [
        JobPosting(
            job_id="job-rag-remote",
            title="AI & RAG Backend Engineer",
            company="SynthMind",
            work_mode=WorkMode.REMOTE,
            experience_level=ExperienceLevel.MID,
            min_years_experience=2.0,
            salary_min=120000,
            salary_max=160000,
            required_skills=["Python", "FastAPI", "RAG", "Qdrant"],
            raw_description="Build Python FastAPI RAG and Qdrant vector search pipelines.",
        ),
        JobPosting(
            job_id="job-rag-hybrid",
            title="ML Engineer (Embeddings)",
            company="Vektor",
            work_mode=WorkMode.HYBRID,
            experience_level=ExperienceLevel.MID,
            min_years_experience=3.0,
            salary_min=110000,
            salary_max=140000,
            required_skills=["Python", "Embeddings", "Qdrant"],
            raw_description="Train embeddings and vector retrieval systems in Python.",
        ),
        JobPosting(
            job_id="job-fe-remote",
            title="Frontend React Developer",
            company="PixelUI",
            work_mode=WorkMode.REMOTE,
            experience_level=ExperienceLevel.MID,
            min_years_experience=2.0,
            salary_min=90000,
            salary_max=115000,
            required_skills=["React", "TypeScript"],
            raw_description="Craft React TypeScript CSS frontend dashboards.",
        ),
        JobPosting(
            job_id="job-devops-onsite",
            title="Senior Kubernetes Engineer",
            company="InfraCore",
            work_mode=WorkMode.ONSITE,
            experience_level=ExperienceLevel.SENIOR,
            min_years_experience=5.0,
            salary_min=160000,
            salary_max=200000,
            required_skills=["Docker", "Kubernetes", "AWS"],
            raw_description="Manage Docker Kubernetes AWS CI/CD clusters.",
        ),
    ]
    repo.upsert_jobs(jobs, is_indexed=False)

    qdrant = QdrantClient(":memory:")
    embedder = KeywordAxisEmbedder()
    indexer = QdrantJobIndexer(
        client=qdrant, collection_name="jobs_test", vector_size=embedder.dimension
    )
    indexer.index_unindexed_jobs(repo, embedder)

    return SemanticRetriever(
        qdrant_client=qdrant,
        collection_name="jobs_test",
        embedder=embedder,
        repository=repo,
    )


def test_build_candidate_query_text_formats_and_validates() -> None:
    profile = CandidateProfile(
        candidate_id="cand-1",
        target_roles=["AI Engineer"],
        skills=["py", "qdrant", "rag"],
        years_experience=2.0,
        preferred_work_modes=[WorkMode.REMOTE],
        summary="Building LLM retrieval apps.",
    )
    query = build_candidate_query_text(profile)
    assert "Target Roles: AI Engineer" in query
    assert "Skills: Python, Qdrant, RAG" in query
    assert "Experience: 2 years" in query
    assert "Preferred Work Mode: remote" in query

    empty = CandidateProfile(candidate_id="cand-empty")
    with pytest.raises(ValueError, match="at least one"):
        build_candidate_query_text(empty)


def test_semantic_retriever_ranks_relevant_jobs_first(tmp_path: Path) -> None:
    retriever = _seed_jobs_and_retriever(tmp_path)

    candidate = CandidateProfile(
        candidate_id="cand-rag",
        target_roles=["RAG Engineer"],
        skills=["Python", "FastAPI", "RAG", "Qdrant"],
        years_experience=2.5,
    )
    results = retriever.search_for_candidate(candidate, top_k=4)

    assert len(results) == 4
    # Top 2 must be the Python/RAG/Qdrant roles before Frontend or DevOps.
    top_two_ids = {results[0].job.job_id, results[1].job.job_id}
    assert top_two_ids == {"job-rag-remote", "job-rag-hybrid"}
    assert results[0].semantic_score >= results[1].semantic_score
    assert results[1].semantic_score > results[2].semantic_score


def test_semantic_retriever_applies_qdrant_metadata_filters(tmp_path: Path) -> None:
    retriever = _seed_jobs_and_retriever(tmp_path)

    results = retriever.search_by_text(
        "Python RAG Qdrant backend engineer",
        top_k=10,
        filters=RetrievalFilters(
            work_modes=[WorkMode.REMOTE],
            min_salary=130000,
            max_years_experience=3.0,
        ),
    )

    assert len(results) == 1
    assert results[0].job.job_id == "job-rag-remote"
