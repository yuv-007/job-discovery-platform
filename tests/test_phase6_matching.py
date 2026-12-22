"""Phase 6 tests: hard constraints, skill overlap, preferences, and 3-stage pipeline."""

import math
from pathlib import Path

from qdrant_client import QdrantClient

from job_platform.domain.schemas import CandidateProfile, JobPosting, WorkMode
from job_platform.ingestion.repository import JobRepository
from job_platform.matching.pipeline import JobDiscoveryPipeline
from job_platform.matching.scorer import (
    MatchingConstraints,
    MatchingWeights,
    PersonalisedMatcher,
    compute_skill_match,
    passes_hard_constraints,
)
from job_platform.retrieval.embeddings import l2_normalize
from job_platform.retrieval.qdrant_index import QdrantJobIndexer
from job_platform.retrieval.reranker import CrossEncoderReranker, RerankedJob
from job_platform.retrieval.semantic import SemanticRetriever


def _job(
    job_id: str,
    title: str,
    *,
    required_skills: list[str] | None = None,
    preferred_skills: list[str] | None = None,
    min_years: float | None = 2.0,
    salary_max: int | None = 140000,
    work_mode: WorkMode | None = WorkMode.REMOTE,
    location: str | None = "Remote",
) -> JobPosting:
    return JobPosting(
        job_id=job_id,
        title=title,
        company="TestCo",
        location=location,
        work_mode=work_mode,
        min_years_experience=min_years,
        salary_max=salary_max,
        required_skills=required_skills or [],
        preferred_skills=preferred_skills or [],
        raw_description=f"{title} role building Python and AI systems.",
    )


def test_hard_constraints_filter_experience_salary_work_mode_and_location() -> None:
    profile = CandidateProfile(
        candidate_id="c1",
        skills=["Python"],
        years_experience=2.0,
        min_salary=100000,
        preferred_work_modes=[WorkMode.REMOTE],
        preferred_locations=["Bengaluru"],
    )
    constraints = MatchingConstraints(
        enforce_experience=True,
        experience_stretch_years=1.0,
        enforce_salary=True,
        enforce_work_mode=True,
        enforce_location=True,
    )

    # 8 years > 2.0 + 1.0 -> rejected
    too_senior = _job("j-senior", "Lead AI", min_years=8.0, location="Bengaluru")
    assert not passes_hard_constraints(too_senior, profile, constraints)

    # 2.5 years <= 2.0 + 1.0 -> allowed via stretch buffer
    stretch_ok = _job("j-stretch", "AI Engineer", min_years=2.5, location="Bengaluru")
    assert passes_hard_constraints(stretch_ok, profile, constraints)

    # Salary below min_salary -> rejected
    low_pay = _job("j-low", "AI Engineer", salary_max=80000, location="Bengaluru")
    assert not passes_hard_constraints(low_pay, profile, constraints)

    # Onsite when remote required -> rejected
    onsite = _job("j-onsite", "AI Engineer", work_mode=WorkMode.ONSITE, location="Bengaluru")
    assert not passes_hard_constraints(onsite, profile, constraints)

    # Wrong city -> rejected; "Worldwide" -> allowed
    wrong_city = _job("j-nyc", "AI Engineer", location="New York")
    assert not passes_hard_constraints(wrong_city, profile, constraints)
    worldwide = _job("j-ww", "AI Engineer", location="Worldwide")
    assert passes_hard_constraints(worldwide, profile, constraints)


def test_compute_skill_match_normalizes_aliases_and_tracks_missing() -> None:
    profile = CandidateProfile(
        candidate_id="c1",
        skills=["py", "fastapi", "k8s"],
    )
    job = _job(
        "j1",
        "AI Backend",
        required_skills=["Python", "FastAPI", "Qdrant"],
        preferred_skills=["Kubernetes", "Docker"],
    )

    score, matched, missing = compute_skill_match(job, profile)
    assert matched == ["Python", "FastAPI"]
    assert missing == ["Qdrant"]
    # 0.85 * (2/3) + 0.15 * (1/2)
    expected = 0.85 * (2 / 3) + 0.15 * 0.5
    assert math.isclose(score, expected, rel_tol=1e-4)


def test_personalised_matcher_reranks_by_combined_signals_and_explains() -> None:
    profile = CandidateProfile(
        candidate_id="c1",
        target_roles=["RAG Engineer"],
        skills=["Python", "FastAPI", "RAG", "Qdrant"],
        years_experience=2.0,
        preferred_work_modes=[WorkMode.REMOTE],
        min_salary=100000,
    )

    candidates = [
        # Filtered out due to 8 years experience
        RerankedJob(
            job=_job(
                "j-lead",
                "Lead AI Architect",
                required_skills=["Python", "RAG", "Qdrant"],
                min_years=8.0,
            ),
            semantic_score=0.90,
            rerank_score=0.98,
        ),
        # High rerank, but missing all required skills & onsite
        RerankedJob(
            job=_job(
                "j-mismatch",
                "Java Systems Dev",
                required_skills=["Java", "Kafka", "Kubernetes"],
                min_years=2.0,
                work_mode=WorkMode.ONSITE,
            ),
            semantic_score=0.70,
            rerank_score=0.85,
        ),
        # Strong skill + preference + rerank alignment -> should win #1
        RerankedJob(
            job=_job(
                "j-best",
                "RAG Engineer",
                required_skills=["Python", "FastAPI", "RAG", "Qdrant"],
                min_years=2.0,
                work_mode=WorkMode.REMOTE,
            ),
            semantic_score=0.78,
            rerank_score=0.92,
        ),
    ]

    matcher = PersonalisedMatcher(
        weights=MatchingWeights(
            rerank_weight=0.40,
            semantic_weight=0.20,
            skill_weight=0.25,
            preference_weight=0.15,
        )
    )
    results = matcher.match(profile, candidates, top_k=5)

    assert [r.job.job_id for r in results] == ["j-best", "j-mismatch"]
    assert results[0].scores.final_score > results[1].scores.final_score
    assert results[0].matched_skills == ["Python", "FastAPI", "RAG", "Qdrant"]
    assert results[0].missing_skills == []
    assert "4/4 required skills" in (results[0].explanation or "")


def test_job_discovery_pipeline_end_to_end(tmp_path: Path) -> None:
    class SimpleEmbedder:
        model_name = "test-embed"
        dimension = 3

        def _vec(self, text: str) -> list[float]:
            lowered = text.lower()
            return l2_normalize(
                [
                    1.0 if "rag" in lowered else 0.1,
                    1.0 if "python" in lowered else 0.1,
                    1.0 if "java" in lowered else 0.1,
                ]
            )

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self._vec(t) for t in texts]

        def embed_query(self, text: str) -> list[float]:
            return self._vec(text)

    class SimpleScorer:
        def score_pairs(self, query: str, documents: list[str]) -> list[float]:
            return [0.95 if "rag" in doc.lower() else 0.40 for doc in documents]

    repo = JobRepository(tmp_path / "jobs.db")
    repo.upsert_jobs(
        [
            _job(
                "j-rag",
                "RAG Engineer",
                required_skills=["Python", "RAG", "Qdrant"],
                min_years=2.0,
            ),
            _job(
                "j-lead-rag",
                "Lead RAG Architect",
                required_skills=["Python", "RAG", "Qdrant"],
                min_years=9.0,
            ),
            _job(
                "j-java",
                "Java Developer",
                required_skills=["Java"],
                min_years=2.0,
            ),
        ],
        is_indexed=False,
    )

    qdrant = QdrantClient(":memory:")
    embedder = SimpleEmbedder()
    QdrantJobIndexer(qdrant, "jobs_test", embedder.dimension).index_unindexed_jobs(
        repo, embedder
    )

    pipeline = JobDiscoveryPipeline(
        retriever=SemanticRetriever(qdrant, "jobs_test", embedder, repo),
        reranker=CrossEncoderReranker(scorer=SimpleScorer()),
        matcher=PersonalisedMatcher(),
    )

    profile = CandidateProfile(
        candidate_id="c1",
        target_roles=["RAG Engineer"],
        skills=["Python", "RAG", "Qdrant"],
        years_experience=2.0,
        preferred_work_modes=[WorkMode.REMOTE],
    )
    matches = pipeline.discover_jobs(profile, retrieval_top_k=10, rerank_top_k=5)

    # j-lead-rag is filtered out (9 yrs > 2 + 1); j-rag ranks #1 above j-java.
    assert [m.job.job_id for m in matches] == ["j-rag", "j-java"]
    assert matches[0].scores.rerank_score == 0.95
