"""Phase 1 verification tests: config, domain schemas, SQLite init, and Qdrant health adapter."""

from pathlib import Path

from pydantic import ValidationError
import pytest
from qdrant_client import QdrantClient

from job_platform.core.config import Settings
from job_platform.db.qdrant import check_qdrant_health
from job_platform.db.sqlite import check_sqlite_health, get_connection
from job_platform.domain.schemas import (
    CandidateProfile,
    ExperienceLevel,
    JobPosting,
    MatchResult,
    ScoreBreakdown,
    WorkMode,
)


def test_settings_defaults_and_api_key_guard(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        sqlite_db_path=tmp_path / "test.db",
        gemini_api_key=None,
    )
    assert settings.embedding_dimension == 768
    assert settings.retrieval_top_k == 30
    assert settings.rerank_top_k == 10

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        settings.require_gemini_api_key()

    configured = Settings(_env_file=None, gemini_api_key="  test-key  ")
    assert configured.require_gemini_api_key() == "test-key"


def test_domain_schemas_and_salary_validation() -> None:
    job = JobPosting(
        job_id="job-001",
        title="Machine Learning Engineer",
        company="Acme AI",
        location="Bengaluru",
        work_mode=WorkMode.HYBRID,
        experience_level=ExperienceLevel.MID,
        min_years_experience=2.0,
        salary_min=120000,
        salary_max=160000,
        required_skills=["Python", "PyTorch", "Qdrant"],
        raw_description="Build semantic search and RAG pipelines.",
    )
    candidate = CandidateProfile(
        candidate_id="cand-001",
        name="Asha",
        target_roles=["ML Engineer"],
        skills=["Python", "Qdrant"],
        years_experience=3.0,
    )
    match = MatchResult(
        job=job,
        scores=ScoreBreakdown(semantic_score=0.88, final_score=0.88),
        matched_skills=["Python", "Qdrant"],
        missing_skills=["PyTorch"],
    )
    assert match.job.work_mode == WorkMode.HYBRID
    assert candidate.years_experience == 3.0

    with pytest.raises(ValidationError, match="salary_max"):
        JobPosting(
            job_id="job-bad",
            title="ML Engineer",
            company="Acme AI",
            salary_min=200000,
            salary_max=100000,
            raw_description="Invalid salary range.",
        )


def test_sqlite_schema_initialization_and_foreign_keys(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "platform.db"
    health = check_sqlite_health(db_path)

    assert health["status"] == "ok"
    assert health["tables"] == [
        "candidates",
        "conversations",
        "evaluation_runs",
        "jobs",
        "messages",
    ]

    with get_connection(db_path) as conn:
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_enabled == 1


def test_qdrant_health_reports_unreachable_gracefully() -> None:
    client = QdrantClient(url="http://127.0.0.1:1", timeout=0.5)
    health = check_qdrant_health(client)
    assert health["status"] == "unreachable"
    assert "error" in health
