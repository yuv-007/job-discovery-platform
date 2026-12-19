"""Phase 2 tests: text cleaning, skill normalization, hybrid parsing, and SQLite ingestion."""

from pathlib import Path
from types import SimpleNamespace

import httpx

from job_platform.core.config import Settings
from job_platform.domain.schemas import ExperienceLevel, WorkMode
from job_platform.ingestion.cleaner import (
    clean_description,
    generate_job_id,
    normalize_skills,
)
from job_platform.ingestion.parser import parse_raw_job_text, parse_with_gemini
from job_platform.ingestion.pipeline import IngestionPipeline
from job_platform.ingestion.repository import JobRepository


def test_clean_description_strips_html_and_eeo_boilerplate() -> None:
    raw = """
    <p>Build <b>scalable</b> RAG APIs in Python.</p>
    <p>Work with Qdrant and FastAPI.</p>

    Equal Opportunity Employer: We do not discriminate based on race or gender.
    """
    cleaned = clean_description(raw)
    assert "<p>" not in cleaned
    assert "<b>" not in cleaned
    assert "Equal Opportunity Employer" not in cleaned
    assert "Build scalable RAG APIs in Python." in cleaned
    assert "Work with Qdrant and FastAPI." in cleaned


def test_normalize_skills_maps_aliases_and_deduplicates() -> None:
    skills = ["py", "Python3", "k8s", "Kubernetes", "postgres", "sklearn", "fastapi"]
    normalized = normalize_skills(skills)
    assert normalized == ["Python", "Kubernetes", "PostgreSQL", "scikit-learn", "FastAPI"]


def test_generate_job_id_is_deterministic() -> None:
    id1 = generate_job_id("Acme AI", "ML Engineer", "Build search systems.")
    id2 = generate_job_id(" acme ai ", "ML Engineer", "Build search   systems.")
    id3 = generate_job_id("Acme AI", "Backend Engineer", "Build search systems.")
    assert id1 == id2
    assert id1 != id3
    assert id1.startswith("job-")


def test_parse_raw_job_text_extracts_fields_without_llm() -> None:
    raw_jd = """
    Senior AI Engineer
    We are hiring a remote engineer with 4+ years of experience.
    Compensation: $130k - $165k per year.
    Requirements:
    - Strong Python, PyTorch, and FastAPI experience
    - Hands-on with RAG and Qdrant
    Nice to have:
    - Docker and k8s deployment experience
    """
    job = parse_raw_job_text(
        raw_jd,
        title="Senior AI Engineer",
        company="VectorCo",
        location="Remote",
    )
    assert job.title == "Senior AI Engineer"
    assert job.company == "VectorCo"
    assert job.work_mode == WorkMode.REMOTE
    assert job.experience_level == ExperienceLevel.SENIOR
    assert job.min_years_experience == 4.0
    assert job.salary_min == 130000
    assert job.salary_max == 165000
    assert "Python" in job.required_skills
    assert "PyTorch" in job.required_skills
    assert "Qdrant" in job.required_skills
    assert "Docker" in job.preferred_skills
    assert "Kubernetes" in job.preferred_skills


def test_parse_with_gemini_uses_structured_json_response(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        sqlite_db_path=tmp_path / "db.sqlite",
        gemini_api_key="dummy-key",
    )

    fake_json = """{
        "title": "ML Engineer",
        "company": "NovaAI",
        "location": "Bengaluru",
        "work_mode": "hybrid",
        "experience_level": "mid",
        "min_years_experience": 2.0,
        "salary_min": 100000,
        "salary_max": 130000,
        "currency": "USD",
        "required_skills": ["py", "pytorch", "qdrant"],
        "preferred_skills": ["k8s", "py"],
        "parsed_summary": "Build semantic search pipelines."
    }"""

    class FakeModels:
        def generate_content(self, **_kwargs):
            return SimpleNamespace(text=fake_json)

    fake_client = SimpleNamespace(models=FakeModels())
    job = parse_with_gemini(
        "Build semantic search pipelines at NovaAI.",
        settings=settings,
        source="unit-test",
        client=fake_client,
    )

    assert job.title == "ML Engineer"
    assert job.company == "NovaAI"
    assert job.work_mode == WorkMode.HYBRID
    assert job.required_skills == ["Python", "PyTorch", "Qdrant"]
    # Duplicate "py" in preferred_skills is removed since "Python" is already required.
    assert job.preferred_skills == ["Kubernetes"]


def test_job_repository_upsert_idempotency_and_index_tracking(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.db"
    repo = JobRepository(db_path)

    job = parse_raw_job_text(
        "Python developer with FastAPI and SQLite experience. Remote, $90k - $110k.",
        title="Python Developer",
        company="DataCorp",
    )
    repo.upsert_job(job)
    repo.upsert_job(job)  # Re-upserting same job_id should not create a duplicate.

    assert repo.count_jobs() == 1
    fetched = repo.get_job(job.job_id)
    assert fetched is not None
    assert fetched.title == "Python Developer"
    assert len(repo.list_jobs(only_unindexed=True)) == 1

    updated = repo.mark_indexed([job.job_id], embedding_model="gemini-embedding-001")
    assert updated == 1
    assert repo.list_jobs(only_unindexed=True) == []


def test_ingestion_pipeline_loads_sample_dataset(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, sqlite_db_path=tmp_path / "sample.db")
    pipeline = IngestionPipeline(settings)

    sample_file = Path(__file__).resolve().parents[1] / "samples" / "sample_jobs.json"
    jobs = pipeline.ingest_json_file(sample_file)

    assert len(jobs) == 15
    assert pipeline.repository.count_jobs() == 15
    # Verify skill alias normalization ran on sample_jobs.json ("postgres" -> "PostgreSQL", "k8s" -> "Kubernetes")
    be_job = pipeline.repository.get_job("job-be-003")
    assert be_job is not None
    assert "PostgreSQL" in be_job.required_skills
    assert "Kubernetes" in be_job.preferred_skills


def test_ingestion_pipeline_fetches_remotive_and_arbeitnow_with_mock_http(
    tmp_path: Path,
) -> None:
    remotive_payload = {
        "jobs": [
            {
                "id": 9001,
                "url": "https://remotive.com/remote-jobs/9001",
                "title": "Senior Python AI Engineer",
                "company_name": "RemoteLab",
                "candidate_required_location": "Worldwide",
                "salary": "$140k - $175k",
                "tags": ["py", "k8s", "fintech"],
                "description": (
                    "<p>Build RAG pipelines with FastAPI and Qdrant. "
                    "3+ years of experience required.</p>"
                ),
            }
        ]
    }
    arbeitnow_payload = {
        "data": [
            {
                "slug": "ml-intern-berlin-123",
                "title": "Machine Learning Intern",
                "company_name": "EuroAI",
                "location": "Berlin",
                "remote": False,
                "url": "https://www.arbeitnow.com/jobs/ml-intern-berlin-123",
                "tags": ["pytorch", "Business Intelligence"],
                "job_types": ["internship"],
                "description": "<p>Hybrid role working with Python and SQL.</p>",
            },
            {
                "slug": "remote-backend-456",
                "title": "Backend Engineer",
                "company_name": "CloudNine",
                "location": "Remote",
                "remote": True,
                "url": "https://www.arbeitnow.com/jobs/remote-backend-456",
                "tags": ["docker", "postgres"],
                "job_types": ["full-time"],
                "description": "<p>Build APIs with FastAPI.</p>",
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if "remotive.com" in str(request.url):
            return httpx.Response(200, json=remotive_payload)
        return httpx.Response(200, json=arbeitnow_payload)

    settings = Settings(_env_file=None, sqlite_db_path=tmp_path / "live.db")
    pipeline = IngestionPipeline(settings)

    with httpx.Client(transport=httpx.MockTransport(handler)) as mock_client:
        remotive_jobs = pipeline.ingest_from_remotive(limit=5, client=mock_client)
        arbeitnow_jobs = pipeline.ingest_from_arbeitnow(
            limit=5, remote_only=True, client=mock_client
        )

    assert len(remotive_jobs) == 1
    assert remotive_jobs[0].job_id == "remotive-9001"
    assert remotive_jobs[0].work_mode == WorkMode.REMOTE
    assert remotive_jobs[0].salary_min == 140000
    assert remotive_jobs[0].salary_max == 175000
    assert "Python" in remotive_jobs[0].required_skills
    assert "Kubernetes" in remotive_jobs[0].required_skills
    assert "FastAPI" in remotive_jobs[0].required_skills
    assert "fintech" not in remotive_jobs[0].required_skills

    # remote_only=True skips the non-remote internship and keeps only remote-backend-456
    assert len(arbeitnow_jobs) == 1
    assert arbeitnow_jobs[0].job_id == "arbeitnow-remote-backend-456"
    assert arbeitnow_jobs[0].work_mode == WorkMode.REMOTE
    assert "Docker" in arbeitnow_jobs[0].required_skills
    assert "PostgreSQL" in arbeitnow_jobs[0].required_skills
    assert pipeline.repository.count_jobs() == 2
