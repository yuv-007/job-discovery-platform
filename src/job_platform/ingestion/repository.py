"""SQLite persistence repository for parsed job postings."""

import json
from pathlib import Path
import sqlite3

from job_platform.db.sqlite import get_connection, init_db
from job_platform.domain.schemas import ExperienceLevel, JobPosting, WorkMode


_UPSERT_JOB_SQL = """
INSERT INTO jobs (
    job_id, title, company, location, work_mode, experience_level,
    min_years_experience, salary_min, salary_max, currency,
    required_skills_json, preferred_skills_json, raw_description,
    parsed_summary, source, is_indexed, updated_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
ON CONFLICT(job_id) DO UPDATE SET
    title = excluded.title,
    company = excluded.company,
    location = excluded.location,
    work_mode = excluded.work_mode,
    experience_level = excluded.experience_level,
    min_years_experience = excluded.min_years_experience,
    salary_min = excluded.salary_min,
    salary_max = excluded.salary_max,
    currency = excluded.currency,
    required_skills_json = excluded.required_skills_json,
    preferred_skills_json = excluded.preferred_skills_json,
    raw_description = excluded.raw_description,
    parsed_summary = excluded.parsed_summary,
    source = excluded.source,
    is_indexed = excluded.is_indexed,
    updated_at = datetime('now');
"""


def _row_to_job(row: sqlite3.Row) -> JobPosting:
    """Convert a SQLite row back into a validated JobPosting."""
    return JobPosting(
        job_id=row["job_id"],
        title=row["title"],
        company=row["company"],
        location=row["location"],
        work_mode=WorkMode(row["work_mode"]) if row["work_mode"] else None,
        experience_level=(
            ExperienceLevel(row["experience_level"])
            if row["experience_level"]
            else None
        ),
        min_years_experience=row["min_years_experience"],
        salary_min=row["salary_min"],
        salary_max=row["salary_max"],
        currency=row["currency"],
        required_skills=json.loads(row["required_skills_json"]),
        preferred_skills=json.loads(row["preferred_skills_json"]),
        raw_description=row["raw_description"],
        parsed_summary=row["parsed_summary"],
        source=row["source"],
    )


def _job_params(job: JobPosting, is_indexed: bool) -> tuple:
    return (
        job.job_id,
        job.title,
        job.company,
        job.location,
        job.work_mode.value if job.work_mode else None,
        job.experience_level.value if job.experience_level else None,
        job.min_years_experience,
        job.salary_min,
        job.salary_max,
        job.currency,
        json.dumps(job.required_skills),
        json.dumps(job.preferred_skills),
        job.raw_description,
        job.parsed_summary,
        job.source,
        1 if is_indexed else 0,
    )


class JobRepository:
    """Handles saving, reading, and tracking index status of jobs in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        init_db(self.db_path)

    def upsert_job(self, job: JobPosting, is_indexed: bool = False) -> None:
        """Insert or update a single job posting."""
        with get_connection(self.db_path) as conn:
            conn.execute(_UPSERT_JOB_SQL, _job_params(job, is_indexed))
            conn.commit()

    def upsert_jobs(self, jobs: list[JobPosting], is_indexed: bool = False) -> int:
        """Insert or update a batch of jobs in one transaction."""
        if not jobs:
            return 0
        with get_connection(self.db_path) as conn:
            conn.executemany(
                _UPSERT_JOB_SQL, [_job_params(job, is_indexed) for job in jobs]
            )
            conn.commit()
        return len(jobs)

    def get_job(self, job_id: str) -> JobPosting | None:
        """Fetch a single job by its ID, or None if not found."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?;", (job_id,)
            ).fetchone()
        return _row_to_job(row) if row else None

    def get_jobs_by_ids(self, job_ids: list[str]) -> dict[str, JobPosting]:
        """Fetch multiple jobs in a single SQL query, keyed by job_id."""
        if not job_ids:
            return {}
        placeholders = ", ".join("?" for _ in job_ids)
        sql = f"SELECT * FROM jobs WHERE job_id IN ({placeholders});"
        with get_connection(self.db_path) as conn:
            rows = conn.execute(sql, job_ids).fetchall()
        return {row["job_id"]: _row_to_job(row) for row in rows}

    def list_jobs(self, only_unindexed: bool = False) -> list[JobPosting]:
        """List all stored jobs, or only those not yet indexed in Qdrant."""
        query = "SELECT * FROM jobs"
        if only_unindexed:
            query += " WHERE is_indexed = 0"
        query += " ORDER BY created_at ASC, job_id ASC;"

        with get_connection(self.db_path) as conn:
            rows = conn.execute(query).fetchall()
        return [_row_to_job(row) for row in rows]

    def mark_indexed(self, job_ids: list[str], embedding_model: str) -> int:
        """Mark a batch of jobs as indexed in Qdrant."""
        if not job_ids:
            return 0
        placeholders = ", ".join("?" for _ in job_ids)
        sql = (
            f"UPDATE jobs SET is_indexed = 1, embedding_model = ?, "
            f"updated_at = datetime('now') WHERE job_id IN ({placeholders});"
        )
        with get_connection(self.db_path) as conn:
            cursor = conn.execute(sql, [embedding_model, *job_ids])
            conn.commit()
            return cursor.rowcount

    def count_jobs(self) -> int:
        """Return total number of jobs stored in SQLite."""
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM jobs;").fetchone()
        return int(row["cnt"])
