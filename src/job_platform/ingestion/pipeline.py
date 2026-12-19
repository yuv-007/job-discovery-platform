"""High-level ingestion pipeline connecting parsing and SQLite storage."""

import json
import logging
from pathlib import Path
from typing import Any

import httpx

from job_platform.core.config import Settings
from job_platform.domain.schemas import JobPosting
from job_platform.ingestion.fetchers import (
    fetch_arbeitnow_jobs,
    fetch_remotive_jobs,
)
from job_platform.ingestion.parser import (
    parse_raw_job_text,
    parse_structured_record,
    parse_with_gemini,
)
from job_platform.ingestion.repository import JobRepository

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """Orchestrates parsing job descriptions and storing them in SQLite."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.repository = JobRepository(settings.sqlite_db_path)

    def ingest_json_file(self, file_path: Path) -> list[JobPosting]:
        """Load a JSON file of job records, parse/normalize them, and save to SQLite."""
        raw_data = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(raw_data, list):
            raise ValueError(f"Expected a JSON list of jobs in {file_path}")

        source_name = file_path.name
        parsed_jobs = [
            parse_structured_record(record, source=source_name) for record in raw_data
        ]
        self.repository.upsert_jobs(parsed_jobs, is_indexed=False)
        logger.info("Ingested %d jobs from %s", len(parsed_jobs), file_path)
        return parsed_jobs

    def ingest_raw_texts(
        self,
        items: list[dict[str, Any]],
        use_llm: bool = False,
        source: str = "raw_text",
        genai_client: Any | None = None,
    ) -> list[JobPosting]:
        """Parse unstructured JD texts (rule-based or via Gemini) and save to SQLite."""
        parsed_jobs: list[JobPosting] = []
        for item in items:
            raw_text = str(item["raw_description"])
            if use_llm:
                job = parse_with_gemini(
                    raw_text,
                    settings=self.settings,
                    source=item.get("source") or source,
                    client=genai_client,
                )
            else:
                job = parse_raw_job_text(
                    raw_text=raw_text,
                    title=item.get("title"),
                    company=item.get("company"),
                    location=item.get("location"),
                    source=item.get("source") or source,
                )
            parsed_jobs.append(job)

        self.repository.upsert_jobs(parsed_jobs, is_indexed=False)
        logger.info(
            "Ingested %d raw job descriptions (use_llm=%s)", len(parsed_jobs), use_llm
        )
        return parsed_jobs

    def ingest_from_remotive(
        self,
        *,
        search: str | None = None,
        category: str | None = "software-dev",
        limit: int = 20,
        client: httpx.Client | None = None,
    ) -> list[JobPosting]:
        """Fetch live jobs from Remotive public API and save them to SQLite."""
        jobs = fetch_remotive_jobs(
            search=search, category=category, limit=limit, client=client
        )
        self.repository.upsert_jobs(jobs, is_indexed=False)
        logger.info("Saved %d live Remotive jobs to SQLite", len(jobs))
        return jobs

    def ingest_from_arbeitnow(
        self,
        *,
        limit: int = 20,
        remote_only: bool = False,
        page: int = 1,
        client: httpx.Client | None = None,
    ) -> list[JobPosting]:
        """Fetch live jobs from Arbeitnow public API and save them to SQLite."""
        jobs = fetch_arbeitnow_jobs(
            limit=limit, remote_only=remote_only, page=page, client=client
        )
        self.repository.upsert_jobs(jobs, is_indexed=False)
        logger.info("Saved %d live Arbeitnow jobs to SQLite", len(jobs))
        return jobs
