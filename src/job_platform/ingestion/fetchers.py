"""Live public job board API fetchers (no API keys required)."""

import logging
from typing import Any

import httpx

from job_platform.domain.schemas import ExperienceLevel, JobPosting, WorkMode
from job_platform.ingestion.parser import build_job_posting_from_text

logger = logging.getLogger(__name__)

REMOTIVE_API_URL = "https://remotive.com/api/remote-jobs"
ARBEITNOW_API_URL = "https://www.arbeitnow.com/api/job-board-api"


def _map_remotive_item(item: dict[str, Any]) -> JobPosting | None:
    description = str(item.get("description") or "").strip()
    title = str(item.get("title") or "").strip()
    company = str(item.get("company_name") or "").strip()
    if not (description and title and company):
        return None

    raw_id = item.get("id")
    job_id = f"remotive-{raw_id}" if raw_id is not None else None
    tags = [str(tag) for tag in (item.get("tags") or []) if tag]

    return build_job_posting_from_text(
        raw_text=description,
        title=title,
        company=company,
        job_id=job_id,
        location=str(item.get("candidate_required_location") or "Remote"),
        work_mode=WorkMode.REMOTE,
        salary_text=str(item.get("salary") or ""),
        extra_skills=tags,
        source=str(item.get("url") or "remotive"),
    )


def _map_arbeitnow_item(item: dict[str, Any]) -> JobPosting | None:
    description = str(item.get("description") or "").strip()
    title = str(item.get("title") or "").strip()
    company = str(item.get("company_name") or "").strip()
    if not (description and title and company):
        return None

    slug = str(item.get("slug") or "").strip()
    job_id = f"arbeitnow-{slug}" if slug else None
    tags = [str(tag) for tag in (item.get("tags") or []) if tag]

    job_types_text = " ".join(str(jt).lower() for jt in (item.get("job_types") or []))
    exp_level = (
        ExperienceLevel.INTERN
        if any(word in job_types_text for word in ("intern", "praktikum"))
        else None
    )

    is_remote = bool(item.get("remote"))
    return build_job_posting_from_text(
        raw_text=description,
        title=title,
        company=company,
        job_id=job_id,
        location=str(item.get("location") or ("Remote" if is_remote else "")).strip()
        or None,
        work_mode=WorkMode.REMOTE if is_remote else None,
        experience_level=exp_level,
        extra_skills=tags,
        source=str(item.get("url") or "arbeitnow"),
    )


def fetch_remotive_jobs(
    *,
    search: str | None = None,
    category: str | None = "software-dev",
    limit: int = 20,
    client: httpx.Client | None = None,
) -> list[JobPosting]:
    """Fetch live remote jobs from Remotive's free public API (no API key needed)."""
    params: dict[str, Any] = {"limit": limit}
    if search:
        params["search"] = search
    if category:
        params["category"] = category

    if client is not None:
        response = client.get(REMOTIVE_API_URL, params=params)
        response.raise_for_status()
        payload = response.json()
    else:
        with httpx.Client(timeout=15.0) as http_client:
            response = http_client.get(REMOTIVE_API_URL, params=params)
            response.raise_for_status()
            payload = response.json()

    raw_jobs = payload.get("jobs") or []
    parsed = [
        job
        for item in raw_jobs[:limit]
        if (job := _map_remotive_item(item)) is not None
    ]
    logger.info("Fetched %d live jobs from Remotive API", len(parsed))
    return parsed


def fetch_arbeitnow_jobs(
    *,
    limit: int = 20,
    remote_only: bool = False,
    page: int = 1,
    client: httpx.Client | None = None,
) -> list[JobPosting]:
    """Fetch live tech jobs from Arbeitnow's free public API (no API key needed)."""
    params = {"page": page}

    if client is not None:
        response = client.get(ARBEITNOW_API_URL, params=params)
        response.raise_for_status()
        payload = response.json()
    else:
        with httpx.Client(timeout=15.0) as http_client:
            response = http_client.get(ARBEITNOW_API_URL, params=params)
            response.raise_for_status()
            payload = response.json()

    raw_jobs = payload.get("data") or []
    parsed: list[JobPosting] = []
    for item in raw_jobs:
        if remote_only and not item.get("remote"):
            continue
        job = _map_arbeitnow_item(item)
        if job is not None:
            parsed.append(job)
        if len(parsed) >= limit:
            break

    logger.info("Fetched %d live jobs from Arbeitnow API", len(parsed))
    return parsed
