"""Hybrid job description parser: deterministic rule-based + optional Gemini extraction."""

import re
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from job_platform.core.config import Settings
from job_platform.domain.schemas import ExperienceLevel, JobPosting, WorkMode
from job_platform.ingestion.cleaner import (
    SKILL_ALIASES,
    clean_description,
    generate_job_id,
    normalize_skills,
)


class ExtractedJobFields(BaseModel):
    """Schema used when asking Gemini to extract structured fields from raw JD text."""

    title: str
    company: str
    location: str | None = None
    work_mode: WorkMode | None = None
    experience_level: ExperienceLevel | None = None
    min_years_experience: float | None = Field(default=None, ge=0)
    salary_min: int | None = Field(default=None, ge=0)
    salary_max: int | None = Field(default=None, ge=0)
    currency: str = "USD"
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    parsed_summary: str | None = None


_PREFERRED_SECTION_HINTS = ("preferred", "nice to have", "nice-to-have", "bonus", "plus")


def _summarize_text(cleaned_text: str, max_chars: int = 240) -> str:
    """Create a concise summary from the opening sentences of a cleaned description."""
    flattened = re.sub(r"\s+", " ", cleaned_text).strip()
    if len(flattened) <= max_chars:
        return flattened
    clipped = flattened[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{clipped}..."


def _extract_work_mode(text: str) -> WorkMode | None:
    lowered = text.lower()
    if re.search(r"\bhybrid\b", lowered):
        return WorkMode.HYBRID
    if re.search(r"\bremote\b|\bwork from home\b|\bwfh\b", lowered):
        return WorkMode.REMOTE
    if re.search(r"\bon-?site\b|\bin-?office\b", lowered):
        return WorkMode.ONSITE
    return None


def _extract_min_years(text: str) -> float | None:
    match = re.search(
        r"(?i)\b(\d+(?:\.\d+)?)\s*(?:\+|-\s*\d+)?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)?",
        text,
    )
    if match:
        return float(match.group(1))
    return None


def _extract_experience_level(
    text: str, title: str, min_years: float | None
) -> ExperienceLevel | None:
    combined = f"{title} {text}".lower()
    keyword_map = [
        (r"\bintern(?:ship)?\b", ExperienceLevel.INTERN),
        (r"\bstaff\b", ExperienceLevel.STAFF),
        (r"\blead\b|\bprincipal\b", ExperienceLevel.LEAD),
        (r"\bsenior\b|\bsr\.?\b", ExperienceLevel.SENIOR),
        (r"\bjunior\b|\bjr\.?\b|\bentry[- ]level\b", ExperienceLevel.JUNIOR),
        (r"\bmid[- ]level\b", ExperienceLevel.MID),
    ]
    for pattern, level in keyword_map:
        if re.search(pattern, combined):
            return level

    if min_years is not None:
        if min_years <= 1.5:
            return ExperienceLevel.JUNIOR
        if min_years < 5:
            return ExperienceLevel.MID
        return ExperienceLevel.SENIOR
    return None


def _parse_salary_number(raw_num: str, has_k: bool) -> int:
    value = int(float(raw_num.replace(",", "")))
    if has_k:
        value *= 1000
    return value


def _extract_salary_range(text: str) -> tuple[int | None, int | None]:
    range_match = re.search(
        r"\$\s*(\d[\d,]*(?:\.\d+)?)\s*(k)?\s*(?:-|–|to)\s*\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(k)?",
        text,
        flags=re.IGNORECASE,
    )
    if range_match:
        low_num, low_k, high_num, high_k = range_match.groups()
        # Handle "$120 - $150k" where the 'k' only appears on the upper bound.
        low_has_k = bool(low_k or high_k)
        high_has_k = bool(high_k)
        low_val = _parse_salary_number(low_num, low_has_k)
        high_val = _parse_salary_number(high_num, high_has_k)
        return (min(low_val, high_val), max(low_val, high_val))

    single_match = re.search(
        r"\$\s*(\d[\d,]*(?:\.\d+)?)\s*(k)?\b",
        text,
        flags=re.IGNORECASE,
    )
    if single_match:
        num, has_k = single_match.groups()
        val = _parse_salary_number(num, bool(has_k))
        if val >= 20000:
            return (val, val)

    return (None, None)


def _extract_skills(cleaned_text: str) -> tuple[list[str], list[str]]:
    """Find known skills and split them into required vs preferred based on line context."""
    required: list[str] = []
    preferred: list[str] = []
    in_preferred_section = False

    # Match longest aliases first so multi-word skills (e.g., "machine learning") match cleanly.
    sorted_aliases = sorted(SKILL_ALIASES.keys(), key=len, reverse=True)

    for raw_line in cleaned_text.split("\n"):
        line = raw_line.strip()
        lowered = line.lower()

        if any(hint in lowered for hint in _PREFERRED_SECTION_HINTS):
            in_preferred_section = True
        elif any(
            header in lowered
            for header in ("requirements", "required", "must have", "responsibilities")
        ):
            in_preferred_section = False

        line_is_preferred = in_preferred_section or any(
            hint in lowered for hint in _PREFERRED_SECTION_HINTS
        )

        for alias in sorted_aliases:
            pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
            if re.search(pattern, lowered):
                canonical = SKILL_ALIASES[alias]
                if line_is_preferred:
                    preferred.append(canonical)
                else:
                    required.append(canonical)

    req_norm = normalize_skills(required)
    req_set = {s.lower() for s in req_norm}
    pref_norm = [s for s in normalize_skills(preferred) if s.lower() not in req_set]
    return req_norm, pref_norm


def parse_structured_record(
    record: dict[str, Any], source: str | None = None
) -> JobPosting:
    """Validate and normalize a structured job dictionary (e.g. from JSON)."""
    cleaned_desc = clean_description(str(record["raw_description"]))
    title = str(record["title"]).strip()
    company = str(record["company"]).strip()
    job_id = str(record.get("job_id") or "").strip() or generate_job_id(
        company, title, cleaned_desc
    )

    return JobPosting(
        job_id=job_id,
        title=title,
        company=company,
        location=record.get("location"),
        work_mode=record.get("work_mode"),
        experience_level=record.get("experience_level"),
        min_years_experience=record.get("min_years_experience"),
        salary_min=record.get("salary_min"),
        salary_max=record.get("salary_max"),
        currency=record.get("currency") or "USD",
        required_skills=normalize_skills(record.get("required_skills") or []),
        preferred_skills=normalize_skills(record.get("preferred_skills") or []),
        raw_description=cleaned_desc,
        parsed_summary=record.get("parsed_summary") or _summarize_text(cleaned_desc),
        source=record.get("source") or source,
    )


def build_job_posting_from_text(
    raw_text: str,
    *,
    title: str | None = None,
    company: str | None = None,
    job_id: str | None = None,
    location: str | None = None,
    work_mode: WorkMode | None = None,
    experience_level: ExperienceLevel | None = None,
    salary_text: str | None = None,
    extra_skills: list[str] | None = None,
    source: str | None = None,
) -> JobPosting:
    """Clean raw JD text, extract structured metadata, and return a validated JobPosting."""
    cleaned_desc = clean_description(raw_text)
    lines = [line.strip() for line in cleaned_desc.split("\n") if line.strip()]

    resolved_title = (title or (lines[0] if lines else "Untitled Role")).strip()
    resolved_company = (company or "Unknown Company").strip()
    resolved_id = (job_id or "").strip() or generate_job_id(
        resolved_company, resolved_title, cleaned_desc
    )

    min_years = _extract_min_years(cleaned_desc)
    salary_min, salary_max = _extract_salary_range(
        f"{salary_text or ''} {cleaned_desc}"
    )
    required_skills, preferred_skills = _extract_skills(cleaned_desc)

    if extra_skills:
        known_extra = [
            SKILL_ALIASES[s.strip().lower()]
            for s in extra_skills
            if s.strip().lower() in SKILL_ALIASES
        ]
        required_skills = normalize_skills([*required_skills, *known_extra])
        req_set = {s.lower() for s in required_skills}
        preferred_skills = [s for s in preferred_skills if s.lower() not in req_set]

    resolved_work_mode = work_mode or _extract_work_mode(cleaned_desc)
    resolved_level = experience_level or _extract_experience_level(
        cleaned_desc, resolved_title, min_years
    )

    return JobPosting(
        job_id=resolved_id,
        title=resolved_title,
        company=resolved_company,
        location=location,
        work_mode=resolved_work_mode,
        experience_level=resolved_level,
        min_years_experience=min_years,
        salary_min=salary_min,
        salary_max=salary_max,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        raw_description=cleaned_desc,
        parsed_summary=_summarize_text(cleaned_desc),
        source=source,
    )


def parse_raw_job_text(
    raw_text: str,
    title: str | None = None,
    company: str | None = None,
    location: str | None = None,
    source: str | None = None,
) -> JobPosting:
    """Parse unstructured JD text into a JobPosting without calling an external LLM."""
    return build_job_posting_from_text(
        raw_text=raw_text,
        title=title,
        company=company,
        location=location,
        source=source,
    )


def parse_with_gemini(
    raw_text: str,
    settings: Settings,
    source: str | None = None,
    client: Any | None = None,
) -> JobPosting:
    """Use Gemini structured output to parse messy unstructured JD text into JobPosting."""
    cleaned_desc = clean_description(raw_text)
    genai_client = client or genai.Client(api_key=settings.require_gemini_api_key())

    prompt = (
        "Extract structured job posting fields from the job description below. "
        "Separate must-have skills into required_skills and bonus/nice-to-have skills "
        "into preferred_skills. Write a concise 1-2 sentence parsed_summary.\n\n"
        f"Job Description:\n{cleaned_desc}"
    )

    response = genai_client.models.generate_content(
        model=settings.gemini_chat_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ExtractedJobFields,
            temperature=0.0,
        ),
    )

    extracted = ExtractedJobFields.model_validate_json(response.text)
    req_skills = normalize_skills(extracted.required_skills)
    req_set = {s.lower() for s in req_skills}
    pref_skills = [
        s for s in normalize_skills(extracted.preferred_skills) if s.lower() not in req_set
    ]

    return JobPosting(
        job_id=generate_job_id(extracted.company, extracted.title, cleaned_desc),
        title=extracted.title.strip(),
        company=extracted.company.strip(),
        location=extracted.location,
        work_mode=extracted.work_mode,
        experience_level=extracted.experience_level,
        min_years_experience=extracted.min_years_experience,
        salary_min=extracted.salary_min,
        salary_max=extracted.salary_max,
        currency=extracted.currency or "USD",
        required_skills=req_skills,
        preferred_skills=pref_skills,
        raw_description=cleaned_desc,
        parsed_summary=extracted.parsed_summary or _summarize_text(cleaned_desc),
        source=source,
    )
