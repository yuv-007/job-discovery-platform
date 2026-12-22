"""Phase 8: Resume / bio text parser to build CandidateProfile automatically."""

import io
import re
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

from job_platform.core.config import Settings
from job_platform.domain.schemas import CandidateProfile, WorkMode
from job_platform.ingestion.cleaner import SKILL_ALIASES, clean_description, normalize_skills
from job_platform.ingestion.parser import _extract_min_years, _extract_work_mode


class ExtractedCandidateFields(BaseModel):
    """Schema used when asking Gemini to extract a CandidateProfile from resume text."""

    name: str | None = None
    target_roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    years_experience: float | None = Field(default=0.0, ge=0)
    preferred_locations: list[str] = Field(default_factory=list)
    preferred_work_modes: list[WorkMode] = Field(default_factory=list)
    min_salary: int | None = Field(default=None, ge=0)
    summary: str | None = ""


_COMMON_ROLE_PATTERNS = [
    ("AI Engineer", r"\bai\s+engineer\b"),
    ("Machine Learning Engineer", r"\bmachine\s+learning\s+engineer\b|\bml\s+engineer\b"),
    ("RAG Engineer", r"\brag\s+engineer\b"),
    ("Backend Engineer", r"\bbackend\s+(?:python\s+)?engineer\b|\bbackend\s+developer\b"),
    ("Data Scientist", r"\bdata\s+scientist\b"),
    ("Data Engineer", r"\bdata\s+engineer\b"),
    ("MLOps Engineer", r"\bmlops\s+engineer\b"),
    ("Full-Stack Engineer", r"\bfull[- ]stack\s+(?:ai\s+)?(?:engineer|developer)\b"),
]


def extract_text_from_resume_bytes(content: bytes, filename: str) -> str:
    """Extract plain text from an uploaded .pdf, .txt, or .md resume file."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
        combined = "\n\n".join(text for text in pages_text if text)
        if not combined.strip():
            raise ValueError(
                "Could not extract selectable text from the PDF (it may be a scanned image)."
            )
        return combined

    if ext in {".txt", ".md"}:
        text = content.decode("utf-8", errors="ignore").strip()
        if not text:
            raise ValueError("Uploaded resume file is empty.")
        return text

    raise ValueError(
        f"Unsupported file format '{ext or 'unknown'}'. Please upload a .pdf, .txt, or .md file."
    )


def parse_resume_text(
    raw_resume: str,
    *,
    candidate_id: str = "default",
    name: str | None = None,
    min_salary: int | None = None,
) -> CandidateProfile:
    """Extract skills, experience, work mode, and roles from resume text offline."""
    cleaned = clean_description(raw_resume)
    lowered = cleaned.lower()

    sorted_aliases = sorted(SKILL_ALIASES.keys(), key=len, reverse=True)
    found_skills: list[str] = []
    for alias in sorted_aliases:
        pattern = rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])"
        if re.search(pattern, lowered):
            found_skills.append(SKILL_ALIASES[alias])

    roles = [
        label
        for label, pattern in _COMMON_ROLE_PATTERNS
        if re.search(pattern, lowered)
    ]

    years = _extract_min_years(cleaned) or 0.0
    work_mode = _extract_work_mode(cleaned)
    work_modes = [work_mode] if work_mode else []

    summary = re.sub(r"\s+", " ", cleaned).strip()
    if len(summary) > 400:
        summary = summary[:400].rsplit(" ", 1)[0] + "..."

    return CandidateProfile(
        candidate_id=candidate_id,
        name=name,
        target_roles=roles,
        skills=normalize_skills(found_skills),
        years_experience=years,
        preferred_work_modes=work_modes,
        min_salary=min_salary,
        summary=summary,
    )


def parse_resume_with_gemini(
    raw_resume: str,
    settings: Settings,
    *,
    candidate_id: str = "default",
    client: Any | None = None,
) -> CandidateProfile:
    """Use Gemini structured output to parse messy resume text into CandidateProfile."""
    cleaned = clean_description(raw_resume)
    genai_client = client or genai.Client(api_key=settings.require_gemini_api_key())

    prompt = (
        "Extract structured candidate profile fields from the resume or bio below. "
        "Include technical skills, target roles, total years of experience, "
        "preferred locations/work modes if mentioned, and a concise 2-sentence summary.\n\n"
        f"Resume / Bio:\n{cleaned}"
    )

    response = genai_client.models.generate_content(
        model=settings.gemini_chat_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ExtractedCandidateFields,
            temperature=0.0,
        ),
    )
    extracted = ExtractedCandidateFields.model_validate_json(response.text)

    return CandidateProfile(
        candidate_id=candidate_id,
        name=extracted.name,
        target_roles=extracted.target_roles,
        skills=normalize_skills(extracted.skills),
        years_experience=extracted.years_experience or 0.0,
        preferred_locations=extracted.preferred_locations,
        preferred_work_modes=extracted.preferred_work_modes,
        min_salary=extracted.min_salary,
        summary=extracted.summary or "",
    )
