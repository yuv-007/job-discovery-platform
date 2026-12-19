"""Pydantic domain models defining contracts between platform components."""

from enum import Enum
from pydantic import BaseModel, Field, model_validator


class WorkMode(str, Enum):
    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"


class ExperienceLevel(str, Enum):
    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    STAFF = "staff"
    LEAD = "lead"


class JobPosting(BaseModel):
    """Canonical representation of a parsed and stored job posting."""

    job_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    company: str = Field(min_length=1)
    location: str | None = None
    work_mode: WorkMode | None = None
    experience_level: ExperienceLevel | None = None
    min_years_experience: float | None = Field(default=None, ge=0)
    salary_min: int | None = Field(default=None, ge=0)
    salary_max: int | None = Field(default=None, ge=0)
    currency: str = "USD"
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    raw_description: str = Field(min_length=1)
    parsed_summary: str | None = None
    source: str | None = None

    @model_validator(mode="after")
    def validate_salary_range(self) -> "JobPosting":
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_max < self.salary_min
        ):
            raise ValueError("salary_max must be greater than or equal to salary_min")
        return self


class CandidateProfile(BaseModel):
    """Structured candidate profile and search preferences."""

    candidate_id: str = Field(min_length=1)
    name: str | None = None
    target_roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    years_experience: float = Field(default=0.0, ge=0)
    preferred_locations: list[str] = Field(default_factory=list)
    preferred_work_modes: list[WorkMode] = Field(default_factory=list)
    min_salary: int | None = Field(default=None, ge=0)
    summary: str = ""


class ScoreBreakdown(BaseModel):
    """Decomposed scoring signals for explainable ranking."""

    semantic_score: float
    rerank_score: float | None = None
    skill_match_score: float | None = None
    preference_score: float | None = None
    final_score: float


class MatchResult(BaseModel):
    """Ranked job recommendation paired with transparent scoring and skill overlap."""

    job: JobPosting
    scores: ScoreBreakdown
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    explanation: str | None = None
