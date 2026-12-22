"""Phase 6: Personalised multi-signal matching, hard constraints, and explainability."""

import logging

from pydantic import BaseModel, Field, model_validator

from job_platform.domain.schemas import (
    CandidateProfile,
    JobPosting,
    MatchResult,
    ScoreBreakdown,
)
from job_platform.ingestion.cleaner import normalize_skills
from job_platform.retrieval.reranker import RerankedJob

logger = logging.getLogger(__name__)


class MatchingWeights(BaseModel):
    """Weights controlling how Stage 1, Stage 2, skills, and preferences combine."""

    rerank_weight: float = Field(default=0.40, ge=0.0)
    semantic_weight: float = Field(default=0.20, ge=0.0)
    skill_weight: float = Field(default=0.25, ge=0.0)
    preference_weight: float = Field(default=0.15, ge=0.0)

    @model_validator(mode="after")
    def validate_total_weight(self) -> "MatchingWeights":
        total = (
            self.rerank_weight
            + self.semantic_weight
            + self.skill_weight
            + self.preference_weight
        )
        if total <= 0.0:
            raise ValueError("At least one matching weight must be greater than zero.")
        return self

    def normalized(self) -> tuple[float, float, float, float]:
        total = (
            self.rerank_weight
            + self.semantic_weight
            + self.skill_weight
            + self.preference_weight
        )
        return (
            self.rerank_weight / total,
            self.semantic_weight / total,
            self.skill_weight / total,
            self.preference_weight / total,
        )


class MatchingConstraints(BaseModel):
    """Hard eligibility rules applied before ranking."""

    enforce_experience: bool = True
    experience_stretch_years: float = Field(default=1.0, ge=0.0)
    enforce_salary: bool = True
    enforce_work_mode: bool = False
    enforce_location: bool = False


def _location_matches(job_location: str | None, preferred_locations: list[str]) -> bool:
    if not job_location or not preferred_locations:
        return False
    job_loc = job_location.lower()
    if "worldwide" in job_loc or "anywhere" in job_loc:
        return True
    return any(pref.strip().lower() in job_loc for pref in preferred_locations if pref.strip())


def passes_hard_constraints(
    job: JobPosting,
    profile: CandidateProfile,
    constraints: MatchingConstraints,
) -> bool:
    """Return True if a job satisfies the candidate's hard dealbreakers."""
    if constraints.enforce_experience and job.min_years_experience is not None:
        max_allowed = profile.years_experience + constraints.experience_stretch_years
        if job.min_years_experience > max_allowed:
            return False

    if (
        constraints.enforce_salary
        and profile.min_salary is not None
        and job.salary_max is not None
        and job.salary_max < profile.min_salary
    ):
        return False

    if (
        constraints.enforce_work_mode
        and profile.preferred_work_modes
        and job.work_mode is not None
        and job.work_mode not in profile.preferred_work_modes
    ):
        return False

    if (
        constraints.enforce_location
        and profile.preferred_locations
        and not _location_matches(job.location, profile.preferred_locations)
    ):
        return False

    return True


def compute_skill_match(
    job: JobPosting, profile: CandidateProfile
) -> tuple[float, list[str], list[str]]:
    """Compare candidate skills against job required/preferred skills."""
    candidate_skills = normalize_skills(profile.skills)
    candidate_set = {s.lower() for s in candidate_skills}

    req_skills = normalize_skills(job.required_skills)
    pref_skills = normalize_skills(job.preferred_skills)

    matched_required = [s for s in req_skills if s.lower() in candidate_set]
    missing_required = [s for s in req_skills if s.lower() not in candidate_set]
    matched_preferred = [s for s in pref_skills if s.lower() in candidate_set]

    if not req_skills and not pref_skills:
        return 0.5, [], []

    if req_skills and pref_skills:
        req_ratio = len(matched_required) / len(req_skills)
        pref_ratio = len(matched_preferred) / len(pref_skills)
        score = 0.85 * req_ratio + 0.15 * pref_ratio
    elif req_skills:
        score = len(matched_required) / len(req_skills)
    else:
        score = 0.5 + 0.5 * (len(matched_preferred) / len(pref_skills))

    return min(1.0, max(0.0, score)), matched_required, missing_required


def compute_preference_score(job: JobPosting, profile: CandidateProfile) -> float:
    """Score soft alignment on work mode, location, salary, experience, and role title."""
    signals: list[float] = []

    if profile.preferred_work_modes:
        if job.work_mode in profile.preferred_work_modes:
            signals.append(1.0)
        elif job.work_mode is not None:
            signals.append(0.0)
        else:
            signals.append(0.5)

    if profile.preferred_locations:
        signals.append(
            1.0 if _location_matches(job.location, profile.preferred_locations) else 0.2
        )

    if profile.min_salary is not None and job.salary_max is not None:
        signals.append(1.0 if job.salary_max >= profile.min_salary else 0.0)

    if job.min_years_experience is not None:
        if profile.years_experience >= job.min_years_experience:
            signals.append(1.0)
        else:
            gap = job.min_years_experience - profile.years_experience
            signals.append(max(0.0, 1.0 - (gap / 2.0)))

    if profile.target_roles:
        title_lower = job.title.lower()
        role_tokens = {
            token
            for role in profile.target_roles
            for token in role.lower().split()
            if len(token) > 2
        }
        if role_tokens:
            hits = sum(1 for tok in role_tokens if tok in title_lower)
            signals.append(min(1.0, hits / max(1, min(3, len(role_tokens)))))

    if not signals:
        return 0.5
    return sum(signals) / len(signals)


def build_match_explanation(
    job: JobPosting,
    scores: ScoreBreakdown,
    matched_skills: list[str],
    missing_skills: list[str],
    profile: CandidateProfile,
) -> str:
    """Create a concise, factual summary explaining why a job ranked where it did."""
    pct = round(scores.final_score * 100)
    parts = [f"{pct}% overall match"]

    total_req = len(matched_skills) + len(missing_skills)
    if total_req > 0:
        skill_text = f"matched {len(matched_skills)}/{total_req} required skills"
        if matched_skills:
            skill_text += f" ({', '.join(matched_skills[:4])})"
        parts.append(skill_text)

    if missing_skills:
        parts.append(f"missing: {', '.join(missing_skills[:4])}")

    if job.work_mode and job.work_mode in profile.preferred_work_modes:
        parts.append(f"matches {job.work_mode.value} preference")

    return " — ".join(parts) + "."


class PersonalisedMatcher:
    """Applies hard constraints and computes explainable multi-signal MatchResults."""

    def __init__(
        self,
        *,
        weights: MatchingWeights | None = None,
        constraints: MatchingConstraints | None = None,
    ) -> None:
        self.weights = weights or MatchingWeights()
        self.constraints = constraints or MatchingConstraints()

    def match(
        self,
        profile: CandidateProfile,
        candidates: list[RerankedJob],
        *,
        top_k: int = 10,
        constraints: MatchingConstraints | None = None,
    ) -> list[MatchResult]:
        """Filter, score, explain, and rank reranked jobs for a specific candidate."""
        if not candidates or top_k <= 0:
            return []

        active_constraints = constraints or self.constraints
        w_rerank, w_sem, w_skill, w_pref = self.weights.normalized()

        results: list[MatchResult] = []
        filtered_out = 0

        for item in candidates:
            job = item.job
            if not passes_hard_constraints(job, profile, active_constraints):
                filtered_out += 1
                continue

            skill_score, matched, missing = compute_skill_match(job, profile)
            pref_score = compute_preference_score(job, profile)

            final_score = (
                w_rerank * item.rerank_score
                + w_sem * item.semantic_score
                + w_skill * skill_score
                + w_pref * pref_score
            )

            scores = ScoreBreakdown(
                semantic_score=round(item.semantic_score, 4),
                rerank_score=round(item.rerank_score, 4),
                skill_match_score=round(skill_score, 4),
                preference_score=round(pref_score, 4),
                final_score=round(final_score, 4),
            )
            explanation = build_match_explanation(
                job, scores, matched, missing, profile
            )

            results.append(
                MatchResult(
                    job=job,
                    scores=scores,
                    matched_skills=matched,
                    missing_skills=missing,
                    explanation=explanation,
                )
            )

        results.sort(key=lambda m: m.scores.final_score, reverse=True)
        logger.info(
            "PersonalisedMatcher evaluated %d candidates (%d filtered out) -> returning top %d",
            len(candidates),
            filtered_out,
            min(top_k, len(results)),
        )
        return results[:top_k]
