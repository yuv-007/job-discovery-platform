"""Phase 4: Semantic retrieval using query embeddings and Qdrant ANN search."""

import logging

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, Range

from job_platform.domain.schemas import (
    CandidateProfile,
    ExperienceLevel,
    JobPosting,
    WorkMode,
)
from job_platform.ingestion.cleaner import normalize_skills
from job_platform.ingestion.repository import JobRepository
from job_platform.retrieval.embeddings import Embedder

logger = logging.getLogger(__name__)


class RetrievalFilters(BaseModel):
    """Optional metadata filters pushed down into Qdrant during vector search."""

    work_modes: list[WorkMode] | None = None
    experience_levels: list[ExperienceLevel] | None = None
    required_skills_any: list[str] | None = None
    min_salary: int | None = Field(default=None, ge=0)
    max_years_experience: float | None = Field(default=None, ge=0)


class RetrievedJob(BaseModel):
    """A full JobPosting paired with its Stage 1 vector similarity score."""

    job: JobPosting
    semantic_score: float


def build_candidate_query_text(profile: CandidateProfile) -> str:
    """Turn a CandidateProfile into a clear natural-language search query."""
    parts: list[str] = []

    if profile.target_roles:
        parts.append(f"Target Roles: {', '.join(profile.target_roles)}")

    normalized_skills = normalize_skills(profile.skills)
    if normalized_skills:
        parts.append(f"Skills: {', '.join(normalized_skills)}")

    if profile.years_experience > 0:
        parts.append(f"Experience: {profile.years_experience:g} years")

    if profile.preferred_work_modes:
        modes = ", ".join(mode.value for mode in profile.preferred_work_modes)
        parts.append(f"Preferred Work Mode: {modes}")

    if profile.preferred_locations:
        parts.append(f"Preferred Locations: {', '.join(profile.preferred_locations)}")

    if profile.summary.strip():
        parts.append(f"Profile Summary: {profile.summary.strip()}")

    if not parts:
        raise ValueError(
            "CandidateProfile must include at least one target role, skill, or summary."
        )

    return "\n".join(parts)


def build_qdrant_filter(filters: RetrievalFilters | None) -> Filter | None:
    """Convert RetrievalFilters into a Qdrant Filter object, or None if empty."""
    if filters is None:
        return None

    conditions: list[FieldCondition] = []

    if filters.work_modes:
        conditions.append(
            FieldCondition(
                key="work_mode",
                match=MatchAny(any=[mode.value for mode in filters.work_modes]),
            )
        )

    if filters.experience_levels:
        conditions.append(
            FieldCondition(
                key="experience_level",
                match=MatchAny(any=[lvl.value for lvl in filters.experience_levels]),
            )
        )

    if filters.required_skills_any:
        norm_skills = normalize_skills(filters.required_skills_any)
        if norm_skills:
            conditions.append(
                FieldCondition(
                    key="required_skills",
                    match=MatchAny(any=norm_skills),
                )
            )

    if filters.min_salary is not None:
        conditions.append(
            FieldCondition(
                key="salary_max",
                range=Range(gte=filters.min_salary),
            )
        )

    if filters.max_years_experience is not None:
        conditions.append(
            FieldCondition(
                key="min_years_experience",
                range=Range(lte=filters.max_years_experience),
            )
        )

    return Filter(must=conditions) if conditions else None


class SemanticRetriever:
    """Stage 1 retrieval: embeds a query, queries Qdrant, and hydrates jobs from SQLite."""

    def __init__(
        self,
        qdrant_client: QdrantClient,
        collection_name: str,
        embedder: Embedder,
        repository: JobRepository,
    ) -> None:
        self.qdrant_client = qdrant_client
        self.collection_name = collection_name
        self.embedder = embedder
        self.repository = repository

    def search_by_text(
        self,
        query_text: str,
        *,
        top_k: int = 30,
        filters: RetrievalFilters | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedJob]:
        """Search Qdrant by meaning for a free-text query and hydrate full jobs."""
        cleaned_query = query_text.strip()
        if not cleaned_query:
            raise ValueError("query_text cannot be empty")

        query_vector = self.embedder.embed_query(cleaned_query)
        qdrant_filter = build_qdrant_filter(filters)

        response = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=qdrant_filter,
            limit=top_k,
            with_payload=True,
            score_threshold=score_threshold,
        )

        ordered_hits: list[tuple[str, float]] = []
        for point in response.points:
            payload = point.payload or {}
            job_id = payload.get("job_id")
            if job_id:
                ordered_hits.append((str(job_id), float(point.score)))

        jobs_by_id = self.repository.get_jobs_by_ids(
            [job_id for job_id, _ in ordered_hits]
        )

        results: list[RetrievedJob] = []
        for job_id, score in ordered_hits:
            job = jobs_by_id.get(job_id)
            if job is None:
                logger.warning("Qdrant hit job_id=%s not found in SQLite", job_id)
                continue
            results.append(RetrievedJob(job=job, semantic_score=score))

        logger.info(
            "Semantic search returned %d jobs (requested top_k=%d)",
            len(results),
            top_k,
        )
        return results

    def search_for_candidate(
        self,
        profile: CandidateProfile,
        *,
        top_k: int = 30,
        filters: RetrievalFilters | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedJob]:
        """Build a semantic query from a CandidateProfile and retrieve top jobs."""
        query_text = build_candidate_query_text(profile)
        return self.search_by_text(
            query_text,
            top_k=top_k,
            filters=filters,
            score_threshold=score_threshold,
        )
