"""Phase 10: HTTP request and response schemas for FastAPI endpoints."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from job_platform.domain.schemas import CandidateProfile, JobPosting, MatchResult
from job_platform.matching.scorer import MatchingConstraints
from job_platform.rag.prompts import ChatTurn
from job_platform.retrieval.semantic import RetrievalFilters


class HealthResponse(BaseModel):
    status: str
    sqlite: dict[str, Any]
    qdrant: dict[str, Any]


class RawJobItem(BaseModel):
    raw_description: str = Field(min_length=1)
    title: str | None = None
    company: str | None = None
    location: str | None = None
    source: str | None = None


class IngestRawRequest(BaseModel):
    items: list[RawJobItem] = Field(min_length=1)
    use_llm: bool = False
    auto_index: bool = True


class IngestLiveRequest(BaseModel):
    source: Literal["remotive", "arbeitnow", "both"] = "both"
    search: str | None = None
    limit: int = Field(default=10, ge=1, le=50)
    auto_index: bool = True


class IngestResponse(BaseModel):
    ingested_count: int
    indexed_count: int
    job_ids: list[str]


class IndexResponse(BaseModel):
    newly_indexed: int
    total_vectors_in_qdrant: int


class ResumeParseRequest(BaseModel):
    candidate_id: str = Field(min_length=1)
    raw_resume: str = Field(min_length=1)
    name: str | None = None
    min_salary: int | None = Field(default=None, ge=0)
    use_llm: bool = False


class MatchRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "candidate_id": "default",
                "user_query": "Which AI, ML, or Python backend roles or internships fit me?",
                "top_k": 5,
                "retrieval_filters": None,
                "matching_constraints": None,
            }
        }
    )

    candidate_id: str = Field(default="default", min_length=1)
    user_query: str | None = None
    top_k: int = Field(default=5, ge=1, le=30)
    retrieval_filters: RetrievalFilters | None = None
    matching_constraints: MatchingConstraints | None = None


class MatchResponse(BaseModel):
    candidate_id: str
    count: int
    matches: list[MatchResult]


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "candidate_id": "default",
                "question": "Which jobs or internships fit my resume best, and what skills am I missing?",
                "conversation_id": None,
                "top_k": 5,
                "retrieval_filters": None,
                "matching_constraints": None,
            }
        }
    )

    candidate_id: str = Field(default="default", min_length=1)
    question: str = Field(min_length=1)
    conversation_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    retrieval_filters: RetrievalFilters | None = None
    matching_constraints: MatchingConstraints | None = None


class ChatResponse(BaseModel):
    conversation_id: str
    candidate_id: str
    answer: str
    cited_job_ids: list[str]
    matches: list[MatchResult]


class ConversationHistoryResponse(BaseModel):
    conversation_id: str
    turns: list[ChatTurn]


class JobListResponse(BaseModel):
    total: int
    jobs: list[JobPosting]
