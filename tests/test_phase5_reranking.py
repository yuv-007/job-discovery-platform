"""Phase 5 tests: Cross-Encoder reranking, sigmoid scaling, and order refinement."""

import math

import pytest

from job_platform.domain.schemas import CandidateProfile, JobPosting, WorkMode
from job_platform.retrieval.reranker import CrossEncoderReranker, sigmoid
from job_platform.retrieval.semantic import RetrievedJob


class FakeCrossEncoderScorer:
    """Scores pairs higher when specific target keywords appear in the job text."""

    def __init__(self) -> None:
        self.received_query: str = ""
        self.received_docs: list[str] = []

    def score_pairs(self, query: str, documents: list[str]) -> list[float]:
        self.received_query = query
        self.received_docs = documents
        scores: list[float] = []
        for doc in documents:
            lowered = doc.lower()
            if "rag" in lowered and "qdrant" in lowered:
                scores.append(sigmoid(4.5))
            elif "fastapi" in lowered:
                scores.append(sigmoid(1.2))
            else:
                scores.append(sigmoid(-2.0))
        return scores


def _make_retrieved(
    job_id: str, title: str, description: str, semantic_score: float
) -> RetrievedJob:
    job = JobPosting(
        job_id=job_id,
        title=title,
        company="TestCo",
        work_mode=WorkMode.REMOTE,
        raw_description=description,
    )
    return RetrievedJob(job=job, semantic_score=semantic_score)


def test_sigmoid_handles_extreme_logits_safely() -> None:
    assert math.isclose(sigmoid(0.0), 0.5, rel_tol=1e-6)
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(-1000.0) < 1e-10


def test_cross_encoder_reranker_reorders_stage1_candidates() -> None:
    # Stage 1 ranked the generic Python job higher than the exact RAG+Qdrant job.
    stage1 = [
        _make_retrieved(
            "job-generic",
            "Python Backend Engineer",
            "Build FastAPI microservices.",
            semantic_score=0.82,
        ),
        _make_retrieved(
            "job-unrelated",
            "Frontend Engineer",
            "Build React interfaces.",
            semantic_score=0.79,
        ),
        _make_retrieved(
            "job-exact",
            "RAG Engineer",
            "Build RAG systems using Qdrant and FastAPI.",
            semantic_score=0.75,
        ),
    ]

    scorer = FakeCrossEncoderScorer()
    reranker = CrossEncoderReranker(scorer=scorer)
    candidate = CandidateProfile(
        candidate_id="cand-1",
        target_roles=["RAG Engineer"],
        skills=["Python", "Qdrant", "RAG"],
    )

    reranked = reranker.rerank_for_candidate(candidate, stage1, top_k=2)

    assert len(reranked) == 2
    assert len(scorer.received_docs) == 3
    assert "RAG Engineer" in scorer.received_query
    # Cross-Encoder promotes job-exact from #3 to #1.
    assert reranked[0].job.job_id == "job-exact"
    assert reranked[1].job.job_id == "job-generic"
    assert reranked[0].rerank_score > reranked[1].rerank_score
    assert 0.0 <= reranked[0].rerank_score <= 1.0


def test_cross_encoder_reranker_edge_cases() -> None:
    reranker = CrossEncoderReranker(scorer=FakeCrossEncoderScorer())
    assert reranker.rerank("python developer", [], top_k=5) == []

    with pytest.raises(ValueError, match="cannot be empty"):
        reranker.rerank("   ", [_make_retrieved("j1", "Dev", "Code", 0.5)])
