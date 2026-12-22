"""Phase 7 tests: RAG prompt grounding, JobAssistant citations, and empty-match guard."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from job_platform.core.config import Settings
from job_platform.domain.schemas import (
    CandidateProfile,
    JobPosting,
    MatchResult,
    ScoreBreakdown,
    WorkMode,
)
from job_platform.rag.assistant import JobAssistant
from job_platform.rag.prompts import SYSTEM_INSTRUCTION, ChatTurn, build_rag_prompt


def _sample_profile() -> CandidateProfile:
    return CandidateProfile(
        candidate_id="cand-1",
        name="Yuvraj",
        target_roles=["AI Engineer"],
        skills=["Python", "FastAPI", "RAG", "Qdrant"],
        years_experience=2.0,
        preferred_work_modes=[WorkMode.REMOTE],
        min_salary=90000,
    )


def _sample_match(job_id: str = "job-rag-002") -> MatchResult:
    return MatchResult(
        job=JobPosting(
            job_id=job_id,
            title="Generative AI & RAG Engineer",
            company="SynthMind AI",
            location="Remote",
            work_mode=WorkMode.REMOTE,
            min_years_experience=2.0,
            salary_min=120000,
            salary_max=160000,
            required_skills=["Python", "RAG", "Qdrant", "Docker"],
            raw_description="Design grounded RAG workflows with Qdrant and FastAPI.",
            source="https://example.com/jobs/rag-002",
        ),
        scores=ScoreBreakdown(
            semantic_score=0.79,
            rerank_score=0.99,
            skill_match_score=0.75,
            preference_score=1.0,
            final_score=0.89,
        ),
        matched_skills=["Python", "RAG", "Qdrant"],
        missing_skills=["Docker"],
    )


def test_build_rag_prompt_includes_grounded_facts_and_history() -> None:
    prompt = build_rag_prompt(
        question="Should I apply to the SynthMind role?",
        profile=_sample_profile(),
        matches=[_sample_match()],
        history=[
            ChatTurn(role="user", content="Show me remote AI jobs."),
            ChatTurn(role="assistant", content="SynthMind AI is your top match."),
        ],
    )

    assert "=== CANDIDATE PROFILE ===" in prompt
    assert "=== RETRIEVED MATCHED JOBS ===" in prompt
    assert "job-rag-002" in prompt
    assert "Matched Skills: Python, RAG, Qdrant" in prompt
    assert "Missing Required Skills: Docker" in prompt
    assert "https://example.com/jobs/rag-002" in prompt
    assert "USER: Show me remote AI jobs." in prompt
    assert "Should I apply to the SynthMind role?" in prompt


def test_job_assistant_retrieves_grounds_and_cites_jobs(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        sqlite_db_path=tmp_path / "db.sqlite",
        gemini_api_key="dummy-key",
    )
    match = _sample_match("job-rag-002")

    pipeline_calls: list[dict] = []

    class FakePipeline:
        def discover_jobs(self, profile, **kwargs):
            pipeline_calls.append({"profile": profile, **kwargs})
            return [match]

    gemini_calls: list[dict] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            gemini_calls.append(
                {
                    "model": model,
                    "contents": contents,
                    "system_instruction": config.system_instruction,
                }
            )
            return SimpleNamespace(
                text=(
                    "Your strongest fit is Generative AI & RAG Engineer at SynthMind AI "
                    "(job-rag-002). You already match Python, RAG, and Qdrant; only "
                    "Docker is missing."
                )
            )

    assistant = JobAssistant(
        settings,
        pipeline=FakePipeline(),
        genai_client=SimpleNamespace(models=FakeModels()),
    )

    resp = assistant.ask(
        "Which remote RAG job fits me best?",
        _sample_profile(),
        top_k=5,
    )

    assert len(pipeline_calls) == 1
    assert pipeline_calls[0]["user_query"] == "Which remote RAG job fits me best?"
    assert len(gemini_calls) == 1
    assert gemini_calls[0]["system_instruction"] == SYSTEM_INSTRUCTION
    assert "job-rag-002" in gemini_calls[0]["contents"]
    assert resp.cited_job_ids == ["job-rag-002"]
    assert len(resp.matches) == 1


def test_job_assistant_handles_empty_matches_and_blank_question(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        sqlite_db_path=tmp_path / "db.sqlite",
        gemini_api_key="dummy-key",
    )

    class EmptyPipeline:
        def discover_jobs(self, *_args, **_kwargs):
            return []

    class FailingGemini:
        # Should never be called when no jobs matched.
        def generate_content(self, **_kwargs):
            raise AssertionError("Gemini should not be called on empty matches")

    assistant = JobAssistant(
        settings,
        pipeline=EmptyPipeline(),
        genai_client=SimpleNamespace(models=FailingGemini()),
    )

    resp = assistant.ask("Any aerospace roles?", _sample_profile())
    assert resp.matches == []
    assert resp.cited_job_ids == []
    assert "couldn't find any jobs" in resp.answer.lower()

    with pytest.raises(ValueError, match="cannot be empty"):
        assistant.ask("   ", _sample_profile())
