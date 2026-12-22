"""Phase 8 tests: SQLite candidate & conversation persistence and resume parsing."""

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
from job_platform.rag.context_store import CandidateRepository, ConversationRepository
from job_platform.rag.profile_parser import parse_resume_text, parse_resume_with_gemini


def test_candidate_repository_crud_and_skill_normalization(tmp_path: Path) -> None:
    repo = CandidateRepository(tmp_path / "platform.db")

    saved = repo.upsert_candidate(
        CandidateProfile(
            candidate_id="cand-yuvraj",
            name="Yuvraj",
            target_roles=["AI Engineer"],
            skills=["py", "k8s", "qdrant", "Python3"],
            years_experience=2.0,
            preferred_work_modes=[WorkMode.REMOTE],
            min_salary=90000,
            summary="Building RAG apps.",
        )
    )
    assert saved.skills == ["Python", "Kubernetes", "Qdrant"]

    loaded = repo.get_candidate("cand-yuvraj")
    assert loaded is not None
    assert loaded.name == "Yuvraj"
    assert loaded.preferred_work_modes == [WorkMode.REMOTE]
    assert len(repo.list_candidates()) == 1

    assert repo.delete_candidate("cand-yuvraj") is True
    assert repo.get_candidate("cand-yuvraj") is None


def test_conversation_repository_persists_chronological_history(tmp_path: Path) -> None:
    db_path = tmp_path / "platform.db"
    cand_repo = CandidateRepository(db_path)
    conv_repo = ConversationRepository(db_path)

    cand_repo.upsert_candidate(CandidateProfile(candidate_id="c1", skills=["Python"]))
    conv_id = conv_repo.create_conversation(candidate_id="c1")

    conv_repo.add_message(conv_id, "user", "First question")
    conv_repo.add_message(
        conv_id, "assistant", "First answer", metadata={"cited_job_ids": ["j1"]}
    )
    conv_repo.add_message(conv_id, "user", "Follow-up question")

    history = conv_repo.get_history(conv_id, limit=10)
    assert [(t.role, t.content) for t in history] == [
        ("user", "First question"),
        ("assistant", "First answer"),
        ("user", "Follow-up question"),
    ]

    convs = conv_repo.list_conversations(candidate_id="c1")
    assert len(convs) == 1
    assert convs[0]["message_count"] == 3


def test_parse_resume_text_and_gemini_parser(tmp_path: Path) -> None:
    offline = parse_resume_text(
        "AI Engineer with 2.5 years of experience in py, FastAPI, RAG, and Qdrant. Looking for remote roles.",
        candidate_id="c-off",
        name="Asha",
        min_salary=95000,
    )
    assert offline.candidate_id == "c-off"
    assert "AI Engineer" in offline.target_roles
    assert offline.years_experience == 2.5
    assert offline.preferred_work_modes == [WorkMode.REMOTE]
    assert set(["Python", "FastAPI", "RAG", "Qdrant"]).issubset(set(offline.skills))

    settings = Settings(
        _env_file=None,
        sqlite_db_path=tmp_path / "db.sqlite",
        gemini_api_key="dummy-key",
    )
    fake_json = """{
        "name": "Asha",
        "target_roles": ["ML Engineer"],
        "skills": ["py", "pytorch", "k8s"],
        "years_experience": 3.0,
        "preferred_locations": ["Bengaluru"],
        "preferred_work_modes": ["hybrid"],
        "min_salary": 110000,
        "summary": "ML engineer focused on NLP and retrieval."
    }"""

    class FakeModels:
        def generate_content(self, **_kwargs):
            return SimpleNamespace(text=fake_json)

    parsed = parse_resume_with_gemini(
        "Asha resume text",
        settings,
        candidate_id="c-gem",
        client=SimpleNamespace(models=FakeModels()),
    )
    assert parsed.skills == ["Python", "PyTorch", "Kubernetes"]
    assert parsed.preferred_locations == ["Bengaluru"]
    assert parsed.preferred_work_modes == [WorkMode.HYBRID]


def test_job_assistant_chat_remembers_context_across_restarts(tmp_path: Path) -> None:
    db_path = tmp_path / "platform.db"
    settings = Settings(
        _env_file=None,
        sqlite_db_path=db_path,
        gemini_api_key="dummy-key",
    )

    cand_repo = CandidateRepository(db_path)
    cand_repo.upsert_candidate(
        CandidateProfile(
            candidate_id="yuvraj",
            name="Yuvraj",
            skills=["Python", "RAG", "Qdrant"],
            years_experience=2.0,
        )
    )

    match = MatchResult(
        job=JobPosting(
            job_id="job-rag-002",
            title="Generative AI & RAG Engineer",
            company="SynthMind AI",
            raw_description="Build RAG backends with Qdrant.",
        ),
        scores=ScoreBreakdown(semantic_score=0.8, final_score=0.88),
        matched_skills=["Python", "RAG", "Qdrant"],
        missing_skills=[],
    )

    class FakePipeline:
        def discover_jobs(self, *_args, **_kwargs):
            return [match]

    prompts_seen: list[str] = []

    class FakeModels:
        def generate_content(self, *, contents, **_kwargs):
            prompts_seen.append(contents)
            return SimpleNamespace(
                text=f"Turn {len(prompts_seen)}: Recommend SynthMind AI (job-rag-002)."
            )

    # First session asks Turn 1
    assistant_session1 = JobAssistant(
        settings,
        pipeline=FakePipeline(),
        genai_client=SimpleNamespace(models=FakeModels()),
    )
    r1 = assistant_session1.chat(
        "Which RAG jobs fit me?",
        candidate_id="yuvraj",
    )

    # Simulate app restart with a brand-new JobAssistant pointing at the same SQLite DB
    assistant_session2 = JobAssistant(
        settings,
        pipeline=FakePipeline(),
        genai_client=SimpleNamespace(models=FakeModels()),
    )
    r2 = assistant_session2.chat(
        "Tell me more about the first one.",
        candidate_id="yuvraj",
        conversation_id=r1.conversation_id,
    )

    assert r2.conversation_id == r1.conversation_id
    # Turn 2's prompt automatically includes Turn 1's question and answer from SQLite!
    assert "USER: Which RAG jobs fit me?" in prompts_seen[1]
    assert "ASSISTANT: Turn 1: Recommend SynthMind AI (job-rag-002)." in prompts_seen[1]

    with pytest.raises(ValueError, match="not found"):
        assistant_session2.chat("Hello", candidate_id="unknown-user")
