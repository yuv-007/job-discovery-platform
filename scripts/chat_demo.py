"""Phase 8 terminal interface: interactive RAG chat with persistent SQLite memory."""

import logging

from job_platform.core.config import get_settings
from job_platform.core.logging import configure_logging
from job_platform.domain.schemas import CandidateProfile, WorkMode
from job_platform.rag.assistant import JobAssistant
from job_platform.rag.context_store import CandidateRepository, ConversationRepository
from job_platform.rag.profile_parser import parse_resume_text


def _load_or_create_candidate(repo: CandidateRepository) -> CandidateProfile:
    candidate_id = input("Candidate ID [yuvraj]: ").strip() or "yuvraj"
    existing = repo.get_candidate(candidate_id)
    if existing is not None:
        print(
            f"Loaded saved profile '{existing.candidate_id}' "
            f"(skills={existing.skills}, exp={existing.years_experience:g} yrs)."
        )
        return existing

    print("No saved profile found. Paste a short bio/resume (or press Enter for default):")
    bio = input("> ").strip()
    if bio:
        profile = parse_resume_text(bio, candidate_id=candidate_id, name=candidate_id)
    else:
        profile = CandidateProfile(
            candidate_id=candidate_id,
            name=candidate_id,
            target_roles=["AI Engineer", "RAG Engineer"],
            skills=["Python", "FastAPI", "RAG", "Qdrant", "Docker"],
            years_experience=2.0,
            preferred_work_modes=[WorkMode.REMOTE, WorkMode.HYBRID],
            min_salary=85000,
            summary="Building semantic search, embeddings, and RAG backend systems.",
        )

    saved = repo.upsert_candidate(profile)
    print(f"Saved profile '{saved.candidate_id}' to SQLite!")
    return saved


def main() -> None:
    settings = get_settings()
    configure_logging("WARNING")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    candidate_repo = CandidateRepository(settings.sqlite_db_path)
    conv_repo = ConversationRepository(settings.sqlite_db_path)
    assistant = JobAssistant(
        settings,
        candidate_repo=candidate_repo,
        conversation_repo=conv_repo,
    )

    print("\n=== AI Job Discovery Assistant (Persistent Terminal Mode) ===")
    profile = _load_or_create_candidate(candidate_repo)

    past = conv_repo.list_conversations(candidate_id=profile.candidate_id)
    conv_id: str | None = None
    if past:
        latest = past[0]
        choice = input(
            f"Resume last chat '{latest['conversation_id']}' "
            f"({latest['message_count']} msgs)? [Y/n]: "
        ).strip().lower()
        if choice in {"", "y", "yes"}:
            conv_id = str(latest["conversation_id"])

    print("Type a question about matching jobs, or type 'exit' to quit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        response = assistant.chat(
            question,
            candidate_id=profile.candidate_id,
            conversation_id=conv_id,
            top_k=5,
        )
        conv_id = response.conversation_id
        print(f"\nAssistant (conv={conv_id}):\n{response.answer}\n")

        if response.matches:
            print("Top grounded matches considered:")
            for idx, m in enumerate(response.matches[:3], start=1):
                print(
                    f"  {idx}. [{m.job.job_id}] {m.job.title} @ {m.job.company} "
                    f"({round(m.scores.final_score * 100)}%)"
                )
            print()


if __name__ == "__main__":
    main()
