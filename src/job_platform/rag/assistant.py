"""Phase 7: RAG-based conversational assistant powered by Gemini and JobDiscoveryPipeline."""

import logging
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from job_platform.core.config import Settings
from job_platform.domain.schemas import CandidateProfile, MatchResult
from job_platform.matching.pipeline import JobDiscoveryPipeline
from job_platform.matching.scorer import MatchingConstraints
from job_platform.rag.context_store import CandidateRepository, ConversationRepository
from job_platform.rag.prompts import (
    SYSTEM_INSTRUCTION,
    ChatTurn,
    build_rag_prompt,
)
from job_platform.retrieval.semantic import RetrievalFilters

logger = logging.getLogger(__name__)


class AssistantResponse(BaseModel):
    """Structured reply from the RAG assistant along with the grounded jobs used."""

    answer: str
    matches: list[MatchResult] = Field(default_factory=list)
    cited_job_ids: list[str] = Field(default_factory=list)


class PersistentAssistantResponse(AssistantResponse):
    """AssistantResponse enriched with saved SQLite candidate and conversation IDs."""

    conversation_id: str
    candidate_id: str


class JobAssistant:
    """Conversational RAG assistant grounded in 3-stage matched job postings."""

    def __init__(
        self,
        settings: Settings,
        *,
        pipeline: JobDiscoveryPipeline | None = None,
        genai_client: Any | None = None,
        candidate_repo: CandidateRepository | None = None,
        conversation_repo: ConversationRepository | None = None,
    ) -> None:
        self.settings = settings
        self._pipeline = pipeline
        self._genai_client = genai_client
        self._candidate_repo = candidate_repo
        self._conversation_repo = conversation_repo

    def _get_candidate_repo(self) -> CandidateRepository:
        if self._candidate_repo is None:
            self._candidate_repo = CandidateRepository(self.settings.sqlite_db_path)
        return self._candidate_repo

    def _get_conversation_repo(self) -> ConversationRepository:
        if self._conversation_repo is None:
            self._conversation_repo = ConversationRepository(
                self.settings.sqlite_db_path
            )
        return self._conversation_repo

    def _get_pipeline(self) -> JobDiscoveryPipeline:
        if self._pipeline is None:
            self._pipeline = JobDiscoveryPipeline.from_settings(self.settings)
        return self._pipeline

    def _get_genai_client(self) -> Any:
        if self._genai_client is None:
            self._genai_client = genai.Client(
                api_key=self.settings.require_gemini_api_key()
            )
        return self._genai_client

    def ask(
        self,
        question: str,
        profile: CandidateProfile,
        *,
        history: list[ChatTurn] | None = None,
        top_k: int = 5,
        retrieval_filters: RetrievalFilters | None = None,
        matching_constraints: MatchingConstraints | None = None,
        pre_retrieved_matches: list[MatchResult] | None = None,
    ) -> AssistantResponse:
        """Retrieve relevant matched jobs and generate a grounded Gemini answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        if pre_retrieved_matches is not None:
            matches = pre_retrieved_matches[:top_k]
        else:
            matches = self._get_pipeline().discover_jobs(
                profile,
                user_query=cleaned_question,
                retrieval_top_k=self.settings.retrieval_top_k,
                rerank_top_k=max(top_k * 3, 15),
                final_top_k=top_k,
                retrieval_filters=retrieval_filters,
                matching_constraints=matching_constraints,
            )

        if not matches:
            return AssistantResponse(
                answer=(
                    "I couldn't find any jobs in the database that pass your current "
                    "filters and experience/salary constraints. Try relaxing your "
                    "minimum salary, experience stretch, or work-mode filter."
                ),
                matches=[],
                cited_job_ids=[],
            )

        prompt = build_rag_prompt(
            question=cleaned_question,
            profile=profile,
            matches=matches,
            history=history,
        )

        client = self._get_genai_client()
        response = client.models.generate_content(
            model=self.settings.gemini_chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,
            ),
        )
        answer_text = (response.text or "").strip()

        cited_ids = [
            m.job.job_id
            for m in matches
            if m.job.job_id in answer_text
            or m.job.title.lower() in answer_text.lower()
        ]
        logger.info(
            "RAG assistant answered with %d retrieved jobs (%d cited)",
            len(matches),
            len(cited_ids),
        )
        return AssistantResponse(
            answer=answer_text,
            matches=matches,
            cited_job_ids=cited_ids,
        )

    def chat(
        self,
        question: str,
        *,
        candidate_id: str,
        conversation_id: str | None = None,
        top_k: int = 5,
        history_limit: int = 6,
        retrieval_filters: RetrievalFilters | None = None,
        matching_constraints: MatchingConstraints | None = None,
        pre_retrieved_matches: list[MatchResult] | None = None,
    ) -> PersistentAssistantResponse:
        """Load candidate & chat history from SQLite, answer, and persist both turns."""
        candidate_repo = self._get_candidate_repo()
        profile = candidate_repo.get_candidate(candidate_id)
        if profile is None:
            raise ValueError(
                f"Candidate '{candidate_id}' not found in SQLite. Save a profile first."
            )

        conv_repo = self._get_conversation_repo()
        conv_id = conv_repo.ensure_conversation(
            conversation_id, candidate_id=candidate_id
        )
        history = conv_repo.get_history(conv_id, limit=history_limit)

        result = self.ask(
            question,
            profile,
            history=history,
            top_k=top_k,
            retrieval_filters=retrieval_filters,
            matching_constraints=matching_constraints,
            pre_retrieved_matches=pre_retrieved_matches,
        )

        conv_repo.add_message(conv_id, "user", question.strip())
        conv_repo.add_message(
            conv_id,
            "assistant",
            result.answer,
            metadata={"cited_job_ids": result.cited_job_ids},
        )

        return PersistentAssistantResponse(
            conversation_id=conv_id,
            candidate_id=candidate_id,
            answer=result.answer,
            matches=result.matches,
            cited_job_ids=result.cited_job_ids,
        )
