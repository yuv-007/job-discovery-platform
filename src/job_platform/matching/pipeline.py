"""End-to-end 3-stage job discovery pipeline: Retrieval -> Reranking -> Matching."""

from job_platform.core.config import Settings
from job_platform.db.qdrant import get_qdrant_client
from job_platform.domain.schemas import CandidateProfile, MatchResult
from job_platform.ingestion.repository import JobRepository
from job_platform.matching.scorer import MatchingConstraints, PersonalisedMatcher
from job_platform.retrieval.embeddings import GeminiEmbedder
from job_platform.retrieval.reranker import CrossEncoderReranker
from job_platform.retrieval.semantic import (
    RetrievalFilters,
    SemanticRetriever,
    build_candidate_query_text,
)


class JobDiscoveryPipeline:
    """Combines Stage 1 (Qdrant), Stage 2 (Cross-Encoder), and Stage 3 (Matcher)."""

    def __init__(
        self,
        *,
        retriever: SemanticRetriever,
        reranker: CrossEncoderReranker,
        matcher: PersonalisedMatcher,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.matcher = matcher

    @classmethod
    def from_settings(cls, settings: Settings) -> "JobDiscoveryPipeline":
        """Build a live pipeline wired to SQLite, Qdrant, Gemini, and ONNX reranker."""
        retriever = SemanticRetriever(
            qdrant_client=get_qdrant_client(settings),
            collection_name=settings.qdrant_collection_name,
            embedder=GeminiEmbedder(settings),
            repository=JobRepository(settings.sqlite_db_path),
        )
        reranker = CrossEncoderReranker(model_name=settings.cross_encoder_model)
        matcher = PersonalisedMatcher()
        return cls(retriever=retriever, reranker=reranker, matcher=matcher)

    def discover_jobs(
        self,
        profile: CandidateProfile,
        *,
        user_query: str | None = None,
        retrieval_top_k: int = 30,
        rerank_top_k: int = 15,
        final_top_k: int = 10,
        retrieval_filters: RetrievalFilters | None = None,
        matching_constraints: MatchingConstraints | None = None,
    ) -> list[MatchResult]:
        """Run all 3 ranking stages and return explainable MatchResults."""
        cleaned_query = (user_query or "").strip()
        if cleaned_query:
            combined_query = (
                f"{build_candidate_query_text(profile)}\n"
                f"Focus / Question: {cleaned_query}"
            )
            stage1 = self.retriever.search_by_text(
                combined_query,
                top_k=retrieval_top_k,
                filters=retrieval_filters,
            )
            if not stage1:
                return []
            stage2 = self.reranker.rerank(
                combined_query,
                stage1,
                top_k=rerank_top_k,
            )
        else:
            stage1 = self.retriever.search_for_candidate(
                profile,
                top_k=retrieval_top_k,
                filters=retrieval_filters,
            )
            if not stage1:
                return []
            stage2 = self.reranker.rerank_for_candidate(
                profile,
                stage1,
                top_k=rerank_top_k,
            )

        return self.matcher.match(
            profile,
            stage2,
            top_k=final_top_k,
            constraints=matching_constraints,
        )
