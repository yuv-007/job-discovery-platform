"""Phase 9 tests: Precision@K, Recall@K, NDCG@K, EvalRepo, and stage comparison."""

import math
from pathlib import Path

from qdrant_client import QdrantClient

from job_platform.domain.schemas import CandidateProfile, JobPosting, WorkMode
from job_platform.evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k
from job_platform.evaluation.runner import (
    EvalCase,
    EvaluationRepository,
    PipelineEvaluator,
    evaluate_predictions,
    load_eval_cases,
)
from job_platform.ingestion.repository import JobRepository
from job_platform.matching.pipeline import JobDiscoveryPipeline
from job_platform.matching.scorer import PersonalisedMatcher
from job_platform.retrieval.embeddings import l2_normalize
from job_platform.retrieval.qdrant_index import QdrantJobIndexer
from job_platform.retrieval.reranker import CrossEncoderReranker
from job_platform.retrieval.semantic import SemanticRetriever


def test_precision_recall_and_ndcg_calculations() -> None:
    relevant = {"j1", "j2", "j4"}
    preds = ["j1", "j3", "j2", "j5"]

    # Top 3 = [j1, j3, j2] -> 2 hits out of 3 predicted, 2 hits out of 3 total relevant
    assert math.isclose(precision_at_k(preds, relevant, 3), 2 / 3, rel_tol=1e-6)
    assert math.isclose(recall_at_k(preds, relevant, 3), 2 / 3, rel_tol=1e-6)

    # Edge cases
    assert precision_at_k([], relevant, 3) == 0.0
    assert recall_at_k(preds, set(), 3) == 0.0
    assert ndcg_at_k(preds, {}, 3) == 0.0

    # Graded NDCG: ideal order puts j1 (2.0) then j2 (1.0) -> NDCG == 1.0
    grades = {"j1": 2.0, "j2": 1.0}
    assert math.isclose(ndcg_at_k(["j1", "j2", "j9"], grades, 3), 1.0, rel_tol=1e-6)

    # Worse order puts j9 (0.0) first -> NDCG < 1.0
    worse = ndcg_at_k(["j9", "j2", "j1"], grades, 3)
    assert 0.0 < worse < 1.0


def test_evaluation_repository_saves_and_lists_runs(tmp_path: Path) -> None:
    repo = EvaluationRepository(tmp_path / "eval.db")
    cases = [
        EvalCase(
            case_id="c1",
            description="Test case",
            profile=CandidateProfile(candidate_id="u1", skills=["Python"]),
            relevant_grades={"j1": 2.0, "j2": 1.0},
        )
    ]
    summary = evaluate_predictions(
        stage_name="stage3_personalised",
        cases=cases,
        predictions_by_case={"c1": ["j1", "j2"]},
        k=2,
    )
    run_id = repo.save_run(summary)
    runs = repo.list_runs()

    assert len(runs) == 1
    assert runs[0]["run_id"] == run_id
    assert runs[0]["k"] == 2
    assert math.isclose(runs[0]["precision_at_k"], 1.0)
    assert math.isclose(runs[0]["recall_at_k"], 1.0)
    assert math.isclose(runs[0]["ndcg_at_k"], 1.0)


def test_pipeline_evaluator_shows_stage3_filtering_improves_metrics(tmp_path: Path) -> None:
    class AxisEmbedder:
        model_name = "test"
        dimension = 2

        def _v(self, text: str) -> list[float]:
            lowered = text.lower()
            return l2_normalize(
                [1.0 if "rag" in lowered else 0.1, 1.0 if "ml" in lowered else 0.1]
            )

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self._v(t) for t in texts]

        def embed_query(self, text: str) -> list[float]:
            return self._v(text)

    class BiasedScorer:
        # Gives the 8-year senior role a slightly higher raw score than the junior role.
        def score_pairs(self, query: str, documents: list[str]) -> list[float]:
            return [0.99 if "lead" in d.lower() else 0.90 for d in documents]

    repo = JobRepository(tmp_path / "jobs.db")
    repo.upsert_jobs(
        [
            JobPosting(
                job_id="j-lead",
                title="Lead RAG Architect",
                company="Nexus",
                work_mode=WorkMode.REMOTE,
                min_years_experience=8.0,
                required_skills=["Python", "RAG"],
                raw_description="Lead RAG architecture role.",
            ),
            JobPosting(
                job_id="j-mid",
                title="RAG Engineer",
                company="SynthMind",
                work_mode=WorkMode.REMOTE,
                min_years_experience=2.0,
                required_skills=["Python", "RAG"],
                raw_description="RAG engineer role.",
            ),
        ],
        is_indexed=False,
    )

    qdrant = QdrantClient(":memory:")
    embedder = AxisEmbedder()
    QdrantJobIndexer(qdrant, "eval_jobs", embedder.dimension).index_unindexed_jobs(
        repo, embedder
    )

    pipeline = JobDiscoveryPipeline(
        retriever=SemanticRetriever(qdrant, "eval_jobs", embedder, repo),
        reranker=CrossEncoderReranker(scorer=BiasedScorer()),
        matcher=PersonalisedMatcher(),
    )
    eval_repo = EvaluationRepository(tmp_path / "jobs.db")
    evaluator = PipelineEvaluator(pipeline, eval_repo=eval_repo)

    cases = [
        EvalCase(
            case_id="case-1",
            description="2-yr candidate should not match 8-yr lead role",
            profile=CandidateProfile(
                candidate_id="u1",
                target_roles=["RAG Engineer"],
                skills=["Python", "RAG"],
                years_experience=2.0,
                preferred_work_modes=[WorkMode.REMOTE],
            ),
            relevant_grades={"j-mid": 2.0},
        )
    ]

    summaries = evaluator.compare_stages(cases, k=1, save_to_db=True)

    # Stage 2 picked j-lead at rank #1 (Precision@1 = 0.0).
    # Stage 3 filtered out j-lead (8 yrs > 2 + 1) and promoted j-mid (Precision@1 = 1.0)!
    assert summaries["stage2_reranked"].mean_precision_at_k == 0.0
    assert summaries["stage3_personalised"].mean_precision_at_k == 1.0
    assert summaries["stage3_personalised"].mean_ndcg_at_k == 1.0
    assert len(eval_repo.list_runs()) == 3


def test_load_sample_eval_cases() -> None:
    eval_file = Path(__file__).resolve().parents[1] / "samples" / "eval_cases.json"
    cases = load_eval_cases(eval_file)
    assert len(cases) == 5
    assert all(case.relevant_grades for case in cases)
