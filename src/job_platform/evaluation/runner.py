"""Phase 9: Benchmark evaluation runner comparing retrieval, reranking, and matching."""

import json
import logging
from pathlib import Path
from typing import Any
import uuid

from pydantic import BaseModel, Field

from job_platform.db.sqlite import get_connection, init_db
from job_platform.domain.schemas import CandidateProfile
from job_platform.evaluation.metrics import (
    EvaluationSummary,
    QueryEvalResult,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from job_platform.matching.pipeline import JobDiscoveryPipeline

logger = logging.getLogger(__name__)


class EvalCase(BaseModel):
    """One labeled benchmark query with expected relevant job_ids and grades."""

    case_id: str
    description: str
    profile: CandidateProfile
    user_query: str | None = None
    relevant_grades: dict[str, float] = Field(default_factory=dict)


def load_eval_cases(file_path: Path) -> list[EvalCase]:
    """Load evaluation cases from a JSON file."""
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list in {file_path}")
    return [EvalCase.model_validate(item) for item in raw]


def evaluate_predictions(
    *,
    stage_name: str,
    cases: list[EvalCase],
    predictions_by_case: dict[str, list[str]],
    k: int,
) -> EvaluationSummary:
    """Compute Precision@K, Recall@K, and NDCG@K across a list of EvalCases."""
    if not cases:
        raise ValueError("Evaluation requires at least one EvalCase.")

    per_case: list[QueryEvalResult] = []
    for case in cases:
        preds = predictions_by_case.get(case.case_id, [])
        rel_set = {job_id for job_id, grade in case.relevant_grades.items() if grade > 0}

        per_case.append(
            QueryEvalResult(
                case_id=case.case_id,
                k=k,
                precision_at_k=round(precision_at_k(preds, rel_set, k), 4),
                recall_at_k=round(recall_at_k(preds, rel_set, k), 4),
                ndcg_at_k=round(ndcg_at_k(preds, case.relevant_grades, k), 4),
                predicted_ids=preds[:k],
            )
        )

    n = len(per_case)
    return EvaluationSummary(
        stage_name=stage_name,
        k=k,
        num_cases=n,
        mean_precision_at_k=round(sum(r.precision_at_k for r in per_case) / n, 4),
        mean_recall_at_k=round(sum(r.recall_at_k for r in per_case) / n, 4),
        mean_ndcg_at_k=round(sum(r.ndcg_at_k for r in per_case) / n, 4),
        per_case=per_case,
    )


class EvaluationRepository:
    """Persists evaluation benchmark summaries in SQLite's evaluation_runs table."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        init_db(self.db_path)

    def save_run(
        self,
        summary: EvaluationSummary,
        *,
        run_id: str | None = None,
        notes: str | None = None,
    ) -> str:
        resolved_id = (run_id or "").strip() or f"eval-{uuid.uuid4().hex[:10]}"
        resolved_notes = notes or f"stage={summary.stage_name} cases={summary.num_cases}"
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    run_id, k, recall_at_k, precision_at_k, ndcg_at_k, notes
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    resolved_id,
                    summary.k,
                    summary.mean_recall_at_k,
                    summary.mean_precision_at_k,
                    summary.mean_ndcg_at_k,
                    resolved_notes,
                ),
            )
            conn.commit()
        return resolved_id

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT run_id, k, recall_at_k, precision_at_k, ndcg_at_k, notes, created_at
                FROM evaluation_runs
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]


class PipelineEvaluator:
    """Runs side-by-side ablation evaluation across Stages 1, 2, and 3."""

    def __init__(
        self,
        pipeline: JobDiscoveryPipeline,
        eval_repo: EvaluationRepository | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.eval_repo = eval_repo

    def compare_stages(
        self,
        cases: list[EvalCase],
        *,
        k: int = 3,
        retrieval_top_k: int = 30,
        rerank_top_k: int = 15,
        save_to_db: bool = True,
    ) -> dict[str, EvaluationSummary]:
        """Evaluate Stage 1 (Qdrant), Stage 2 (Reranker), and Stage 3 (Matcher) at K."""
        stage1_preds: dict[str, list[str]] = {}
        stage2_preds: dict[str, list[str]] = {}
        stage3_preds: dict[str, list[str]] = {}

        for case in cases:
            stage1 = self.pipeline.retriever.search_for_candidate(
                case.profile, top_k=retrieval_top_k
            )
            stage1_preds[case.case_id] = [item.job.job_id for item in stage1]

            stage2 = self.pipeline.reranker.rerank_for_candidate(
                case.profile, stage1, top_k=rerank_top_k
            )
            stage2_preds[case.case_id] = [item.job.job_id for item in stage2]

            stage3 = self.pipeline.matcher.match(
                case.profile, stage2, top_k=max(k, rerank_top_k)
            )
            stage3_preds[case.case_id] = [item.job.job_id for item in stage3]

        summaries = {
            "stage1_semantic": evaluate_predictions(
                stage_name="stage1_semantic",
                cases=cases,
                predictions_by_case=stage1_preds,
                k=k,
            ),
            "stage2_reranked": evaluate_predictions(
                stage_name="stage2_reranked",
                cases=cases,
                predictions_by_case=stage2_preds,
                k=k,
            ),
            "stage3_personalised": evaluate_predictions(
                stage_name="stage3_personalised",
                cases=cases,
                predictions_by_case=stage3_preds,
                k=k,
            ),
        }

        if save_to_db and self.eval_repo is not None:
            for stage_name, summary in summaries.items():
                self.eval_repo.save_run(summary, notes=f"stage={stage_name}")

        return summaries
