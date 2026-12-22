"""Phase 9 script: compares Stage 1, Stage 2, and Stage 3 using Precision@K, Recall@K, NDCG@K."""

import logging
from pathlib import Path

from job_platform.core.config import get_settings
from job_platform.core.logging import configure_logging
from job_platform.evaluation.runner import (
    EvaluationRepository,
    PipelineEvaluator,
    load_eval_cases,
)
from job_platform.matching.pipeline import JobDiscoveryPipeline


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("evaluate_pipeline")

    cases = load_eval_cases(Path("samples/eval_cases.json"))
    pipeline = JobDiscoveryPipeline.from_settings(settings)
    eval_repo = EvaluationRepository(settings.sqlite_db_path)

    evaluator = PipelineEvaluator(pipeline, eval_repo=eval_repo)
    summaries = evaluator.compare_stages(cases, k=3, save_to_db=True)

    logger.info("=== Retrieval & Matching Evaluation Summary (K=3) ===")
    for stage_name, summary in summaries.items():
        logger.info(
            "%-20s | Precision@%d=%.4f | Recall@%d=%.4f | NDCG@%d=%.4f",
            stage_name,
            summary.k,
            summary.mean_precision_at_k,
            summary.k,
            summary.mean_recall_at_k,
            summary.k,
            summary.mean_ndcg_at_k,
        )


if __name__ == "__main__":
    main()
