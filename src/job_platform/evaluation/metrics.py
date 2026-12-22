"""Phase 9: Information retrieval evaluation metrics (Precision@K, Recall@K, NDCG@K)."""

import math

from pydantic import BaseModel, Field


class QueryEvalResult(BaseModel):
    """Metric breakdown for one evaluation test case."""

    case_id: str
    k: int
    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    predicted_ids: list[str] = Field(default_factory=list)


class EvaluationSummary(BaseModel):
    """Macro-averaged evaluation metrics across a suite of test cases."""

    stage_name: str
    k: int
    num_cases: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_ndcg_at_k: float
    per_case: list[QueryEvalResult] = Field(default_factory=list)


def precision_at_k(predicted_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of the top-k predicted jobs that are relevant."""
    if k <= 0 or not predicted_ids:
        return 0.0
    top_k = predicted_ids[:k]
    hits = sum(1 for job_id in top_k if job_id in relevant_ids)
    return hits / len(top_k)


def recall_at_k(predicted_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of all relevant jobs captured within the top-k predictions."""
    if k <= 0 or not relevant_ids or not predicted_ids:
        return 0.0
    top_k = predicted_ids[:k]
    hits = sum(1 for job_id in top_k if job_id in relevant_ids)
    return hits / len(relevant_ids)


def _dcg_at_k(relevances: list[float], k: int) -> float:
    score = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            gain = (2.0**rel) - 1.0
            discount = math.log2(idx + 1)
            score += gain / discount
    return score


def ndcg_at_k(
    predicted_ids: list[str],
    relevance_grades: dict[str, float],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain@K (1.0 means ideal ranking order)."""
    if k <= 0 or not predicted_ids or not relevance_grades:
        return 0.0

    actual_rels = [float(relevance_grades.get(job_id, 0.0)) for job_id in predicted_ids[:k]]
    ideal_rels = sorted((float(v) for v in relevance_grades.values() if v > 0), reverse=True)

    idcg = _dcg_at_k(ideal_rels, k)
    if idcg == 0.0:
        return 0.0

    dcg = _dcg_at_k(actual_rels, k)
    return min(1.0, dcg / idcg)
