"""Phase 5: Stage 2 Cross-Encoder reranking over Stage 1 retrieved jobs."""

import io
import logging
import math
from pathlib import Path
from typing import Protocol
import zipfile

import httpx
import numpy as np
from pydantic import BaseModel

from job_platform.domain.schemas import CandidateProfile, JobPosting
from job_platform.retrieval.embeddings import build_job_embedding_text
from job_platform.retrieval.semantic import RetrievedJob, build_candidate_query_text

logger = logging.getLogger(__name__)

_MODEL_ARCHIVE_URL = "https://huggingface.co/prithivida/flashrank/resolve/main/{model_name}.zip"
_MODEL_ONNX_FILES: dict[str, str] = {
    "ms-marco-MiniLM-L-12-v2": "flashrank-MiniLM-L-12-v2_Q.onnx",
    "ms-marco-TinyBERT-L-2-v2": "flashrank-TinyBERT-L-2-v2.onnx",
    "ms-marco-MultiBERT-L-12": "flashrank-MultiBERT-L12_Q.onnx",
}


class CrossEncoderScorer(Protocol):
    """Interface for scoring a query against a list of job documents."""

    def score_pairs(self, query: str, documents: list[str]) -> list[float]:
        """Return relevance scores in [0, 1] matching the input documents order."""
        ...


class RerankedJob(BaseModel):
    """A job after Stage 2 Cross-Encoder reranking."""

    job: JobPosting
    semantic_score: float
    rerank_score: float


def sigmoid(logit: float) -> float:
    """Convert an unbounded logit into a [0, 1] score safely."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


class OnnxCrossEncoder:
    """Lightweight ONNX Cross-Encoder (runs ms-marco-MiniLM on CPU without PyTorch)."""

    def __init__(
        self,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        cache_dir: Path = Path("data/model_cache"),
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.max_length = max_length
        self._session = None
        self._tokenizer = None

    def _ensure_model_files(self) -> tuple[Path, Path]:
        model_dir = self.cache_dir / self.model_name
        onnx_name = _MODEL_ONNX_FILES.get(self.model_name)
        if onnx_name is None:
            raise ValueError(
                f"Unsupported ONNX cross-encoder model '{self.model_name}'. "
                f"Supported: {list(_MODEL_ONNX_FILES)}"
            )

        onnx_path = model_dir / onnx_name
        tokenizer_path = model_dir / "tokenizer.json"

        if not onnx_path.exists() or not tokenizer_path.exists():
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            url = _MODEL_ARCHIVE_URL.format(model_name=self.model_name)
            logger.info("Downloading ONNX Cross-Encoder from %s...", url)
            with httpx.Client(timeout=120.0, follow_redirects=True) as client:
                response = client.get(url)
                response.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                archive.extractall(self.cache_dir)

        return onnx_path, tokenizer_path

    def _load(self) -> None:
        if self._session is not None and self._tokenizer is not None:
            return

        import onnxruntime as ort
        import tokenizers
        from tokenizers import Tokenizer

        onnx_path, tokenizer_path = self._ensure_model_files()
        logger.info("Loading ONNX Cross-Encoder '%s'...", self.model_name)

        self._session = ort.InferenceSession(str(onnx_path))
        tok = Tokenizer.from_file(str(tokenizer_path))

        # Support both tokenizers >= 1.0 (Truncation/Padding + compile) and 0.x APIs.
        if hasattr(tok, "compile"):
            tok.truncation = tokenizers.Truncation(max_length=self.max_length)
            tok.padding = tokenizers.Padding()
            self._tokenizer = tok.compile()
        else:
            tok.enable_truncation(max_length=self.max_length)
            tok.enable_padding()
            self._tokenizer = tok

    def score_pairs(self, query: str, documents: list[str]) -> list[float]:
        """Score (query, document) pairs jointly and return [0, 1] relevance scores."""
        if not documents:
            return []

        self._load()
        pairs = [(query, doc) for doc in documents]
        encoded = self._tokenizer.encode_batch(pairs)

        input_ids = np.array([item.ids for item in encoded], dtype=np.int64)
        attention_mask = np.array(
            [item.attention_mask for item in encoded], dtype=np.int64
        )
        token_type_ids = np.array([item.type_ids for item in encoded], dtype=np.int64)

        onnx_inputs: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        input_names = {inp.name for inp in self._session.get_inputs()}
        if "token_type_ids" in input_names:
            onnx_inputs["token_type_ids"] = token_type_ids

        logits = self._session.run(None, onnx_inputs)[0]
        if logits.ndim == 2 and logits.shape[1] > 1:
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exp_scores = np.exp(shifted)
            probs = exp_scores[:, 1] / np.sum(exp_scores, axis=1)
            return [float(p) for p in probs]

        return [sigmoid(float(val)) for val in logits.flatten()]


class CrossEncoderReranker:
    """Stage 2 reranker: reads query and each candidate job side-by-side."""

    def __init__(
        self,
        *,
        scorer: CrossEncoderScorer | None = None,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        max_job_chars: int = 2500,
    ) -> None:
        self.model_name = model_name
        self.max_job_chars = max_job_chars
        self.scorer: CrossEncoderScorer = scorer or OnnxCrossEncoder(
            model_name=model_name
        )

    def rerank(
        self,
        query_text: str,
        candidates: list[RetrievedJob],
        *,
        top_k: int = 10,
    ) -> list[RerankedJob]:
        """Re-score Stage 1 retrieved jobs with a Cross-Encoder and return top_k."""
        cleaned_query = query_text.strip()
        if not cleaned_query:
            raise ValueError("query_text cannot be empty")
        if not candidates or top_k <= 0:
            return []

        documents = [
            build_job_embedding_text(item.job, max_chars=self.max_job_chars)
            for item in candidates
        ]
        scores = self.scorer.score_pairs(cleaned_query, documents)

        reranked = [
            RerankedJob(
                job=item.job,
                semantic_score=item.semantic_score,
                rerank_score=float(score),
            )
            for item, score in zip(candidates, scores, strict=True)
        ]

        reranked.sort(
            key=lambda r: (r.rerank_score, r.semantic_score),
            reverse=True,
        )
        top_results = reranked[:top_k]
        logger.info(
            "Cross-Encoder reranked %d candidates -> returning top %d",
            len(candidates),
            len(top_results),
        )
        return top_results

    def rerank_for_candidate(
        self,
        profile: CandidateProfile,
        candidates: list[RetrievedJob],
        *,
        top_k: int = 10,
    ) -> list[RerankedJob]:
        """Build query text from CandidateProfile and rerank Stage 1 results."""
        query_text = build_candidate_query_text(profile)
        return self.rerank(query_text, candidates, top_k=top_k)
