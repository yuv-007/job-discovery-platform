"""Text formatting and Gemini embedding generation for jobs and search queries."""

import math
from typing import Any, Protocol

from google import genai
from google.genai import types

from job_platform.core.config import Settings
from job_platform.domain.schemas import JobPosting


class Embedder(Protocol):
    """Interface implemented by live Gemini and test embedders."""

    model_name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for documents being indexed."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding vector for a search query."""
        ...


def l2_normalize(vector: list[float]) -> list[float]:
    """Scale a vector to unit length so dot product equals cosine similarity."""
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return list(vector)
    return [value / norm for value in vector]


def build_job_embedding_text(job: JobPosting, max_chars: int = 6000) -> str:
    """Format a JobPosting into one structured text block for semantic embedding."""
    parts = [
        f"Title: {job.title}",
        f"Company: {job.company}",
    ]
    if job.location:
        parts.append(f"Location: {job.location}")
    if job.work_mode:
        parts.append(f"Work Mode: {job.work_mode.value}")
    if job.experience_level:
        parts.append(f"Experience Level: {job.experience_level.value}")
    if job.required_skills:
        parts.append(f"Required Skills: {', '.join(job.required_skills)}")
    if job.preferred_skills:
        parts.append(f"Preferred Skills: {', '.join(job.preferred_skills)}")
    if job.parsed_summary:
        parts.append(f"Summary: {job.parsed_summary}")
    parts.append(f"Description:\n{job.raw_description}")

    combined = "\n".join(parts)
    if len(combined) <= max_chars:
        return combined
    return combined[:max_chars].rsplit(" ", 1)[0]


class GeminiEmbedder:
    """Generates normalized vector embeddings using Google's Gemini embedding API."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        batch_size: int = 20,
    ) -> None:
        self._settings = settings
        self.model_name = settings.gemini_embedding_model
        self.dimension = settings.embedding_dimension
        self.batch_size = batch_size
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(
                api_key=self._settings.require_gemini_api_key()
            )
        return self._client

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        response = self._get_client().models.embed_content(
            model=self.model_name,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.dimension,
            ),
        )
        return [l2_normalize(list(emb.values)) for emb in response.embeddings]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of job descriptions in batches using RETRIEVAL_DOCUMENT."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a candidate/search query using RETRIEVAL_QUERY."""
        vectors = self._embed_batch([text], task_type="RETRIEVAL_QUERY")
        return vectors[0]
