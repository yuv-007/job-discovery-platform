"""Qdrant vector database client and health-check helpers."""

from typing import Any

from qdrant_client import QdrantClient

from job_platform.core.config import Settings


def get_qdrant_client(settings: Settings) -> QdrantClient:
    """Instantiate a QdrantClient from application settings."""
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=5.0,
    )


def check_qdrant_health(client: QdrantClient) -> dict[str, Any]:
    """Check whether Qdrant is reachable and list existing collections."""
    try:
        response = client.get_collections()
        collections = [c.name for c in response.collections]
        return {
            "status": "ok",
            "collections": collections,
        }
    except Exception as exc:
        return {
            "status": "unreachable",
            "error": str(exc),
        }
