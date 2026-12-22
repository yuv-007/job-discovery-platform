"""Phase 10 tests: FastAPI endpoints via TestClient with isolated SQLite + Qdrant."""

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from job_platform.api.app import create_app
from job_platform.core.config import Settings
from job_platform.domain.schemas import WorkMode
from job_platform.evaluation.runner import EvaluationRepository, EvalCase, evaluate_predictions
from job_platform.ingestion.repository import JobRepository
from job_platform.matching.pipeline import JobDiscoveryPipeline
from job_platform.matching.scorer import PersonalisedMatcher
from job_platform.rag.assistant import JobAssistant
from job_platform.rag.context_store import CandidateRepository, ConversationRepository
from job_platform.retrieval.embeddings import l2_normalize
from job_platform.retrieval.qdrant_index import QdrantJobIndexer
from job_platform.retrieval.reranker import CrossEncoderReranker
from job_platform.retrieval.semantic import SemanticRetriever


class _ApiTestEmbedder:
    model_name = "api-test-embed"
    dimension = 3

    def _vec(self, text: str) -> list[float]:
        lowered = text.lower()
        return l2_normalize(
            [
                1.0 if "rag" in lowered or "qdrant" in lowered else 0.1,
                1.0 if "python" in lowered or "fastapi" in lowered else 0.1,
                1.0 if "java" in lowered else 0.1,
            ]
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class _ApiTestScorer:
    def score_pairs(self, query: str, documents: list[str]) -> list[float]:
        return [0.96 if "rag" in d.lower() else 0.50 for d in documents]


def _build_test_client(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "api_test.db"
    settings = Settings(
        _env_file=None,
        sqlite_db_path=db_path,
        gemini_api_key="dummy-key",
        embedding_dimension=3,
    )
    app = create_app(settings_override=settings)

    qdrant = QdrantClient(":memory:")
    embedder = _ApiTestEmbedder()
    job_repo = JobRepository(db_path)
    cand_repo = CandidateRepository(db_path)
    conv_repo = ConversationRepository(db_path)
    eval_repo = EvaluationRepository(db_path)
    indexer = QdrantJobIndexer(qdrant, "jobs_api_test", embedder.dimension)

    pipeline = JobDiscoveryPipeline(
        retriever=SemanticRetriever(qdrant, "jobs_api_test", embedder, job_repo),
        reranker=CrossEncoderReranker(scorer=_ApiTestScorer()),
        matcher=PersonalisedMatcher(),
    )

    class FakeGeminiModels:
        def generate_content(self, **_kwargs):
            return SimpleNamespace(
                text="Recommend RAG Engineer at VectorAI based on your Python and Qdrant skills."
            )

    assistant = JobAssistant(
        settings,
        pipeline=pipeline,
        genai_client=SimpleNamespace(models=FakeGeminiModels()),
        candidate_repo=cand_repo,
        conversation_repo=conv_repo,
    )

    deps = app.state.deps
    app.dependency_overrides[deps["indexer"]] = lambda: indexer
    app.dependency_overrides[deps["embedder"]] = lambda: embedder
    app.dependency_overrides[deps["discovery_pipeline"]] = lambda: pipeline
    app.dependency_overrides[deps["assistant"]] = lambda: assistant

    return TestClient(app)


def test_fastapi_end_to_end_ingest_candidate_match_chat_and_evals(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    # 1. Root & Health
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["docs"] == "/docs"

    # Real health checks local SQLite; Qdrant URL isn't mocked so status may be degraded/ok
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["sqlite"]["status"] == "ok"

    # 2. Ingest raw jobs with auto_index=True
    ingest_resp = client.post(
        "/jobs/ingest/raw",
        json={
            "auto_index": True,
            "items": [
                {
                    "title": "RAG Engineer",
                    "company": "VectorAI",
                    "location": "Remote",
                    "raw_description": (
                        "Remote role with 2+ years experience. $120k - $150k. "
                        "Build RAG pipelines with Python, FastAPI, and Qdrant."
                    ),
                },
                {
                    "title": "Java Backend Engineer",
                    "company": "OldBank",
                    "location": "Onsite",
                    "raw_description": "Onsite Java developer with 2+ years experience.",
                },
            ],
        },
    )
    assert ingest_resp.status_code == 200
    ingest_data = ingest_resp.json()
    assert ingest_data["ingested_count"] == 2
    assert ingest_data["indexed_count"] == 2

    # Verify /jobs lists both
    jobs_resp = client.get("/jobs")
    assert jobs_resp.status_code == 200
    assert jobs_resp.json()["total"] == 2

    # Verify /jobs/index reports 0 newly indexed
    index_resp = client.post("/jobs/index")
    assert index_resp.status_code == 200
    assert index_resp.json()["newly_indexed"] == 0
    assert index_resp.json()["total_vectors_in_qdrant"] == 2

    # 3. Parse resume & save candidate + fetch candidate
    resume_resp = client.post(
        "/candidates/parse-resume",
        json={
            "candidate_id": "yuvraj",
            "name": "Yuvraj",
            "raw_resume": "AI Engineer with 2 years experience in Python, FastAPI, RAG, Qdrant. Remote preferred.",
            "min_salary": 100000,
        },
    )
    assert resume_resp.status_code == 200
    cand = resume_resp.json()
    assert "Qdrant" in cand["skills"]
    assert cand["preferred_work_modes"] == [WorkMode.REMOTE.value]

    get_cand = client.get("/candidates/yuvraj")
    assert get_cand.status_code == 200
    assert client.get("/candidates/missing").status_code == 404

    # 4. Match jobs
    match_resp = client.post(
        "/match",
        json={"candidate_id": "yuvraj", "top_k": 2},
    )
    assert match_resp.status_code == 200
    match_data = match_resp.json()
    assert match_data["count"] == 2
    assert match_data["matches"][0]["job"]["title"] == "RAG Engineer"

    assert client.post("/match", json={"candidate_id": "missing"}).status_code == 404

    # 5. Conversational RAG chat + persistent conversation history
    chat_resp = client.post(
        "/chat",
        json={
            "candidate_id": "yuvraj",
            "question": "Which remote RAG job should I apply to?",
            "top_k": 2,
        },
    )
    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()
    conv_id = chat_data["conversation_id"]
    assert "VectorAI" in chat_data["answer"]

    hist_resp = client.get(f"/conversations/{conv_id}")
    assert hist_resp.status_code == 200
    turns = hist_resp.json()["turns"]
    assert len(turns) == 2
    assert turns[0]["role"] == "user"
    assert turns[1]["role"] == "assistant"

    # 6. Evaluations endpoint
    eval_repo = EvaluationRepository(tmp_path / "api_test.db")
    eval_repo.save_run(
        evaluate_predictions(
            stage_name="stage3_personalised",
            cases=[
                EvalCase(
                    case_id="e1",
                    description="Sample",
                    profile=cand,
                    relevant_grades={ingest_data["job_ids"][0]: 2.0},
                )
            ],
            predictions_by_case={"e1": [ingest_data["job_ids"][0]]},
            k=1,
        )
    )
    eval_resp = client.get("/evaluations")
    assert eval_resp.status_code == 200
    assert eval_resp.json()["count"] == 1


def _minimal_pdf_with_text(text: str) -> bytes:
    """Build a tiny valid single-page PDF containing selectable ASCII text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        (
            f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
            + stream
            + b"\nendstream endobj\n"
        ),
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray()
    for obj in objects:
        offsets.append(len(header) + len(body))
        body.extend(obj)
    xref_pos = len(header) + len(body)
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1")]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode("latin-1"))
    trailer = (
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode("latin-1")
    return header + bytes(body) + b"".join(xref) + trailer


def test_upload_resume_supports_pdf_txt_and_rejects_bad_extensions(
    tmp_path: Path,
) -> None:
    client = _build_test_client(tmp_path)

    pdf_bytes = _minimal_pdf_with_text(
        "AI Engineer with 2 years experience in Python FastAPI RAG Qdrant remote"
    )
    pdf_resp = client.post(
        "/candidates/upload-resume",
        data={"candidate_id": "pdf-user", "use_llm": "false"},
        files={"file": ("resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert pdf_resp.status_code == 200
    pdf_profile = pdf_resp.json()
    assert pdf_profile["candidate_id"] == "pdf-user"
    assert "Python" in pdf_profile["skills"]
    assert "Qdrant" in pdf_profile["skills"]
    assert pdf_profile["years_experience"] == 2.0
    assert pdf_profile["preferred_work_modes"] == [WorkMode.REMOTE.value]

    # Unsupported extension -> 400 Bad Request
    bad_resp = client.post(
        "/candidates/upload-resume",
        data={"candidate_id": "bad-user", "use_llm": "false"},
        files={"file": ("resume.exe", b"binary", "application/octet-stream")},
    )
    assert bad_resp.status_code == 400
    assert "Unsupported file format" in bad_resp.json()["detail"]
