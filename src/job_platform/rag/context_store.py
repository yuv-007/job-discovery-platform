"""Phase 8: SQLite persistence for candidate profiles and conversation history."""

import json
from pathlib import Path
import sqlite3
from typing import Any, Literal
import uuid

from job_platform.db.sqlite import get_connection, init_db
from job_platform.domain.schemas import CandidateProfile, WorkMode
from job_platform.ingestion.cleaner import normalize_skills
from job_platform.rag.prompts import ChatTurn


def _row_to_candidate(row: sqlite3.Row) -> CandidateProfile:
    return CandidateProfile(
        candidate_id=row["candidate_id"],
        name=row["name"],
        target_roles=json.loads(row["target_roles_json"]),
        skills=json.loads(row["skills_json"]),
        years_experience=float(row["years_experience"]),
        preferred_locations=json.loads(row["preferred_locations_json"]),
        preferred_work_modes=[
            WorkMode(m) for m in json.loads(row["preferred_work_modes_json"])
        ],
        min_salary=row["min_salary"],
        summary=row["summary"] or "",
    )


class CandidateRepository:
    """Saves, loads, and updates CandidateProfile records in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        init_db(self.db_path)

    def upsert_candidate(self, profile: CandidateProfile) -> CandidateProfile:
        """Save or update a candidate profile (normalizing skill aliases)."""
        normalized = profile.model_copy(
            update={"skills": normalize_skills(profile.skills)}
        )
        sql = """
        INSERT INTO candidates (
            candidate_id, name, target_roles_json, skills_json,
            years_experience, preferred_locations_json, preferred_work_modes_json,
            min_salary, summary, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
        ON CONFLICT(candidate_id) DO UPDATE SET
            name = excluded.name,
            target_roles_json = excluded.target_roles_json,
            skills_json = excluded.skills_json,
            years_experience = excluded.years_experience,
            preferred_locations_json = excluded.preferred_locations_json,
            preferred_work_modes_json = excluded.preferred_work_modes_json,
            min_salary = excluded.min_salary,
            summary = excluded.summary,
            updated_at = datetime('now');
        """
        params = (
            normalized.candidate_id,
            normalized.name,
            json.dumps(normalized.target_roles),
            json.dumps(normalized.skills),
            normalized.years_experience,
            json.dumps(normalized.preferred_locations),
            json.dumps([m.value for m in normalized.preferred_work_modes]),
            normalized.min_salary,
            normalized.summary,
        )
        with get_connection(self.db_path) as conn:
            conn.execute(sql, params)
            conn.commit()
        return normalized

    def get_candidate(self, candidate_id: str) -> CandidateProfile | None:
        """Fetch a candidate profile by ID, or None if not found."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM candidates WHERE candidate_id = ?;",
                (candidate_id,),
            ).fetchone()
        return _row_to_candidate(row) if row else None

    def list_candidates(self) -> list[CandidateProfile]:
        """Return all saved candidate profiles."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM candidates ORDER BY updated_at DESC, candidate_id ASC;"
            ).fetchall()
        return [_row_to_candidate(row) for row in rows]

    def delete_candidate(self, candidate_id: str) -> bool:
        """Delete a candidate profile; returns True if a row was removed."""
        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM candidates WHERE candidate_id = ?;",
                (candidate_id,),
            )
            conn.commit()
        return cursor.rowcount > 0


class ConversationRepository:
    """Persists conversations and chat turns in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        init_db(self.db_path)

    def create_conversation(
        self,
        *,
        candidate_id: str | None = None,
        conversation_id: str | None = None,
    ) -> str:
        """Create a new conversation row and return its conversation_id."""
        conv_id = (conversation_id or "").strip() or f"conv-{uuid.uuid4().hex[:12]}"
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO conversations (conversation_id, candidate_id)
                VALUES (?, ?);
                """,
                (conv_id, candidate_id),
            )
            conn.commit()
        return conv_id

    def ensure_conversation(
        self,
        conversation_id: str | None = None,
        *,
        candidate_id: str | None = None,
    ) -> str:
        """Return an existing conversation_id or create one if missing."""
        conv_id = (conversation_id or "").strip() or f"conv-{uuid.uuid4().hex[:12]}"
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO conversations (conversation_id, candidate_id)
                VALUES (?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    candidate_id = COALESCE(excluded.candidate_id, conversations.candidate_id),
                    updated_at = datetime('now');
                """,
                (conv_id, candidate_id),
            )
            conn.commit()
        return conv_id

    def add_message(
        self,
        conversation_id: str,
        role: Literal["user", "assistant", "system"],
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Append one message to a conversation and return its row ID."""
        metadata_json = json.dumps(metadata) if metadata is not None else None
        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (conversation_id, role, content, metadata_json)
                VALUES (?, ?, ?, ?);
                """,
                (conversation_id, role, content, metadata_json),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = datetime('now') WHERE conversation_id = ?;",
                (conversation_id,),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def get_history(self, conversation_id: str, *, limit: int = 20) -> list[ChatTurn]:
        """Return the most recent user/assistant messages in chronological order."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT role, content
                FROM messages
                WHERE conversation_id = ? AND role IN ('user', 'assistant')
                ORDER BY id DESC
                LIMIT ?;
                """,
                (conversation_id, limit),
            ).fetchall()

        turns = [
            ChatTurn(role=row["role"], content=row["content"])
            for row in reversed(rows)
        ]
        return turns

    def list_conversations(
        self, candidate_id: str | None = None
    ) -> list[dict[str, Any]]:
        """List saved conversations along with message counts."""
        base_sql = """
        SELECT c.conversation_id, c.candidate_id, c.created_at, c.updated_at,
               COUNT(m.id) AS message_count
        FROM conversations c
        LEFT JOIN messages m ON m.conversation_id = c.conversation_id
        """
        params: tuple[Any, ...] = ()
        if candidate_id is not None:
            base_sql += " WHERE c.candidate_id = ?"
            params = (candidate_id,)
        base_sql += " GROUP BY c.conversation_id ORDER BY c.updated_at DESC;"

        with get_connection(self.db_path) as conn:
            rows = conn.execute(base_sql, params).fetchall()
        return [dict(row) for row in rows]
