from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


class SQLiteSessionStore:
    """Lightweight, zero-dependency SQLite persistence for tutoring sessions.

    Replaces the monolithic `sessions.json` rewrite with indexed per-session upserts
    in WAL mode, supporting fast reads, session renaming, deletion, and automatic
    one-time migration from legacy `sessions.json`.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    student_name TEXT NOT NULL DEFAULT '学习者',
                    material_id TEXT NOT NULL DEFAULT 'mat_tongji_structured',
                    twin_json TEXT NOT NULL,
                    twin_history_json TEXT NOT NULL DEFAULT '[]',
                    messages_json TEXT NOT NULL DEFAULT '[]',
                    compacted_summary TEXT NOT NULL DEFAULT '',
                    compacted_up_to INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_created ON sessions(created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_student ON sessions(student_name, created_at DESC)"
            )

    def count(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM sessions").fetchone()
            return int(row["cnt"]) if row else 0

    def load_all(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, title, student_name, material_id, twin_json,
                       twin_history_json, messages_json, compacted_summary,
                       compacted_up_to, created_at, updated_at
                FROM sessions
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        items: list[dict[str, Any]] = []
        for r in rows:
            try:
                items.append(
                    {
                        "session_id": r["session_id"],
                        "title": r["title"],
                        "student_name": r["student_name"],
                        "material_id": r["material_id"],
                        "twin": json.loads(r["twin_json"]),
                        "twin_history": json.loads(r["twin_history_json"]),
                        "messages": json.loads(r["messages_json"]),
                        "compacted_summary": r["compacted_summary"],
                        "compacted_up_to": r["compacted_up_to"],
                        "created_at": r["created_at"],
                        "updated_at": r["updated_at"],
                    }
                )
            except Exception:
                continue
        return items

    def upsert(self, record: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, title, student_name, material_id, twin_json,
                    twin_history_json, messages_json, compacted_summary,
                    compacted_up_to, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    title = excluded.title,
                    student_name = excluded.student_name,
                    material_id = excluded.material_id,
                    twin_json = excluded.twin_json,
                    twin_history_json = excluded.twin_history_json,
                    messages_json = excluded.messages_json,
                    compacted_summary = excluded.compacted_summary,
                    compacted_up_to = excluded.compacted_up_to,
                    updated_at = excluded.updated_at
                """,
                (
                    record["session_id"],
                    record.get("title") or "",
                    record.get("student_name") or "学习者",
                    record.get("material_id") or "mat_tongji_structured",
                    json.dumps(record["twin"], ensure_ascii=False),
                    json.dumps(record.get("twin_history") or [], ensure_ascii=False),
                    json.dumps(record.get("messages") or [], ensure_ascii=False),
                    record.get("compacted_summary") or "",
                    int(record.get("compacted_up_to") or 0),
                    record["created_at"],
                    record.get("updated_at") or record["created_at"],
                ),
            )

    def rename(self, session_id: str, title: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE sessions SET title = ? WHERE session_id = ?",
                (title.strip()[:80], session_id),
            )
            return cur.rowcount > 0

    def delete(self, session_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            return cur.rowcount > 0

    def migrate_from_json(self, legacy_json_path: Path, max_import: int = 40) -> int:
        """One-time safe import of legacy `sessions.json` when SQLite DB is brand new."""
        if self.count() > 0 or not legacy_json_path.exists():
            return 0
        try:
            raw_items = json.loads(legacy_json_path.read_text(encoding="utf-8"))
            if not isinstance(raw_items, list):
                return 0
        except Exception:
            return 0

        imported = 0
        for raw in raw_items[:max_import]:
            if not isinstance(raw, dict) or raw.get("mode", "human") != "human":
                continue
            sid = raw.get("session_id")
            if not sid or "twin" not in raw:
                continue
            try:
                self.upsert(
                    {
                        "session_id": sid,
                        "title": str(raw.get("title") or ""),
                        "student_name": raw.get("student_name") or "学习者",
                        "material_id": raw.get("material_id") or "mat_tongji_structured",
                        "twin": raw["twin"],
                        "twin_history": (raw.get("twin_history") or [])[-20:],
                        "messages": raw.get("messages") or [],
                        "compacted_summary": str(raw.get("compacted_summary") or ""),
                        "compacted_up_to": int(raw.get("compacted_up_to") or 0),
                        "created_at": raw.get("created_at") or "",
                        "updated_at": raw.get("updated_at") or raw.get("created_at") or "",
                    }
                )
                imported += 1
            except Exception:
                continue
        return imported
