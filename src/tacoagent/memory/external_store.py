"""SQLite-backed, ID-addressable store for complete memory payloads."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from tacoagent.memory.text_utils import _clean_text

EXTERNAL_MEMORY_DB = ".tacoagent/memory/external_memory.sqlite3"


def _external_memory_path(workspace: str | Path) -> Path:
    root = Path(workspace).expanduser().resolve()
    path = root / EXTERNAL_MEMORY_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _external_memory_connection(workspace: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(_external_memory_path(workspace), timeout=10)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS memories (
            memory_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            session_id TEXT NOT NULL,
            session_turn INTEGER NOT NULL,
            task TEXT NOT NULL,
            status TEXT NOT NULL,
            summary_hint TEXT NOT NULL,
            detail_json TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at DESC)"
    )
    return connection


def store_external_memory(workspace: str | Path, detail: dict[str, Any]) -> dict[str, Any]:
    """Upsert the complete memory record into the local ID-addressable store."""
    memory_id = str(detail.get("memory_id", "")).strip()
    if not memory_id:
        return {"ok": False, "stored": False, "error": "memory_id is required"}
    try:
        with closing(_external_memory_connection(workspace)) as connection:
            connection.execute(
                """
                INSERT INTO memories (
                    memory_id, created_at, session_id, session_turn,
                    task, status, summary_hint, detail_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    created_at=excluded.created_at,
                    session_id=excluded.session_id,
                    session_turn=excluded.session_turn,
                    task=excluded.task,
                    status=excluded.status,
                    summary_hint=excluded.summary_hint,
                    detail_json=excluded.detail_json
                """,
                (
                    memory_id,
                    str(detail.get("created_at", "")),
                    str(detail.get("session_id", "")),
                    int(detail.get("session_turn", 0) or 0),
                    str(detail.get("task", "")),
                    str(detail.get("status", "")),
                    _clean_text(detail.get("summary", ""), 240),
                    json.dumps(detail, ensure_ascii=False, default=str),
                ),
            )
            connection.commit()
    except (OSError, sqlite3.Error) as exc:
        return {"ok": False, "stored": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": True, "stored": True, "memory_id": memory_id, "path": EXTERNAL_MEMORY_DB}


def get_external_memory(workspace: str | Path, memory_id: str) -> dict[str, Any]:
    """Fetch one complete memory by its stable ID without semantic inference."""
    identifier = str(memory_id).strip()
    if not identifier:
        return {"ok": False, "error": "memory_id is required"}
    if not (Path(workspace).expanduser().resolve() / EXTERNAL_MEMORY_DB).is_file():
        return {"ok": False, "error": f"Unknown memory_id: {identifier}"}
    try:
        with closing(_external_memory_connection(workspace)) as connection:
            row = connection.execute(
                "SELECT detail_json FROM memories WHERE memory_id = ?", (identifier,)
            ).fetchone()
    except (OSError, sqlite3.Error) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if row is None:
        return {"ok": False, "error": f"Unknown memory_id: {identifier}"}
    try:
        detail = json.loads(row[0])
    except json.JSONDecodeError:
        return {"ok": False, "error": f"Corrupt memory record: {identifier}"}
    return {"ok": True, "memory_id": identifier, "detail": detail}


def load_external_memory_index(
    workspace: str | Path, *, limit: int = 6, memory_ids: list[str] | None = None
) -> list[dict[str, Any]]:
    """Load prompt-safe metadata; detailed payloads remain outside model context."""
    if limit <= 0:
        return []
    if not (Path(workspace).expanduser().resolve() / EXTERNAL_MEMORY_DB).is_file():
        return []
    try:
        with closing(_external_memory_connection(workspace)) as connection:
            if memory_ids:
                ordered_ids = list(dict.fromkeys(str(item) for item in memory_ids if item))[:limit]
                placeholders = ",".join("?" for _ in ordered_ids)
                rows = connection.execute(
                    f"SELECT memory_id, created_at, task, status, summary_hint "
                    f"FROM memories WHERE memory_id IN ({placeholders})",
                    ordered_ids,
                ).fetchall()
                by_id = {row[0]: row for row in rows}
                rows = [by_id[item] for item in ordered_ids if item in by_id]
            else:
                rows = connection.execute(
                    "SELECT memory_id, created_at, task, status, summary_hint "
                    "FROM memories ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
    except (OSError, sqlite3.Error):
        return []
    return [
        {
            "memory_id": row[0],
            "created_at": row[1],
            "task": row[2],
            "status": row[3],
            "summary_hint": row[4],
            "detail_available": True,
            "detail_tool": "memory_get",
        }
        for row in rows
    ]
