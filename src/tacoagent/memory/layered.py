"""Layered graph memory: rules, working set, history and external index."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tacoagent.memory.external_store import EXTERNAL_MEMORY_DB, load_external_memory_index

if TYPE_CHECKING:
    from tacoagent.core.runtime import RuntimeState
    from tacoagent.graph.state import LayeredMemory, TacoGraphState


RULES_LAYER = {
    "scope": "workspace",
    "storage": "internal",
    "rules": [
        "Work inside the current workspace only.",
        "Use paths relative to the workspace; do not prefix paths with workspace/.",
        "Keep durable task context outside the raw messages transcript when possible.",
        "Treat TODO.md as working plan state, NOTEPAD.md as durable notes, HISTORY_SUMMARY.md as compressed history, and .tacoagent/memory as external task memory.",
        "Recent task memories are lightweight indexes; call memory_get with an exact memory_id only when detailed prior context is relevant.",
        "Do not expose memory write tools to agents; layered memory is assembled by the runtime.",
    ],
}


MEMORY_NODE_PROFILES: dict[str, dict[str, Any]] = {
    "single_agent_planner": {
        "working": {"session_id", "session_turn", "attempts", "max_attempts"},
        "history": 700,
        "notepad": 500,
        "external_index": 4,
    },
    "multi_agent_supervisor": {
        "working": {"session_id", "session_turn", "attempts", "max_attempts"},
        "history": 700,
        "notepad": 500,
        "external_index": 4,
    },
    "actor": {
        "working": {"session_id", "session_turn", "attempts", "max_attempts"},
        "history": 800,
        "notepad": 700,
        "external_index": 4,
    },
    "codeAgent": {
        "working": {"session_id", "session_turn", "attempts", "max_attempts"},
        "history": 800,
        "notepad": 700,
        "external_index": 4,
    },
    "verifier": {
        "working": {"session_id", "session_turn", "attempts", "max_attempts"},
        "history": 400,
        "notepad": 300,
        "external_index": 0,
    },
    "searchAgent": {
        "working": {"session_id", "session_turn"},
        "history": 0,
        "notepad": 0,
        "external_index": 0,
    },
    "context_monitor": {
        "working": {"attempts", "max_attempts"},
        "history": 200,
        "notepad": 0,
        "external_index": 0,
    },
    "context_compressor": {
        "working": {
            "session_id", "session_turn", "plan_summary", "todos",
            "acceptance_criteria", "verification_commands", "last_error",
            "attempts", "max_attempts",
        },
        "history": 1200,
        "notepad": 1000,
        "external_index": 0,
    },
}

DEFAULT_MEMORY_PROFILE = {
    "working": {"session_id", "session_turn", "attempts", "max_attempts", "last_error"},
    "history": 600,
    "notepad": 500,
    "external_index": 4,
}


def _short_text(text: object, limit: int) -> str:
    if limit < 0:
        raise ValueError("limit must not be negative")
    value = "" if text is None else str(text)
    if len(value) <= limit:
        return value
    return "." * limit if limit <= 3 else value[: limit - 3] + "..."


def _trim_handoffs(handoffs: object) -> list[dict[str, Any]]:
    if not isinstance(handoffs, list):
        return []
    return [dict(item) for item in handoffs[-6:] if isinstance(item, dict)]


def _read_memory_file(runtime: RuntimeState, relative_path: str) -> dict[str, Any]:
    path = runtime.sandbox.resolve(relative_path)
    if not path.exists():
        return {"exists": False, "path": relative_path, "content": ""}
    if not path.is_file():
        return {"exists": False, "path": relative_path, "content": "", "error": "path is not a file"}
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return {"exists": True, "path": relative_path, "content": "", "error": f"{type(exc).__name__}: {exc}"}
    return {"exists": True, "path": relative_path, "content": content}


def read_notepad(runtime: RuntimeState) -> dict[str, Any]:
    return _read_memory_file(runtime, "NOTEPAD.md")


def read_history_summary(runtime: RuntimeState) -> dict[str, Any]:
    return _read_memory_file(runtime, "HISTORY_SUMMARY.md")


def recall_external_memory_index(
    workspace: str | Path,
    query: str,
    *,
    session_id: str = "",
    limit: int = 4,
    semantic: bool = False,
) -> list[dict[str, Any]]:
    """Resolve relevant IDs without loading detailed JSONL memory records."""
    if limit <= 0:
        return []
    # Resolve through the facade module so tests can patch the Mem0 entry point.
    from tacoagent.memory import memory as _memory

    recalled = _memory.search_mem0_task_memories(
        workspace, query, session_id=session_id, limit=limit
    ) if semantic and query.strip() else []
    recalled_ids = [str(item.get("memory_id", "")) for item in recalled]
    return load_external_memory_index(
        workspace, limit=limit, memory_ids=recalled_ids
    ) or load_external_memory_index(workspace, limit=limit)


def build_layered_memory(state: TacoGraphState, *, node: str = "graph") -> LayeredMemory:
    from tacoagent.core.runtime import require_runtime
    from tacoagent.memory import memory as _memory

    runtime = require_runtime(state)
    profile = MEMORY_NODE_PROFILES.get(node, DEFAULT_MEMORY_PROFILE)
    if state.get("memory_profile_mode") == "legacy-uniform":
        profile = {
            "working": {
                "task", "session_id", "session_turn", "plan_summary", "todos",
                "acceptance_criteria", "verification_commands", "research_notes",
                "sources", "agent_handoffs", "code_agent_summary",
                "verifier_summary", "last_error", "attempts", "max_attempts",
            },
            "history": 2200,
            "notepad": 1800,
            "external_index": 6,
        }
    history_limit = int(profile["history"])
    notepad_limit = int(profile["notepad"])
    index_limit = int(profile["external_index"])
    notepad = read_notepad(runtime) if notepad_limit else {"exists": False, "content": ""}
    history = read_history_summary(runtime) if history_limit else {"exists": False, "content": ""}
    task_memories = recall_external_memory_index(
        runtime.workspace,
        str(state.get("task", "")),
        session_id=str(state.get("session_id", "")),
        limit=index_limit,
        semantic=bool(state.get("memory_semantic_recall", False)),
    )
    working_candidates = {
        "node": node,
        "task": state.get("task", ""),
        "session_id": state.get("session_id", ""),
        "session_turn": state.get("session_turn", 0),
        "plan_summary": state.get("plan_summary", ""),
        "todos": state.get("todos", []),
        "acceptance_criteria": state.get("acceptance_criteria", []),
        "verification_commands": state.get("verification_commands", []),
        "research_notes": _short_text(state.get("research_notes", ""), 1600),
        "sources": [
            {"title": str(source.get("title", "")), "url": str(source.get("url", ""))}
            for source in state.get("sources", [])
            if isinstance(source, dict)
        ],
        "agent_handoffs": _trim_handoffs(state.get("agent_handoffs", [])),
        "code_agent_summary": _short_text(state.get("code_agent_summary", ""), 1000),
        "verifier_summary": _short_text(state.get("verifier_summary", ""), 1000),
        "last_error": _short_text(state.get("last_error", ""), 1400),
        "attempts": state.get("attempts", 0),
        "max_attempts": state.get("max_attempts", 3),
    }
    working_memory = {"node": node}
    working_memory.update({
        key: value
        for key, value in working_candidates.items()
        if key in profile["working"] and value not in ("", [], {}, None)
        and not (key == "session_turn" and value == 0)
    })
    history_store = {
        "history_path": "HISTORY_SUMMARY.md",
        "history_exists": history.get("exists", False),
        "history_summary": _short_text(history.get("content", ""), history_limit),
        "notepad_path": "NOTEPAD.md",
        "notepad_exists": notepad.get("exists", False),
        "notepad": _short_text(notepad.get("content", ""), notepad_limit),
        "context_summary": _short_text(
            state.get("context_summary", ""),
            1600 if state.get("memory_profile_mode") == "legacy-uniform" else history_limit,
        ),
        "compression_events": state.get("compression_events", [])[(-3 if state.get("memory_profile_mode") == "legacy-uniform" else -1):],
        "external_memory_path": EXTERNAL_MEMORY_DB,
        "external_memory_backend": "sqlite-detail-store+optional-mem0-index",
        "external_memory_detail_path": EXTERNAL_MEMORY_DB,
        "semantic_index_path": _memory.MEM0_QDRANT_PATH,
        "recent_task_memories": task_memories,
    }
    return {
        "rules": dict(RULES_LAYER),
        "working_memory": working_memory,
        "history_summary_store": history_store,
    }


def format_layered_memory_for_prompt(memory: LayeredMemory) -> str:
    return json.dumps(memory, ensure_ascii=False, indent=2, default=str)


def memory_event(memory: LayeredMemory, *, node: str) -> dict[str, Any]:
    return {"type": "memory_snapshot", "node": node, "memory": memory}
