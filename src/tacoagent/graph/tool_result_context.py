"""Bounded, indexable tool results for the model context.

A single 100k-character command output can consume most of a context window.
Oversized results are written to task memory and only a bounded preview travels
back to the model, so the actor and codeAgent share one rule.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from tacoagent.memory import MemoryService

PROMPT_TOOL_RESULT_CHARS = 6_000


def compact_text(value: Any, limit: int) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    head = max(1, limit * 2 // 3)
    tail = max(1, limit - head)
    return f"{text[:head]}\n...[{len(text) - limit} characters omitted]...\n{text[-tail:]}"


def prompt_tool_result(
    result: Any, *, workspace: Any, tool_name: str
) -> dict[str, Any] | Any:
    """Keep a small evidence capsule in-context and index the full result locally."""
    serialized = json.dumps(result, ensure_ascii=False, default=str)
    if len(serialized) <= PROMPT_TOOL_RESULT_CHARS:
        return result
    memory_id = "tool-" + hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:20]
    stored = MemoryService(workspace).store_detail({
        "memory_id": memory_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "task": f"actor tool output: {tool_name}",
        "status": "tool_output",
        "summary": f"Full {tool_name} result ({len(serialized)} characters)",
        "tool_name": tool_name,
        "result": result,
    })
    preview: dict[str, Any] = {
        "ok": bool(result.get("ok", False)) if isinstance(result, dict) else True,
        "truncated_for_context": True,
        "original_characters": len(serialized),
        "preview": compact_text(serialized, PROMPT_TOOL_RESULT_CHARS - 700),
    }
    if stored.get("ok"):
        preview.update({"memory_id": memory_id, "detail_tool": "memory_get"})
    return preview
