"""Rolling context compaction for the actor's in-loop message list.

The actor accumulates one assistant message plus one tool message per call and
previously never compacted that list. Long SWE-bench episodes therefore grew to
hundreds of thousands of input tokens, which slowed every provider call and
starved the edit/verify window. This module keeps the head (system prompt, task,
loop policy) and the most recent turns intact, replacing only older tool
exchanges with a short summary. Full tool outputs are already stored through
``MemoryService`` before they enter the prompt, so nothing is lost.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from tacoagent.core.codec import encode_value

ACTOR_CONTEXT_TOKEN_LIMIT = 12_000
ACTOR_KEEP_RECENT_MESSAGES = 6
_HEAD_MESSAGES = 3  # system prompt + task + loop policy

_EDIT_TOOLS = {"file_edit", "file_create", "file_delete"}


def estimate_context_tokens(messages: list[Any]) -> int:
    """Estimate prompt tokens, including tool-call arguments."""
    total = 0
    for message in messages:
        payload = encode_value(message, limit=None)
        serialized = json.dumps(payload, ensure_ascii=False, default=str)
        total += max(1, (len(serialized) + 3) // 4)
    return total


def _tool_activity(messages: list[Any]) -> tuple[dict[str, int], list[str]]:
    counts: dict[str, int] = {}
    touched: list[str] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            name = str(getattr(message, "name", "") or "tool")
            counts[name] = counts.get(name, 0) + 1
        for call in getattr(message, "tool_calls", None) or []:
            name = str(call.get("name", ""))
            if name in _EDIT_TOOLS:
                path = str((call.get("args") or {}).get("file_path", "")).strip()
                if path and path not in touched:
                    touched.append(path)
    return counts, touched


def _summary_message(
    omitted: list[Any], *, before_tokens: int, after_tokens: int
) -> str:
    counts, touched = _tool_activity(omitted)
    activity = ", ".join(
        f"{name} x{count}" for name, count in sorted(counts.items())
    ) or "none"
    lines = [
        f"[Context compacted: {len(omitted)} earlier messages omitted "
        f"({before_tokens} -> {after_tokens} estimated tokens).",
        f"Earlier tool activity: {activity}.",
    ]
    reads = dict.fromkeys(
        call["args"]["file_path"] for message in omitted
        for call in getattr(message, "tool_calls", []) or []
        if call.get("name") == "file_read"
        and isinstance((call.get("args") or {}).get("file_path"), str)
    )
    if reads:
        lines.append("Earlier read requests: " + ", ".join(list(reads)[-8:])[:500])
    if touched:
        lines.append("Files already touched: " + ", ".join(touched[:8]) + ".")
    lines.append(
        "Full tool outputs are stored in local memory; use memory_get with the "
        "memory_id from a tool preview when the exact content is needed."
    )
    lines.append("Continue from the recent messages below.]")
    return "\n".join(lines)


def compact_actor_messages(
    messages: list[Any],
    *,
    token_limit: int = ACTOR_CONTEXT_TOKEN_LIMIT,
    keep_recent: int = ACTOR_KEEP_RECENT_MESSAGES,
) -> tuple[list[Any], dict[str, Any] | None]:
    """Compact old tool exchanges when the prompt exceeds ``token_limit``.

    Returns the (possibly rewritten) message list and a stats dict when a
    compaction happened. The cut point never leaves an orphan ``ToolMessage``
    at the start of the retained tail, so assistant tool-call pairs stay valid.
    """
    if len(messages) <= _HEAD_MESSAGES + 2:
        return messages, None
    before_tokens = estimate_context_tokens(messages)
    if before_tokens <= token_limit:
        return messages, None
    tail_start = max(_HEAD_MESSAGES, len(messages) - max(1, keep_recent))
    # Keep complete exchanges, including a final batch larger than keep_recent.
    while tail_start > _HEAD_MESSAGES and isinstance(messages[tail_start], ToolMessage):
        tail_start -= 1
    while tail_start < len(messages):
        next_turn = next((i for i in range(tail_start + 1, len(messages))
                          if isinstance(messages[i], AIMessage)), None)
        if next_turn is None or estimate_context_tokens(
            messages[:_HEAD_MESSAGES] + messages[tail_start:]
        ) <= token_limit:
            break
        tail_start = next_turn
    if tail_start <= _HEAD_MESSAGES or tail_start >= len(messages):
        return messages, None
    head = messages[:_HEAD_MESSAGES]
    omitted = messages[_HEAD_MESSAGES:tail_start]
    retained = messages[tail_start:]
    placeholder = _summary_message(
        omitted, before_tokens=before_tokens, after_tokens=0
    )
    compacted = head + [AIMessage(content=placeholder)] + retained
    after_tokens = estimate_context_tokens(compacted)
    if after_tokens >= before_tokens:
        return messages, None
    # Rebuild once so the placeholder reports the real post-compaction size.
    compacted[3] = AIMessage(content=_summary_message(
        omitted, before_tokens=before_tokens, after_tokens=after_tokens
    ))
    return compacted, {
        "omitted_messages": len(omitted),
        "retained_messages": len(retained),
        "before_tokens": before_tokens,
        "after_tokens": after_tokens,
    }
