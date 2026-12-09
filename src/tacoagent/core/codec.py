"""Canonical JSON-safe encoding for events, state, and graph updates.

One codec keeps the run log, trace views, and checkpoint snapshots consistent:
strings use the same truncation policy, paths/containers use the same shape,
and message payloads always round-trip through LangChain's ``messages_to_dict``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage, messages_from_dict, messages_to_dict

# Per-string ceiling so an accidental huge tool payload cannot make the log
# unbounded. Truncated text keeps a digest so the original can be verified.
MAX_LOGGED_TEXT = 32_000


def truncate_text(text: str, limit: int | None = MAX_LOGGED_TEXT) -> str:
    if limit is None or len(text) <= limit:
        return text
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"{text[:limit]}…[truncated {len(text) - limit} chars sha256:{digest}]"


def encode_value(value: Any, *, limit: int | None = MAX_LOGGED_TEXT) -> Any:
    """Convert arbitrary values into JSON-safe, replay-friendly data.

    ``limit=None`` preserves full strings (checkpoint snapshots need exact
    content); the default is the log ceiling.
    """
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return truncate_text(value, limit)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, BaseMessage):
        return encode_value(messages_to_dict([value])[0], limit=limit)
    if isinstance(value, dict):
        return {str(key): encode_value(item, limit=limit) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [encode_value(item, limit=limit) for item in value]
    return truncate_text(str(value), limit)


def serialize_for_log(value: Any, *, limit: int = MAX_LOGGED_TEXT) -> Any:
    """Encode a value for the append-only run log (with string truncation)."""
    return encode_value(value, limit=limit)


def decode_messages(payload: Any) -> Any:
    if (
        isinstance(payload, list)
        and payload
        and all(isinstance(item, dict) and "type" in item and "data" in item for item in payload)
    ):
        return messages_from_dict(payload)
    return payload


def encode_state(state: dict[str, Any], *, limit: int | None = None) -> dict[str, Any]:
    """Encode a graph state for a checkpoint snapshot."""
    return {
        str(key): encode_value(value, limit=limit)
        for key, value in state.items()
        if key != "runtime"
    }


def decode_state(payload: dict[str, Any]) -> dict[str, Any]:
    result = dict(payload)
    if "messages" in result:
        result["messages"] = decode_messages(result["messages"])
    return result


def encode_update(update: dict[str, Any], *, limit: int = MAX_LOGGED_TEXT) -> dict[str, Any]:
    """Encode a LangGraph node update for the trace/run log."""
    encoded = encode_value(update, limit=limit)
    return encoded if isinstance(encoded, dict) else {}


def decode_update(update: dict[str, Any]) -> dict[str, Any]:
    """Restore message dicts recorded in the run log to message objects."""
    result = dict(update)
    if "messages" in result:
        result["messages"] = decode_messages(result["messages"])
    return result
