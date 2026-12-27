"""Append-only run log: the single event source for state and diagnostics.

Inspired by DeepSeek Harness' session log: every event that can affect the
agent run is appended to one JSONL stream, and the checkpoint snapshot is a
derived cache that carries the log sequence it was built from. When the
snapshot is missing or stale, state can be replayed from the log.

Layout (schema version 2)::

    {"type":"session","version":2,"id":...,"createdAt":<ms>,"cwd":...}
    {"type":"turn/start","seq":1,"time":<ms>,"data":{...}}
    {"type":"assistant/message","seq":2,"time":<ms>,"data":{...},"surfaceOp":"append"}
    ...

The first line is a session header. Every following line is one namespaced
event. Message history is a derived surface (``derive_messages``) projected
from ``user/message`` / ``assistant/message`` / ``tool/result``; events with
``surfaceOp:"replace"`` hide the ``sourceEventSeqs`` they supersede without
deleting the original records, so compaction stays auditable.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from tacoagent.core.codec import MAX_LOGGED_TEXT, serialize_for_log

SCHEMA_VERSION = 2

# Legacy trace event -> namespaced session-log event type.
EVENT_TYPES = {
    "run_start": "turn/start",
    "run_end": "turn/end",
    "node_start": "step/start",
    "node_output": "step/end",
    "graph_update": "state/update",
    "model_request": "request/context",
    "model_response": "assistant/message",
    "model_error": "llm/error",
    "model_usage": "assistant/chunk",
    "ai_delta": "assistant/chunk",
    "ai_message": "assistant/text",
    "final_answer": "assistant/final",
    "actor_summary": "agent/summary",
    "tool_call": "tool/call",
    "tool_result": "tool/result",
    "tool_policy_blocked": "tool/blocked",
    "search_results": "tool/search-results",
    "handoff": "agent/handoff",
    "auto_handoff_trigger": "agent/handoff-auto",
    "user_message": "user/message",
    "user_steer": "user/message",
    "intent_route": "agent/intent-route",
    "node_update": "state/node-update",
    "context_update": "context/update",
    "context_elision": "compact/elide",
    "context_compression_failed": "compact/failed",
    "plan_snapshot": "todo/write",
    "verifier_result": "verify/result",
    "patch_status": "workspace/patch",
    "memory_snapshot": "context/memory",
    "session_turn": "session/turn",
    "session_saved": "session/saved",
    "task_memory_saved": "memory/task-saved",
    "workflow_error": "workflow/error",
    "orchestration_config": "workflow/config",
    "checkpoint_saved": "session/checkpoint",
    "checkpoint_resumed": "session/resume",
    "provider_wait": "llm/wait",
    "provider_retry": "llm/retry-started",
    "actor_model_error": "llm/error",
}

# Event types that project into the derived message surface.
SURFACE_TYPES = {"user/message", "assistant/message", "tool/result"}

# Provider usage is recorded with dsh's field names.
_USAGE_FIELDS = (
    ("inputTokens", "input_tokens"),
    ("outputTokens", "output_tokens"),
    ("totalTokens", "total_tokens"),
    ("cacheReadTokens", "cache_read_tokens"),
    ("cacheWriteTokens", "cache_write_tokens"),
    ("reasoningTokens", "reasoning_tokens"),
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _usage_fields(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: payload[source] for key, source in _USAGE_FIELDS if source in payload}


def normalize_event(
    kind: str, payload: dict[str, Any]
) -> tuple[str, dict[str, Any], str | None, list[int]]:
    """Map one legacy trace event onto a namespaced session-log event.

    Returns ``(type, data, surfaceOp, sourceEventSeqs)``. Unmodelled custom
    events fall back to the ``plugin:`` namespace.
    """
    legacy = kind or str(payload.get("type") or "event")
    event_type = EVENT_TYPES.get(legacy, f"plugin:{legacy}")
    data = {
        key: value
        for key, value in payload.items()
        if key not in {"type", "category", "surfaceOp", "sourceEventSeqs"}
    }

    if legacy == "graph_update":
        data = {"update": payload.get("update")}
        if payload.get("node") is not None:
            data["node"] = payload["node"]
    elif legacy == "ai_delta":
        data = {"type": "text", "text": payload.get("delta", "")}
        for key in ("node", "phase"):
            if payload.get(key) is not None:
                data[key] = payload[key]
    elif legacy == "model_usage":
        data = {"type": "usage", **_usage_fields(payload)}
        if payload.get("node") is not None:
            data["node"] = payload["node"]
    elif legacy in {"user_message", "user_steer"}:
        data = {"content": payload.get("content", "")}
        for key in ("node", "workflow"):
            if payload.get(key) is not None:
                data[key] = payload[key]

    surface_op = payload.get("surfaceOp")
    if surface_op is None and event_type in SURFACE_TYPES:
        surface_op = "append"
    if surface_op not in {"append", "replace"}:
        surface_op = None
    sources = payload.get("sourceEventSeqs")
    if sources is not None and not isinstance(sources, list):
        sources = [sources]
    return event_type, data, surface_op, [int(seq) for seq in (sources or [])]


def _infer_cwd(root: Path) -> str:
    resolved = Path(root).resolve()
    parts = resolved.parts
    if ".tacoagent" in parts:
        return str(Path(*parts[: parts.index(".tacoagent")]))
    return str(resolved.parent)


def trace_dir(workspace: Path, trace_id: str) -> Path:
    return Path(workspace) / ".tacoagent" / "traces" / trace_id


def run_trace_id(runtime: Any) -> str:
    return str(getattr(runtime, "trace_id", "") or "")


class RunLog:
    """One append-only JSONL stream per run."""

    def __init__(
        self,
        root: Path,
        trace_id: str,
        *,
        enabled: bool = True,
        cwd: str | None = None,
    ) -> None:
        self.root = Path(root)
        self.trace_id = trace_id
        self.enabled = enabled
        self.path = self.root / "events.jsonl"
        self.cwd = cwd if cwd is not None else _infer_cwd(self.root)
        self._seq = self._scan_tail()
        self._has_header = self._file_has_content()

    def _file_has_content(self) -> bool:
        try:
            return self.path.is_file() and self.path.stat().st_size > 0
        except OSError:
            return False

    def _scan_tail(self) -> int:
        if not self.path.is_file():
            return 0
        seq = 0
        try:
            with self.path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(record, dict):
                        seq = max(seq, int(record.get("seq", 0) or 0))
        except OSError:
            return 0
        return seq

    @property
    def last_seq(self) -> int:
        return self._seq

    @property
    def last_event_id(self) -> str | None:
        # The v2 stream is addressed by dense ``seq``; the id is kept as a
        # stable alias for checkpoint metadata written by older code.
        return None if self._seq <= 0 else f"evt-{self._seq:06d}"

    def exists(self) -> bool:
        return self.path.is_file()

    def _ensure_header(self) -> None:
        if self._has_header:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        header = {
            "type": "session",
            "version": SCHEMA_VERSION,
            "id": self.trace_id,
            "createdAt": _now_ms(),
            "cwd": self.cwd,
        }
        with self.path.open("a", encoding="utf-8") as stream:
            json.dump(header, stream, ensure_ascii=False, default=str)
            stream.write("\n")
        self._has_header = True

    def append(self, kind: str, event: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        payload = serialize_for_log(event or {})
        if not isinstance(payload, dict):
            payload = {"value": payload}
        event_type, data, surface_op, sources = normalize_event(kind, payload)
        self._ensure_header()
        self._seq += 1
        record: dict[str, Any] = {
            "type": event_type,
            "seq": self._seq,
            "time": _now_ms(),
            "data": data,
        }
        if sources:
            record["sourceEventSeqs"] = sources
        if surface_op:
            record["surfaceOp"] = surface_op
        with self.path.open("a", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, default=str)
            stream.write("\n")
        return record

    def iter_events(self, *, until_seq: int | None = None) -> Iterator[dict[str, Any]]:
        if not self.path.is_file():
            return
        with self.path.open("r", encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                if record.get("type") == "session":
                    continue
                seq = int(record.get("seq", 0) or 0)
                if until_seq is not None and seq > until_seq:
                    break
                yield record

    def sync(self) -> None:
        """Flush the log to disk; call at durable boundaries (checkpoint/end)."""
        if not self.enabled or not self.path.is_file():
            return
        try:
            with self.path.open("ab") as stream:
                stream.flush()
                import os

                os.fsync(stream.fileno())
        except OSError:
            pass

    def header(self) -> dict[str, Any] | None:
        """Return the session header, or ``None`` for a legacy v1 stream."""
        if not self.path.is_file():
            return None
        try:
            with self.path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    if isinstance(record, dict) and record.get("type") == "session":
                        return record
                    return None
        except (OSError, json.JSONDecodeError):
            return None
        return None

    def _turn_is_open(self, until_seq: int | None = None) -> bool:
        open_turn = False
        for record in self.iter_events(until_seq=until_seq):
            event_type = str(record.get("type") or record.get("kind") or "")
            if event_type in {"turn/start", "run_start"}:
                open_turn = True
            elif event_type in {"turn/end", "run_end"}:
                open_turn = False
        return open_turn

    def _validate_boundary(self, boundary_seq: int) -> int:
        boundary = max(0, int(boundary_seq))
        if boundary > self.last_seq:
            raise ValueError(
                f"boundary seq {boundary} is beyond the last seq {self.last_seq}"
            )
        if self._turn_is_open(until_seq=boundary):
            raise ValueError(
                f"cannot split the log inside an open turn (boundary seq {boundary})"
            )
        return boundary

    def fork(
        self,
        trace_id: str,
        *,
        boundary_seq: int | None = None,
        dest_root: str | Path | None = None,
    ) -> "RunLog":
        """Create a new session from an inclusive prefix of this log.

        The new header records ``parentSession``/``seedLength`` so a fork keeps
        its provenance. Forking inside an open turn is rejected, matching the
        DeepSeek Harness contract.
        """
        boundary = self.last_seq if boundary_seq is None else int(boundary_seq)
        boundary = self._validate_boundary(boundary)
        events = list(self.iter_events(until_seq=boundary))
        destination = (
            Path(dest_root) if dest_root is not None else self.root.parent / trace_id
        )
        destination.mkdir(parents=True, exist_ok=True)
        header = {
            "type": "session",
            "version": SCHEMA_VERSION,
            "id": trace_id,
            "createdAt": _now_ms(),
            "cwd": self.cwd,
            "parentSession": self.trace_id,
            "seedLength": boundary,
        }
        child_header = self.header() or {}
        if child_header.get("delegationDepth") is not None:
            header["delegationDepth"] = child_header["delegationDepth"]
        with (destination / "events.jsonl").open("w", encoding="utf-8") as stream:
            json.dump(header, stream, ensure_ascii=False, default=str)
            stream.write("\n")
            for record in events:
                json.dump(record, stream, ensure_ascii=False, default=str)
                stream.write("\n")
        return RunLog(destination, trace_id)

    def rewind(self, boundary_seq: int, *, backup: bool = True) -> dict[str, Any]:
        """Truncate the active log to ``boundary_seq`` so the run can continue.

        The discarded suffix is copied to ``events.rewound-<stamp>.jsonl`` by
        default, so an in-place rewind never destroys the original history.
        """
        boundary = self._validate_boundary(boundary_seq)
        if backup:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup_path: Path | None = self.root / f"events.rewound-{stamp}.jsonl"
            shutil.copyfile(self.path, backup_path)
        else:
            backup_path = None
        header = self.header()
        if header is None:
            header = {
                "type": "session",
                "version": SCHEMA_VERSION,
                "id": self.trace_id,
                "createdAt": _now_ms(),
                "cwd": self.cwd,
            }
        events = list(self.iter_events(until_seq=boundary))
        dropped = self.last_seq - boundary
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(header, stream, ensure_ascii=False, default=str)
            stream.write("\n")
            for record in events:
                json.dump(record, stream, ensure_ascii=False, default=str)
                stream.write("\n")
        os.replace(temporary, self.path)
        self._seq = boundary
        self._has_header = True
        return {
            "trace_id": self.trace_id,
            "boundary_seq": boundary,
            "kept_events": len(events),
            "dropped_events": max(0, dropped),
            "backup": str(backup_path) if backup_path is not None else None,
        }


def derive_messages(log: Any) -> list[dict[str, Any]]:
    """Project the visible message surface from a run log.

    Only ``user/message`` / ``assistant/message`` / ``tool/result`` contribute.
    A ``surfaceOp:"replace"`` event hides the ``sourceEventSeqs`` listed on it,
    which is how compaction removes context without deleting the raw log.
    """
    events = log.iter_events() if hasattr(log, "iter_events") else log
    visible: list[dict[str, Any]] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        if event.get("surfaceOp") == "replace":
            shadowed = {int(seq) for seq in event.get("sourceEventSeqs") or []}
            if shadowed:
                visible = [item for item in visible if int(item.get("seq", 0)) not in shadowed]
        if event.get("type") in SURFACE_TYPES:
            visible.append(event)
    return [_message_from_event(event) for event in visible]


def _message_from_event(event: dict[str, Any]) -> dict[str, Any]:
    data = event.get("data") if isinstance(event.get("data"), dict) else {}
    event_type = event.get("type")
    if event_type == "user/message":
        return {"role": "user", "content": data.get("content", "")}
    if event_type == "assistant/message":
        message: dict[str, Any] = {"role": "assistant", "content": data.get("content", "")}
        if data.get("tool_calls"):
            message["tool_calls"] = data["tool_calls"]
        return message
    content = data.get("result", "")
    if isinstance(content, (dict, list)):
        content = json.dumps(content, ensure_ascii=False, default=str)
    message = {"role": "tool", "content": content}
    if data.get("name") is not None:
        message["name"] = data["name"]
    if data.get("tool_call_id") is not None:
        message["tool_call_id"] = data["tool_call_id"]
    return message


_registry: "weakref.WeakValueDictionary[str, RunLog]" = weakref.WeakValueDictionary()
_registry_lock = threading.Lock()


def get_run_log(
    root: str | Path, trace_id: str, *, enabled: bool = True
) -> RunLog | None:
    """Return the process-wide log for one trace directory."""
    if not enabled:
        return None
    key = str(Path(root).resolve())
    with _registry_lock:
        existing = _registry.get(key)
        if existing is not None:
            return existing
        log = RunLog(Path(root), trace_id, enabled=enabled)
        _registry[key] = log
        return log


def run_log_for_runtime(runtime: Any) -> RunLog | None:
    trace_id = run_trace_id(runtime)
    if not trace_id or str(getattr(runtime, "trace_mode", "on")) == "off":
        return None
    workspace = Path(getattr(runtime, "workspace"))
    return get_run_log(trace_dir(workspace, trace_id), trace_id)


_run_log_var: ContextVar[RunLog | None] = ContextVar("tacoagent_run_log", default=None)
_node_var: ContextVar[str] = ContextVar("tacoagent_run_node", default="")


@contextmanager
def bind_run_log(log: RunLog | None):
    """Make ``log`` visible to model calls made inside the current run."""
    token = _run_log_var.set(log)
    try:
        yield log
    finally:
        _run_log_var.reset(token)


@contextmanager
def bind_node(node: str):
    token = _node_var.set(node)
    try:
        yield
    finally:
        _node_var.reset(token)


def current_run_log() -> RunLog | None:
    return _run_log_var.get()


def current_node() -> str:
    return _node_var.get()


def iter_with_run_log(log: RunLog | None, iterator: Any) -> Iterator[Any]:
    """Iterate a graph stream while the run log is bound for model calls."""
    with bind_run_log(log):
        yield from iterator
