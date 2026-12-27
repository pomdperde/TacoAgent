"""Shared multi-turn session workflow driver for TacoAgent."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from tacoagent.core.session import SessionManager
from tacoagent.memory import generate_task_summary, save_task_summary


EventStream = Callable[..., Iterator[dict[str, Any]]]
MAX_SUMMARY_EVENTS = 400


def _summary_event(event: dict[str, Any]) -> dict[str, Any] | None:
    """Keep only what task-memory summarisation reads from a turn event.

    The raw stream carries ``node_output`` events embedding entire message
    lists. Retaining every event until the turn ends keeps those payloads
    alive for the whole run, so summarisation gets a trimmed copy instead.
    """
    kind = event.get("type")
    if kind == "plan_snapshot":
        todos = [
            {
                "id": str(item.get("id", "")),
                "content": str(item.get("content", ""))[:400],
                "status": str(item.get("status", "pending")),
            }
            for item in event.get("todos", [])[:20]
            if isinstance(item, dict)
        ]
        return {
            "type": kind,
            "plan_summary": str(event.get("plan_summary", "")),
            "todos": todos,
        }
    if kind == "tool_call":
        args = event.get("args")
        kept: dict[str, Any] = {}
        if isinstance(args, dict):
            kept = {
                key: args[key]
                for key in ("path", "file_path", "filename")
                if args.get(key)
            }
        return {"type": kind, "name": str(event.get("name", "")), "args": kept}
    if kind == "verifier_result":
        return {
            "type": kind,
            "passed": bool(event.get("passed", False)),
            "last_error": str(event.get("last_error", ""))[:1000],
            "checks": [
                dict(item)
                for item in event.get("checks", [])
                if isinstance(item, dict)
            ][:20],
        }
    return None


def run_session_event_stream(
    task: str,
    *,
    session_workspace: str | Path | None,
    stream: EventStream,
    stream_kwargs: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    from tacoagent.core.session_space import workspace_lease

    workspace = Path(session_workspace or "workspace").expanduser().resolve()
    with workspace_lease(workspace):
        yield from _run_session_event_stream(
            task, session_workspace=workspace, stream=stream, stream_kwargs=stream_kwargs,
        )


def _run_session_event_stream(
    task: str,
    *,
    session_workspace: str | Path | None,
    stream: EventStream,
    stream_kwargs: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Persist one conversation turn around an existing workflow event stream."""
    workspace = Path(session_workspace or "workspace").expanduser().resolve()
    manager = SessionManager(workspace)
    turn = manager.start_turn(task)
    route = "chat"
    final_content = ""
    summary_events: list[dict[str, Any]] = []
    event_count = 0
    yield {
        "type": "session_turn",
        "session_id": turn.session_id,
        "turn": turn.number,
        "role": "user",
    }
    try:
        for event in stream(
            task,
            workspace=workspace,
            session_context=turn.context,
            session_id=turn.session_id,
            session_turn=turn.number,
            **(stream_kwargs or {}),
        ):
            event_count += 1
            compact = _summary_event(event)
            if compact is not None and len(summary_events) < MAX_SUMMARY_EVENTS:
                summary_events.append(compact)
            if event.get("type") == "intent_route":
                candidate = str(event.get("intent_route", ""))
                route = candidate if candidate in {"chat", "workflow"} else "chat"
            elif event.get("type") == "final_answer":
                final_content = str(event.get("content", ""))
            yield event
    except KeyboardInterrupt:
        manager.complete_turn(
            turn,
            route=route,
            content="The turn was interrupted.",
            summary="Interrupted before completion.",
            status="interrupted",
        )
        raise
    except GeneratorExit:
        manager.complete_turn(
            turn,
            route=route,
            content="The event stream was closed before completion.",
            summary="Cancelled before completion.",
            status="cancelled",
        )
        raise
    except Exception as exc:
        manager.complete_turn(
            turn,
            route=route,
            content=f"{type(exc).__name__}: {exc}",
            summary=f"Turn failed: {type(exc).__name__}",
            status="failed",
        )
        raise

    memory = None
    saved_memory_event = None
    if route == "workflow":
        memory = generate_task_summary(
            task,
            summary_events,
            final_answer=final_content,
            route=route,
            session_id=turn.session_id,
            session_turn=turn.number,
            event_count=event_count,
        )
    manager.complete_turn(
        turn,
        route=route,
        content=final_content,
        summary=str(memory.get("summary", "")) if memory else "",
    )
    if memory is not None:
        stored_memory = save_task_summary(workspace, memory)
        saved_memory_event = {
            "type": "task_memory_saved",
            "memory_id": memory["memory_id"],
            "status": memory["status"],
            "path": ".tacoagent/memory/external_memory.sqlite3",
            "backend": "sqlite-detail-store",
            "stored": stored_memory.get("external_memory_storage", {}).get("stored", False),
            "semantic_index": {
                "backend": "mem0-local-qdrant",
                "stored": stored_memory.get("mem0_storage", {}).get("stored", False),
                "deduplicated": stored_memory.get("mem0_storage", {}).get("deduplicated", False),
            },
        }
    if saved_memory_event is not None:
        yield saved_memory_event
    yield {
        "type": "session_saved",
        "session_id": turn.session_id,
        "turn": turn.number,
        "route": route,
    }


def stream_session_events(
    task: str,
    *,
    session_workspace: str | Path | None = None,
    workflow_mode: str = "single-agent",
    max_attempts: int = 3,
    user_id: str | None = None,
    session_id: str | None = None,
    user_channel: Any = None,
    approval_mode: str = "inline",
    approval_handler: Any = None,
    force_workflow: bool = False,
) -> Iterator[dict[str, Any]]:
    """Dispatch a persistent turn to any of TacoAgent's workflow modes."""
    if (user_id is None) != (session_id is None):
        raise ValueError("user_id and session_id must be supplied together")
    if user_id is not None:
        from tacoagent.core.session_space import SessionSpace
        session_workspace = SessionSpace(session_workspace or "workspace", user_id).open(session_id)
    mode = str(workflow_mode).strip().lower()
    if mode == "multi-agent":
        from tacoagent.workflow.multi_agent_workflow import stream_multi_agent_workflow_events

        selected = stream_multi_agent_workflow_events
        kwargs = {
            "max_attempts": max_attempts,
            "user_channel": user_channel,
            "approval_mode": approval_mode,
            "approval_handler": approval_handler,
            "force_workflow": force_workflow,
        }
    elif mode == "react":
        from tacoagent.workflow.react_workflow import stream_react_workflow_events

        selected = stream_react_workflow_events
        kwargs = {
            "max_loops": max_attempts,
            "approval_mode": approval_mode,
            "approval_handler": approval_handler,
            "force_workflow": force_workflow,
        }
    elif mode in {"single-agent", "graph"}:
        from tacoagent.workflow.single_agent_workflow import stream_workflow_events

        selected = stream_workflow_events
        kwargs = {
            "max_attempts": max_attempts,
            "user_channel": user_channel,
            "approval_mode": approval_mode,
            "approval_handler": approval_handler,
            "force_workflow": force_workflow,
        }
    else:
        raise ValueError(f"Unknown workflow mode: {workflow_mode}")
    return run_session_event_stream(
        task,
        session_workspace=session_workspace,
        stream=selected,
        stream_kwargs=kwargs,
    )
