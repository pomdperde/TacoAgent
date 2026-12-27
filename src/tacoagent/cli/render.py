"""Streaming event rendering for run and chat commands."""
from __future__ import annotations

from typing import Any

from rich.panel import Panel
from rich.pretty import Pretty

from tacoagent.cli.base import SPINNER_NODES, console


def _compact(value: Any, limit: int = 240) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "…"


def _tool_call_text(name: str, args: Any) -> str:
    data = args if isinstance(args, dict) else {}
    if name in {"file_read", "file_edit", "file_create", "file_delete", "code_outline"}:
        return str(data.get("file_path", ""))
    if name == "regex_search":
        return f"/{data.get('pattern', '')}/  in {data.get('path', '.')}"
    if name == "command_run":
        return _compact(data.get("command", ""), 160)
    if name == "list_workspace_files":
        return f"limit={data.get('limit', 50)}"
    if name == "memory_get":
        return str(data.get("memory_id", ""))
    if name == "TodoUpdateTool":
        return f"{data.get('id', '?')} → {data.get('status', '?')}"
    return _compact(data, 160)


def _tool_result_text(name: str, result: Any) -> tuple[bool, str]:
    if not isinstance(result, dict):
        return True, _compact(result)
    if result.get("ok") is False:
        reason = result.get("error") or result.get("reason") or result
        return False, _compact(reason, 220)
    change = str(result.get("change_id", ""))[:8]
    if name == "file_edit":
        return True, (
            f"{result.get('path', '')} · {result.get('characters_before')}→"
            f"{result.get('characters_after')} chars"
            + (f" · /undo {change}" if change else "")
        )
    if name == "file_create":
        return True, (
            f"{result.get('path', '')} · {result.get('characters', 0)} chars"
            + (f" · /undo {change}" if change else "")
        )
    if name == "file_delete":
        return True, f"{result.get('path', '')}" + (f" · /undo {change}" if change else "")
    if name == "file_read":
        return True, f"{result.get('path', '')} · {result.get('characters', 0)} chars"
    if name == "regex_search":
        return True, (
            f"{result.get('match_count', 0)} match(es) · "
            f"{result.get('searched_files', 0)} file(s) searched"
        )
    if name == "command_run":
        code = result.get("exit_code")
        return bool(result.get("ok")), f"exit {code}" if code is not None else "no exit code"
    if name == "code_outline":
        items = result.get("items") or result.get("outline") or []
        count = len(items) if isinstance(items, list) else 0
        return True, f"{result.get('path', '')} · {count} symbol(s)"
    if name == "list_workspace_files":
        files = result.get("files", [])
        return True, f"{len(files) if isinstance(files, list) else 0} file(s)"
    return True, "ok"


def _render_events(events: Any) -> dict[str, Any] | None:
    """Render the event stream, printing model text live as it arrives.

    Returns the last ``approval_required`` event so the caller can answer a
    suspended run; ``None`` means the stream finished on its own.
    """
    active_node: str | None = None
    streamed = ""
    last_stream = {"node": "", "text": ""}
    pending: dict[str, Any] | None = None
    for event in events:
        if event.get("type") == "approval_required":
            pending = event
        if event.get("type") == "ai_delta":
            node = str(event.get("node", ""))
            delta = str(event.get("delta", ""))
            if not delta:
                continue
            if active_node is not None and node != active_node:
                console.print()
                active_node, streamed = None, ""
            if active_node is None:
                last_stream = {"node": node, "text": ""}
            active_node = node
            console.out(delta, end="", style="dim")
            streamed += delta
            last_stream["text"] = streamed
            continue
        if active_node is not None:
            console.print()
            active_node, streamed = None, ""
        # The full message is replayed after streaming; don't print it twice.
        replay = event.get("type") in {"ai_message", "actor_summary"} or (
            event.get("type") == "final_answer" and event.get("streamed")
        )
        if replay:
            content = str(event.get("content", "")).strip()
            if content and content == last_stream["text"].strip():
                last_stream = {"node": "", "text": ""}
                continue
        _render_event(event)
    if active_node is not None:
        console.print()
    return pending


def _render_event(event: dict[str, Any]) -> None:
    event_type = event.get("type")
    if event_type == "session_turn":
        console.print(
            f"[dim]— session {str(event.get('session_id', '?'))[:8]} · "
            f"turn {event.get('turn', '?')} —[/]"
        )
    elif event_type == "user_steer":
        console.print(
            f"\n[bold green]User steer injected[/] ({event.get('node', '?')}): "
            f"{event.get('content', '')}"
        )
    elif event_type == "node_start":
        if event.get("node") in SPINNER_NODES:
            console.print(f"[dim]▸ {event.get('node')}[/]")
    elif event_type == "plan_snapshot":
        console.print("\n[bold blue]📋 Planner[/]")
        summary = str(event.get("plan_summary", "")).strip()
        if summary:
            console.print(summary)
        markers = {"completed": "✔", "in_progress": "▶", "blocked": "✖"}
        for todo in event.get("todos", []):
            status = str(todo.get("status", "pending"))
            console.print(
                f"  [dim]{markers.get(status, '·')} {todo.get('id', '?')} "
                f"[{status}][/] {todo.get('content', '')}"
            )
    elif event_type == "handoff":
        console.print(
            f"[bold magenta]↪ 委派[/] {event.get('from', 'planner')} → "
            f"[bold]{event.get('to', 'agent')}[/] "
            f"[dim]{_compact(event.get('instruction', ''), 160)}[/]"
        )
    elif event_type == "patch_status":
        files = event.get("changed_files")
        if isinstance(files, list) and files:
            console.print(f"  [green]Δ {len(files)} file(s) changed[/]")
    elif event_type == "tool_call":
        name = str(event.get("name", "tool"))
        console.print(f"[bold cyan]🔧 {name}[/] [dim]{_tool_call_text(name, event.get('args'))}[/]")
    elif event_type == "tool_result":
        name = str(event.get("name", "tool"))
        ok, summary = _tool_result_text(name, event.get("result", {}))
        style = "green" if ok else "red"
        console.print(f"  [{style}]{'✓' if ok else '✗'}[/] [dim]{summary}[/]")
    elif event_type == "tool_policy_blocked":
        console.print(
            f"  [yellow]⚠ {event.get('tool', 'tool')} 被策略跳过："
            f"{_compact(event.get('reason', ''), 200)}[/]"
        )
    elif event_type == "ai_message":
        content = str(event.get("content", "")).strip()
        if content:
            console.print(f"[dim]{_compact(content, 800)}[/]")
    elif event_type == "actor_summary":
        content = str(event.get("content", "")).strip()
        if content:
            console.print("\n[bold yellow]🔧 Actor[/]")
            console.print(content)
    elif event_type == "provider_retry":
        console.print(f"[dim]↻ retry #{event.get('retry', '?')} ({event.get('reason', '')})[/]")
    elif event_type == "actor_model_error":
        console.print(f"[red]model error: {_compact(event.get('error', ''), 240)}[/]")
    elif event_type == "verifier_result":
        passed = bool(event.get("passed"))
        color = "green" if passed else "red"
        marker = "✅" if passed else "❌"
        console.print(
            f"\n[bold {color}]{marker} Verifier — attempt "
            f"{event.get('attempts', 0)}[/]"
        )
        if event.get("last_error"):
            console.print(_compact(event["last_error"], 600))
        if event.get("results"):
            console.print(Pretty(event["results"]))
    elif event_type == "final_answer":
        console.print(Panel(str(event.get("content", "")), title="🌮 TacoAgent"))
    elif event_type == "approval_required":
        request = event.get("request") or {}
        console.print("\n[bold yellow]⏸ 审批挂起[/] — 计划中的高风险命令：")
        for item in request.get("risky_commands", []) or []:
            console.print(
                f"  • [bold]{item.get('command', '')}[/] "
                f"[dim]({item.get('risk_reason', '')})[/]"
            )
    elif event_type == "approval_decision":
        approved = bool(event.get("approved"))
        marker = "✓ 已放行" if approved else "✗ 已拒绝"
        console.print(f"[{'green' if approved else 'red'}]{marker}[/] [dim]{event.get('reason', '')}[/]")
    elif event_type == "workflow_error":
        console.print(f"[bold red]Workflow error:[/] {_compact(event.get('error', ''), 600)}")
