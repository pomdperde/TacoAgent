"""Trace inspection, fork and rewind commands."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.panel import Panel
from rich.pretty import Pretty

from tacoagent.cli.base import WORKSPACE_HELP, app, console


@app.command("trace-show")
def trace_show(
    trace_id: Annotated[
        str | None,
        typer.Argument(help="Trace ID to inspect; omit to list stored traces."),
    ] = None,
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help=WORKSPACE_HELP)] = Path("."),
    events: Annotated[
        bool,
        typer.Option("--events", help="Print every raw event from events.jsonl instead of the summary."),
    ] = False,
) -> None:
    """Inspect stored run traces under .tacoagent/traces (read-only)."""
    traces_root = workspace.resolve() / ".tacoagent" / "traces"
    if trace_id is None:
        _trace_list(traces_root)
        return
    _trace_detail(traces_root / trace_id, events=events)


def _trace_list(traces_root: Path) -> None:
    import json

    if not traces_root.is_dir():
        console.print("[dim]No traces stored yet.[/]")
        return
    entries = sorted(path for path in traces_root.iterdir() if path.is_dir())
    if not entries:
        console.print("[dim]No traces stored yet.[/]")
        return
    console.print(f"[bold]Traces[/] in {traces_root}\n")
    for path in entries:
        summary = {}
        summary_path = path / "trace.json"
        if summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                summary = {}
        status = str(summary.get("status", "incomplete"))
        color = {"completed": "green", "failed": "red"}.get(status, "yellow")
        task = str(summary.get("task", ""))[:50]
        duration = summary.get("duration_ms")
        tail = f" · {duration:.0f} ms" if isinstance(duration, (int, float)) else ""
        console.print(
            f"[{color}]{status:>10}[/] {path.name}  [dim]{task}{tail}[/]"
        )
    console.print("\n[dim]Use: taco trace-show <trace-id> for details.[/]")


def _event_clock(event: dict) -> str:
    moment = event.get("time")
    if isinstance(moment, (int, float)):
        from datetime import datetime

        return datetime.fromtimestamp(moment / 1000).strftime("%H:%M:%S")
    timestamp = str(event.get("timestamp", ""))
    return timestamp[11:19] if len(timestamp) >= 19 else timestamp


def _trace_detail(trace_dir: Path, *, events: bool) -> None:
    import json

    if not trace_dir.is_dir():
        console.print(f"[bold red]Trace not found:[/] {trace_dir.name}")
        raise typer.Exit(code=1)
    summary_path = trace_dir / "trace.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            console.print(f"[bold red]Corrupted trace.json:[/] {exc}")
            raise typer.Exit(code=1) from exc
        header = f"{summary.get('workflow', '?')} · {summary.get('status', '?')} · {summary.get('duration_ms', '?')} ms"
        console.print(Panel(header, title=f"Trace {trace_dir.name}", subtitle=str(summary.get("task", ""))))
        console.print(
            f"nodes={summary.get('node_visits', {})} · "
            f"tools={summary.get('tool_calls', 0)} (failed {summary.get('failed_tool_calls', 0)}) · "
            f"approvals={summary.get('approval_count', 0)} · "
            f"checkpoints={summary.get('checkpoint_count', 0)} · "
            f"handoffs={summary.get('handoff_count', 0)}\n"
        )
        console.print(
            f"[dim]timeline: head {len(summary.get('timeline_head', []))} + "
            f"tail {len(summary.get('timeline_tail', []))} events, "
            f"{summary.get('timeline_omitted', 0)} omitted (full stream in events.jsonl)[/]\n"
        )
    else:
        console.print("[yellow]No trace.json yet — run still in progress or ended without cleanup.[/]")

    events_path = trace_dir / "events.jsonl"
    if not events_path.is_file():
        console.print("[yellow]No events.jsonl in this trace.[/]")
        return
    with events_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if events:
                console.print(Pretty(event))
                continue
            label = str(event.get("type", "event"))
            if label == "session":
                console.print(
                    f"[dim]session {event.get('id', '')} · v{event.get('version', '')}[/]"
                )
                continue
            data = event.get("data") if isinstance(event.get("data"), dict) else event
            node = str(data.get("node", ""))
            status = str(data.get("task_status") or data.get("status") or "")
            detail = " · ".join(part for part in (node, status) if part)
            console.print(
                f"[dim]{_event_clock(event)}[/] [bold]{label}[/]{f' — {detail}' if detail else ''}"
            )


def _trace_path(workspace: Path, trace_id: str) -> Path:
    return workspace.resolve() / ".tacoagent" / "traces" / trace_id


@app.command("trace-fork")
def trace_fork(
    trace_id: Annotated[str, typer.Argument(help="Source trace ID to fork.")],
    boundary: Annotated[
        int | None,
        typer.Option("--at", help="Inclusive last seq to copy; defaults to the full log."),
    ] = None,
    new_trace_id: Annotated[
        str | None,
        typer.Option("--new-id", help="New trace ID; generated when omitted."),
    ] = None,
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help=WORKSPACE_HELP)] = Path("."),
) -> None:
    """Fork a trace's event log into a new session (inclusive seq prefix)."""
    from uuid import uuid4

    from tacoagent.core.run_log import RunLog

    source_root = _trace_path(workspace, trace_id)
    if not (source_root / "events.jsonl").is_file():
        console.print(f"[bold red]Trace not found:[/] {trace_id}")
        raise typer.Exit(code=1)
    target_id = new_trace_id or f"trace-{uuid4().hex[:12]}"
    if target_id == trace_id or (source_root.parent / target_id).exists():
        console.print(f"[bold red]Target trace already exists:[/] {target_id}")
        raise typer.Exit(code=1)
    try:
        child = RunLog(source_root, trace_id).fork(target_id, boundary_seq=boundary)
    except ValueError as exc:
        console.print(f"[bold red]Cannot fork:[/] {exc}")
        raise typer.Exit(code=1) from exc
    header = child.header() or {}
    console.print(
        f"[green]Forked[/] {trace_id} → {target_id} "
        f"([dim]seed {header.get('seedLength', 0)} events[/])"
    )
    console.print(f"[dim]{child.path}[/]")


def _reset_checkpoint_to_boundary(workspace: Path, trace_id: str, boundary: int) -> bool:
    """Drop the stale snapshot so resume rebuilds from the truncated log."""
    import json

    path = workspace / ".tacoagent" / "checkpoints" / "checkpoint.json"
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if str(payload.get("trace_id") or "") != trace_id:
        return False
    payload["resume_state"] = {}
    payload["base_seq"] = boundary
    payload["base_event_id"] = None if boundary <= 0 else f"evt-{boundary:06d}"
    payload["rewind_boundary"] = boundary
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def _mark_trace_rewound(root: Path, boundary: int) -> None:
    import json
    from datetime import datetime, timezone

    path = root / "trace.json"
    if not path.is_file():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    payload["status"] = "rewound"
    payload["task_status"] = "rewound"
    payload["rewind_boundary"] = boundary
    payload["rewound_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@app.command("trace-rewind")
def trace_rewind(
    trace_id: Annotated[str, typer.Argument(help="Trace ID to rewind.")],
    boundary: Annotated[int, typer.Option("--at", help="Inclusive seq to keep.")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help=WORKSPACE_HELP)] = Path("."),
    backup: Annotated[
        bool,
        typer.Option("--backup/--no-backup", help="Keep a copy of the discarded suffix."),
    ] = True,
) -> None:
    """Rewind a trace to an earlier boundary so it can continue from there."""
    from tacoagent.core.checkpoint import rebuild_state_from_run_log
    from tacoagent.core.run_log import RunLog

    root = _trace_path(workspace, trace_id)
    if not (root / "events.jsonl").is_file():
        console.print(f"[bold red]Trace not found:[/] {trace_id}")
        raise typer.Exit(code=1)
    log = RunLog(root, trace_id)
    try:
        result = log.rewind(boundary, backup=backup)
    except ValueError as exc:
        console.print(f"[bold red]Cannot rewind:[/] {exc}")
        raise typer.Exit(code=1) from exc
    state = rebuild_state_from_run_log(
        log, None, since_seq=-1, include_run_start=True
    )
    checkpoint_reset = _reset_checkpoint_to_boundary(
        workspace.resolve(), trace_id, result["boundary_seq"]
    )
    _mark_trace_rewound(root, result["boundary_seq"])
    console.print(
        f"[green]Rewound[/] {trace_id} to seq {result['boundary_seq']} "
        f"([dim]kept {result['kept_events']}, dropped {result['dropped_events']}[/])"
    )
    if result["backup"]:
        console.print(f"[dim]backup: {result['backup']}[/]")
    if checkpoint_reset:
        console.print("[dim]checkpoint invalidated; resume will replay the truncated log[/]")
    keys = ", ".join(sorted(key for key in state if key != "runtime"))
    if keys:
        console.print(f"[dim]rebuilt state:[/] {keys}")
