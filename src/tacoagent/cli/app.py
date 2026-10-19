from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.pretty import Pretty

from tacoagent import __version__
from tacoagent.core.user_channel import UserChannel
from tacoagent.workflow import stream_session_events


app = typer.Typer(
    name="taco",
    no_args_is_help=True,
    add_completion=False,
    help="TacoAgent — a workspace-scoped LangGraph agent.",
)
console = Console()


class WorkflowMode(str, Enum):
    MULTI_AGENT = "multi-agent"
    SINGLE_AGENT = "single-agent"
    # Backward-compatible aliases for earlier CLI versions.
    GRAPH = "graph"
    REACT = "react"

def _run_and_render(
    task: str,
    workspace: Path,
    max_attempts: int,
    workflow_mode: WorkflowMode = WorkflowMode.SINGLE_AGENT,
    user_id: str | None = None,
    session_id: str | None = None,
    user_channel: UserChannel | None = None,
) -> None:
    try:
        extra: dict = {}
        if user_id is not None or session_id is not None:
            extra.update({"user_id": user_id, "session_id": session_id})
        if user_channel is not None:
            extra["user_channel"] = user_channel
        events = stream_session_events(
            task,
            session_workspace=workspace,
            workflow_mode=workflow_mode.value,
            max_attempts=max_attempts,
            **extra,
        )
        for event in events:
            event_type = event["type"]
            if event_type == "session_turn":
                console.print(
                    f"[dim]— session {event.get('session_id', '?')} · "
                    f"turn {event.get('turn', '?')} —[/]"
                )
            elif event_type == "user_steer":
                console.print(
                    f"\n[bold green]User steer injected[/] ({event.get('node', '?')}): "
                    f"{event.get('content', '')}"
                )
            elif event_type == "node_start":
                console.print(f"\n[bold magenta]▶ {event.get('node', 'node')}[/]")
            elif event_type == "node_output":
                console.print(
                    f"[bold magenta]● {event.get('node', 'node')} output[/]"
                )
                console.print(Pretty(event.get("output", {})))
            elif event_type == "plan_snapshot":
                console.print("\n[bold blue]📋 Planner[/]")
                console.print(str(event.get("plan_summary", "")))
                for todo in event.get("todos", []):
                    console.print(
                        f"  {todo.get('id', '?')} [{todo.get('status', 'pending')}] "
                        f"{todo.get('content', '')}"
                    )
            elif event_type == "ai_message":
                content = str(event.get("content", "")).strip()
                if content:
                    console.print(f"[dim]{content}[/]")
            elif event_type == "tool_call":
                console.print(f"\n[bold cyan]🔧 {event.get('name', 'tool')}[/]")
                console.print(Pretty(event.get("args", {})))
            elif event_type == "tool_result":
                result = event.get("result", {})
                ok = not isinstance(result, dict) or result.get("ok") is not False
                console.print(f"{'✅' if ok else '❌'} [bold]Tool result[/]")
                console.print(Pretty(result))
            elif event_type == "actor_summary":
                console.print("\n[bold yellow]🔧 Actor[/]")
                console.print(str(event.get("content", "")))
            elif event_type == "verifier_result":
                passed = bool(event.get("passed"))
                color = "green" if passed else "red"
                marker = "✅" if passed else "❌"
                console.print(
                    f"\n[bold {color}]{marker} Verifier — attempt "
                    f"{event.get('attempts', 0)}[/]"
                )
                if event.get("last_error"):
                    console.print(str(event["last_error"]))
                if event.get("results"):
                    console.print(Pretty(event["results"]))
            elif event_type == "final_answer":
                console.print(Panel(str(event.get("content", "")), title="🌮 TacoAgent"))
    except Exception as exc:
        console.print(f"[bold red]TacoAgent failed:[/] {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def run(
    task: Annotated[str, typer.Argument(help="Task for TacoAgent.")],
    user: Annotated[str | None, typer.Option("--user")] = None,
    session: Annotated[str | None, typer.Option("--session")] = None,
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Workspace available to the agent."),
    ] = Path("workspace"),
    max_attempts: Annotated[
        int,
        typer.Option("--max-attempts", min=1, max=20, help="Maximum verification attempts."),
    ] = 3,
    workflow_mode: Annotated[
        WorkflowMode,
        typer.Option(
            "--workflow-mode",
            "--mode",
            help=(
                "Agent mode: multi-agent (supervisor/specialists/verifier) or "
                "single-agent (ReAct). Legacy graph/react values are also accepted."
            ),
        ),
    ] = WorkflowMode.SINGLE_AGENT,
) -> None:
    """Run a task in multi-agent or single-agent mode."""
    channel = UserChannel()
    channel.start_stdin_reader()
    _run_and_render(task, workspace, max_attempts, workflow_mode, user, session,
                    user_channel=channel)


@app.command()
def chat(
    user: Annotated[str | None, typer.Option("--user")] = None,
    session: Annotated[str | None, typer.Option("--session")] = None,
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help="Workspace available to the agent."),
    ] = Path("workspace"),
    max_attempts: Annotated[
        int,
        typer.Option("--max-attempts", min=1, max=20, help="Maximum verification attempts per turn."),
    ] = 3,
    workflow_mode: Annotated[
        WorkflowMode,
        typer.Option(
            "--workflow-mode",
            "--mode",
            help="Agent mode for each turn: multi-agent or single-agent.",
        ),
    ] = WorkflowMode.SINGLE_AGENT,
) -> None:
    """Start a multi-turn terminal session; /help for commands, /exit to leave."""
    mode = workflow_mode
    channel = UserChannel()
    channel.start_stdin_reader()
    console.print(f"[bold yellow]🌮 TacoAgent[/] session terminal — [dim]{workspace.resolve()}[/]")
    console.print(
        "[dim]Type a task in natural language. While the agent runs, type a new\n"
        "requirement and press Enter to steer it at the next step boundary.\n"
        "/help for commands, /exit to quit.[/]"
    )
    while True:
        console.print("[bold cyan]You> [/]", end="")
        task: str | None = None
        while task is None:
            if channel.closed:
                break
            try:
                task = channel.get(timeout=0.1)
            except KeyboardInterrupt:
                console.print("  [dim](^C — type /exit to quit)[/]")
                console.print("[bold cyan]You> [/]", end="")
        if task is None:
            console.print()
            break
        folded = task.casefold()
        if folded in {"/exit", "/quit", "exit", "quit"}:
            break
        if folded in {"/help", "/?", "help"}:
            _chat_help()
            continue
        if folded == "/mode" or folded.startswith("/mode "):
            parts = task.split(maxsplit=1)
            choice = parts[1].strip().lower() if len(parts) == 2 else ""
            if choice in {"single-agent", "multi-agent"}:
                mode = WorkflowMode(choice)
                console.print(f"[green]Switched to {mode.value} mode.[/]")
            else:
                console.print(f"[dim]Current mode: {mode.value}[/] — [red]usage: /mode single-agent|multi-agent[/]")
            continue
        if folded == "/new":
            if user is None:
                console.print("[yellow]/new needs a user identity — restart with --user <name>.[/]")
            else:
                from tacoagent.core.session_space import SessionSpace
                session_id, path = SessionSpace(workspace, user).create()
                session = session_id
                console.print(f"[green]New session:[/] {session_id}\n[dim]{path}[/]")
            continue
        try:
            _run_and_render(task, workspace, max_attempts, mode, user, session,
                            user_channel=channel)
        except KeyboardInterrupt:
            console.print("\n[yellow]Turn interrupted — session state saved.[/]")


def _chat_help() -> None:
    console.print(
        "[bold]Commands[/]\n"
        "  /help            Show this help\n"
        "  /mode <mode>     Switch agent mode: single-agent | multi-agent\n"
        "  /new             Create and switch to a new isolated session (needs --user)\n"
        "  /exit            Leave the terminal (Ctrl+D also works; Ctrl+C cancels the current turn)\n"
        "Anything else is sent to the agent as a task. Text typed while the agent runs\n"
        "is injected as a steering requirement at the next step boundary."
    )


@app.command("session-new")
def session_new(
    user: Annotated[str, typer.Option("--user")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("workspace"),
) -> None:
    """Create an isolated session copy for a local user identity."""
    from tacoagent.core.session_space import SessionSpace
    session_id, path = SessionSpace(workspace, user).create()
    console.print(f"Session: {session_id}\nWorkspace: {path}")


@app.command("session-list")
def session_list(
    user: Annotated[str, typer.Option("--user")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("workspace"),
) -> None:
    """List sessions belonging to this local user identity."""
    from tacoagent.core.session_space import SessionSpace
    for session_id in SessionSpace(workspace, user).list():
        console.print(session_id)


@app.command()
def info() -> None:
    """Show project information."""
    console.print(f"[bold yellow]TacoAgent[/] {__version__}")


@app.command()
def rollback(
    change_id: Annotated[str | None, typer.Argument(help="Change ID to undo; omit to list changes.")] = None,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("workspace"),
    user: Annotated[str | None, typer.Option("--user")] = None,
    session: Annotated[str | None, typer.Option("--session")] = None,
) -> None:
    """List file changes or undo one change after checking its current version."""
    from tacoagent.core.file_journal import FileJournal
    from tacoagent.core.session_space import SessionSpace, workspace_lease

    try:
        if (user is None) != (session is None):
            raise ValueError("--user and --session must be provided together")
        target = SessionSpace(workspace, user).open(session) if user is not None else workspace.resolve()
        with workspace_lease(target):
            journal = FileJournal(target)
            if change_id is None:
                for record in journal.entries():
                    console.print({key: record[key] for key in ("id", "path", "operation", "status")})
            else:
                result = journal.rollback(change_id)
                console.print(Pretty(result))
                if not result["ok"]:
                    raise typer.Exit(code=1)
    except (OSError, ValueError, RuntimeError) as exc:
        console.print(f"Rollback failed: {exc}")
        raise typer.Exit(code=1) from exc


@app.command("propose-merge")
def propose_merge(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("workspace"),
    user: Annotated[str | None, typer.Option("--user")] = None,
    session: Annotated[str | None, typer.Option("--session")] = None,
) -> None:
    """Scan sibling sessions for change-footprint overlap before merging.

    This is a **read-only** diagnostic — it never writes to any workspace or
    journal. It compares each sibling session's FileJournal-derived change
    footprint against the target session, and reports three layers of overlap:

    * hard    — same path, different final content (real collision)
    * soft    — same path, same final content (redundant work) OR
                delete-versus-edit on the same path
    * none    — disjoint path sets or one-sided changes

    The exit code is ``0`` when no hard conflicts are found and ``1`` when
    at least one pair of sessions has a real collision — callers can use
    this in CI.
    """
    from tacoagent.core.change_footprint import (
        compare_footprints,
        extract_footprint,
        summarize_conflicts,
    )
    from tacoagent.core.session_space import SessionSpace

    if (user is None) != (session is None):
        raise typer.BadParameter("--user and --session must be provided together")
    sessions_root = workspace.resolve() / ".tacoagent" / "sessions"
    if not sessions_root.is_dir():
        console.print("[dim]No sibling sessions to scan.[/]")
        return
    target_workspace: Path
    target_label: str
    if user is not None and session is not None:
        target_workspace = SessionSpace(workspace, user).open(session)
        target_label = f"{user}/{session[:8]}"
    else:
        target_workspace = workspace.resolve()
        target_label = workspace.resolve().name

    target_footprint = extract_footprint(target_workspace)
    pairs: list[tuple[str, dict[str, str], dict]] = []
    sibling_ids: list[str] = []
    for entry in sorted(sessions_root.iterdir()):
        if entry.name.startswith("."):
            continue
        if not entry.is_dir():
            continue
        metadata_path = entry / "owner.json"
        sibling_label = entry.name[:8]
        if metadata_path.is_file():
            try:
                owner = __import__("json").loads(metadata_path.read_text(encoding="utf-8"))
                sibling_label = f"{owner.get('user_id', '?')}/{entry.name[:8]}"
            except (OSError, ValueError):
                pass
        sibling_ws = entry / "workspace"
        if not sibling_ws.is_dir():
            continue
        if session is not None and entry.name == str(session):
            continue  # don't compare a session to itself
        sibling_ids.append(sibling_label)
        sibling_fp = extract_footprint(sibling_ws)
        classification = compare_footprints(target_footprint, sibling_fp)
        summary = summarize_conflicts(classification)
        pairs.append((sibling_label, classification, summary))

    if not pairs:
        console.print("[dim]No sibling sessions to compare against.[/]")
        return

    console.print(f"[bold]Change-footprint overlap — target: {target_label}[/]")
    console.print(f"[dim]Sessions scanned: {', '.join(sibling_ids)}[/]\n")
    hard_found = False
    for sibling_label, classification, summary in pairs:
        marker = "🔴" if summary["has_conflict"] else ("🟡" if summary["has_soft_risk"] else "🟢")
        console.print(
            f"{marker} [bold]{target_label}[/] ↔ [bold]{sibling_label}[/] "
            f"(hard={len(summary['hard_conflicts'])} "
            f"soft={len(summary['soft_risks'])} "
            f"target-only={len(summary['a_only'])} "
            f"sibling-only={len(summary['b_only'])})"
        )
        if summary["hard_conflicts"]:
            hard_found = True
            console.print("  [bold red]hard conflicts:[/]")
            for path in summary["hard_conflicts"]:
                console.print(f"    [red]●[/] {path}")
        if summary["soft_risks"]:
            console.print("  [bold yellow]soft risks:[/]")
            for path in summary["soft_risks"]:
                console.print(f"    [yellow]●[/] {path}")
        if summary["a_only"]:
            console.print("  [dim]changed only in target:[/]")
            for path in summary["a_only"]:
                console.print(f"    · {path}")
        if summary["b_only"]:
            console.print("  [dim]changed only in sibling:[/]")
            for path in summary["b_only"]:
                console.print(f"    · {path}")
        console.print()

    if hard_found:
        console.print(
            "[bold red]⚠ Hard conflicts detected — "
            "these sessions will collide on merge.[/]"
        )
        raise typer.Exit(code=1)
    console.print("[bold green]✓ No hard conflicts across all sessions.[/]")


@app.command("memory-prune")
def memory_prune(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("workspace"),
    keep_latest: Annotated[
        int | None,
        typer.Option("--keep-latest", min=0, help="Delete all but the newest N memories."),
    ] = None,
    before: Annotated[
        str | None,
        typer.Option("--before", help="Delete memories created before this ISO date/datetime."),
    ] = None,
    memory_id: Annotated[
        list[str] | None,
        typer.Option("--memory-id", help="Delete these exact memory IDs (repeatable)."),
    ] = None,
    min_value: Annotated[
        float | None,
        typer.Option("--min-value", min=0.0, max=1.0, help="Delete memories scoring below this value threshold."),
    ] = None,
    yes: Annotated[
        bool,
        typer.Option("--yes", help="Actually delete; without this flag only a dry-run report is shown."),
    ] = False,
) -> None:
    """Prune the task-memory stores (JSONL audit log, SQLite details, vector index).

    Time- and count-based pruning always keeps the newest few memories so prompt
    assembly still has its recent window; explicit --memory-id deletes bypass that
    protection. Defaults to a dry run — pass --yes to apply.
    """
    from tacoagent.memory import prune_task_memories

    try:
        report = prune_task_memories(
            workspace,
            keep_latest=keep_latest,
            before=before,
            memory_ids=memory_id,
            min_value=min_value,
            dry_run=not yes,
        )
    except ValueError as exc:
        console.print(f"[bold red]Invalid selector:[/] {exc}")
        raise typer.Exit(code=2) from exc
    if not report["ok"]:
        console.print(f"[bold red]Prune failed:[/] {report.get('error', '')}")
        raise typer.Exit(code=2)

    mode = "[yellow]dry run[/]" if report["dry_run"] else "[bold red]deleted[/]"
    console.print(f"Memory prune ({mode}): {len(report['deleted_ids'])} matched, {report['kept']} kept")
    for item in report["deleted_ids"]:
        console.print(f"  [red]●[/] {item}")
    if report["missing_ids"]:
        console.print(f"[yellow]Not found:[/] {', '.join(report['missing_ids'])}")
    if not report["dry_run"]:
        console.print(Pretty(report["removed"]))
    for error in report["errors"]:
        console.print(f"[yellow]warning:[/] {error}")
    if report["dry_run"] and report["deleted_ids"]:
        console.print("[dim]Re-run with --yes to delete.[/]")


@app.command("memory-score")
def memory_score(
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("workspace"),
    limit: Annotated[int, typer.Option("--limit", "-n", min=1, max=200)] = 30,
) -> None:
    """Show long-term value scores for stored memories (read-only, lowest first).

    Scores combine outcome, file relevance, richness, recency and uniqueness.
    Use the distribution to pick a --min-value threshold for memory-prune.
    """
    from tacoagent.memory import score_task_memories

    scored = score_task_memories(workspace)
    if not scored:
        console.print("[dim]No task memories stored yet.[/]")
        return
    console.print(f"[bold]Memory value scores[/] ({len(scored)} memories, lowest first)\n")
    for item in scored[:limit]:
        grade = item["grade"]
        color = {"high": "green", "medium": "yellow", "low": "red"}[grade]
        console.print(
            f"[{color}]{item['score']:.2f}[/{color}] {item['memory_id']}  "
            f"[dim]{item['created_at'][:10]}[/] {item['task'][:60]}"
        )
        dims = item["dimensions"]
        weakest = min(dims, key=lambda key: dims[key])
        console.print(
            f"      [dim]weakest: {weakest}={dims[weakest]:.2f} · "
            f"outcome={dims['outcome']:.2f} files={dims['file_relevance']:.2f} "
            f"recency={dims['recency']:.2f} uniqueness={dims['uniqueness']:.2f}[/]"
        )
    if len(scored) > limit:
        console.print(f"[dim]... and {len(scored) - limit} more (raise --limit)[/]")


@app.command("trace-show")
def trace_show(
    trace_id: Annotated[
        str | None,
        typer.Argument(help="Trace ID to inspect; omit to list stored traces."),
    ] = None,
    workspace: Annotated[Path, typer.Option("--workspace", "-w")] = Path("workspace"),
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
            node = str(event.get("node", ""))
            status = str(event.get("task_status") or event.get("status") or "")
            detail = " · ".join(part for part in (node, status) if part)
            console.print(f"[dim]{str(event.get('timestamp', ''))[11:19]}[/] [bold]{label}[/]{f' — {detail}' if detail else ''}")


def main() -> None:
    app()
