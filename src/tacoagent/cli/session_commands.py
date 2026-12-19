"""Session lifecycle, rollback and merge-diagnostics commands."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.pretty import Pretty

from tacoagent import __version__
from tacoagent.cli.base import WORKSPACE_HELP, app, console


@app.command("session-new")
def session_new(
    user: Annotated[str, typer.Option("--user")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help=WORKSPACE_HELP)] = Path("."),
) -> None:
    """Create an isolated session copy for a local user identity."""
    from tacoagent.core.session_space import SessionSpace
    session_id, path = SessionSpace(workspace, user).create()
    console.print(f"Session: {session_id}\nWorkspace: {path}")


@app.command("session-list")
def session_list(
    user: Annotated[str, typer.Option("--user")],
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help=WORKSPACE_HELP)] = Path("."),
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
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help=WORKSPACE_HELP)] = Path("."),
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
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help=WORKSPACE_HELP)] = Path("."),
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
