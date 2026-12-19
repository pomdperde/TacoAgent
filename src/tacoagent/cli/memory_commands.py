"""Long-term memory pruning and scoring commands."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.pretty import Pretty

from tacoagent.cli.base import WORKSPACE_HELP, app, console


@app.command("memory-prune")
def memory_prune(
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help=WORKSPACE_HELP)] = Path("."),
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
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help=WORKSPACE_HELP)] = Path("."),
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
