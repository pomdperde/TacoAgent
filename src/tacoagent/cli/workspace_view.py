"""Workspace inspection helpers used by the interactive chat commands."""
from __future__ import annotations

import subprocess
from pathlib import Path

from tacoagent.cli.base import console
from tacoagent.core.model import model_config_summary


def _git_run(workspace: Path, *args: str, timeout: float = 20.0):
    try:
        return subprocess.run(
            ["git", "-C", str(workspace), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _git_branch(workspace: Path) -> str:
    result = _git_run(workspace, "rev-parse", "--abbrev-ref", "HEAD")
    if result is None or result.returncode != 0:
        return ""
    name = result.stdout.strip()
    return "" if not name or name == "HEAD" else name


def _show_workspace_files(workspace: Path) -> None:
    from tacoagent.core.workspace import WorkspaceSandbox

    files = WorkspaceSandbox(workspace).files(limit=80)
    if not files:
        console.print("[dim]工作区没有可列出的文件。[/]")
        return
    console.print("\n".join(files))
    console.print("[dim]（最多显示 80 个文件）[/]")


def _show_workspace_diff(workspace: Path) -> None:
    stat = _git_run(workspace, "diff", "--stat")
    if stat is None:
        console.print("[yellow]git 不可用，无法显示差异。[/]")
        return
    if stat.returncode != 0:
        console.print("[dim]当前目录不是 git 仓库，无法显示差异。[/]")
        return
    if not stat.stdout.strip():
        console.print("[dim]没有未提交的改动。[/]")
        return
    console.print(stat.stdout.rstrip())
    diff = _git_run(workspace, "diff", "--unified=3")
    if diff is None or diff.returncode != 0 or not diff.stdout.strip():
        return
    lines = diff.stdout.splitlines()
    limit = 300
    for line in lines[:limit]:
        if line.startswith(("+++", "---")):
            style = "bold"
        elif line.startswith("+"):
            style = "green"
        elif line.startswith("-"):
            style = "red"
        elif line.startswith("@@"):
            style = "cyan"
        else:
            style = "dim"
        console.print(line, style=style)
    if len(lines) > limit:
        console.print(
            f"[dim]... 省略 {len(lines) - limit} 行（运行 git diff 查看完整内容）[/]"
        )


def _undo_change(workspace: Path, target: str | None) -> None:
    from tacoagent.core.file_journal import FileJournal

    try:
        journal = FileJournal(workspace)
        entries = [item for item in journal.entries() if item.get("status") == "applied"]
    except (OSError, ValueError) as exc:
        console.print(f"[red]无法读取改动记录：{exc}[/]")
        return
    if target:
        matches = [item for item in entries if str(item.get("id", "")).startswith(target)]
        if len(matches) != 1:
            console.print(f"[red]未找到唯一的改动：{target}[/]")
            return
        entry = matches[0]
    elif entries:
        entry = entries[-1]
    else:
        console.print("[dim]没有可撤销的改动。[/]")
        return
    result = journal.rollback(entry["id"])
    if result.get("ok"):
        console.print(
            f"[green]✓ 已撤销[/] {result.get('path', entry.get('path', ''))} "
            f"[dim]({result.get('status')})[/]"
        )
    else:
        console.print(f"[red]撤销失败：[/] {result.get('error', result)}")


def _show_model() -> None:
    summary = model_config_summary()
    console.print(f"[bold]model[/]     {summary['model']}")
    console.print(f"[bold]endpoint[/]  {summary['base_url']}")
    if summary["configured"]:
        console.print(f"[bold]api key[/]   已通过 {summary['api_key_env']} 配置")
    else:
        console.print("[yellow]未配置密钥：在 .env 中设置 TACO_API_KEY 或 OPENAI_API_KEY。[/]")
