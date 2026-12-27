from __future__ import annotations

import sys
from enum import Enum
from pathlib import Path
from typing import Annotated, Any

import typer

from tacoagent import __version__
from tacoagent.cli.base import WORKSPACE_HELP, app, console
from tacoagent.cli.render import _render_events
from tacoagent.cli.workspace_view import (
    _git_branch,
    _show_model,
    _show_workspace_diff,
    _show_workspace_files,
    _undo_change,
)
from tacoagent.core.approval import ApprovalDecision, ApprovalRequest
from tacoagent.core.model import model_config_summary
from tacoagent.core.user_channel import UserChannel
from tacoagent.workflow import resume_workflow_events, stream_session_events

# Importing these modules registers their Typer commands on the shared app.
from tacoagent.cli import memory_commands as _memory_commands  # noqa: F401
from tacoagent.cli import session_commands as _session_commands  # noqa: F401
from tacoagent.cli import trace_commands as _trace_commands  # noqa: F401


class WorkflowMode(str, Enum):
    MULTI_AGENT = "multi-agent"
    SINGLE_AGENT = "single-agent"
    # Backward-compatible aliases for earlier CLI versions.
    GRAPH = "graph"
    REACT = "react"


class ApprovalMode(str, Enum):
    INLINE = "inline"
    AUTO = "auto"
    DENY = "deny"
    INTERRUPT = "interrupt"


APPROVAL_HELP = (
    "高风险命令审批策略：inline（交互式询问）、auto（直接放行）、"
    "deny（一律拒绝）、interrupt（在审批节点挂起，答复后在本进程内继续）。"
)

# A resumed run may pause again (e.g. after a re-plan); bound the round trips.
MAX_APPROVAL_ROUNDS = 5


@app.callback(invoke_without_command=True)
def _entry(
    ctx: typer.Context,
    workspace: Annotated[Path, typer.Option("--workspace", "-w", help=WORKSPACE_HELP)] = Path("."),
) -> None:
    """在没有子命令时直接进入本地代码助手会话。"""
    if ctx.invoked_subcommand is None:
        _chat_loop(
            workspace=workspace,
            user=None,
            session=None,
            max_attempts=3,
            mode=WorkflowMode.MULTI_AGENT,
            approval_mode=ApprovalMode.INLINE,
        )


def _run_and_render(
    task: str,
    workspace: Path,
    max_attempts: int,
    workflow_mode: WorkflowMode = WorkflowMode.SINGLE_AGENT,
    user_id: str | None = None,
    session_id: str | None = None,
    *,
    approval_mode: str = "inline",
    approval_handler: Any = None,
    force_workflow: bool = False,
) -> None:
    try:
        extra: dict = {}
        if user_id is not None or session_id is not None:
            extra.update({"user_id": user_id, "session_id": session_id})
        events = stream_session_events(
            task,
            session_workspace=workspace,
            workflow_mode=workflow_mode.value,
            max_attempts=max_attempts,
            approval_mode=approval_mode,
            approval_handler=approval_handler,
            force_workflow=force_workflow,
            **extra,
        )
        pending = _render_events(events)
        # "interrupt" pauses inside the graph; the same process owns the
        # in-memory checkpoint, so the answer is sent straight back to it.
        for _ in range(MAX_APPROVAL_ROUNDS):
            if pending is None:
                break
            pending = _render_events(
                resume_workflow_events(
                    workflow_mode.value,
                    workspace=workspace,
                    thread_id=str(pending.get("thread_id", "")),
                    decision=_ask_interrupt_approval(pending.get("request") or {}),
                    task=task,
                    max_attempts=max_attempts,
                )
            )
    except Exception as exc:
        console.print(f"[bold red]TacoAgent failed:[/] {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1) from exc


def _ask_interrupt_approval(request: dict[str, Any]) -> dict[str, Any]:
    """Collect the answer to a suspended approval request."""
    if not sys.stdin.isatty():
        return {
            "approved": False,
            "reason": "non-interactive session; rerun with --approval auto to allow",
        }
    approved = typer.confirm("是否放行上述命令？", default=False)
    return {
        "approved": approved,
        "reason": "approved by user" if approved else "denied by user",
    }


@app.command()
def run(
    task: Annotated[str, typer.Argument(help="交给 TacoAgent 的任务。")],
    user: Annotated[str | None, typer.Option("--user")] = None,
    session: Annotated[str | None, typer.Option("--session")] = None,
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help=WORKSPACE_HELP),
    ] = Path("."),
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
    ] = WorkflowMode.MULTI_AGENT,
    approve: Annotated[
        bool,
        typer.Option(
            "--approve",
            help="自动允许高风险命令（安装依赖、网络下载、启动服务等）。",
        ),
    ] = False,
    approval: Annotated[
        ApprovalMode,
        typer.Option("--approval", help=APPROVAL_HELP),
    ] = ApprovalMode.INLINE,
) -> None:
    """执行单个任务（默认在当前目录）。"""
    mode = ApprovalMode.AUTO if approve else approval
    _run_and_render(
        task,
        workspace,
        max_attempts,
        workflow_mode,
        user,
        session,
        approval_mode=mode.value,
        approval_handler=_confirm_approval if mode is ApprovalMode.INLINE else None,
        # `run` is already an explicit task request: skip the intent-router model
        # call and the "task was classified as chat" failure mode.
        force_workflow=True,
    )


@app.command()
def chat(
    user: Annotated[str | None, typer.Option("--user")] = None,
    session: Annotated[str | None, typer.Option("--session")] = None,
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", help=WORKSPACE_HELP),
    ] = Path("."),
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
    ] = WorkflowMode.MULTI_AGENT,
    approval: Annotated[
        ApprovalMode,
        typer.Option("--approval", help=APPROVAL_HELP),
    ] = ApprovalMode.INLINE,
) -> None:
    """在当前目录启动本地代码助手会话；/help 查看命令，/exit 退出。"""
    _chat_loop(
        workspace=workspace,
        user=user,
        session=session,
        max_attempts=max_attempts,
        mode=workflow_mode,
        approval_mode=approval,
    )


class _SessionApproval:
    """本次会话内的高风险命令审批策略。"""

    def __init__(self) -> None:
        self.auto_approve = False

    def __call__(self, request: ApprovalRequest) -> ApprovalDecision:
        if self.auto_approve:
            return ApprovalDecision(True, "auto-approved for this session")
        console.print(
            f"[yellow]⚠ 高风险命令需要确认[/]（{request.risk_reason}）: "
            f"[bold]{request.command}[/]"
        )
        console.print("[dim]已跳过。输入 /approve on 可在本会话内自动允许此类命令。[/]")
        return ApprovalDecision(False, "denied: run /approve on to allow risky commands")


def _confirm_approval(request: ApprovalRequest) -> ApprovalDecision:
    console.print(
        f"[yellow]⚠ 高风险命令[/]（{request.risk_reason}）: [bold]{request.command}[/]"
    )
    if not sys.stdin.isatty():
        return ApprovalDecision(False, "non-interactive session; pass --approve to allow")
    approved = typer.confirm("是否执行？", default=False)
    return ApprovalDecision(approved, "approved by user" if approved else "denied by user")


def _chat_loop(
    *,
    workspace: Path,
    user: str | None,
    session: str | None,
    max_attempts: int,
    mode: WorkflowMode,
    approval_mode: ApprovalMode = ApprovalMode.INLINE,
) -> None:
    workspace_path = Path(workspace).expanduser().resolve()
    approval = _SessionApproval()
    channel = UserChannel()
    channel.start_stdin_reader()
    _print_banner(workspace_path, mode)
    while True:
        if channel.pending:
            console.print(
                f"[dim]▶ {channel.pending} queued message(s) — running them in order[/]"
            )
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
            if choice in {"single-agent", "multi-agent", "react"}:
                mode = WorkflowMode(choice)
                console.print(f"[green]Switched to {mode.value} mode.[/]")
            else:
                console.print(f"[dim]Current mode: {mode.value}[/] — [red]usage: /mode single-agent|multi-agent|react[/]")
            continue
        if folded in {"/files", "/ls"}:
            _show_workspace_files(workspace_path)
            continue
        if folded == "/diff":
            _show_workspace_diff(workspace_path)
            continue
        if folded == "/undo" or folded.startswith("/undo "):
            parts = task.split(maxsplit=1)
            _undo_change(workspace_path, parts[1].strip() if len(parts) == 2 else None)
            continue
        if folded == "/model":
            _show_model()
            continue
        if folded == "/approve" or folded.startswith("/approve "):
            parts = task.split(maxsplit=1)
            choice = parts[1].strip().lower() if len(parts) == 2 else "on"
            if choice in {"on", "off"}:
                approval.auto_approve = choice == "on"
                console.print(
                    "[green]高风险命令自动放行：[/]"
                    + ("开启（本会话有效）" if approval.auto_approve else "关闭")
                )
            else:
                console.print("[red]usage: /approve on|off[/]")
            continue
        if folded in {"/clear", "/reset"}:
            from tacoagent.core.session import reset_session

            fresh = reset_session(workspace_path)
            console.print(f"[green]已开启新会话：[/] {fresh['session_id']}")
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
            _run_and_render(
                task,
                workspace_path,
                max_attempts,
                mode,
                user,
                session,
                approval_mode=approval_mode.value,
                approval_handler=approval if approval_mode is ApprovalMode.INLINE else None,
            )
        except KeyboardInterrupt:
            console.print("\n[yellow]Turn interrupted — session state saved.[/]")


def _print_banner(workspace: Path, mode: WorkflowMode) -> None:
    console.print(f"[bold yellow]🌮 TacoAgent[/] {__version__} — 本地代码助手")
    console.print(f"[dim]workspace:[/] {workspace}")
    console.print(f"[dim]mode:[/] {mode.value}")
    branch = _git_branch(workspace)
    if branch:
        console.print(f"[dim]git branch:[/] {branch}")
    summary = model_config_summary()
    if summary["configured"]:
        console.print(
            f"[dim]model:[/] {summary['model']}  [dim]endpoint:[/] {summary['base_url']}"
        )
    else:
        console.print(
            "[yellow]未配置模型密钥[/] — 在 .env 中填写 TACO_API_KEY 或 OPENAI_API_KEY。"
        )
    try:
        from tacoagent.core.session import SessionManager

        manager = SessionManager(workspace)
        console.print(
            f"[dim]session:[/] {manager.session_id} · turn {manager.session['turn_index']}"
        )
    except Exception:
        pass
    console.print(
        "[dim]直接输入任务开始。运行中继续输入会排队执行；"
        "/help 查看命令，/exit 退出。[/]"
    )


def _chat_help() -> None:
    console.print(
        "[bold]Commands[/]\n"
        "  /help            显示帮助\n"
        "  /mode <mode>     切换工作流：multi-agent（默认）| single-agent | react\n"
        "  /files           列出工作区文件\n"
        "  /diff            查看当前未提交的改动\n"
        "  /undo [id]       撤销最近一次（或指定）文件改动\n"
        "  /model           查看当前模型与接口配置\n"
        "  /approve on|off  本会话内自动放行高风险命令\n"
        "  /clear           归档当前会话并开始新会话\n"
        "  /new             创建隔离会话副本（需要 --user）\n"
        "  /exit            退出（Ctrl+D 亦可；Ctrl+C 取消当前回合）\n"
        "其他输入会作为任务交给 Agent。运行中输入的文本会排队，依次执行。\n"
        "启动参数 --approval inline|auto|deny|interrupt 控制高风险命令审批策略。"
    )


def main() -> None:
    app()
