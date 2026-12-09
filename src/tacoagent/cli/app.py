from __future__ import annotations

import subprocess
import sys
from enum import Enum
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.pretty import Pretty

from tacoagent import __version__
from tacoagent.core.approval import ApprovalDecision, ApprovalRequest
from tacoagent.core.model import model_config_summary
from tacoagent.core.user_channel import UserChannel
from tacoagent.workflow import stream_session_events


app = typer.Typer(
    name="taco",
    no_args_is_help=False,
    add_completion=False,
    help="TacoAgent — 本地代码助手。默认在当前目录里对话式读写代码。",
)
console = Console()


WORKSPACE_HELP = "代码工作区目录，默认为当前目录。"
SPINNER_NODES = {
    "single_agent_planner",
    "actor",
    "verifier",
    "multi_agent_supervisor",
    "react",
    "chat_responder",
}


class WorkflowMode(str, Enum):
    MULTI_AGENT = "multi-agent"
    SINGLE_AGENT = "single-agent"
    # Backward-compatible aliases for earlier CLI versions.
    GRAPH = "graph"
    REACT = "react"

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
            **extra,
        )
        _render_events(events)
    except Exception as exc:
        console.print(f"[bold red]TacoAgent failed:[/] {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1) from exc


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


def _render_events(events: Any) -> None:
    """Render the event stream, printing model text live as it arrives."""
    active_node: str | None = None
    streamed = ""
    last_stream = {"node": "", "text": ""}
    for event in events:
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
    elif event_type == "workflow_error":
        console.print(f"[bold red]Workflow error:[/] {_compact(event.get('error', ''), 600)}")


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
) -> None:
    """执行单个任务（默认在当前目录）。"""
    _run_and_render(
        task,
        workspace,
        max_attempts,
        workflow_mode,
        user,
        session,
        approval_mode="inline",
        approval_handler=_auto_approval if approve else _confirm_approval,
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
) -> None:
    """在当前目录启动本地代码助手会话；/help 查看命令，/exit 退出。"""
    _chat_loop(
        workspace=workspace,
        user=user,
        session=session,
        max_attempts=max_attempts,
        mode=workflow_mode,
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


def _auto_approval(_request: ApprovalRequest) -> ApprovalDecision:
    return ApprovalDecision(True, "approved by --approve")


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
                approval_mode="inline",
                approval_handler=approval,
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
        "其他输入会作为任务交给 Agent。运行中输入的文本会排队，依次执行。"
    )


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


def main() -> None:
    app()
