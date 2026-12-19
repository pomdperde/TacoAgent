"""Shared Typer application, console and option help for CLI modules."""
from __future__ import annotations

import typer
from rich.console import Console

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
