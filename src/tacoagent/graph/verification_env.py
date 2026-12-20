"""One place for executing verification commands.

Verification may run in the local workspace or inside an official SWE-bench
container. Both paths share result classification, so the verifier only
decides *which* environment applies.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import uuid
from time import monotonic
from typing import Any

from tacoagent.core.runtime import require_runtime
from tacoagent.graph.node_utils import build_tools, invoke_tool
from tacoagent.graph.patch_status import inspect_workspace_patch
from tacoagent.graph.state import TacoGraphState

BLOCKED_PATTERNS = re.compile(
    r"ModuleNotFoundError|No module named|without building the extension|"
    r"broken or not installed|command not found|is not recognized as an internal",
    re.IGNORECASE,
)


def classify_verification(item: dict[str, Any]) -> tuple[str, str]:
    """Map raw command output to ``(status, category)``."""
    if item.get("timed_out"):
        return "timed_out", "command_timeout"
    if item.get("ok"):
        return "passed", "command_passed"
    detail = f"{item.get('stderr', '')}\n{item.get('stdout', '')}"
    if BLOCKED_PATTERNS.search(detail):
        return "blocked", "environment_unavailable"
    return "failed", "command_failed"


def run_verification_commands(
    state: TacoGraphState, *, deadline: float
) -> list[dict[str, Any]]:
    """Reuse Actor evidence and execute only commands it did not already run."""
    actor_results = list(state.get("actor_verification_results", []))
    completed_commands = {
        str(item.get("command", "")).strip()
        for item in actor_results
        if str(item.get("command", "")).strip()
    }
    required = [
        str(command).strip()
        for command in state.get("target_test_commands", [])
        if str(command).strip()
    ]
    # 目标测试（FAIL_TO_PASS）优先执行，其余命令按 planner 建议补充。
    commands = list(dict.fromkeys(
        [command for command in required if command not in completed_commands]
        + [
            str(command).strip()
            for command in state.get("verification_commands", [])
            if str(command).strip() and str(command).strip() not in completed_commands
        ]
    ))
    results = actor_results
    remaining = max(0, int(deadline - monotonic()))
    if not commands or remaining <= 0:
        return results
    docker_image = str(state.get("verification_docker_image", "")).strip()
    if docker_image:
        results.append(run_docker_commands(
            docker_image,
            require_runtime(state).workspace,
            commands,
            timeout=max(1, remaining),
        ))
        return results
    command_tool = next((tool for tool in build_tools(state) if tool.name == "command_run"), None)
    for command in commands:
        remaining = max(0, int(deadline - monotonic()))
        if remaining <= 0:
            break
        raw = invoke_tool(
            command_tool,
            {"command": command, "timeout_seconds": min(60, remaining)},
        )
        item = raw if isinstance(raw, dict) else {}
        status, category = classify_verification(item)
        results.append({
            "command": command,
            "ok": bool(item.get("ok", False)),
            "status": status,
            "category": category,
            "exit_code": item.get("exit_code"),
            "stdout": str(item.get("stdout", "")),
            "stderr": str(item.get("stderr", item.get("error", ""))),
        })
    return results


def run_docker_commands(
    image: str, workspace: Any, commands: list[str], *, timeout: int
) -> dict[str, Any]:
    """Verify the current checkout inside its official SWE-bench image."""
    workspace = workspace.resolve()
    workspace_slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", workspace.name)[:48]
    container = f"taco-verifier-{workspace_slug}-{uuid.uuid4().hex[:8]}"
    command_text = " && ".join(f"({command})" for command in commands)
    script = (
        "source /opt/miniconda3/bin/activate && conda activate testbed && "
        "cd /testbed && python -m pip install 'setuptools<70' 'Cython<3' extension-helpers && "
        "python -m pip install -e . --no-build-isolation && "
        f"{command_text}"
    )
    try:
        created = subprocess.run(
            ["docker", "create", "--name", container, "--workdir", "/testbed", image, "sleep", "infinity"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
        if created.returncode:
            raise OSError(created.stderr or created.stdout or "docker create failed")
        subprocess.run(["docker", "start", container], check=True, capture_output=True, timeout=30)
        changed = inspect_workspace_patch(workspace).get("changed_files", [])
        for relative in changed:
            source = workspace / relative
            destination = f"/testbed/{relative}"
            if source.is_file():
                parent = str(relative).replace("\\", "/").rsplit("/", 1)[0] if "/" in str(relative).replace("\\", "/") else "."
                subprocess.run(
                    ["docker", "exec", container, "mkdir", "-p", f"/testbed/{parent}"],
                    check=True, capture_output=True, timeout=30,
                )
                subprocess.run(
                    ["docker", "cp", str(source), f"{container}:{destination}"],
                    check=True, capture_output=True, timeout=30,
                )
            else:
                subprocess.run(
                    ["docker", "exec", container, "bash", "-lc", f"rm -f {shlex.quote(destination)}"],
                    check=True, capture_output=True, timeout=30,
                )
        completed = subprocess.run(
            ["docker", "exec", container, "bash", "-lc", script],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout,
        )
        raw = {
            "ok": completed.returncode == 0,
            "exit_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        raw = {
            "ok": False, "exit_code": None,
            "stdout": exc.stdout or "", "stderr": exc.stderr or "",
            "timed_out": True,
        }
    except OSError as exc:
        raw = {"ok": False, "exit_code": None, "stdout": "", "stderr": str(exc), "timed_out": False}
    except subprocess.CalledProcessError as exc:
        raw = {"ok": False, "exit_code": exc.returncode, "stdout": exc.stdout or "", "stderr": exc.stderr or "", "timed_out": False}
    finally:
        try:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            pass
    status, category = classify_verification(raw)
    return {
        "command": command_text,
        "environment": "swebench-docker",
        "docker_image": image,
        "ok": bool(raw["ok"]),
        "status": status,
        "category": category,
        "exit_code": raw["exit_code"],
        "stdout": str(raw["stdout"]),
        "stderr": str(raw["stderr"]),
    }
