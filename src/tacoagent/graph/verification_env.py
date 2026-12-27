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
import atexit
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout, as_completed
from time import monotonic
from typing import Any

from tacoagent.core.runtime import require_runtime
from tacoagent.graph.node_utils import build_tools, invoke_tool, stream_writer
from tacoagent.graph.patch_status import inspect_workspace_patch
from tacoagent.graph.state import TacoGraphState
from tacoagent.graph.verification_plan import reused_results, select_retry_commands

# Independent verification commands (per-file tests, linters) can run together;
# four workers keep the machine responsive while still hiding most of the wait.
PARALLEL_VERIFICATION_COMMANDS = 4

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


def _timeout_result(command: str) -> dict[str, Any]:
    return {
        "command": command,
        "ok": False,
        "status": "timed_out",
        "category": "command_timeout",
        "exit_code": None,
        "stdout": "",
        "stderr": "Verification deadline was reached before the command completed",
    }


def _run_one_verification(
    command_tool: Any, command: str, *, deadline: float
) -> dict[str, Any]:
    """Run one command with its own timeout inside the shared deadline."""
    remaining = max(0, int(deadline - monotonic()))
    if remaining <= 0:
        return _timeout_result(command)
    raw = invoke_tool(
        command_tool,
        {"command": command, "timeout_seconds": min(60, remaining)},
    )
    item = raw if isinstance(raw, dict) else {}
    status, category = classify_verification(item)
    return {
        "command": command,
        "ok": bool(item.get("ok", False)),
        "status": status,
        "category": category,
        "exit_code": item.get("exit_code"),
        "stdout": str(item.get("stdout", "")),
        "stderr": str(item.get("stderr", item.get("error", ""))),
    }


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
    # A retry re-runs only what can still change the verdict; the final allowed
    # round re-runs everything so acceptance never rests on recycled evidence.
    # Incremental mode is limited to runs with target tests: there the verdict is
    # ground-truth driven, while interactive reviews still see every command rerun.
    attempts = int(state.get("attempts", 0))
    max_attempts = int(state.get("max_attempts", 3) or 3)
    if attempts > 0 and required:
        commands, skipped = select_retry_commands(
            commands,
            required=required,
            previous_results=list(state.get("verification_results", [])),
            final_round=attempts + 1 >= max_attempts,
        )
        if skipped:
            results.extend(reused_results(
                list(state.get("verification_results", [])), skipped
            ))
            stream_writer()({
                "type": "verification_skipped",
                "node": "verifier",
                "attempt": attempts,
                "commands": skipped,
                "reason": "passed in the previous round; the final round re-runs everything",
            })
        if not commands:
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
    if command_tool is None:
        results.extend({
            "command": command,
            "ok": False,
            "status": "failed",
            "category": "command_failed",
            "exit_code": None,
            "stdout": "",
            "stderr": "Unknown tool",
        } for command in commands)
        return results
    if len(commands) == 1:
        results.append(_run_one_verification(command_tool, commands[0], deadline=deadline))
        return results

    # The commands are independent, so run them concurrently instead of paying
    # their timeouts one after another. Results are re-ordered to command order
    # so the verifier prompt stays deterministic.
    completed: dict[str, dict[str, Any]] = {}
    pool = ThreadPoolExecutor(max_workers=min(PARALLEL_VERIFICATION_COMMANDS, len(commands)))
    try:
        futures = {
            pool.submit(_run_one_verification, command_tool, command, deadline=deadline): command
            for command in commands
        }
        for future in as_completed(futures, timeout=max(1, remaining)):
            command = futures[future]
            try:
                completed[command] = future.result()
            except Exception as exc:  # noqa: BLE001 - a broken command must not stop the others
                completed[command] = {
                    **_timeout_result(command),
                    "status": "blocked",
                    "category": "environment_unavailable",
                    "stderr": f"{type(exc).__name__}: {exc}",
                }
    except FutureTimeout:
        pass
    finally:
        pool.shutdown(wait=False)
    for command in commands:
        results.append(completed.get(command) or _timeout_result(command))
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
        _sync_workspace_changes(container, changed, workspace)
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


def _sync_workspace_changes(container: str, changed: list[str], workspace: Any) -> None:
    """Copy only the files the agent actually changed into the container."""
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


class DockerCommandRunner:
    """Reuse one official SWE-bench container for the actor's shell commands.

    The official image already ships an editable install of the repository, so
    syncing the changed files is enough — no rebuild or reinstall per command.
    """

    def __init__(self, image: str, workspace: Any) -> None:
        self.image = image
        self.workspace = workspace.resolve()
        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", self.workspace.name)[:48]
        self.container = f"taco-actor-{slug}-{uuid.uuid4().hex[:8]}"
        self._started = False
        self._closed = False

    @classmethod
    def from_state(cls, state: TacoGraphState) -> "DockerCommandRunner | None":
        image = str(state.get("verification_docker_image", "")).strip()
        if not image:
            return None
        return cls(image, require_runtime(state).workspace)

    def start(self) -> None:
        if self._started or self._closed:
            return
        created = subprocess.run(
            ["docker", "create", "--name", self.container, "--workdir", "/testbed",
             self.image, "sleep", "infinity"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        )
        if created.returncode:
            raise OSError(created.stderr or created.stdout or "docker create failed")
        subprocess.run(["docker", "start", self.container], check=True, capture_output=True, timeout=60)
        self._started = True
        # 进程异常退出时也回收容器，避免评测机积累垃圾容器。
        atexit.register(self.close)

    def run(self, command: str, *, timeout: int = 60) -> dict[str, Any]:
        command = str(command or "").strip()
        if not command:
            return {"ok": False, "status": "failed", "category": "command_failed",
                    "command": command, "stdout": "", "stderr": "empty command", "exit_code": None}
        try:
            self.start()
            changed = inspect_workspace_patch(self.workspace).get("changed_files", [])
            _sync_workspace_changes(self.container, changed, self.workspace)
            script = (
                "source /opt/miniconda3/bin/activate && conda activate testbed && "
                f"cd /testbed && {command}"
            )
            completed = subprocess.run(
                ["docker", "exec", self.container, "bash", "-lc", script],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
            )
            raw = {"ok": completed.returncode == 0, "exit_code": completed.returncode,
                   "stdout": completed.stdout, "stderr": completed.stderr, "timed_out": False}
        except subprocess.TimeoutExpired as exc:
            raw = {"ok": False, "exit_code": None, "stdout": exc.stdout or "",
                   "stderr": exc.stderr or "", "timed_out": True}
        except (OSError, subprocess.SubprocessError) as exc:
            raw = {"ok": False, "exit_code": None, "stdout": "", "stderr": str(exc), "timed_out": False}
        status, category = classify_verification(raw)
        return {
            "command": command,
            "environment": "swebench-docker",
            "docker_image": self.image,
            "ok": bool(raw["ok"]),
            "status": status,
            "category": category,
            "exit_code": raw["exit_code"],
            "stdout": str(raw["stdout"]),
            "stderr": str(raw["stderr"]),
            "timed_out": bool(raw["timed_out"]),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._started:
            return
        try:
            subprocess.run(["docker", "rm", "-f", self.container], capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            pass
