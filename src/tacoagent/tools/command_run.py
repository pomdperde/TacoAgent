from __future__ import annotations

import os
import re
import signal
import subprocess
from dataclasses import dataclass
from typing import Any, Callable

from tacoagent.core.approval import (
    ApprovalDecision,
    ApprovalRequest,
    classify_command_risk,
    normalize_approval_mode,
    normalize_command,
)
from tacoagent.core.container_sandbox import ContainerSandbox
from tacoagent.core.posix_cgroup import PosixCgroup
from tacoagent.core.windows_job import WindowsJob
from tacoagent.core.workspace import WorkspaceSandbox

_MAX_COMMAND_CHARS = 8_000
_MAX_OUTPUT_CHARS = 100_000
_SECRET_ENV_PATTERN = re.compile(
    r"(?:API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL"
    r"|PRIVATE_?KEY|ACCESS_?KEY|AUTH_TOKEN|COOKIE"
    r"|SSH_AUTH_SOCK|GIT_ASKPASS)",
    re.IGNORECASE,
)
_SANDBOX_MODES = frozenset({"auto", "local", "container"})


@dataclass(slots=True)
class CommandRunTool:
    """Run a command with a fixed workspace cwd and bounded execution time.

    ``sandbox_mode`` selects where commands execute:

    * ``container`` — require the hardened Docker sandbox; fail if unavailable.
    * ``local``     — run on the host with the in-process hardening only.
    * ``auto``      — use the container when ``TACO_SANDBOX_IMAGE`` is set and
      Docker is reachable, otherwise fall back to the local runner.

The local runner additionally confines each command with the platform
mechanism when available: a Windows job object
(:mod:`tacoagent.core.windows_job`) or a cgroup v2 leaf
(:mod:`tacoagent.core.posix_cgroup`). Both bound memory and process count and
guarantee the whole process tree dies with the handle.
    """

    workspace: WorkspaceSandbox
    approval_mode: str = "inline"
    approval_handler: Callable[[ApprovalRequest], ApprovalDecision | bool] | None = None
    approved_commands: frozenset[str] | None = None
    name: str = "command_run"
    description: str = "Run a shell command from the workspace with timeout control."
    sandbox_mode: str | None = None
    sandbox_image: str | None = None
    container: ContainerSandbox | None = None

    def __post_init__(self) -> None:
        if self.approved_commands is not None:
            self.approved_commands = frozenset(
                normalize_command(command)
                for command in self.approved_commands
                if str(command).strip()
            )

    def invoke(self, **kwargs: Any) -> dict[str, object]:
        command = str(kwargs.get("command", "")).strip()
        if not command:
            raise ValueError("command must not be empty")
        if "\x00" in command:
            raise ValueError("command must not contain null bytes")
        if len(command) > _MAX_COMMAND_CHARS:
            raise ValueError(
                f"command must not exceed {_MAX_COMMAND_CHARS} characters"
            )
        try:
            timeout_seconds = float(kwargs.get("timeout_seconds", 30))
        except (TypeError, ValueError) as exc:
            raise ValueError("timeout_seconds must be a number") from exc
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        if timeout_seconds > 300:
            raise ValueError("timeout_seconds must not exceed 300 seconds")

        risk_reason = classify_command_risk(command)
        approval_request = None
        if risk_reason:
            approval_request = ApprovalRequest.create(command, risk_reason)
            mode = normalize_approval_mode(self.approval_mode)
            if mode == "deny":
                return _approval_denied(approval_request, "approval mode is deny")
            if mode == "interrupt":
                # The graph approval node decided before the actor ran and
                # published the exact plan commands it approved. Never fall back
                # to an inline handler here: an uncovered runtime command is
                # denied instead of being silently auto-approved.
                if not self.approved_commands:
                    return _approval_denied(
                        approval_request,
                        "interrupt approval has no approved command scope; "
                        "refusing to run a risky command",
                    )
                if normalize_command(command) not in self.approved_commands:
                    return _approval_denied(
                        approval_request,
                        "command is not covered by the approved plan; "
                        "add it to the plan or rerun with --approval auto",
                    )
            if mode == "inline":
                if self.approval_handler is None:
                    return _approval_denied(
                        approval_request, "no inline approval handler configured"
                    )
                try:
                    raw_decision = self.approval_handler(approval_request)
                    decision = (
                        raw_decision
                        if isinstance(raw_decision, ApprovalDecision)
                        else ApprovalDecision(bool(raw_decision))
                    )
                except Exception as exc:
                    return _approval_denied(
                        approval_request,
                        f"approval handler failed: {type(exc).__name__}: {exc}",
                    )
                if not decision.approved:
                    return _approval_denied(
                        approval_request, decision.reason or "approval denied"
                    )

        backend, label = self._select_backend()
        if label == "unavailable":
            reason = (
                "Container sandbox is unavailable: set TACO_SANDBOX_IMAGE and "
                "make sure the Docker daemon is running"
            )
            result: dict[str, object] = {
                "ok": False,
                "command": command,
                "cwd": str(self.workspace.root),
                "exit_code": None,
                "stdout": "",
                "stderr": reason,
                "timed_out": False,
                "timeout_seconds": timeout_seconds,
                "stdout_truncated": False,
                "stderr_truncated": False,
                "sandbox": "unavailable",
                "error": reason,
            }
        elif backend is not None:
            result = backend.run(command, timeout_seconds)
        else:
            result = self._run_local(command, timeout_seconds)
            isolation = str(result.pop("isolation", ""))
            result["sandbox"] = f"{label}_{isolation}" if isolation else label

        if approval_request is not None:
            result.update(_approval_metadata(approval_request))
        return result

    def _mode(self) -> str:
        raw = (
            self.sandbox_mode
            if self.sandbox_mode is not None
            else os.environ.get("TACO_SANDBOX_MODE", "auto")
        )
        mode = str(raw or "").strip().lower()
        return mode if mode in _SANDBOX_MODES else "auto"

    def _image(self) -> str:
        if self.sandbox_image is not None:
            return self.sandbox_image.strip()
        return os.environ.get("TACO_SANDBOX_IMAGE", "").strip()

    def _container_backend(self) -> ContainerSandbox | None:
        if self.container is not None:
            return self.container if self.container.available() else None
        image = self._image()
        if not image:
            return None
        try:
            pids_limit = int(os.environ.get("TACO_SANDBOX_PIDS", "256"))
        except ValueError:
            pids_limit = 256
        runner = ContainerSandbox(
            workspace=self.workspace.root,
            image=image,
            network=os.environ.get("TACO_SANDBOX_NETWORK", "none").strip() or "none",
            memory=os.environ.get("TACO_SANDBOX_MEMORY", "1g").strip() or "1g",
            cpus=os.environ.get("TACO_SANDBOX_CPUS", "1.0").strip() or "1.0",
            pids_limit=max(1, pids_limit),
            user=os.environ.get("TACO_SANDBOX_USER", "65534:65534").strip()
            or "65534:65534",
        )
        self.container = runner
        return runner if runner.available() else None

    def _select_backend(self) -> tuple[ContainerSandbox | None, str]:
        mode = self._mode()
        if mode == "local":
            return None, "local"
        runner = self._container_backend()
        if runner is not None:
            return runner, "container"
        if mode == "container":
            return None, "unavailable"
        return None, "local_fallback"

    def _run_local(self, command: str, timeout_seconds: float) -> dict[str, object]:
        env = _sandboxed_env()
        popen_kwargs: dict[str, object] = {
            "shell": True,
            "cwd": self.workspace.root,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "env": env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        guardian, isolation = _local_guardian()
        guarded = bool(guardian is not None and guardian.open())
        process = subprocess.Popen(command, **popen_kwargs)
        if guarded and not guardian.assign(process.pid):
            # The command already exited or the handle is refused; degrade to
            # the kill-based path instead of claiming isolation.
            guardian.close()
            guarded = False
        try:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            if guarded:
                guardian.close()
            else:
                _terminate_process_tree(process)
            try:
                stdout, stderr = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                stdout = _timeout_text(exc.stdout)
                stderr = _timeout_text(exc.stderr)
                process.kill()
                try:
                    process.wait(timeout=5)
                except Exception:
                    pass
            stdout_text, stdout_truncated = _clip_output(_timeout_text(stdout))
            stderr_text, stderr_truncated = _clip_output(_timeout_text(stderr))
            return {
                "ok": False,
                "command": command,
                "cwd": str(self.workspace.root),
                "exit_code": None,
                "stdout": stdout_text,
                "stderr": stderr_text,
                "timed_out": True,
                "timeout_seconds": timeout_seconds,
                "stdout_truncated": stdout_truncated,
                "stderr_truncated": stderr_truncated,
                "isolation": isolation if guarded else "",
                "error": f"Command timed out after {timeout_seconds:g} seconds",
            }
        finally:
            if guardian is not None:
                guardian.close()

        stdout_text, stdout_truncated = _clip_output(stdout or "")
        stderr_text, stderr_truncated = _clip_output(stderr or "")
        return {
            "ok": process.returncode == 0,
            "command": command,
            "cwd": str(self.workspace.root),
            "exit_code": process.returncode,
            "stdout": stdout_text,
            "stderr": stderr_text,
            "timed_out": False,
            "timeout_seconds": timeout_seconds,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
            "isolation": isolation if guarded else "",
        }


def _local_guardian() -> tuple[Any, str]:
    """Return the platform isolation wrapper for local execution and its label."""
    if os.name == "nt":
        return WindowsJob.from_env(), "job"
    return PosixCgroup.from_env(), "cgroup"


def _timeout_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _sandboxed_env() -> dict[str, str]:
    """Copy the environment minus variables that look like credentials."""
    env = {
        name: value
        for name, value in os.environ.items()
        if not _SECRET_ENV_PATTERN.search(name)
    }
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def _clip_output(text: str) -> tuple[str, bool]:
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text, False
    return text[:_MAX_OUTPUT_CHARS] + "\n...[output truncated]...", True


def _terminate_process_tree(process: subprocess.Popen) -> None:
    """Kill the shell and its children so a timeout cannot leak processes."""
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                timeout=10,
            )
        else:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass


def _approval_denied(request: ApprovalRequest, reason: str) -> dict[str, object]:
    return {
        "ok": False,
        "command": request.command,
        "exit_code": None,
        "stdout": "",
        "stderr": reason,
        "timed_out": False,
        "requires_approval": True,
        "approval_id": request.id,
        "risk_reason": request.risk_reason,
        "approval_denied": True,
        "error": reason,
    }


def _approval_metadata(request: ApprovalRequest) -> dict[str, object]:
    return {
        "requires_approval": True,
        "approval_id": request.id,
        "risk_reason": request.risk_reason,
    }
