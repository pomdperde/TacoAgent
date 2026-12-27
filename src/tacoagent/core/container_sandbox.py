from __future__ import annotations

import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path

_MAX_OUTPUT_CHARS = 100_000


@dataclass(slots=True)
class ContainerSandbox:
    """Run each command in a disposable, deny-by-default Docker container.

    The container gets no host environment variables, no Docker socket, no
    extra capabilities and no network by default. Only the workspace is
    mounted, and the root filesystem stays read-only.
    """

    workspace: Path
    image: str
    network: str = "none"
    memory: str = "1g"
    cpus: str = "1.0"
    pids_limit: int = 256
    tmpfs_size: str = "64m"
    user: str = "65534:65534"
    docker: str = "docker"
    _available: bool | None = field(default=None, init=False, repr=False)

    def available(self) -> bool:
        """Whether a usable Docker daemon is reachable (result is cached)."""
        if self._available is not None:
            return self._available
        if shutil.which(self.docker) is None:
            self._available = False
            return False
        try:
            completed = subprocess.run(
                [self.docker, "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
            )
            self._available = completed.returncode == 0
        except (OSError, subprocess.SubprocessError):
            self._available = False
        return self._available

    def build_run_args(self, name: str, command: str) -> list[str]:
        """Build the hardened ``docker run`` argument vector."""
        return [
            self.docker,
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            self.network,
            "--read-only",
            "--tmpfs",
            f"/tmp:rw,size={self.tmpfs_size}",
            "--tmpfs",
            "/run:rw,size=8m",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            str(self.pids_limit),
            "--memory",
            self.memory,
            "--cpus",
            self.cpus,
            "--user",
            self.user,
            "-e",
            "HOME=/tmp",
            "-w",
            "/workspace",
            "-v",
            f"{self.workspace}:/workspace",
            self.image,
            "sh",
            "-lc",
            command,
        ]

    def run(self, command: str, timeout_seconds: float) -> dict[str, object]:
        name = f"taco-cmd-{uuid.uuid4().hex[:12]}"
        args = self.build_run_args(name, command)
        try:
            completed = subprocess.run(
                args,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            self._force_remove(name)
            stdout, stdout_truncated = _clip(_text(exc.stdout))
            stderr, stderr_truncated = _clip(_text(exc.stderr))
            return {
                "ok": False,
                "command": command,
                "cwd": "/workspace",
                "exit_code": None,
                "stdout": stdout,
                "stderr": stderr,
                "timed_out": True,
                "timeout_seconds": timeout_seconds,
                "stdout_truncated": stdout_truncated,
                "stderr_truncated": stderr_truncated,
                "sandbox": "container",
                "error": f"Command timed out after {timeout_seconds:g} seconds",
            }
        except (OSError, subprocess.SubprocessError) as exc:
            self._force_remove(name)
            return {
                "ok": False,
                "command": command,
                "cwd": "/workspace",
                "exit_code": None,
                "stdout": "",
                "stderr": str(exc),
                "timed_out": False,
                "timeout_seconds": timeout_seconds,
                "stdout_truncated": False,
                "stderr_truncated": False,
                "sandbox": "container",
                "error": f"Container sandbox failed: {type(exc).__name__}: {exc}",
            }

        stdout, stdout_truncated = _clip(completed.stdout or "")
        stderr, stderr_truncated = _clip(completed.stderr or "")
        return {
            "ok": completed.returncode == 0,
            "command": command,
            "cwd": "/workspace",
            "exit_code": completed.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "timed_out": False,
            "timeout_seconds": timeout_seconds,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
            "sandbox": "container",
        }

    def _force_remove(self, name: str) -> None:
        try:
            subprocess.run(
                [self.docker, "rm", "-f", name],
                capture_output=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            pass


def _text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _clip(text: str) -> tuple[str, bool]:
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text, False
    return text[:_MAX_OUTPUT_CHARS] + "\n...[output truncated]...", True
