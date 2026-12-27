"""POSIX cgroup v2 limits for commands executed on the host.

This is the Linux counterpart of :mod:`tacoagent.core.windows_job`: each local
command gets its own leaf cgroup with a memory cap and a task cap, and the
whole group is killed on close, so a timed-out command cannot leave processes
behind.

cgroup v2 files are writable only from inside a delegated subtree, so this
layer activates when one of these holds:

* the process runs as root;
* the parent cgroup is delegated to the user (``Delegate=yes``);
* ``TACO_SANDBOX_CGROUP_ROOT`` points at a writable cgroup v2 directory.

Otherwise :meth:`PosixCgroup.supported` returns ``False`` and the local backend
keeps its previous behaviour. There is no equivalent on macOS.

Environment knobs: ``TACO_SANDBOX_CGROUP`` (``0`` disables),
``TACO_SANDBOX_CGROUP_ROOT``, plus ``TACO_SANDBOX_MEMORY_MB`` and
``TACO_SANDBOX_MAX_PROCS``.
"""
from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path
from uuid import uuid4

_DEFAULT_CGROUP_ROOT = "/sys/fs/cgroup"
_CONTROLLERS_FILE = "cgroup.controllers"
_GROUP_NAME = "tacoagent"
_DISABLED_VALUES = frozenset({"0", "false", "no", "off"})


def _env_enabled(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in _DISABLED_VALUES


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


class PosixCgroup:
    """One leaf cgroup v2 per command, released (and killed) on close."""

    _probe: bool | None = None

    def __init__(
        self,
        *,
        memory_mb: int = 2048,
        max_processes: int = 64,
        root: str | Path | None = None,
    ) -> None:
        self.memory_mb = max(0, int(memory_mb))
        self.max_processes = max(0, int(max_processes))
        self.root = Path(root) if root else Path(
            os.environ.get("TACO_SANDBOX_CGROUP_ROOT", _DEFAULT_CGROUP_ROOT)
        )
        self._path: Path | None = None

    @classmethod
    def supported(cls) -> bool:
        if not sys.platform.startswith("linux"):
            return False
        if cls._probe is None:
            cls._probe = cls._probe_support()
        return cls._probe

    @classmethod
    def _probe_support(cls) -> bool:
        base = Path(os.environ.get("TACO_SANDBOX_CGROUP_ROOT", _DEFAULT_CGROUP_ROOT))
        if not (base / _CONTROLLERS_FILE).is_file():
            return False
        group = base / _GROUP_NAME
        try:
            group.mkdir(exist_ok=True)
            probe = group / f"probe-{os.getpid()}"
            probe.mkdir()
            probe.rmdir()
        except OSError:
            return False
        return True

    @classmethod
    def from_env(cls) -> "PosixCgroup | None":
        """Build a cgroup from environment settings, or ``None`` to stay unmanaged."""
        if not _env_enabled("TACO_SANDBOX_CGROUP") or not cls.supported():
            return None
        return cls(
            memory_mb=_env_int("TACO_SANDBOX_MEMORY_MB", 2048),
            max_processes=_env_int("TACO_SANDBOX_MAX_PROCS", 64),
        )

    @property
    def active(self) -> bool:
        return self._path is not None

    @property
    def path(self) -> Path | None:
        """Leaf cgroup directory while open; useful for audit output."""
        return self._path

    def open(self) -> bool:
        if not self.supported():
            return False
        if self._path is not None:
            return True
        group = self.root / _GROUP_NAME / f"cmd-{uuid4().hex[:12]}"
        try:
            group.mkdir()
        except OSError:
            return False
        self._path = group
        if not self._write_limits(group):
            self.close()
            return False
        return True

    def _write_limits(self, group: Path) -> bool:
        if self.memory_mb:
            if not _write(group / "memory.max", str(self.memory_mb << 20)):
                return False
            # Best effort: keep the memory cap honest when swap is configured.
            _write(group / "memory.swap.max", "0")
        if self.max_processes:
            if not _write(group / "pids.max", str(self.max_processes)):
                return False
        return True

    def assign(self, pid: int) -> bool:
        """Move an already-started process into the leaf cgroup."""
        if self._path is None:
            return False
        return _write(self._path / "cgroup.procs", str(int(pid)))

    def close(self) -> None:
        """Kill everything left in the cgroup, then remove the leaf."""
        path, self._path = self._path, None
        if path is None:
            return
        kill_file = path / "cgroup.kill"
        if kill_file.exists():
            _write(kill_file, "1")
        else:
            for pid in _read_pids(path / "cgroup.procs"):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        _remove_group(path)

    def __enter__(self) -> "PosixCgroup":
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _write(path: Path, value: str) -> bool:
    try:
        path.write_text(value, encoding="ascii")
    except OSError:
        return False
    return True


def _read_pids(path: Path) -> list[int]:
    try:
        text = path.read_text(encoding="ascii")
    except OSError:
        return []
    pids = []
    for line in text.splitlines():
        try:
            pids.append(int(line.strip()))
        except ValueError:
            continue
    return pids


def _remove_group(path: Path, timeout: float = 2.0) -> None:
    """``rmdir`` needs the cgroup empty; killing is asynchronous, so retry."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            path.rmdir()
            return
        except OSError:
            if time.monotonic() >= deadline:
                return
            time.sleep(0.05)
