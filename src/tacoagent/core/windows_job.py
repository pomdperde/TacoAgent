"""Windows Job Object isolation for commands executed on the host.

The local command backend used to rely only on ``taskkill /T`` after a
timeout. That has two holes: it cannot run if the TacoAgent process itself is
killed, and it cannot bound memory or process count. A job object moves those
guarantees into the kernel:

* ``KILL_ON_JOB_CLOSE`` — closing the handle kills every process in the job,
  including grandchildren, even when TacoAgent crashes.
* ``ACTIVE_PROCESS`` — caps how many processes one command may fan out to.
* ``PROCESS_MEMORY`` / ``JOB_MEMORY`` — bounds one process and the whole job.
* ``CPU_RATE_CONTROL`` — optional hard CPU share cap (Windows 8+).

This is a resource and lifecycle boundary for a cooperative-but-buggy agent,
not a security boundary against a determined local attacker. The process joins
the job immediately after ``Popen`` returns, so the escape window is bounded by
process startup latency rather than eliminated.

Environment knobs: ``TACO_SANDBOX_JOB`` (``0`` disables), and optionally
``TACO_SANDBOX_MEMORY_MB``, ``TACO_SANDBOX_JOB_MEMORY_MB``,
``TACO_SANDBOX_MAX_PROCS``, ``TACO_SANDBOX_CPU_PERCENT``.
"""
from __future__ import annotations

import os
from typing import Any

_IS_WINDOWS = os.name == "nt"

_JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x0000_0008
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x0000_0100
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x0000_0200
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x0000_2000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION = 15
_CPU_RATE_CONTROL_ENABLE = 0x1
_CPU_RATE_CONTROL_HARD_CAP = 0x4
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001
_DISABLED_VALUES = frozenset({"0", "false", "no", "off"})

if _IS_WINDOWS:
    import ctypes
    from ctypes import wintypes

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOB_BASIC_LIMITS(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOB_EXTENDED_LIMITS(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOB_BASIC_LIMITS),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _CPU_RATE_CONTROL(ctypes.Structure):
        _fields_ = [
            ("ControlFlags", wintypes.DWORD),
            ("CpuRate", wintypes.DWORD),
        ]

    def _load_kernel32() -> Any:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
        ]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        return kernel32

_KERNEL32: Any = None


def _kernel32() -> Any:
    """Return a cached kernel32 handle, or ``None`` when job objects are unusable."""
    global _KERNEL32
    if not _IS_WINDOWS:
        return None
    if _KERNEL32 is None:
        try:
            _KERNEL32 = _load_kernel32()
        except OSError:
            _KERNEL32 = False
    return _KERNEL32 or None


def _job_enabled() -> bool:
    raw = os.environ.get("TACO_SANDBOX_JOB", "1").strip().lower()
    return raw not in _DISABLED_VALUES


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


class WindowsJob:
    """A per-command job object with kernel-enforced resource limits."""

    def __init__(
        self,
        *,
        memory_mb: int = 2048,
        job_memory_mb: int = 4096,
        max_processes: int = 64,
        cpu_percent: int = 0,
    ) -> None:
        self.memory_mb = max(0, int(memory_mb))
        self.job_memory_mb = max(0, int(job_memory_mb))
        self.max_processes = max(0, int(max_processes))
        self.cpu_percent = max(0, min(100, int(cpu_percent)))
        self._handle: Any = None

    @classmethod
    def supported(cls) -> bool:
        return _IS_WINDOWS and _kernel32() is not None

    @classmethod
    def from_env(cls) -> "WindowsJob | None":
        """Build a job from environment settings, or ``None`` to stay unmanaged."""
        if not cls.supported() or not _job_enabled():
            return None
        return cls(
            memory_mb=_env_int("TACO_SANDBOX_MEMORY_MB", 2048),
            job_memory_mb=_env_int("TACO_SANDBOX_JOB_MEMORY_MB", 4096),
            max_processes=_env_int("TACO_SANDBOX_MAX_PROCS", 64),
            cpu_percent=_env_int("TACO_SANDBOX_CPU_PERCENT", 0),
        )

    @property
    def active(self) -> bool:
        return self._handle is not None

    def open(self) -> bool:
        if not self.supported():
            return False
        if self._handle is not None:
            return True
        kernel32 = _kernel32()
        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            return False
        self._handle = handle
        if not self._apply_limits(kernel32):
            self.close()
            return False
        return True

    def _apply_limits(self, kernel32: Any) -> bool:
        info = _JOB_EXTENDED_LIMITS()
        flags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if self.max_processes:
            flags |= _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            info.BasicLimitInformation.ActiveProcessLimit = self.max_processes
        if self.memory_mb:
            flags |= _JOB_OBJECT_LIMIT_PROCESS_MEMORY
            info.ProcessMemoryLimit = self.memory_mb << 20
        if self.job_memory_mb:
            flags |= _JOB_OBJECT_LIMIT_JOB_MEMORY
            info.JobMemoryLimit = self.job_memory_mb << 20
        info.BasicLimitInformation.LimitFlags = flags
        applied = kernel32.SetInformationJobObject(
            self._handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not applied:
            return False
        if self.cpu_percent:
            # Best effort: CPU rate control needs Windows 8+ and an empty job.
            rate = _CPU_RATE_CONTROL()
            rate.ControlFlags = _CPU_RATE_CONTROL_ENABLE | _CPU_RATE_CONTROL_HARD_CAP
            rate.CpuRate = self.cpu_percent * 100
            kernel32.SetInformationJobObject(
                self._handle,
                _JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION,
                ctypes.byref(rate),
                ctypes.sizeof(rate),
            )
        return True

    def assign(self, pid: int) -> bool:
        """Attach an already-started process to the job."""
        if self._handle is None:
            return False
        kernel32 = _kernel32()
        process = kernel32.OpenProcess(
            _PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, int(pid)
        )
        if not process:
            return False
        try:
            return bool(kernel32.AssignProcessToJobObject(self._handle, process))
        finally:
            kernel32.CloseHandle(process)

    def close(self) -> None:
        """Release the job; ``KILL_ON_JOB_CLOSE`` terminates what is left inside."""
        handle, self._handle = self._handle, None
        if handle is not None and _IS_WINDOWS:
            _kernel32().CloseHandle(handle)

    def __enter__(self) -> "WindowsJob":
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
