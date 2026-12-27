import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tacoagent.core.windows_job import WindowsJob
from tacoagent.core.workspace import WorkspaceSandbox
from tacoagent.tools import CommandRunTool


def python_command(code: str) -> str:
    escaped = code.replace('"', '\\"')
    return f'"{sys.executable}" -c "{escaped}"'


def _process_alive(pid: int) -> bool:
    completed = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    for line in (completed.stdout or "").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[1] == str(pid):
            return True
    return False


def _wait_until_dead(pid: int, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _process_alive(pid):
            return True
        time.sleep(0.2)
    return False


# The 0.5s pause keeps the assignment race out of the test: the parent is in the
# job before it can create the grandchild, so the grandchild inherits membership.
GRANDCHILD_SCRIPT = """
import subprocess, sys, time
time.sleep(0.5)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(child.pid, flush=True)
time.sleep(60)
"""

PROCESS_LIMIT_SCRIPT = """
import subprocess, sys, time
time.sleep(0.5)
started = 0
for _ in range(6):
    try:
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        started += 1
    except OSError:
        pass
print(started, flush=True)
time.sleep(1)
"""


class WindowsJobConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        if not WindowsJob.supported():
            self.skipTest("Windows job objects are unavailable")

    def test_env_flag_disables_the_job(self) -> None:
        os.environ["TACO_SANDBOX_JOB"] = "0"
        try:
            self.assertIsNone(WindowsJob.from_env())
        finally:
            os.environ.pop("TACO_SANDBOX_JOB", None)

    def test_from_env_reads_limits(self) -> None:
        overrides = {
            "TACO_SANDBOX_MEMORY_MB": "512",
            "TACO_SANDBOX_JOB_MEMORY_MB": "1024",
            "TACO_SANDBOX_MAX_PROCS": "7",
            "TACO_SANDBOX_CPU_PERCENT": "25",
        }
        os.environ.update(overrides)
        try:
            job = WindowsJob.from_env()
        finally:
            for name in overrides:
                os.environ.pop(name, None)
        self.assertIsNotNone(job)
        self.assertEqual(job.memory_mb, 512)
        self.assertEqual(job.job_memory_mb, 1024)
        self.assertEqual(job.max_processes, 7)
        self.assertEqual(job.cpu_percent, 25)


class WindowsJobBehaviorTests(unittest.TestCase):
    def setUp(self) -> None:
        if not WindowsJob.supported():
            self.skipTest("Windows job objects are unavailable")

    def test_close_terminates_grandchildren(self) -> None:
        job = WindowsJob(memory_mb=0, job_memory_mb=0, max_processes=0)
        self.assertTrue(job.open())
        process = subprocess.Popen(
            [sys.executable, "-c", GRANDCHILD_SCRIPT],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
        )
        try:
            self.assertTrue(job.assign(process.pid), "process could not join the job")
            child_pid = int(str(process.stdout.readline()).strip())
            self.assertTrue(_process_alive(child_pid))
            job.close()
            self.assertTrue(_wait_until_dead(child_pid), "grandchild survived job close")
            process.wait(timeout=10)
        finally:
            job.close()
            if process.poll() is None:
                process.kill()

    def test_active_process_limit_blocks_extra_children(self) -> None:
        job = WindowsJob(memory_mb=0, job_memory_mb=0, max_processes=3)
        self.assertTrue(job.open())
        process = subprocess.Popen(
            [sys.executable, "-c", PROCESS_LIMIT_SCRIPT],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
        )
        try:
            self.assertTrue(job.assign(process.pid), "process could not join the job")
            started = int(str(process.stdout.readline()).strip())
        finally:
            job.close()
            if process.poll() is None:
                process.kill()
        self.assertGreaterEqual(started, 1)
        self.assertLessEqual(started, 2)


class CommandRunJobTests(unittest.TestCase):
    def setUp(self) -> None:
        if not WindowsJob.supported():
            self.skipTest("Windows job objects are unavailable")

    def test_successful_command_reports_job_backend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = CommandRunTool(
                WorkspaceSandbox(directory), sandbox_mode="local"
            ).invoke(command=python_command("print('job')"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["sandbox"], "local_job")

    def test_timeout_kills_the_tree_through_the_job(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            started = time.monotonic()
            result = CommandRunTool(
                WorkspaceSandbox(directory), sandbox_mode="local"
            ).invoke(
                command=python_command("import time; time.sleep(30)"),
                timeout_seconds=1,
            )
            elapsed = time.monotonic() - started
        self.assertFalse(result["ok"])
        self.assertTrue(result["timed_out"])
        self.assertEqual(result["sandbox"], "local_job")
        self.assertLess(elapsed, 15)


if __name__ == "__main__":
    unittest.main()
