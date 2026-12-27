import os
import subprocess
import sys
import tempfile
import unittest

from tacoagent.core.posix_cgroup import PosixCgroup
from tacoagent.core.workspace import WorkspaceSandbox
from tacoagent.tools import CommandRunTool


def python_command(code: str) -> str:
    escaped = code.replace('"', '\\"')
    return f'"{sys.executable}" -c "{escaped}"'


class CgroupAvailabilityTests(unittest.TestCase):
    def test_missing_cgroup_degrades_to_none(self) -> None:
        if PosixCgroup.supported():
            self.skipTest("cgroup v2 delegation is available on this host")
        self.assertIsNone(PosixCgroup.from_env())


class CgroupConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        if not PosixCgroup.supported():
            self.skipTest("cgroup v2 delegation is unavailable")

    def test_env_flag_disables_the_cgroup(self) -> None:
        os.environ["TACO_SANDBOX_CGROUP"] = "0"
        try:
            self.assertIsNone(PosixCgroup.from_env())
        finally:
            os.environ.pop("TACO_SANDBOX_CGROUP", None)

    def test_limits_are_written_before_assignment(self) -> None:
        cgroup = PosixCgroup(memory_mb=64, max_processes=7)
        self.assertTrue(cgroup.open())
        try:
            assert cgroup.path is not None
            self.assertEqual(
                (cgroup.path / "memory.max").read_text(encoding="ascii").strip(),
                str(64 << 20),
            )
            self.assertEqual(
                (cgroup.path / "pids.max").read_text(encoding="ascii").strip(), "7"
            )
        finally:
            cgroup.close()
        self.assertIsNone(cgroup.path)


class CgroupBehaviorTests(unittest.TestCase):
    def setUp(self) -> None:
        if not PosixCgroup.supported():
            self.skipTest("cgroup v2 delegation is unavailable")

    def test_close_kills_the_assigned_process(self) -> None:
        cgroup = PosixCgroup(memory_mb=0, max_processes=0)
        self.assertTrue(cgroup.open())
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            self.assertTrue(cgroup.assign(process.pid))
            cgroup.close()
            self.assertIsNotNone(process.wait(timeout=10))
        finally:
            cgroup.close()
            if process.poll() is None:
                process.kill()

    def test_active_process_limit_blocks_extra_children(self) -> None:
        script = (
            "import subprocess, sys, time\n"
            "time.sleep(0.5)\n"
            "started = 0\n"
            "for _ in range(6):\n"
            "    try:\n"
            "        subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'])\n"
            "        started += 1\n"
            "    except OSError:\n"
            "        pass\n"
            "print(started, flush=True)\n"
            "time.sleep(1)\n"
        )
        cgroup = PosixCgroup(memory_mb=0, max_processes=3)
        self.assertTrue(cgroup.open())
        process = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
        )
        try:
            self.assertTrue(cgroup.assign(process.pid))
            started = int(str(process.stdout.readline()).strip())
        finally:
            cgroup.close()
            if process.poll() is None:
                process.kill()
        self.assertGreaterEqual(started, 1)
        self.assertLessEqual(started, 2)

    def test_command_run_reports_cgroup_backend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = CommandRunTool(
                WorkspaceSandbox(directory), sandbox_mode="local"
            ).invoke(command=python_command("print('cgroup')"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["sandbox"], "local_cgroup")


if __name__ == "__main__":
    unittest.main()
