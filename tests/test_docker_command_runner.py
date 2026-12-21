from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tacoagent.core.runtime import RuntimeState
from tacoagent.graph.verification_env import DockerCommandRunner


def _completed(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=["docker"], returncode=returncode, stdout=stdout, stderr=stderr)


class DockerCommandRunnerTests(unittest.TestCase):
    def test_from_state_requires_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(DockerCommandRunner.from_state({"runtime": RuntimeState(directory)}))
            runner = DockerCommandRunner.from_state({
                "runtime": RuntimeState(directory),
                "verification_docker_image": "swebench/example:latest",
            })
        self.assertIsNotNone(runner)
        self.assertEqual(runner.image, "swebench/example:latest")

    def test_run_reuses_one_container(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.verification_env.subprocess.run", return_value=_completed(stdout="1 passed")
        ) as run, patch(
            "tacoagent.graph.verification_env.inspect_workspace_patch", return_value={"changed_files": []}
        ):
            runner = DockerCommandRunner("swebench/example:latest", Path(directory))
            first = runner.run("python -m pytest a.py -q", timeout=10)
            second = runner.run("python -m pytest b.py -q", timeout=10)
            runner.close()
            runner.close()

        self.assertTrue(first["ok"])
        self.assertEqual(first["status"], "passed")
        self.assertEqual(first["environment"], "swebench-docker")
        self.assertTrue(second["ok"])
        creates = [c for c in run.call_args_list if c.args[0][1:2] == ["create"]]
        self.assertEqual(len(creates), 1)
        removes = [c for c in run.call_args_list if c.args[0][1:3] == ["rm", "-f"]]
        self.assertEqual(len(removes), 1)

    def test_run_reports_test_failure(self) -> None:
        def fake_run(args, **kwargs):
            if args[1:2] == ["exec"]:
                return _completed(returncode=1, stdout="FAILED a.py::test_x - assert 1 == 2")
            return _completed()

        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.verification_env.subprocess.run", side_effect=fake_run
        ), patch(
            "tacoagent.graph.verification_env.inspect_workspace_patch", return_value={"changed_files": []}
        ):
            runner = DockerCommandRunner("swebench/example:latest", Path(directory))
            result = runner.run("python -m pytest a.py -q", timeout=10)
            runner.close()

        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["category"], "command_failed")
        self.assertIn("FAILED a.py::test_x", result["stdout"])


if __name__ == "__main__":
    unittest.main()
