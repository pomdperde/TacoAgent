import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tacoagent.core.container_sandbox import ContainerSandbox
from tacoagent.core.workspace import WorkspaceSandbox
from tacoagent.tools import CommandRunTool


def python_command(code: str) -> str:
    escaped = code.replace('"', '\\"')
    return f'"{sys.executable}" -c "{escaped}"'


class ContainerArgsTests(unittest.TestCase):
    def test_hardening_flags_are_present(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory).resolve()
            runner = ContainerSandbox(workspace, image="sandbox:latest")
            args = runner.build_run_args("taco-cmd-test", "echo hi")

        joined = " ".join(args)
        for expected in (
            "--network none",
            "--read-only",
            "--cap-drop ALL",
            "--security-opt no-new-privileges",
            "--pids-limit 256",
            "--memory 1g",
            "--cpus 1.0",
            "-w /workspace",
            f"{workspace}:/workspace",
        ):
            self.assertIn(expected, joined)
        self.assertNotIn("--privileged", joined)
        self.assertNotIn("docker.sock", joined)
        self.assertEqual(args[-3:], ["sh", "-lc", "echo hi"])

    def test_only_safe_environment_is_passed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runner = ContainerSandbox(Path(directory), image="sandbox:latest")
            args = runner.build_run_args("taco-cmd-test", "env")
        self.assertEqual(args.count("-e"), 1)
        self.assertEqual(args[args.index("-e") + 1], "HOME=/tmp")


class BackendSelectionTests(unittest.TestCase):
    def test_container_mode_without_image_is_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tool = CommandRunTool(
                WorkspaceSandbox(directory),
                sandbox_mode="container",
                sandbox_image="",
            )
            result = tool.invoke(command=python_command("print('never')"))
        self.assertFalse(result["ok"])
        self.assertEqual(result["sandbox"], "unavailable")

    def test_auto_without_image_falls_back_to_local(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tool = CommandRunTool(
                WorkspaceSandbox(directory),
                sandbox_mode="auto",
                sandbox_image="",
            )
            result = tool.invoke(command=python_command("print('local')"))
        self.assertTrue(result["ok"])
        self.assertTrue(str(result["sandbox"]).startswith("local_fallback"))
        self.assertEqual(str(result["stdout"]).strip(), "local")

    def test_local_mode_never_touches_docker(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.core.container_sandbox.ContainerSandbox.available"
        ) as available:
            tool = CommandRunTool(
                WorkspaceSandbox(directory),
                sandbox_mode="local",
                sandbox_image="sandbox:latest",
            )
            result = tool.invoke(command=python_command("print('host')"))
        self.assertTrue(result["ok"])
        self.assertTrue(str(result["sandbox"]).startswith("local"))
        available.assert_not_called()


class ContainerIntegrationTests(unittest.TestCase):
    def test_runs_inside_container_when_configured(self) -> None:
        image = os.environ.get("TACO_SANDBOX_TEST_IMAGE", "").strip()
        if not image:
            self.skipTest("set TACO_SANDBOX_TEST_IMAGE to run the container test")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "hello.txt").write_text("hi", encoding="utf-8")
            runner = ContainerSandbox(root.resolve(), image=image)
            if not runner.available():
                self.skipTest("Docker daemon is unavailable")
            result = runner.run("cat hello.txt && pwd", 60)
        if not result["ok"] and "pull access denied" in str(result.get("stderr", "")):
            self.skipTest("sandbox image is unavailable")
        self.assertTrue(result["ok"], result)
        lines = str(result["stdout"]).strip().splitlines()
        self.assertEqual(lines[0], "hi")
        self.assertEqual(lines[-1], "/workspace")


if __name__ == "__main__":
    unittest.main()
