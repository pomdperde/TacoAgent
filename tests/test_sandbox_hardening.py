import os
import sys
import tempfile
import unittest
from pathlib import Path

from tacoagent.core.workspace import WorkspaceBoundaryError, WorkspaceSandbox
from tacoagent.tools import CommandRunTool


def python_command(code: str) -> str:
    escaped = code.replace('"', '\\"')
    return f'"{sys.executable}" -c "{escaped}"'


class WorkspaceSandboxHardeningTests(unittest.TestCase):
    def test_normal_nested_path_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sandbox = WorkspaceSandbox(directory)
            target = sandbox.resolve("pkg/module.py")
            self.assertEqual(target, Path(directory).resolve() / "pkg" / "module.py")

    def test_rejects_git_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            sandbox = WorkspaceSandbox(directory)
            with self.assertRaises(WorkspaceBoundaryError):
                sandbox.resolve(".git/config")

    def test_rejects_vcs_on_case_insensitive_windows(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows-only case folding")
        with tempfile.TemporaryDirectory() as directory:
            sandbox = WorkspaceSandbox(directory)
            with self.assertRaises(WorkspaceBoundaryError):
                sandbox.resolve(".GIT/config")

    def test_rejects_alternate_data_stream(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows-only alternate data streams")
        with tempfile.TemporaryDirectory() as directory:
            sandbox = WorkspaceSandbox(directory)
            with self.assertRaises(WorkspaceBoundaryError):
                sandbox.resolve("notes.txt:hidden")

    def test_rejects_reserved_device_names(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows-only device names")
        with tempfile.TemporaryDirectory() as directory:
            sandbox = WorkspaceSandbox(directory)
            for name in ("NUL", "CON.txt", "com1"):
                with self.assertRaises(WorkspaceBoundaryError, msg=name):
                    sandbox.resolve(name)

    def test_rejects_trailing_dot_component(self) -> None:
        if os.name != "nt":
            self.skipTest("Windows-only path normalization")
        with tempfile.TemporaryDirectory() as directory:
            sandbox = WorkspaceSandbox(directory)
            with self.assertRaises(WorkspaceBoundaryError):
                sandbox.resolve("notes.")

    def test_relative_still_resolves(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.txt").write_text("x", encoding="utf-8")
            sandbox = WorkspaceSandbox(root)
            self.assertEqual(sandbox.relative(root / "a.txt"), "a.txt")


class CommandSandboxHardeningTests(unittest.TestCase):
    def test_secret_environment_is_not_exposed(self) -> None:
        os.environ["TACO_TEST_API_KEY"] = "super-secret"
        try:
            with tempfile.TemporaryDirectory() as directory:
                result = CommandRunTool(WorkspaceSandbox(directory)).invoke(
                    command=python_command(
                        "import os; print(os.environ.get('TACO_TEST_API_KEY', 'absent'))"
                    )
                )
        finally:
            os.environ.pop("TACO_TEST_API_KEY", None)
        self.assertTrue(result["ok"])
        self.assertEqual(str(result["stdout"]).strip(), "absent")

    def test_large_output_is_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = CommandRunTool(WorkspaceSandbox(directory)).invoke(
                command=python_command("print('x' * 200000)"),
                timeout_seconds=60,
            )
        self.assertTrue(result["ok"])
        self.assertTrue(result["stdout_truncated"])
        self.assertLessEqual(len(str(result["stdout"])), 100_040)

    def test_null_byte_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                CommandRunTool(WorkspaceSandbox(directory)).invoke(command="echo hi\x00")


if __name__ == "__main__":
    unittest.main()
