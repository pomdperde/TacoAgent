from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tacoagent.core.workspace import WorkspaceSandbox
from tacoagent.tools import ExplorerTool, TestRunnerTool, build_structured_tools


class FakeCommandTool:
    def __init__(self, result: dict):
        self.result = result
        self.calls: list[dict] = []

    def invoke(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class ExplorerToolTests(unittest.TestCase):
    def test_returns_file_line_evidence_and_confidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "src" / "module.py").write_text(
                "def target():\n    return 1\n", encoding="utf-8"
            )
            (root / "docs").mkdir()
            (root / "docs" / "notes.md").write_text("# target notes\n", encoding="utf-8")

            result = ExplorerTool(WorkspaceSandbox(root)).invoke(query="target")

        self.assertTrue(result["ok"])
        self.assertGreater(result["match_count"], 0)
        self.assertTrue(0.0 < result["confidence"] <= 1.0)
        self.assertNotIn("content", result)
        for finding in result["findings"]:
            self.assertIn("file", finding)
            self.assertIn("line", finding)
            self.assertIn("excerpt", finding)
            self.assertLessEqual(len(finding["excerpt"]), 160)

    def test_no_match_returns_zero_confidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "module.py").write_text("value = 1\n", encoding="utf-8")
            result = ExplorerTool(WorkspaceSandbox(directory)).invoke(query="missing_symbol")
        self.assertEqual(result["match_count"], 0)
        self.assertEqual(result["confidence"], 0.0)

    def test_bounds_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "module.py").write_text(
                "\n".join("value = 1" for _ in range(20)), encoding="utf-8"
            )
            result = ExplorerTool(WorkspaceSandbox(directory)).invoke(query="value", max_results=1)
        self.assertEqual(result["match_count"], 1)
        self.assertTrue(result["truncated"])

    def test_invalid_regex_is_treated_as_literal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "module.py").write_text("a[\n", encoding="utf-8")
            result = ExplorerTool(WorkspaceSandbox(directory)).invoke(query="a[")
        self.assertTrue(result["ok"])
        self.assertEqual(result["match_count"], 1)

    def test_rejects_empty_query(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                ExplorerTool(WorkspaceSandbox(directory)).invoke(query="  ")


class TestRunnerToolTests(unittest.TestCase):
    def test_parses_pytest_failures_without_full_output(self) -> None:
        command_tool = FakeCommandTool({
            "ok": False,
            "command": "pytest tests/test_x.py",
            "exit_code": 1,
            "stdout": (
                "noise line\n"
                "FAILED tests/test_x.py::test_a - assert 1 == 2\n"
                "ERROR tests/test_x.py::test_b - KeyError: 'x'\n"
            ),
            "stderr": "AssertionError: boom\n",
        })
        result = TestRunnerTool("/tmp", command_tool).invoke(
            command="pytest tests/test_x.py", timeout_seconds=10
        )

        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["ok"])
        self.assertEqual(result["command"], "pytest tests/test_x.py")
        self.assertEqual(
            [item["name"] for item in result["failed_tests"]],
            ["tests/test_x.py::test_a", "tests/test_x.py::test_b"],
        )
        self.assertIn("AssertionError", result["suspected_root_cause"])
        self.assertNotIn("stdout", result)
        self.assertNotIn("stderr", result)
        self.assertGreater(result["output_chars"], 0)

    def test_parses_unittest_failures(self) -> None:
        command_tool = FakeCommandTool({
            "ok": False,
            "exit_code": 1,
            "stdout": "FAIL: test_value (tests.test_a.TestA)\nAssertionError: 1 != 2\n",
            "stderr": "",
        })
        result = TestRunnerTool("/tmp", command_tool).invoke(command="python -m unittest")
        self.assertEqual(result["failed_tests"][0]["name"], "test_value")

    def test_passed_status(self) -> None:
        command_tool = FakeCommandTool({
            "ok": True, "exit_code": 0, "stdout": "1 passed", "stderr": "",
        })
        result = TestRunnerTool("/tmp", command_tool).invoke(command="pytest -q")
        self.assertEqual(result["status"], "passed")
        self.assertTrue(result["ok"])
        self.assertEqual(result["failed_tests"], [])

    def test_timeout_status(self) -> None:
        command_tool = FakeCommandTool({
            "ok": False, "exit_code": None, "timed_out": True, "stdout": "", "stderr": "",
        })
        result = TestRunnerTool("/tmp", command_tool).invoke(command="pytest -q")
        self.assertEqual(result["status"], "timed_out")

    def test_blocked_status(self) -> None:
        command_tool = FakeCommandTool({
            "ok": False, "exit_code": None, "approval_denied": True,
            "stdout": "", "stderr": "approval denied",
        })
        result = TestRunnerTool("/tmp", command_tool).invoke(command="rm -rf /")
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(result["ok"])

    def test_large_output_is_not_returned(self) -> None:
        command_tool = FakeCommandTool({
            "ok": False,
            "exit_code": 1,
            "stdout": "x" * 100_000,
            "stderr": "",
        })
        result = TestRunnerTool("/tmp", command_tool).invoke(command="pytest -q")
        self.assertTrue(result["truncated"])
        self.assertEqual(result["output_chars"], 100_000)
        self.assertLessEqual(len(result["error_summary"]), 2_000)
        self.assertNotIn("stdout", result)
        self.assertNotIn("stderr", result)


class FactorySubagentToolTests(unittest.TestCase):
    def test_factory_exposes_subagent_tools(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "module.py").write_text("needle = 1\n", encoding="utf-8")
            tools = {tool.name: tool for tool in build_structured_tools(directory)}
            self.assertIn("explorer", tools)
            self.assertIn("test_runner", tools)

            found = tools["explorer"].invoke({"query": "needle"})
            self.assertEqual(found["match_count"], 1)

            passed = tools["test_runner"].invoke({
                "command": "python -c \"print('1 passed')\"",
                "timeout_seconds": 30,
            })
            self.assertEqual(passed["status"], "passed")


if __name__ == "__main__":
    unittest.main()
