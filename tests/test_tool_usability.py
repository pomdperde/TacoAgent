from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from tacoagent.agents.code_agent import run_code_agent
from tacoagent.core.runtime import RuntimeState
from tacoagent.core.workspace import WorkspaceSandbox
from tacoagent.tools import RegexSearchTool
from tacoagent.tools.file_create import FileCreateTool
from tacoagent.tools.file_edit import FileEditTool
from tacoagent.tools.file_read import FileReadTool


class FileReadUsabilityTests(unittest.TestCase):
    def test_line_numbers_use_file_line_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "app.txt").write_text(
                "alpha\nbeta\ngamma\n", encoding="utf-8"
            )
            result = FileReadTool(WorkspaceSandbox(directory)).invoke(
                file_path="app.txt", start_line=2, with_line_numbers=True
            )
            self.assertEqual(result["content"], "2\tbeta\n3\tgamma")
            self.assertEqual(result["start_line"], 2)
            self.assertEqual(result["end_line"], 3)

    def test_truncated_read_reports_next_start_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "long.txt").write_text(
                "".join(f"line-{number}\n" for number in range(1, 11)), encoding="utf-8"
            )
            result = FileReadTool(WorkspaceSandbox(directory)).invoke(
                file_path="long.txt", max_chars=20
            )
            self.assertTrue(result["truncated"])
            self.assertEqual(result["content"], "line-1\nline-2\n")
            self.assertEqual(result["next_start_line"], 3)
            self.assertEqual(result["end_line"], 2)

    def test_missing_file_suggests_recovery_tools(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "list_workspace_files"):
                FileReadTool(WorkspaceSandbox(directory)).invoke(file_path="nope.txt")


class RegexSearchUsabilityTests(unittest.TestCase):
    def test_context_lines_wrap_each_match(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "app.py").write_text(
                "before\nTARGET\nafter\n", encoding="utf-8"
            )
            result = RegexSearchTool(WorkspaceSandbox(directory)).invoke(
                pattern="TARGET", path="app.py", context_lines=1
            )
            self.assertEqual(result["match_count"], 1)
            self.assertEqual(
                result["matches"][0]["context"], ["1: before", "2: TARGET", "3: after"]
            )

    def test_no_match_returns_actionable_hint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "app.py").write_text("taco\n", encoding="utf-8")
            result = RegexSearchTool(WorkspaceSandbox(directory)).invoke(pattern="burrito")
            self.assertEqual(result["match_count"], 0)
            self.assertIn("case_sensitive=false", result["hint"])


class ToolErrorGuidanceTests(unittest.TestCase):
    def test_create_existing_file_points_at_file_edit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "app.txt").write_text("x", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "file_edit"):
                FileCreateTool(WorkspaceSandbox(directory)).invoke(file_path="app.txt")

    def test_edit_missing_file_points_at_file_create(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "file_create"):
                FileEditTool(WorkspaceSandbox(directory)).invoke(
                    file_path="app.txt", old_text="old", new_text="new"
                )


class _OneEditModel:
    """Emit one failing file_edit call, then a final answer."""

    def __init__(self) -> None:
        self.responses = iter(
            [
                AIMessage(
                    content="editing",
                    tool_calls=[
                        {
                            "id": "edit-1",
                            "name": "file_edit",
                            "args": {
                                "file_path": "app.txt",
                                "old_text": "missing",
                                "new_text": "new",
                            },
                        }
                    ],
                ),
                AIMessage(content="done"),
            ]
        )

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return next(self.responses)


class CodeAgentRecoveryTests(unittest.TestCase):
    def test_code_agent_result_keeps_file_edit_recovery_excerpt(self) -> None:
        events: list[dict] = []
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "app.txt").write_text("alpha\nbeta\n", encoding="utf-8")
            state = {"task": "fix app", "runtime": RuntimeState(directory), "todos": []}
            with patch(
                "tacoagent.agents.code_agent.create_model",
                return_value=_OneEditModel(),
            ):
                run_code_agent(state, "fix app", writer=events.append)

        results = [
            event for event in events
            if event["type"] == "tool_result" and event["name"] == "file_edit"
        ]
        self.assertEqual(len(results), 1)
        recovery = results[0]["result"]["recovery"]
        self.assertIn("1: alpha", recovery["excerpt"]["content"])
        self.assertEqual(recovery["candidate_lines"], [])


if __name__ == "__main__":
    unittest.main()
