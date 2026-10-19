import unittest
import importlib
from unittest.mock import patch

from typer.testing import CliRunner

from tacoagent.cli import app

cli_module = importlib.import_module("tacoagent.cli.app")


class TacoCliTests(unittest.TestCase):
    def test_info(self) -> None:
        result = CliRunner().invoke(app, ["info"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("TacoAgent", result.stdout)

    def test_trace_show_lists_and_details(self) -> None:
        import json
        import tempfile

        from tacoagent.cli import app as cli_app

        with tempfile.TemporaryDirectory() as directory:
            trace_dir = (
                __import__("pathlib").Path(directory) / ".tacoagent" / "traces" / "trace-abc123"
            )
            trace_dir.mkdir(parents=True)
            (trace_dir / "trace.json").write_text(
                json.dumps(
                    {
                        "trace_id": "trace-abc123",
                        "task": "fix bug",
                        "workflow": "single-agent",
                        "status": "completed",
                        "duration_ms": 1234.5,
                        "node_visits": {"actor": 3},
                        "tool_calls": 2,
                        "failed_tool_calls": 0,
                        "approval_count": 0,
                        "checkpoint_count": 1,
                        "handoff_count": 0,
                        "timeline_head": [],
                        "timeline_tail": [],
                        "timeline_omitted": 0,
                    }
                ),
                encoding="utf-8",
            )
            (trace_dir / "events.jsonl").write_text(
                json.dumps(
                    {
                        "timestamp": "2026-10-18T10:00:00+00:00",
                        "trace_id": "trace-abc123",
                        "type": "run_start",
                        "task": "fix bug",
                        "status": "running",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            listed = CliRunner().invoke(cli_app, ["trace-show", "-w", directory])
            self.assertEqual(listed.exit_code, 0)
            self.assertIn("trace-abc123", listed.stdout)
            self.assertIn("completed", listed.stdout)
            detailed = CliRunner().invoke(cli_app, ["trace-show", "trace-abc123", "-w", directory])
            self.assertEqual(detailed.exit_code, 0)
            self.assertIn("run_start", detailed.stdout)
            raw = CliRunner().invoke(cli_app, ["trace-show", "trace-abc123", "-w", directory, "--events"])
            self.assertEqual(raw.exit_code, 0)
            self.assertIn("run_start", raw.stdout)
            missing = CliRunner().invoke(cli_app, ["trace-show", "trace-missing", "-w", directory])
            self.assertEqual(missing.exit_code, 1)

    def test_chat_repl_commands_and_interrupt(self) -> None:
        from tacoagent.cli import app as cli_app

        # /help then /exit: REPL stays open, prints help, exits cleanly.
        result = CliRunner().invoke(cli_app, ["chat"], input="/help\n/exit\n")
        self.assertEqual(result.exit_code, 0)
        self.assertIn("/mode", result.stdout)

        # /mode switching without a real model call.
        result = CliRunner().invoke(
            cli_app, ["chat"], input="/mode multi-agent\n/mode bogus\n/exit\n"
        )
        self.assertEqual(result.exit_code, 0)
        self.assertIn("Switched to multi-agent mode.", result.stdout)
        self.assertIn("usage: /mode single-agent|multi-agent", result.stdout)

        # KeyboardInterrupt inside a turn must not kill the REPL.
        with patch.object(
            cli_module, "_run_and_render", side_effect=KeyboardInterrupt
        ):
            result = CliRunner().invoke(cli_app, ["chat"], input="do stuff\n/exit\n")
        self.assertEqual(result.exit_code, 0)
        self.assertIn("Turn interrupted", result.stdout)

    def test_run_renders_user_steer_event(self) -> None:
        events = iter([
            {"type": "user_steer", "node": "actor", "content": "改用 SQLite"},
            {"type": "final_answer", "content": "done"},
        ])
        with patch.object(cli_module, "stream_session_events", return_value=events):
            result = CliRunner().invoke(app, ["run", "task"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("User steer injected", result.stdout)
        self.assertIn("改用 SQLite", result.stdout)

    def test_run_renders_graph_workflow_events(self) -> None:
        events = iter(
            [
                {
                    "type": "plan_snapshot",
                    "plan_summary": "Make a file",
                    "todos": [{"id": "todo-1", "status": "pending", "content": "Create it"}],
                },
                {"type": "tool_call", "name": "file_read", "args": {"file_path": "a.txt"}},
                {"type": "tool_result", "name": "file_read", "result": {"ok": True}},
                {"type": "verifier_result", "passed": True, "attempts": 1, "results": []},
                {"type": "final_answer", "content": "done"},
            ]
        )
        with patch.object(cli_module, "stream_session_events", return_value=events) as stream:
            result = CliRunner().invoke(app, ["run", "task"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn("Planner", result.stdout)
        self.assertIn("Verifier", result.stdout)
        self.assertIn("done", result.stdout)
        stream.assert_called_once()

    def test_run_can_switch_to_react_compatibility_workflow(self) -> None:
        events = iter([{"type": "final_answer", "content": "react done"}])
        with (
            patch.object(cli_module, "stream_session_events", return_value=events) as react_stream,
        ):
            result = CliRunner().invoke(
                app,
                ["run", "task", "--mode", "react", "--max-attempts", "5"],
            )

        self.assertEqual(result.exit_code, 0)
        self.assertIn("react done", result.stdout)
        react_stream.assert_called_once()
        self.assertEqual(react_stream.call_args.kwargs["workflow_mode"], "react")

    def test_run_can_switch_to_multi_agent_workflow(self) -> None:
        events = iter([{"type": "final_answer", "content": "multi done"}])
        with (
            patch.object(cli_module, "stream_session_events", return_value=events) as multi_stream,
        ):
            result = CliRunner().invoke(
                app, ["run", "task", "--mode", "multi-agent"]
            )

        self.assertEqual(result.exit_code, 0)
        self.assertIn("multi done", result.stdout)
        multi_stream.assert_called_once()
        self.assertEqual(multi_stream.call_args.kwargs["workflow_mode"], "multi-agent")


if __name__ == "__main__":
    unittest.main()
