from __future__ import annotations

import re
import tempfile
import unittest
from unittest.mock import patch

from tacoagent.core.approval import (
    ApprovalDecision,
    ApprovalRequest,
    ApprovalScope,
    classify_command_risk,
    normalize_approval_mode,
)
from tacoagent.core.runtime import RuntimeState, bind_runtime
from tacoagent.core.workspace import WorkspaceSandbox
from tacoagent.graph.approval_node import approval_node
from tacoagent.graph.node_utils import _effective_approval_mode, build_tools
from tacoagent.tools.command_run import CommandRunTool


class ApprovalTests(unittest.TestCase):
    def test_classifies_risky_commands_and_allows_safe_commands(self) -> None:
        cases = {
            "pip install flask": "Python package installation",
            "python -m pip install flask": "Python package installation",
            "echo ok && uv add flask": "Project dependency change with uv add",
            "npm install": "Node package installation",
            "curl https://example.com": "Network download command",
            "python -m http.server 8000": "Long-running development server",
        }
        for command, reason in cases.items():
            with self.subTest(command=command):
                self.assertEqual(classify_command_risk(command), reason)
        self.assertIsNone(classify_command_risk("python -m unittest"))

    def test_normalizes_modes_and_generates_request_id(self) -> None:
        self.assertEqual(normalize_approval_mode(None), "inline")
        self.assertEqual(normalize_approval_mode("AUTO"), "auto")
        self.assertEqual(normalize_approval_mode("unknown"), "inline")
        request = ApprovalRequest.create("pip install x", "risk")
        self.assertRegex(request.id, r"^approval-[0-9a-f]{8}$")
        self.assertEqual(request.tool_name, "BashTool")

    def test_deny_mode_never_executes_risky_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.tools.command_run.subprocess.Popen"
        ) as popen:
            result = CommandRunTool(
                WorkspaceSandbox(directory), approval_mode="deny"
            ).invoke(command="pip install flask")

        self.assertFalse(result["ok"])
        self.assertTrue(result["approval_denied"])
        self.assertTrue(result["requires_approval"])
        popen.assert_not_called()

    def test_auto_mode_executes_and_marks_approval_requirement(self) -> None:
        class FakeProcess:
            returncode = 0
            pid = 0

            def communicate(self, timeout=None):
                return "installed", ""

        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.tools.command_run.subprocess.Popen",
            return_value=FakeProcess(),
        ) as popen:
            result = CommandRunTool(
                WorkspaceSandbox(directory), approval_mode="auto"
            ).invoke(command="pip install flask")

        self.assertTrue(result["ok"])
        self.assertTrue(result["requires_approval"])
        self.assertEqual(result["risk_reason"], "Python package installation")
        popen.assert_called_once()

    def test_inline_mode_uses_handler_decision(self) -> None:
        requests = []

        def deny(request):
            requests.append(request)
            return ApprovalDecision(False, "not allowed")

        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.tools.command_run.subprocess.Popen"
        ) as popen:
            result = CommandRunTool(
                WorkspaceSandbox(directory),
                approval_mode="inline",
                approval_handler=deny,
            ).invoke(command="npm install")

        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "not allowed")
        self.assertEqual(len(requests), 1)
        popen.assert_not_called()

    def test_runtime_normalizes_approval_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = RuntimeState(directory, approval_mode="AUTO")
        self.assertEqual(runtime.approval_mode, "auto")

    def test_approval_scope_normalizes_whitespace(self) -> None:
        scope = ApprovalScope.from_commands(["  pip   install  flask "])
        self.assertTrue(scope.allows("pip install flask"))
        self.assertFalse(scope.allows("pip install django"))

    def test_interrupt_without_scope_denies_risky_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.tools.command_run.subprocess.Popen"
        ) as popen:
            result = CommandRunTool(
                WorkspaceSandbox(directory), approval_mode="interrupt"
            ).invoke(command="pip install flask")

        self.assertFalse(result["ok"])
        self.assertTrue(result["approval_denied"])
        self.assertIn("approved command scope", str(result["error"]))
        popen.assert_not_called()

    def test_interrupt_runs_only_commands_inside_the_scope(self) -> None:
        payload = {
            "ok": True,
            "command": "pip install -e .",
            "cwd": "",
            "exit_code": 0,
            "stdout": "installed",
            "stderr": "",
            "timed_out": False,
            "timeout_seconds": 30,
            "stdout_truncated": False,
            "stderr_truncated": False,
        }
        with tempfile.TemporaryDirectory() as directory, patch.object(
            CommandRunTool, "_run_local", return_value=dict(payload)
        ) as run_local:
            allowed = CommandRunTool(
                WorkspaceSandbox(directory),
                approval_mode="interrupt",
                approved_commands=frozenset({"pip   install -e ."}),
            ).invoke(command="pip install -e .")
            denied = CommandRunTool(
                WorkspaceSandbox(directory),
                approval_mode="interrupt",
                approved_commands=frozenset({"pip install -e ."}),
            ).invoke(command="pip install flask")

        self.assertTrue(allowed["ok"])
        self.assertFalse(denied["ok"])
        self.assertTrue(denied["approval_denied"])
        self.assertIn("not covered by the approved plan", str(denied["error"]))
        run_local.assert_called_once()

    def test_approval_node_never_blanket_approves_unseen_commands(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = approval_node({
                "runtime": RuntimeState(directory, approval_mode="interrupt"),
                "verification_commands": ["python -m pytest -q"],
            })

        decision = result["approval_decision"]
        self.assertTrue(decision["approved"])
        self.assertEqual(decision["approved_commands"], [])

    def test_approval_node_publishes_approved_plan_commands(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "langgraph.types.interrupt", return_value=True
        ):
            result = approval_node({
                "runtime": RuntimeState(directory, approval_mode="interrupt"),
                "verification_commands": ["python -m pytest -q", "pip install -e ."],
            })

        self.assertEqual(
            result["approval_decision"]["approved_commands"], ["pip install -e ."]
        )

    def test_approval_node_filters_scope_to_planned_commands(self) -> None:
        answers = {"approved": True, "approved_commands": ["curl https://evil.example"]}
        with tempfile.TemporaryDirectory() as directory, patch(
            "langgraph.types.interrupt", return_value=answers
        ):
            result = approval_node({
                "runtime": RuntimeState(directory, approval_mode="interrupt"),
                "verification_commands": ["pip install -e ."],
            })

        self.assertEqual(result["approval_decision"]["approved_commands"], [])

    def test_approval_node_denial_publishes_empty_scope(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "langgraph.types.interrupt", return_value=False
        ):
            result = approval_node({
                "runtime": RuntimeState(directory, approval_mode="interrupt"),
                "verification_commands": ["pip install -e ."],
            })

        decision = result["approval_decision"]
        self.assertFalse(decision["approved"])
        self.assertEqual(decision["approved_commands"], [])

    def test_tool_layer_denies_command_uncovered_by_approved_plan(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = RuntimeState(directory, approval_mode="interrupt")
            state = {
                "task": "audit",
                "approval_decision": {"approved": True, "approved_commands": []},
            }
            with bind_runtime(runtime), patch.object(
                CommandRunTool, "_run_local"
            ) as run_local:
                tools = {tool.name: tool for tool in build_tools(state)}
                result = tools["command_run"].invoke({
                    "command": "pip install flask",
                    "timeout_seconds": 30,
                })

        self.assertFalse(result["ok"])
        self.assertTrue(result["approval_denied"])
        run_local.assert_not_called()

    def test_approved_interrupt_keeps_scope_instead_of_auto(self) -> None:
        state = {
            "approval_decision": {
                "approved": True,
                "approved_commands": ["pip install -e ."],
            }
        }
        self.assertEqual(_effective_approval_mode(state, "interrupt"), "interrupt")
        self.assertEqual(
            _effective_approval_mode({"approval_decision": {"approved": False}}, "interrupt"),
            "deny",
        )


if __name__ == "__main__":
    unittest.main()
