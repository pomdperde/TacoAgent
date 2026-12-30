from __future__ import annotations

import json
import tempfile
import unittest
import subprocess
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from tacoagent.core.runtime import RuntimeState
from tacoagent.graph.actor_budget import (
    DEFAULT_ACTOR_MAX_TURNS,
    DEFAULT_ACTOR_TOKEN_BUDGET,
    _bound_tool_args,
    _dynamic_actor_window,
    _extend_soft_deadline,
    _provider_call_timeout,
)
from tacoagent.graph.actor_node import (
    _compact_reprompt_messages,
    _prompt_tool_result,
    _verification_succeeded,
    actor_node,
)
from tacoagent.graph.actor_policy import (
    _protected_path_reason,
    _response_stop_reason,
    _tool_calls_are_truncated,
    _tool_policy_rejection,
)
from tacoagent.graph.actor_context import (
    compact_actor_messages,
    estimate_context_tokens,
)
from tacoagent.graph.actor_progress import NO_PROGRESS_TURN_LIMIT, ProgressDetector
from tacoagent.graph.verifier_node import verifier_node, verifier_route
from tacoagent.graph.verification_env import (
    classify_verification as _verification_status,
    run_docker_commands as _run_docker_commands,
)
from tacoagent.graph.verification_feedback import build_verification_feedback
from tacoagent.graph.multi_agent_supervisor_node import multi_agent_supervisor_node


class FakeBoundModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.bound_tools = []
        self.invoke_count = 0

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, _messages):
        self.invoke_count += 1
        return next(self.responses)


class GraphNodeTests(unittest.TestCase):
    def test_actor_provider_timeout_uses_smallest_remaining_budget(self) -> None:
        self.assertEqual(
            _provider_call_timeout(
                configured=45,
                phase_remaining=12,
                actor_remaining=80,
                run_remaining=30,
            ),
            12,
        )
        self.assertEqual(
            _provider_call_timeout(
                configured=45,
                phase_remaining=60,
                actor_remaining=80,
                run_remaining=None,
            ),
            45,
        )

    def test_actor_budget_is_soft_and_can_borrow_instance_time(self) -> None:
        soft, maximum = _dynamic_actor_window(
            run_remaining=500,
            preferred_budget=300,
            verifier_reserve=120,
        )
        self.assertEqual(soft, 300)
        self.assertEqual(maximum, 500)

    def test_progress_detector_ignores_repeats_and_failed_results(self) -> None:
        detector = ProgressDetector(no_progress_turn_limit=2)
        self.assertTrue(detector.record_tool_result(
            "file_read", {"file_path": "a.py"}, {"ok": True, "content": "x"}
        ))
        self.assertFalse(detector.record_tool_result(
            "file_read", {"file_path": "a.py"}, {"ok": True, "content": "x"}
        ))
        self.assertFalse(detector.record_tool_result(
            "file_edit", {"file_path": "a.py"}, {"ok": False, "error": "failed"}
        ))
        self.assertFalse(detector.record_tool_result(
            "file_edit", {"file_path": "a.py"}, {"ok": False, "policy_blocked": True}
        ))
        self.assertEqual(detector.end_turn(False), 1)
        self.assertFalse(detector.limit_reached())
        self.assertEqual(detector.end_turn(False), 2)
        self.assertTrue(detector.limit_reached())
        self.assertEqual(detector.end_turn(True), 0)
        self.assertFalse(detector.limit_reached())

    def test_actor_progress_extends_only_the_soft_deadline(self) -> None:
        self.assertEqual(
            _extend_soft_deadline(
                100, maximum_deadline=180, made_progress=True,
                extension_seconds=45,
            ),
            145,
        )
        self.assertEqual(
            _extend_soft_deadline(
                100, maximum_deadline=180, made_progress=False,
                extension_seconds=45,
            ),
            100,
        )
        self.assertEqual(
            _extend_soft_deadline(
                160, maximum_deadline=180, made_progress=True,
                extension_seconds=45,
            ),
            180,
        )

    def test_actor_cannot_pass_verification_without_a_production_patch(self) -> None:
        self.assertFalse(_verification_succeeded(
            {"ok": True, "exit_code": 0}, has_production_patch=False
        ))
        self.assertTrue(_verification_succeeded(
            {"ok": True, "exit_code": 0}, has_production_patch=True
        ))

    def test_verifier_runs_commands_in_swebench_docker_image(self) -> None:
        completed = subprocess.CompletedProcess([], 0, stdout="1 passed", stderr="")
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.verification_env.subprocess.run", return_value=completed
        ) as run:
            result = _run_docker_commands(
                "swebench/example:latest", Path(directory), ["python -m pytest -q"], timeout=120
            )
        invocations = [item.args[0] for item in run.call_args_list]
        invocation = next(item for item in invocations if "conda activate testbed" in str(item[-1]))
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["environment"], "swebench-docker")
        self.assertIn("conda activate testbed", invocation[-1])
        self.assertIn("setuptools<70", invocation[-1])
        self.assertIn("Cython<3", invocation[-1])
        self.assertIn("pip install -e . --no-build-isolation", invocation[-1])

    def test_long_tool_result_is_externalized(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            compact = _prompt_tool_result(
                {"ok": True, "content": "x" * 20_000},
                workspace=directory,
                tool_name="file_read",
            )
        self.assertTrue(compact["truncated_for_context"])
        self.assertLess(len(compact["preview"]), 6_000)
        self.assertEqual(compact["detail_tool"], "memory_get")

    def test_policy_reprompt_uses_compact_context(self) -> None:
        messages = _compact_reprompt_messages(
            {
                "task": "fix it",
                "plan_summary": "edit module.py",
                "acceptance_criteria": ["works"],
                "verification_commands": ["python -m pytest"],
                "verification_feedback": {"status": "failed"},
                "layered_memory": {"large": "x" * 100_000},
            },
            "Recovery after repeated hard-policy blocks.",
        )
        self.assertEqual(len(messages), 3)
        self.assertNotIn("layered_memory", messages[1].content)
        self.assertIn("explorer", messages[2].content)
        self.assertIn("Repeated".lower(), messages[2].content.lower())

    def test_actor_detects_truncated_tool_calls(self) -> None:
        response = AIMessage(
            content="",
            tool_calls=[{
                "id": "read-1",
                "name": "file_read",
                "args": {"path": "partial.py"},
            }],
            response_metadata={"finish_reason": "length"},
        )
        self.assertEqual(_response_stop_reason(response), "length")
        self.assertTrue(_tool_calls_are_truncated(response))

    def test_actor_model_failure_becomes_loop_result(self) -> None:
        class FailingModel(FakeBoundModel):
            def invoke(self, _messages):
                raise TimeoutError("provider stalled")

        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.actor_node.create_model",
            return_value=FailingModel([]),
        ):
            result = actor_node({
                "task": "build it",
                "runtime": RuntimeState(directory),
                "todos": [],
            })

        self.assertIn("TimeoutError", result["last_actor_summary"])
        self.assertEqual(result["messages"], [])

    def test_planner_reads_todo_write_tool_call(self) -> None:
        response = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "plan-1",
                    "name": "TodoWriteTool",
                    "args": {
                        "plan_summary": "Build and test",
                        "todos": [
                            {"id": "todo-1", "content": "Build", "status": "pending", "note": ""}
                        ],
                        "acceptance_criteria": ["Works"],
                        "verification_commands": ["python -m unittest"],
                    },
                }
            ],
        )
        model = FakeBoundModel([response, AIMessage(content="Plan published.")])
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.multi_agent_supervisor_node.create_model", return_value=model
        ):
            result = multi_agent_supervisor_node(
                {"task": "build it", "runtime": RuntimeState(directory)}
            )

        self.assertEqual(result["plan_summary"], "Build and test")
        self.assertEqual(result["todos"][0]["id"], "todo-1")
        self.assertEqual(
            {tool.name for tool in model.bound_tools},
            {"TodoWriteTool", "CallSearchAgentTool", "CallCodeAgentTool"},
        )

    def test_actor_executes_todo_update_react_call(self) -> None:
        responses = [
            AIMessage(
                content="working",
                tool_calls=[
                    {
                        "id": "update-1",
                        "name": "TodoUpdateTool",
                        "args": {"id": "todo-1", "status": "completed", "note": "done"},
                    }
                ],
            ),
            AIMessage(content="Implemented and checked."),
        ]
        with tempfile.TemporaryDirectory() as directory:
            state = {
                "task": "build it",
                "runtime": RuntimeState(directory),
                "todos": [{"id": "todo-1", "content": "Build", "status": "pending", "note": ""}],
            }
            with patch("tacoagent.graph.actor_node.create_model", return_value=FakeBoundModel(responses)):
                result = actor_node(state)

        self.assertEqual(result["todos"][0]["status"], "completed")
        self.assertEqual(result["last_actor_summary"], "Implemented and checked.")
        self.assertEqual(len(result["messages"]), 3)

    def test_actor_defaults_are_bounded(self) -> None:
        self.assertGreater(DEFAULT_ACTOR_TOKEN_BUDGET, 0)
        self.assertGreater(DEFAULT_ACTOR_MAX_TURNS, 0)
        self.assertGreater(NO_PROGRESS_TURN_LIMIT, 0)

    def test_actor_policy_helpers(self) -> None:
        self.assertIn("test", _protected_path_reason("tests/test_widget.py"))
        self.assertIn("configuration", _protected_path_reason("pytest.ini"))
        self.assertEqual(_protected_path_reason("src/module.py"), "")
        self.assertIn("Absolute", _tool_policy_rejection(
            "file_edit", {"file_path": "C:\\outside\\module.py"}
        ))
        self.assertEqual(_tool_policy_rejection(
            "file_read", {"file_path": "tests/test_widget.py"}
        ), "")
        self.assertEqual(
            _bound_tool_args("file_read", {"max_chars": 99_000}, maximum_deadline=1e18)["max_chars"],
            20_000,
        )
        self.assertEqual(
            _bound_tool_args("command_run", {"command": "pytest", "timeout_seconds": 999}, maximum_deadline=1e18)["timeout_seconds"],
            180,
        )

    def test_actor_policy_blocks_test_file_edits(self) -> None:
        responses = [
            AIMessage(
                content="",
                tool_calls=[{
                    "id": "edit-1",
                    "name": "file_edit",
                    "args": {"file_path": "tests/test_widget.py", "old_text": "a", "new_text": "b"},
                }],
            ),
            AIMessage(content="blocked"),
        ]
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.actor_node.create_model", return_value=FakeBoundModel(responses)
        ):
            result = actor_node({"task": "fix", "runtime": RuntimeState(directory), "todos": []})

        blocked = [
            message for message in result["messages"]
            if isinstance(message, ToolMessage) and "policy_blocked" in message.content
        ]
        self.assertEqual(len(blocked), 1)
        self.assertIn("test", blocked[0].content.lower())

    def test_actor_policy_blocks_absolute_path_edits(self) -> None:
        responses = [
            AIMessage(
                content="",
                tool_calls=[{
                    "id": "edit-1",
                    "name": "file_edit",
                    "args": {"file_path": "C:\\outside\\module.py", "old_text": "a", "new_text": "b"},
                }],
            ),
            AIMessage(content="blocked"),
        ]
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.actor_node.create_model", return_value=FakeBoundModel(responses)
        ):
            result = actor_node({"task": "fix", "runtime": RuntimeState(directory), "todos": []})

        blocked = [
            message for message in result["messages"]
            if isinstance(message, ToolMessage) and "policy_blocked" in message.content
        ]
        self.assertEqual(len(blocked), 1)
        self.assertIn("Absolute paths", blocked[0].content)

    def test_actor_pauses_discovery_until_production_edit(self) -> None:
        offered = []

        class RecordingModel(FakeBoundModel):
            def bind_tools(self, tools):
                offered.append({tool.name for tool in tools})
                return super().bind_tools(tools)

        model = RecordingModel([
            AIMessage(content="", usage_metadata={"input_tokens": 79, "output_tokens": 1, "total_tokens": 80},
                      tool_calls=[{"id": "read", "name": "file_read", "args": {"file_path": "a.py"}}]),
            AIMessage(content="", usage_metadata={"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
                      tool_calls=[{"id": "edit", "name": "file_edit", "args": {
                          "file_path": "a.py", "mode": "exact", "old_text": "x = 1", "new_text": "x = 2",
                      }}]),
            AIMessage(content="done"),
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "a.py")
            path.write_text("x = 1")
            def status(_workspace):
                return {"production_files_changed": path.read_text().strip() == "x = 2"}

            with patch("tacoagent.graph.actor_node.create_model", return_value=model), patch(
                "tacoagent.graph.actor_node.inspect_workspace_patch", side_effect=status
            ):
                actor_node({"task": "fix", "runtime": RuntimeState(directory), "todos": [],
                            "require_production_patch": True, "actor_token_budget": 100})
            self.assertEqual(path.read_text().strip(), "x = 2")
        self.assertIn("explorer", offered[0])
        self.assertNotIn("explorer", offered[1])
        self.assertTrue({"file_read", "file_edit", "test_runner"} <= offered[1])
        self.assertIn("explorer", offered[2])

    def test_actor_allows_many_read_turns_before_edit(self) -> None:
        responses = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(6):
                (root / f"module_{index}.py").write_text(f"value = {index}\n", encoding="utf-8")
                responses.append(AIMessage(
                    content="",
                    tool_calls=[{
                        "id": f"read-{index}",
                        "name": "file_read",
                        "args": {"file_path": f"module_{index}.py"},
                    }],
                ))
            (root / "target.py").write_text("old = 1\n", encoding="utf-8")
            responses.append(AIMessage(
                content="",
                tool_calls=[{
                    "id": "edit-1",
                    "name": "file_edit",
                    "args": {
                        "file_path": "target.py",
                        "mode": "exact",
                        "old_text": "old = 1",
                        "new_text": "old = 2",
                    },
                }],
            ))
            responses.append(AIMessage(content="done"))
            with patch(
                "tacoagent.graph.actor_node.create_model", return_value=FakeBoundModel(responses)
            ):
                result = actor_node({"task": "fix", "runtime": RuntimeState(directory), "todos": []})
            self.assertEqual(
                Path(directory, "target.py").read_text(encoding="utf-8").strip(), "old = 2"
            )

        self.assertEqual(result["last_actor_summary"], "done")
        self.assertFalse(any(
            isinstance(message, ToolMessage) and '"policy_blocked": true' in message.content
            for message in result["messages"]
        ))

    def test_actor_uses_explorer_edit_and_test_runner(self) -> None:
        responses = [
            AIMessage(
                content="",
                tool_calls=[{
                    "id": "explore-1",
                    "name": "explorer",
                    "args": {"query": "needle"},
                }],
            ),
            AIMessage(
                content="",
                tool_calls=[{
                    "id": "edit-1",
                    "name": "file_edit",
                    "args": {
                        "file_path": "module.py",
                        "mode": "exact",
                        "old_text": "needle = 1",
                        "new_text": "needle = 2",
                    },
                }],
            ),
            AIMessage(
                content="",
                tool_calls=[{
                    "id": "test-1",
                    "name": "test_runner",
                    "args": {"command": "python -c \"print('ok')\"", "timeout_seconds": 30},
                }],
            ),
            AIMessage(content="done"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "module.py").write_text("needle = 1\n", encoding="utf-8")
            with patch(
                "tacoagent.graph.actor_node.create_model", return_value=FakeBoundModel(responses)
            ):
                result = actor_node({"task": "fix", "runtime": RuntimeState(directory), "todos": []})
            self.assertEqual(
                Path(directory, "module.py").read_text(encoding="utf-8").strip(), "needle = 2"
            )

        self.assertEqual(result["last_actor_summary"], "done")
        self.assertEqual(len(result["actor_verification_results"]), 1)
        self.assertEqual(result["actor_verification_results"][0]["status"], "passed")

    def test_actor_respects_turn_budget(self) -> None:
        responses = [
            AIMessage(
                content="",
                tool_calls=[{
                    "id": "update-1",
                    "name": "TodoUpdateTool",
                    "args": {"id": "todo-1", "status": "completed", "note": ""},
                }],
            ),
        ]
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.actor_node.create_model", return_value=FakeBoundModel(responses)
        ):
            result = actor_node({
                "task": "fix",
                "runtime": RuntimeState(directory),
                "todos": [{"id": "todo-1", "content": "Build", "status": "pending", "note": ""}],
                "actor_max_turns": 1,
            })

        self.assertEqual(result["actor_usage"]["turns"], 1)
        self.assertNotIn("actor_phase_usage", result)

    def test_supervisor_refuses_delegation_after_the_step_budget(self) -> None:
        responses = [
            AIMessage(
                content="",
                tool_calls=[{
                    "id": "plan", "name": "TodoWriteTool",
                    "args": {
                        "plan_summary": "one step only",
                        "todos": [{"id": "todo-1", "content": "Build", "status": "pending", "note": ""}],
                        "acceptance_criteria": ["verified"],
                        "verification_commands": ["python -m unittest"],
                    },
                }],
            ),
            AIMessage(content="", tool_calls=[{
                "id": "code-1", "name": "CallCodeAgentTool",
                "args": {"instruction": "first step"},
            }]),
            AIMessage(content="", tool_calls=[{
                "id": "code-2", "name": "CallCodeAgentTool",
                "args": {"instruction": "second step"},
            }]),
            AIMessage(content="budget reached"),
        ]
        code_result = {
            "ok": True, "summary": "step done", "todos": [], "messages": [],
            "tool_events": [], "patch_status": {"production_files_changed": ["widget.py"]},
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "tacoagent.graph.multi_agent_supervisor_node.create_model",
                return_value=FakeBoundModel(responses),
            ),
            patch(
                "tacoagent.graph.multi_agent_supervisor_node.run_code_agent",
                return_value=code_result,
            ) as run_code,
        ):
            result = multi_agent_supervisor_node({
                "task": "build it",
                "runtime": RuntimeState(directory),
                "step_budget": {"max_specialist_calls": 1},
            })

        self.assertEqual(run_code.call_count, 1)
        refusals = [
            event for event in result["messages"]
            if getattr(event, "name", "") == "CallCodeAgentTool"
            and "budget" in str(getattr(event, "content", ""))
        ]
        self.assertTrue(refusals)
        self.assertEqual(result["coordination_phase"], "implementing")

    def test_supervisor_planner_delegates_search_then_code(self) -> None:
        responses = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "plan",
                        "name": "TodoWriteTool",
                        "args": {
                            "plan_summary": "Research then implement",
                            "todos": [
                                {"id": "todo-1", "content": "Build", "status": "pending", "note": ""}
                            ],
                            "acceptance_criteria": ["verified"],
                            "verification_commands": ["python -m unittest"],
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "search",
                        "name": "CallSearchAgentTool",
                        "args": {"instruction": "find official facts"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "code",
                        "name": "CallCodeAgentTool",
                        "args": {"instruction": "implement using the research"},
                    }
                ],
            ),
            AIMessage(content="Specialists completed the planned work."),
        ]
        search_result = {
            "ok": True,
            "summary": "Official research",
            "sources": [{"title": "Docs", "url": "https://example.com/docs"}],
            "messages": [],
            "tool_events": [],
        }
        code_message = AIMessage(content="code specialist output")
        code_result = {
            "ok": True,
            "summary": "Implemented",
            "todos": [
                {"id": "todo-1", "content": "Build", "status": "completed", "note": "done"}
            ],
            "messages": [code_message],
            "tool_events": [],
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "tacoagent.graph.multi_agent_supervisor_node.create_model",
                return_value=FakeBoundModel(responses),
            ),
            patch(
                "tacoagent.graph.multi_agent_supervisor_node.run_search_agent",
                return_value=search_result,
            ),
            patch(
                "tacoagent.graph.multi_agent_supervisor_node.run_code_agent",
                return_value=code_result,
            ),
        ):
            result = multi_agent_supervisor_node(
                {"task": "research and build", "runtime": RuntimeState(directory)}
            )

        self.assertEqual(result["research_notes"], "Official research")
        self.assertEqual(result["sources"][0]["url"], "https://example.com/docs")
        self.assertEqual(result["todos"][0]["status"], "completed")
        self.assertEqual(result["code_agent_summary"], "Implemented")
        self.assertEqual(
            [handoff["to_agent"] for handoff in result["agent_handoffs"]],
            ["searchAgent", "codeAgent"],
        )
        # messages 隔离：supervisor 只保留自己的 planner + tool_call/tool_message，
        # 不合并 specialist 内部消息（code_message 不应出现）
        self.assertNotIn(code_message, result["messages"])
        # 结构化 handoff contract：每条 handoff 必须带 cost/scope/status/session_turn/turn_index
        for handoff in result["agent_handoffs"]:
            self.assertIn("cost", handoff)
            self.assertIn("tokens", handoff["cost"])
            self.assertIn("turns", handoff["cost"])
            self.assertIn("scope", handoff)
            self.assertIn("status", handoff)
            self.assertIn("session_turn", handoff)
            self.assertIn("turn_index", handoff)
            self.assertIn("triggered_auto_handoff", handoff)
            # blockers 只允许出现在 deliverables 里（schema 不声明顶层字段）
            self.assertNotIn("blockers", handoff)
            self.assertNotIn("scope_truncated", handoff)
        # 契约发布后，专家 scope 必须带上当前工件
        code_handoff = result["agent_handoffs"][-1]
        self.assertEqual(code_handoff["scope"]["task_contract"]["version"], 1)
        self.assertIn("plan", code_handoff["scope"])
        self.assertEqual(result["supervisor_summary"], "Specialists completed the planned work.")
        # 工件交接：契约、计划、当前步骤都以带版本/哈希的结构化产物发布
        self.assertEqual(result["coordination_phase"], "implementing")
        self.assertEqual(result["task_contract"]["kind"], "task_contract")
        self.assertEqual(
            result["task_contract"]["payload"]["acceptance_criteria"], ["verified"]
        )
        self.assertEqual(
            result["plan_artifact"]["payload"]["steps"][0]["id"], "todo-1"
        )
        self.assertEqual(result["current_step"]["payload"]["agent"], "codeAgent")

    def test_verifier_combines_review_and_command_results(self) -> None:
        review = AIMessage(
            content='{"passed":true,"reason":"ok","checks":[],"recommended_next_instruction":""}'
        )
        with tempfile.TemporaryDirectory() as directory:
            state = {
                "runtime": RuntimeState(directory),
                "verification_commands": ["python -c \"print('ok')\""],
                "todos": [{"id": "todo-1", "content": "Build", "status": "in_progress", "note": ""}],
                "attempts": 0,
            }
            with patch("tacoagent.graph.verifier_node.create_model", return_value=FakeBoundModel([review])):
                result = verifier_node(state)

        self.assertTrue(result["passed"])
        self.assertTrue(result["verification_results"][0]["ok"])
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["todos"][0]["status"], "completed")

    def test_verifier_reuses_actor_command_result_and_reviews_once(self) -> None:
        review = AIMessage(
            content='{"passed":true,"reason":"ok","checks":[],"recommended_next_instruction":""}'
        )
        model = FakeBoundModel([review])
        command = "python -m pytest test_widget.py"
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.verifier_node.create_model", return_value=model
        ), patch("tacoagent.graph.verification_env.invoke_tool") as invoke:
            result = verifier_node({
                "runtime": RuntimeState(directory),
                "verification_commands": [command],
                "actor_verification_results": [{
                    "command": command, "ok": True, "status": "passed",
                    "category": "command_passed", "exit_code": 0,
                    "stdout": "1 passed", "stderr": "",
                }],
            })

        invoke.assert_not_called()
        self.assertEqual(model.invoke_count, 1)
        self.assertTrue(result["passed"])

    def test_verifier_skips_model_for_failed_command_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.verifier_node.create_model"
        ) as create:
            result = verifier_node({
                "runtime": RuntimeState(directory),
                "actor_verification_results": [{
                    "command": "pytest", "ok": False, "status": "failed",
                    "category": "command_failed", "exit_code": 1,
                    "stdout": "FAILED test_widget", "stderr": "",
                }],
            })

        create.assert_not_called()
        self.assertFalse(result["passed"])
        self.assertEqual(result["verification_status"], "failed")

    def test_verifier_rejects_unexecuted_target_tests(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.verifier_node._run_verification_commands", return_value=[]
        ), patch("tacoagent.graph.verifier_node.create_model") as create:
            result = verifier_node({
                "runtime": RuntimeState(directory),
                "target_test_commands": ["python -m pytest 'a.py::test_x' -q"],
            })

        create.assert_not_called()
        self.assertFalse(result["passed"])
        self.assertEqual(result["verification_status"], "failed")
        self.assertIn("not executed", result["verifier_summary"])

    def test_verifier_target_failure_overrides_model_approval(self) -> None:
        command = "python -m pytest 'a.py::test_x' -q"
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.verifier_node._run_verification_commands",
            return_value=[{
                "command": command, "ok": False, "status": "failed",
                "category": "command_failed", "exit_code": 1,
                "stdout": "FAILED a.py::test_x", "stderr": "",
            }],
        ), patch("tacoagent.graph.verifier_node.create_model") as create:
            result = verifier_node({
                "runtime": RuntimeState(directory),
                "target_test_commands": [command],
            })

        create.assert_not_called()
        self.assertFalse(result["passed"])
        self.assertEqual(result["verification_status"], "failed")

    def test_verifier_target_failure_injects_failure_evidence(self) -> None:
        command = "python -m pytest 'a.py::test_x' -q"
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.verifier_node._run_verification_commands",
            return_value=[{
                "command": command, "ok": False, "status": "failed",
                "category": "command_failed", "exit_code": 1,
                "stdout": (
                    "ImportError while loading conftest 'a.py'.\n"
                    "E   ImportError: cannot import name 'NdarrayMixin'\n"
                    "FAILED a.py::test_x"
                ),
                "stderr": "",
            }],
        ), patch("tacoagent.graph.verifier_node.create_model") as create:
            result = verifier_node({
                "runtime": RuntimeState(directory),
                "target_test_commands": [command],
            })

        create.assert_not_called()
        self.assertFalse(result["passed"])
        self.assertIn("cannot import name 'NdarrayMixin'", result["last_error"])
        self.assertIn(
            "cannot import name 'NdarrayMixin'",
            result["verification_feedback"]["recommended_instruction"],
        )

    def test_verifier_target_pass_does_not_need_model_approval(self) -> None:
        command = "python -m pytest 'a.py::test_x' -q"
        review = AIMessage(
            content='{"passed":false,"reason":"unsure","checks":[],"recommended_next_instruction":"do more"}'
        )
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.verifier_node.create_model", return_value=FakeBoundModel([review])
        ), patch(
            "tacoagent.graph.verifier_node.inspect_workspace_patch",
            return_value={"production_files_changed": ["astropy/table/table.py"]},
        ):
            result = verifier_node({
                "runtime": RuntimeState(directory),
                "require_production_patch": True,
                "target_test_commands": [command],
                "actor_verification_results": [{
                    "command": command, "ok": True, "status": "passed",
                    "category": "command_passed", "exit_code": 0,
                    "stdout": "1 passed", "stderr": "",
                }],
            })

        self.assertTrue(result["passed"])
        self.assertEqual(result["verification_status"], "passed")

    def test_verifier_route(self) -> None:
        self.assertEqual(verifier_route({"passed": True}), "final")
        self.assertEqual(verifier_route({"verification_status": "blocked"}), "final")
        self.assertEqual(verifier_route({"verification_status": "timed_out"}), "final")
        self.assertEqual(verifier_route({"verification_status": "not_verified"}), "final")
        self.assertEqual(verifier_route({"attempts": 3, "max_attempts": 3}), "final")
        self.assertEqual(verifier_route({"attempts": 1, "max_attempts": 3}), "actor")

    def test_verification_status_distinguishes_environment_blocker(self) -> None:
        status, category = _verification_status({
            "ok": False,
            "stderr": "ModuleNotFoundError: No module named 'hypothesis'",
        })
        self.assertEqual(status, "blocked")
        self.assertEqual(category, "environment_unavailable")

    def test_verification_status_preserves_real_test_failure(self) -> None:
        status, category = _verification_status({
            "ok": False,
            "stderr": "FAILED test_widget.py::test_value - assert 1 == 2",
        })
        self.assertEqual(status, "failed")
        self.assertEqual(category, "command_failed")

    def test_verification_feedback_is_structured_and_concise(self) -> None:
        feedback = build_verification_feedback(
            [{
                "command": "python -m unittest",
                "status": "failed",
                "category": "command_failed",
                "exit_code": 1,
                "stdout": "noise\nFAILED test_widget - assert 1 == 2\n" + "x" * 4000,
                "stderr": "",
            }],
            [{"name": "behavior", "passed": False, "detail": "wrong value"}],
            recommended_instruction="Fix only the failing behavior",
        )
        self.assertEqual(feedback["failed_commands"][0]["status"], "failed")
        self.assertIn("FAILED test_widget", feedback["failed_commands"][0]["evidence"])
        self.assertLessEqual(len(feedback["failed_commands"][0]["evidence"]), 1800)
        self.assertEqual(feedback["failed_checks"][0]["name"], "behavior")

    def test_only_productive_tools_count_as_actor_progress(self) -> None:
        detector = ProgressDetector(no_progress_turn_limit=2)
        self.assertTrue(detector.record_tool_result(
            "file_read", {"file_path": "a.py"}, {"ok": True, "content": "x"}
        ))
        self.assertFalse(detector.last_result_productive)
        self.assertFalse(detector.has_productive_progress)
        self.assertTrue(detector.record_tool_result(
            "file_edit", {"file_path": "a.py"}, {"ok": True}
        ))
        self.assertTrue(detector.last_result_productive)
        self.assertTrue(detector.has_productive_progress)
        self.assertFalse(detector.record_tool_result(
            "command_run", {"command": "pytest"}, {"ok": False, "stderr": "boom"}
        ))
        self.assertFalse(detector.last_result_productive)

    def test_actor_context_compacts_old_tool_history(self) -> None:
        messages: list[object] = [
            SystemMessage(content="system"),
            HumanMessage(content="task"),
            HumanMessage(content="policy"),
        ]
        for index in range(20):
            call_id = f"call-{index}"
            messages.append(AIMessage(
                content="",
                tool_calls=[{
                    "name": "file_read",
                    "args": {"file_path": f"module_{index}.py"},
                    "id": call_id,
                }],
            ))
            messages.append(ToolMessage(
                content=json.dumps({"ok": True, "content": "x" * 4_000}),
                tool_call_id=call_id,
                name="file_read",
            ))
        before = estimate_context_tokens(messages)
        compacted, stats = compact_actor_messages(
            messages, token_limit=1_000, keep_recent=6
        )
        self.assertIsNotNone(stats)
        self.assertLess(len(compacted), len(messages))
        self.assertEqual(compacted[0].content, "system")
        self.assertEqual(compacted[1].content, "task")
        self.assertEqual(compacted[2].content, "policy")
        self.assertNotIsInstance(compacted[3], ToolMessage)
        self.assertLess(stats["after_tokens"], before)
        self.assertLess(estimate_context_tokens(compacted), before)

    def test_actor_context_keeps_short_history_untouched(self) -> None:
        messages: list[object] = [
            SystemMessage(content="system"),
            HumanMessage(content="task"),
            HumanMessage(content="policy"),
            AIMessage(content="thinking"),
        ]
        compacted, stats = compact_actor_messages(messages, token_limit=1)
        self.assertIsNone(stats)
        self.assertEqual(compacted, messages)


if __name__ == "__main__":
    unittest.main()
