from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from tacoagent.core.runtime import RuntimeState, bind_runtime, current_runtime
from tacoagent.workflow.driver import prepare_workflow_run, stream_graph_workflow
from tacoagent.workflow.multi_agent_workflow import build_multi_agent_workflow
from tacoagent.workflow.single_agent_workflow import build_workflow, stream_workflow_events


class WorkflowDriverRuntimeTests(unittest.TestCase):
    def test_runtime_is_bound_without_being_stored_in_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            task = "runtime injection"
            runtime, recorder, checkpoint = prepare_workflow_run(
                directory, task, checkpoint_mode="off"
            )
            seen: dict[str, object] = {}

            class FakeGraph:
                def stream(self, inputs, **_kwargs):
                    seen["inputs"] = dict(inputs)
                    seen["runtime"] = current_runtime()
                    yield {
                        "type": "updates",
                        "data": {"chat_responder": {"final_answer": "done"}},
                    }

            events = list(
                stream_graph_workflow(
                    task=task,
                    workflow="single-agent",
                    record_scope="graph",
                    runtime=runtime,
                    inputs={"task": task, "runtime": runtime},
                    recorder=recorder,
                    checkpoint=checkpoint,
                    graph=FakeGraph(),
                    translate=lambda node, payload: {
                        "type": "final_answer",
                        "content": payload.get("final_answer", ""),
                    },
                    completed_nodes={"chat_responder"},
                )
            )

        self.assertNotIn("runtime", seen["inputs"])
        self.assertIs(seen["runtime"], runtime)
        self.assertTrue(any(event.get("type") == "final_answer" for event in events))
        self.assertIsNone(current_runtime())


class GraphWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.router_patch = patch(
            "tacoagent.workflow.single_agent_workflow.intent_router_node",
            lambda _state: {"intent_route": "workflow", "intent_confidence": 1.0},
        )
        self.router_patch.start()

    def tearDown(self) -> None:
        self.router_patch.stop()

    def test_pass_path_runs_planner_actor_verifier_and_final(self) -> None:
        visits: list[str] = []

        def planner(_state):
            visits.append("planner")
            return {"plan_summary": "plan", "todos": [], "context_next_node": "actor"}

        def verifier(state):
            visits.append("verifier")
            return {"passed": True, "attempts": int(state.get("attempts", 0)) + 1}

        def actor(_state):
            visits.append("actor")
            return {"last_actor_summary": "implemented"}

        with (
            patch("tacoagent.workflow.single_agent_workflow.single_agent_planner_node", planner),
            patch("tacoagent.workflow.single_agent_workflow.actor_node", actor),
            patch(
                "tacoagent.workflow.single_agent_workflow.context_monitor_node",
                lambda state: {
                    "context_should_compress": False,
                    "context_next_node": state.get("context_next_node", "actor"),
                },
            ),
            patch("tacoagent.workflow.single_agent_workflow.verifier_node", verifier),
        ):
            result = build_workflow().invoke({"task": "test", "attempts": 0, "max_attempts": 3})

        self.assertEqual(visits, ["planner", "actor", "verifier"])
        self.assertTrue(result["passed"])
        self.assertIn("completed and verified", result["final_answer"])

    def test_failed_verification_retries_actor_directly(self) -> None:
        visits: list[str] = []

        def planner(_state):
            visits.append("planner")
            return {"plan_summary": "revised plan", "todos": [], "context_next_node": "actor"}

        def verifier(state):
            visits.append("verifier")
            attempts = int(state.get("attempts", 0)) + 1
            return {
                "passed": attempts >= 2,
                "attempts": attempts,
                "last_error": "fix the failing check" if attempts < 2 else "",
            }

        def actor(_state):
            visits.append("actor")
            return {"last_actor_summary": "implementation"}

        with (
            patch("tacoagent.workflow.single_agent_workflow.single_agent_planner_node", planner),
            patch("tacoagent.workflow.single_agent_workflow.actor_node", actor),
            patch(
                "tacoagent.workflow.single_agent_workflow.context_monitor_node",
                lambda state: {
                    "context_should_compress": False,
                    "context_next_node": state.get("context_next_node", "actor"),
                },
            ),
            patch("tacoagent.workflow.single_agent_workflow.verifier_node", verifier),
        ):
            result = build_workflow().invoke({"task": "test", "attempts": 0, "max_attempts": 3})

        self.assertEqual(
            visits,
            ["planner", "actor", "verifier", "actor", "verifier"],
        )
        self.assertEqual(result["attempts"], 2)
        self.assertTrue(result["passed"])

    def test_failed_workflow_stops_at_max_attempts(self) -> None:
        def verifier(state):
            return {
                "passed": False,
                "attempts": int(state.get("attempts", 0)) + 1,
                "last_error": "still failing",
            }

        with (
            patch("tacoagent.workflow.single_agent_workflow.single_agent_planner_node", lambda _state: {"todos": [], "context_next_node": "actor"}),
            patch("tacoagent.workflow.single_agent_workflow.actor_node", lambda _state: {}),
            patch(
                "tacoagent.workflow.single_agent_workflow.context_monitor_node",
                lambda state: {
                    "context_should_compress": False,
                    "context_next_node": state.get("context_next_node", "actor"),
                },
            ),
            patch("tacoagent.workflow.single_agent_workflow.verifier_node", verifier),
        ):
            result = build_workflow().invoke({"task": "test", "attempts": 0, "max_attempts": 2})

        self.assertFalse(result["passed"])
        self.assertEqual(result["attempts"], 2)
        self.assertIn("did not pass verification", result["final_answer"])

    def test_stream_records_every_node_output_in_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as directory, (
            patch(
                "tacoagent.workflow.single_agent_workflow.single_agent_planner_node",
                lambda _state: {"plan_summary": "plan", "todos": [], "context_next_node": "actor"},
            )
        ), patch(
            "tacoagent.workflow.single_agent_workflow.actor_node",
            lambda _state: {"last_actor_summary": "done", "todos": []},
        ), patch(
            "tacoagent.workflow.single_agent_workflow.context_monitor_node",
            lambda state: {
                "context_should_compress": False,
                "context_next_node": state.get("context_next_node", "actor"),
            },
        ), patch(
            "tacoagent.workflow.single_agent_workflow.verifier_node",
            lambda _state: {"passed": True, "attempts": 1},
        ):
            events = list(
                stream_workflow_events("task", workspace=directory, max_attempts=2)
            )
            trace_root = next((Path(directory) / ".tacoagent" / "traces").glob("trace-*"))
            log_text = (trace_root / "events.jsonl").read_text(encoding="utf-8")
            checkpoint = json.loads(
                (Path(directory) / ".tacoagent" / "checkpoints" / "checkpoint.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertFalse(
                (Path(directory) / ".tacoagent" / "workflow_events.jsonl").exists()
            )

        starts = [event["node"] for event in events if event["type"] == "node_start"]
        outputs = [event["node"] for event in events if event["type"] == "node_output"]
        self.assertEqual(
            starts, ["intent_router", "single_agent_planner", "context_monitor", "actor", "verifier", "final"]
        )
        self.assertEqual(outputs, starts)
        checkpoint_events = [event for event in events if event["type"] == "checkpoint_saved"]
        self.assertEqual(
            [event["latest_node"] for event in checkpoint_events],
            starts,
        )
        self.assertEqual(checkpoint["status"], "completed")
        self.assertEqual(checkpoint["latest_node"], "final")
        self.assertEqual(checkpoint["resume_state"]["attempts"], 1)
        self.assertTrue(checkpoint["resume_state"]["passed"])
        records = [json.loads(line) for line in log_text.splitlines()]
        self.assertEqual(records[0]["type"], "session")
        run_start = next(record for record in records if record["type"] == "turn/start")
        self.assertEqual(run_start["data"]["workflow"], "single-agent")
        node_records = [record for record in records if record.get("type") == "step/end"]
        self.assertTrue(all(record["data"]["workflow"] == "graph" for record in node_records))
        self.assertEqual(
            [record["data"]["node"] for record in node_records],
            starts,
        )


class DynamicMultiAgentGraphTests(unittest.TestCase):
    """The multi-agent profile chooses every hop at runtime (no static DAG)."""

    def test_graph_declares_only_the_entry_edge(self) -> None:
        graph = build_multi_agent_workflow()
        self.assertEqual(set(graph.builder.edges), {("__start__", "intent_router")})
        self.assertEqual(dict(graph.builder.branches), {})

    def test_failed_verification_compresses_before_the_supervisor_retry(self) -> None:
        visits: list[str] = []

        def router(_state):
            visits.append("intent_router")
            return {"intent_route": "workflow"}

        def supervisor(_state):
            visits.append("multi_agent_supervisor")
            return {"todos": [], "context_next_node": "verifier"}

        def monitor(state):
            visits.append("context_monitor")
            return {
                "context_should_compress": False,
                "context_next_node": state.get("context_next_node", "verifier"),
            }

        def compressor(_state):
            visits.append("context_compressor")
            return {"context_should_compress": False}

        def verifier(state):
            visits.append("verifier")
            attempts = int(state.get("attempts", 0)) + 1
            return {
                "passed": attempts >= 2,
                "attempts": attempts,
                "last_error": "fix the failing check" if attempts < 2 else "",
            }

        with (
            patch("tacoagent.workflow.multi_agent_workflow.intent_router_node", router),
            patch("tacoagent.workflow.multi_agent_workflow.multi_agent_supervisor_node", supervisor),
            patch("tacoagent.workflow.multi_agent_workflow.context_monitor_node", monitor),
            patch("tacoagent.workflow.multi_agent_workflow.context_compressor_node", compressor),
            patch("tacoagent.workflow.multi_agent_workflow.verifier_node", verifier),
        ):
            result = build_multi_agent_workflow().invoke(
                {"task": "test", "attempts": 0, "max_attempts": 3}
            )

        self.assertEqual(
            visits,
            [
                "intent_router",
                "multi_agent_supervisor",
                "context_monitor",
                "verifier",
                "context_compressor",
                "multi_agent_supervisor",
                "context_monitor",
                "verifier",
            ],
        )
        self.assertTrue(result["passed"])
        self.assertIn("completed and verified", result["final_answer"])

    def test_environment_failure_is_terminal_for_the_multi_agent_graph(self) -> None:
        visits: list[str] = []

        def router(_state):
            visits.append("intent_router")
            return {"intent_route": "workflow"}

        def supervisor(_state):
            visits.append("multi_agent_supervisor")
            return {"todos": [], "context_next_node": "verifier"}

        def monitor(state):
            visits.append("context_monitor")
            return {
                "context_should_compress": False,
                "context_next_node": state.get("context_next_node", "verifier"),
            }

        def compressor(_state):
            visits.append("context_compressor")
            return {"context_should_compress": False}

        def verifier(_state):
            visits.append("verifier")
            # Only an actionable failure may retry; an unavailable toolchain is
            # reported instead of spending another attempt.
            return {
                "passed": False,
                "attempts": 1,
                "failure_class": "environment",
                "last_error": "No module named foo",
                "retry_decision": {
                    "should_retry": False, "action": "report_environment",
                },
                "coordination_phase": "stopped",
            }

        with (
            patch("tacoagent.workflow.multi_agent_workflow.intent_router_node", router),
            patch("tacoagent.workflow.multi_agent_workflow.multi_agent_supervisor_node", supervisor),
            patch("tacoagent.workflow.multi_agent_workflow.context_monitor_node", monitor),
            patch("tacoagent.workflow.multi_agent_workflow.context_compressor_node", compressor),
            patch("tacoagent.workflow.multi_agent_workflow.verifier_node", verifier),
        ):
            result = build_multi_agent_workflow().invoke(
                {"task": "test", "attempts": 0, "max_attempts": 3}
            )

        self.assertEqual(
            visits,
            ["intent_router", "multi_agent_supervisor", "context_monitor", "verifier"],
        )
        self.assertFalse(result["passed"])
        self.assertIn("Failure class: environment", result["final_answer"])
        self.assertIn("Stop reason: report_environment", result["final_answer"])

    def test_chat_route_stops_before_the_supervisor(self) -> None:
        visits: list[str] = []

        def supervisor(_state):
            visits.append("multi_agent_supervisor")
            return {"todos": []}

        with (
            patch(
                "tacoagent.workflow.multi_agent_workflow.intent_router_node",
                lambda _state: {"intent_route": "chat", "intent_confidence": 1.0},
            ),
            patch(
                "tacoagent.workflow.multi_agent_workflow.chat_responder_node",
                lambda _state: {"final_answer": "hello there"},
            ),
            patch("tacoagent.workflow.multi_agent_workflow.multi_agent_supervisor_node", supervisor),
        ):
            result = build_multi_agent_workflow().invoke({"task": "hi", "max_attempts": 2})

        self.assertEqual(visits, [])
        self.assertEqual(result["final_answer"], "hello there")

    def test_interrupt_mode_pauses_before_supervisor_hands_off(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = RuntimeState(directory, approval_mode="interrupt", trace_id="thread-approval")
            config = {"configurable": {"thread_id": "thread-approval"}}
            with (
                bind_runtime(runtime),
                patch(
                    "tacoagent.workflow.multi_agent_workflow.intent_router_node",
                    lambda _state: {"intent_route": "workflow", "intent_confidence": 1.0},
                ),
                patch(
                    "tacoagent.workflow.multi_agent_workflow.multi_agent_supervisor_node",
                    lambda _state: {
                        "todos": [],
                        "context_next_node": "verifier",
                        "verification_commands": ["npm install react"],
                    },
                ),
                patch(
                    "tacoagent.workflow.multi_agent_workflow.context_monitor_node",
                    lambda state: {
                        "context_should_compress": False,
                        "context_next_node": state.get("context_next_node", "verifier"),
                    },
                ),
                patch(
                    "tacoagent.workflow.multi_agent_workflow.verifier_node",
                    lambda _state: {"passed": True, "attempts": 1},
                ),
            ):
                graph = build_multi_agent_workflow(
                    checkpointer=InMemorySaver(), include_approval=True
                )
                paused = [
                    node
                    for chunk in graph.stream({"task": "x", "max_attempts": 2}, config=config)
                    for node in chunk
                ]
                self.assertIn("__interrupt__", paused)
                self.assertEqual(graph.get_state(config).next, ("approval",))
                resumed = [
                    node
                    for chunk in graph.stream(
                        Command(resume={"approved": True}), config=config
                    )
                    for node in chunk
                ]
                self.assertIn("final", resumed)
            self.assertTrue(graph.get_state(config).values["passed"])


if __name__ == "__main__":
    unittest.main()
