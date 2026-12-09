"""Append-only run log: session header, replay, and request-boundary logging."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import HumanMessage, messages_to_dict

from tacoagent.core.checkpoint import CheckpointManager, rebuild_state_from_run_log
from tacoagent.core.codec import (
    decode_state,
    decode_update,
    encode_state,
    encode_update,
    serialize_for_log,
)
from tacoagent.core.model import iter_model_stream
from tacoagent.core.run_log import (
    SCHEMA_VERSION,
    RunLog,
    bind_node,
    bind_run_log,
    derive_messages,
    get_run_log,
    trace_dir,
)
from tacoagent.core.runtime import RuntimeState
from tacoagent.core.trace import TraceRecorder


class FakeResponse:
    content = "ok"
    tool_calls: list[dict] = []
    usage_metadata = {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}


class FakeAgent:
    def invoke(self, _messages):
        return FakeResponse()


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class RunLogTests(unittest.TestCase):
    def test_session_header_precedes_namespaced_events(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = RunLog(Path(directory), "trace-a")
            first = log.append("run_start", {"type": "run_start", "workflow": "w", "task": "t"})
            second = log.append("tool_call", {"type": "tool_call", "name": "BashTool"})
            events = _read(log.path)

        header, start, call = events
        self.assertEqual(header["type"], "session")
        self.assertEqual(header["version"], SCHEMA_VERSION)
        self.assertEqual(header["id"], "trace-a")
        self.assertIsInstance(header["createdAt"], int)
        self.assertTrue(header["cwd"])
        self.assertEqual(start["type"], "turn/start")
        self.assertEqual(start["seq"], 1)
        self.assertIsInstance(start["time"], int)
        self.assertEqual(start["data"]["workflow"], "w")
        self.assertEqual(call["type"], "tool/call")
        self.assertEqual(call["seq"], 2)
        self.assertEqual(call["data"]["name"], "BashTool")
        # v1 envelope fields are gone from events.jsonl.
        self.assertNotIn("kind", start)
        self.assertNotIn("event_id", start)
        self.assertEqual(first["seq"], 1)
        self.assertEqual(second["seq"], 2)

    def test_header_is_written_once_when_log_reopened(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = RunLog(Path(directory), "trace-reopen")
            first.append("custom", {"type": "custom", "index": 0})
            reopened = RunLog(Path(directory), "trace-reopen")
            reopened.append("custom", {"type": "custom", "index": 1})
            events = _read(first.path)

        self.assertEqual([event["type"] for event in events].count("session"), 1)
        self.assertEqual([event["seq"] for event in events[1:]], [1, 2])

    def test_get_run_log_is_shared_per_trace_dir(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = trace_dir(Path(directory), "trace-shared")
            first = get_run_log(root, "trace-shared")
            second = get_run_log(root, "trace-shared")
            disabled = get_run_log(root, "trace-shared", enabled=False)

        self.assertIs(first, second)
        self.assertIsNone(disabled)

    def test_graph_updates_keep_structured_messages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = RuntimeState(directory, trace_id="trace-msg")
            trace = TraceRecorder(runtime, task="msg")
            trace.start({"task": "msg", "workflow": "test"})
            trace.record_graph_update(
                {"actor": {"messages": [HumanMessage(content="hello")], "attempts": 1}}
            )
            trace.end(status="completed", latest_node="actor", final_state={})
            events = _read(trace.root / "events.jsonl")

        graph_event = next(event for event in events if event["type"] == "state/update")
        message = graph_event["data"]["update"]["actor"]["messages"][0]
        self.assertEqual(message["type"], "human")
        self.assertEqual(message["data"]["content"], "hello")

    def test_trace_off_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = RuntimeState(directory, trace_mode="off")
            trace = TraceRecorder(runtime, task="off")
            self.assertIsNone(trace.log)
            trace.start({"task": "off"})
            trace.end(status="completed", latest_node=None, final_state={})
            self.assertFalse(trace.root.exists())

    def test_iter_events_skips_header_and_supports_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = RunLog(Path(directory), "trace-boundary")
            for index in range(5):
                log.append("custom", {"type": "custom", "index": index})
            events = list(log.iter_events(until_seq=3))

        self.assertEqual([event["seq"] for event in events], [1, 2, 3])


class DerivedMessageSurfaceTests(unittest.TestCase):
    def test_projects_user_assistant_and_tool_messages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = RunLog(Path(directory), "trace-surface")
            log.append("user_message", {"type": "user_message", "content": "hi"})
            log.append(
                "model_response",
                {
                    "type": "model_response",
                    "node": "actor",
                    "content": "edited",
                    "tool_calls": [{"name": "FileEditTool", "args": {"file_path": "a.py"}}],
                },
            )
            log.append(
                "tool_result",
                {
                    "type": "tool_result",
                    "node": "actor",
                    "name": "FileEditTool",
                    "result": {"ok": True},
                },
            )
            messages = derive_messages(log)

        self.assertEqual([message["role"] for message in messages], ["user", "assistant", "tool"])
        self.assertEqual(messages[0]["content"], "hi")
        self.assertEqual(messages[1]["tool_calls"][0]["name"], "FileEditTool")
        self.assertEqual(json.loads(messages[2]["content"]), {"ok": True})

    def test_surface_replace_hides_source_events(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = RunLog(Path(directory), "trace-replace")
            log.append("user_message", {"type": "user_message", "content": "old"})
            log.append("model_response", {"type": "model_response", "content": "reply"})
            log.append(
                "user_message",
                {
                    "type": "user_message",
                    "content": "new",
                    "surfaceOp": "replace",
                    "sourceEventSeqs": [1],
                },
            )
            messages = derive_messages(log)

        self.assertEqual([message["content"] for message in messages], ["reply", "new"])


class LegacyLogCompatibilityTests(unittest.TestCase):
    def test_v1_flat_log_replays_into_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            records = [
                {
                    "schema_version": 1,
                    "seq": 1,
                    "kind": "run_start",
                    "type": "run_start",
                    "task": "legacy",
                    "inputs": {
                        "task": "legacy",
                        "messages": messages_to_dict([HumanMessage(content="start")]),
                    },
                },
                {
                    "schema_version": 1,
                    "seq": 2,
                    "kind": "graph_update",
                    "type": "graph_update",
                    "update": {"planner": {"attempts": 5}},
                },
            ]
            path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            log = RunLog(Path(directory), "trace-v1")
            state = rebuild_state_from_run_log(
                log, None, since_seq=-1, include_run_start=True
            )

        self.assertEqual(state["attempts"], 5)
        self.assertEqual(state["messages"][0].content, "start")


class ResumeReplayTests(unittest.TestCase):
    def test_checkpoint_resume_replays_events_after_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = RuntimeState(directory, trace_id="trace-replay")
            trace = TraceRecorder(runtime, task="replay")
            trace.start({"task": "replay", "workflow": "test"})
            trace.record_graph_update({"planner": {"attempts": 1}})
            checkpoint = CheckpointManager(runtime, task="replay")
            checkpoint.save(
                {
                    "task": "replay",
                    "runtime": runtime,
                    "messages": [HumanMessage(content="hi")],
                    "attempts": 1,
                },
                latest_node="planner",
                snapshot_workspace=False,
            )
            payload = json.loads(
                (checkpoint.root / "checkpoint.json").read_text(encoding="utf-8")
            )
            # A later node update lands in the log after the snapshot.
            trace.record_graph_update({"verifier": {"attempts": 2, "passed": True}})

            inputs, _event = CheckpointManager.load_resume_inputs(runtime)

        self.assertEqual(payload["trace_id"], "trace-replay")
        self.assertGreaterEqual(payload["base_seq"], 2)
        # Snapshot had attempts=1; the replay of the newer state/update wins.
        self.assertEqual(inputs["attempts"], 2)
        self.assertTrue(inputs["passed"])
        self.assertEqual(inputs["messages"][0].content, "hi")
        self.assertNotIn("runtime", inputs)

    def test_resume_rebuilds_from_log_when_snapshot_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runtime = RuntimeState(directory, trace_id="trace-rebuild")
            trace = TraceRecorder(runtime, task="rebuild")
            trace.start(
                {
                    "task": "rebuild",
                    "workflow": "test",
                    "messages": [HumanMessage(content="start")],
                }
            )
            trace.record_graph_update({"planner": {"attempts": 3, "todos": []}})
            trace.end(status="running", latest_node="planner", final_state={})
            # Simulate a checkpoint whose state snapshot was lost/corrupted but
            # whose run/trace identity survived.
            checkpoint = CheckpointManager(runtime)
            checkpoint.root.mkdir(parents=True, exist_ok=True)
            (checkpoint.root / "checkpoint.json").write_text(
                json.dumps(
                    {
                        "task": "rebuild",
                        "status": "running",
                        "latest_node": "planner",
                        "trace_id": "trace-rebuild",
                        "resume_state": {},
                    }
                ),
                encoding="utf-8",
            )
            inputs, _event = CheckpointManager.load_resume_inputs(runtime)

        self.assertEqual(inputs["task"], "rebuild")
        self.assertEqual(inputs["attempts"], 3)
        self.assertEqual(inputs["messages"][0].content, "start")


class ModelBoundaryLoggingTests(unittest.TestCase):
    def test_request_and_response_are_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = RunLog(Path(directory), "trace-model")
            with bind_run_log(log), bind_node("actor"):
                result = list(iter_model_stream(FakeAgent(), [HumanMessage(content="question")]))
            events = _read(log.path)

        self.assertEqual(result[0][0], "response")
        self.assertEqual(
            [event["type"] for event in events[1:]],
            ["request/context", "assistant/message"],
        )
        request = events[1]["data"]
        self.assertEqual(request["node"], "actor")
        self.assertEqual(request["messages"][0]["data"]["content"], "question")
        response = events[2]["data"]
        self.assertEqual(response["usage"]["totalTokens"], 3)
        self.assertEqual(response["content_chars"], 2)
        self.assertEqual(response["content"], "ok")
        self.assertEqual(events[2]["surfaceOp"], "append")

    def test_model_calls_without_binding_do_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            list(iter_model_stream(FakeAgent(), [HumanMessage(content="q")]))
            self.assertFalse(path.exists())


def _two_turn_trace(directory: str, trace_id: str) -> TraceRecorder:
    runtime = RuntimeState(directory, trace_id=trace_id)
    trace = TraceRecorder(runtime, task="turn one")
    trace.start({"task": "turn one", "workflow": "test"})
    trace.record_graph_update({"planner": {"attempts": 1}})
    trace.end(status="completed", latest_node="planner", final_state={})
    trace.start({"task": "turn two", "workflow": "test"})
    trace.record_graph_update({"verifier": {"attempts": 2}})
    trace.end(status="completed", latest_node="verifier", final_state={})
    return trace


class ForkTests(unittest.TestCase):
    def test_fork_copies_full_prefix_and_records_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = _two_turn_trace(directory, "trace-src").log
            child = source.fork("trace-child")
            child_records = _read(child.path)

        header = child_records[0]
        self.assertEqual(header["type"], "session")
        self.assertEqual(header["id"], "trace-child")
        self.assertEqual(header["parentSession"], "trace-src")
        self.assertEqual(header["seedLength"], 8)
        self.assertEqual([record["seq"] for record in child_records[1:]], list(range(1, 9)))
        self.assertEqual(child.last_seq, 8)
        self.assertEqual(child.root.parent, source.root.parent)
        self.assertEqual(derive_messages(child), derive_messages(source))

    def test_fork_at_boundary_keeps_only_the_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = _two_turn_trace(directory, "trace-src").log
            child = source.fork("trace-child", boundary_seq=4)
            child_records = _read(child.path)

        self.assertEqual(child_records[0]["seedLength"], 4)
        self.assertEqual([record["seq"] for record in child_records[1:]], [1, 2, 3, 4])
        self.assertEqual(child.last_seq, 4)

    def test_fork_rejects_an_open_turn(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = _two_turn_trace(directory, "trace-src").log
            with self.assertRaises(ValueError):
                source.fork("trace-child", boundary_seq=3)
            with self.assertRaises(ValueError):
                source.fork("trace-child", boundary_seq=1)


class RewindTests(unittest.TestCase):
    def test_rewind_truncates_and_backs_up_the_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = _two_turn_trace(directory, "trace-src").log
            result = log.rewind(4)
            records = _read(log.path)
            backup_records = _read(Path(result["backup"]))
            appended = log.append("user_message", {"type": "user_message", "content": "again"})
            after_append = _read(log.path)

        self.assertEqual(result["kept_events"], 4)
        self.assertEqual(result["dropped_events"], 4)
        self.assertEqual([record["seq"] for record in records[1:]], [1, 2, 3, 4])
        self.assertEqual(len(backup_records), 9)  # header + 8 original events
        self.assertEqual(log.last_seq, 5)
        self.assertEqual(appended["seq"], 5)
        self.assertEqual(after_append[-1]["data"]["content"], "again")

    def test_rewind_to_zero_keeps_only_the_header(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = _two_turn_trace(directory, "trace-src").log
            result = log.rewind(0, backup=False)
            records = _read(log.path)

        self.assertEqual(result["dropped_events"], 8)
        self.assertIsNone(result["backup"])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["type"], "session")

    def test_rewind_rejects_an_open_turn(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = _two_turn_trace(directory, "trace-src").log
            with self.assertRaises(ValueError):
                log.rewind(7)

    def test_state_rebuilds_at_the_rewind_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = _two_turn_trace(directory, "trace-src").log
            log.rewind(4, backup=False)
            state = rebuild_state_from_run_log(
                log, None, since_seq=-1, include_run_start=True
            )

        self.assertEqual(state["attempts"], 1)
        self.assertNotIn("verifier", state)


class CodecTests(unittest.TestCase):
    def test_checkpoint_state_keeps_full_messages_and_round_trips(self) -> None:
        long_content = "x" * 40_000
        state = {
            "task": "demo",
            "runtime": object(),
            "messages": [HumanMessage(content=long_content)],
        }
        encoded = encode_state(state)

        self.assertNotIn("runtime", encoded)
        self.assertEqual(encoded["messages"][0]["data"]["content"], long_content)

        decoded = decode_state(encoded)
        self.assertEqual(decoded["messages"][0].content, long_content)

    def test_log_encoding_truncates_long_strings_with_digest(self) -> None:
        encoded = serialize_for_log({"text": "y" * 40_000})

        self.assertLess(len(encoded["text"]), 40_000)
        self.assertIn("truncated", encoded["text"])
        self.assertIn("sha256:", encoded["text"])

    def test_graph_update_round_trips_messages(self) -> None:
        encoded = encode_update(
            {"messages": [HumanMessage(content="hello")], "attempts": 1}
        )
        decoded = decode_update(encoded)

        self.assertEqual(decoded["attempts"], 1)
        self.assertEqual(decoded["messages"][0].content, "hello")


if __name__ == "__main__":
    unittest.main()
