from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from tacoagent.core.runtime import RuntimeState
from tacoagent.graph.context_compressor_node import (
    _select_compaction_segments,
    context_compressor_node,
)
from tacoagent.graph.elision import elide_tool_messages


class CompressionModel:
    def invoke(self, _messages):
        return AIMessage(
            content=json.dumps(
                {
                    "summary": "Resume from the verified implementation state.",
                    "active_goal": "finish task",
                    "completed_work": ["implementation"],
                    "open_todos": [],
                    "important_files": ["app.py"],
                    "tool_findings": ["tests pass"],
                    "sources": [],
                    "next_steps": ["verify"],
                    "risks": [],
                }
            )
        )

    def get_num_tokens_from_messages(self, _messages):
        return 12


class BrokenTokenCompressionModel(CompressionModel):
    def get_num_tokens_from_messages(self, _messages):
        raise RuntimeError("no tokenizer")


class FailingCompressionModel:
    def invoke(self, _messages):
        raise TimeoutError("summary provider stalled")


class ContextCompressorTests(unittest.TestCase):
    def test_compression_failure_preserves_messages_by_returning_no_removals(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.context_compressor_node.create_model",
            return_value=FailingCompressionModel(),
        ):
            result = context_compressor_node({
                "runtime": RuntimeState(directory),
                "messages": [HumanMessage(content="keep me")],
                "context_token_count": 500,
                "context_summary": "previous",
            })

        self.assertNotIn("messages", result)
        self.assertFalse(result["context_should_compress"])
        self.assertEqual(result["context_summary"], "previous")
        self.assertEqual(result["compression_events"][-1]["reason"], "compression_failed")

    def test_cut_keeps_tool_call_and_result_together(self) -> None:
        messages = [
            HumanMessage(content="fix it"),
            AIMessage(content="reading", tool_calls=[{
                "id": "call-1", "name": "file_read", "args": {"path": "app.py"}
            }]),
            ToolMessage(content="x" * 80, tool_call_id="call-1", name="file_read"),
            AIMessage(content="next"),
        ]
        main, turn_prefix, retained, cut_index, split_turn = _select_compaction_segments(
            messages, keep_recent_tokens=5
        )

        self.assertEqual(main, [])
        self.assertEqual(turn_prefix, messages[:3])
        self.assertEqual(cut_index, 3)
        self.assertTrue(split_turn)
        self.assertIsInstance(retained[0], AIMessage)
        self.assertFalse(any(isinstance(message, ToolMessage) for message in retained))

    def test_replaces_messages_persists_summary_and_truncates_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.context_compressor_node.create_model", return_value=CompressionModel()
        ):
            state = {
                "runtime": RuntimeState(directory),
                "messages": [HumanMessage(content="large transcript")],
                "context_token_count": 500_000,
                "research_notes": "r" * 2000,
                "plan_summary": "p" * 2000,
                "agent_handoffs": [
                    {"instruction": str(index), "result": "x" * 1000}
                    for index in range(8)
                ],
                "verification_results": [
                    {
                        "command": "test",
                        "ok": False,
                        "exit_code": 1,
                        "stdout": "o" * 2000,
                        "stderr": "e" * 2000,
                    }
                ],
                "compression_events": [{"summary": "older"}],
            }
            result = context_compressor_node(state)
            history_text = (Path(directory) / "HISTORY_SUMMARY.md").read_text(
                encoding="utf-8"
            )
            compaction_ledger_exists = (
                Path(directory) / ".tacoagent/memory/compactions.jsonl"
            ).is_file()

        self.assertIsInstance(result["messages"][0], RemoveMessage)
        self.assertEqual(result["messages"][0].id, REMOVE_ALL_MESSAGES)
        self.assertIn("Resume from the verified implementation state.", result["messages"][1].content)
        self.assertEqual(result["context_token_count"], 12)
        self.assertFalse(result["context_should_compress"])
        self.assertEqual(len(result["research_notes"]), 1600)
        self.assertEqual(len(result["plan_summary"]), 1400)
        self.assertEqual(len(result["agent_handoffs"]), 6)
        self.assertEqual(len(result["agent_handoffs"][0]["result"]), 800)
        self.assertEqual(len(result["verification_results"][0]["stdout"]), 1200)
        self.assertIn(result["context_summary"], history_text)
        self.assertTrue(compaction_ledger_exists)
        self.assertEqual(len(result["compression_events"]), 2)
        event = result["compression_events"][-1]
        self.assertEqual(event["before_tokens"], 500_000)
        self.assertEqual(event["after_tokens"], 12)

    def test_new_token_count_falls_back_to_summary_length(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.context_compressor_node.create_model",
            return_value=BrokenTokenCompressionModel(),
        ):
            result = context_compressor_node(
                {"runtime": RuntimeState(directory), "messages": []}
            )

        self.assertGreaterEqual(result["context_token_count"], len(result["context_summary"]) // 4)

    def test_elision_only_skips_llm_summarization(self) -> None:
        """When elision alone brings tokens under the hard threshold, no LLM call."""
        large_output = "x" * 50_000
        messages = [
            HumanMessage(content="task"),
            AIMessage(content="reading", tool_calls=[{
                "id": "call-1", "name": "file_read", "args": {"path": "app.py"}
            }]),
            ToolMessage(content=large_output, tool_call_id="call-1", name="file_read"),
        ]
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.context_compressor_node.create_model"
        ) as create_model:
            result = context_compressor_node({
                "runtime": RuntimeState(directory),
                "messages": messages,
                "context_token_count": 60_000,
                "context_hard_threshold": 400_000,  # elision easily brings it under
                "context_soft_threshold": 20_000,
            })

        # No model was invoked — elision handled it.
        create_model.assert_not_called()
        self.assertFalse(result["context_should_compress"])
        self.assertFalse(result["context_should_elide"])
        self.assertEqual(result["compression_events"][-1]["reason"], "elision_only")
        # The large tool output was stubbed.
        self.assertIn("[elided tool output]", result["messages"][-1].content)

    def test_compression_resets_handoff_accum_and_persists_snapshot(self) -> None:
        """压缩作为 session 边界：handoff 累计归零，snapshot 写入 state 与 HISTORY_SUMMARY.md。"""
        handoffs = [
            {
                "to_agent": "codeAgent",
                "status": "success",
                "summary": f"handoff summary {index}",
                "cost": {"tokens": 400, "turns": 1},
                "triggered_auto_handoff": False,
                "turn_index": index,
            }
            for index in range(5)
        ]
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.context_compressor_node.create_model",
            return_value=CompressionModel(),
        ):
            result = context_compressor_node({
                "runtime": RuntimeState(directory),
                "messages": [HumanMessage(content="large transcript")],
                "context_token_count": 500_000,
                "agent_handoffs": handoffs,
                "handoff_cost_accum": {"tokens": 2000, "turns": 5},
                "handoff_auto_trigger_count": 1,
                "handoff_session_snapshot": "",
            })
            history_text = (Path(directory) / "HISTORY_SUMMARY.md").read_text(
                encoding="utf-8"
            )

        # 1) accum 归零
        self.assertEqual(result["handoff_cost_accum"], {"tokens": 0, "turns": 0})
        # 2) snapshot 写回 state，包含最近 handoff 的摘要
        snapshot = result["handoff_session_snapshot"]
        self.assertTrue(snapshot)
        parsed = json.loads(snapshot)
        self.assertEqual(len(parsed), 5)
        self.assertEqual(parsed[-1]["summary"], "handoff summary 4")
        # 3) snapshot 也落盘到 HISTORY_SUMMARY.md
        self.assertIn("## Handoff Session Snapshot", history_text)
        self.assertIn("handoff summary 4", history_text)
        # 4) 事件里记录重置前的累计，便于回溯
        event = result["compression_events"][-1]
        self.assertEqual(event["handoff_accum_reset"], {"tokens": 2000, "turns": 5})
        self.assertGreater(event["handoff_snapshot_chars"], 0)
        # session_turn 计数不被压缩重置（只有 accum 归零）
        self.assertNotIn("handoff_auto_trigger_count", result)

    def test_compression_failure_does_not_reset_handoff_accum(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "tacoagent.graph.context_compressor_node.create_model",
            return_value=FailingCompressionModel(),
        ):
            result = context_compressor_node({
                "runtime": RuntimeState(directory),
                "messages": [HumanMessage(content="keep me")],
                "context_token_count": 500,
                "handoff_cost_accum": {"tokens": 1200, "turns": 3},
            })

        # 压缩失败时不应把 accum 归零（没有发生 session 边界）
        self.assertNotIn("handoff_cost_accum", result)
        self.assertNotIn("handoff_session_snapshot", result)


if __name__ == "__main__":
    unittest.main()
