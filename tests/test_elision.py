from __future__ import annotations

import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tacoagent.graph.elision import elide_tool_messages


class ElisionTests(unittest.TestCase):
    def test_large_tool_output_is_elided(self) -> None:
        messages = [
            HumanMessage(content="read file"),
            AIMessage(content="reading", tool_calls=[{
                "id": "call-1", "name": "file_read", "args": {"path": "app.py"}
            }]),
            ToolMessage(content="x" * 10_000, tool_call_id="call-1", name="file_read"),
        ]
        result = elide_tool_messages(messages, char_threshold=4_000)

        self.assertEqual(result.elided_count, 1)
        self.assertGreater(result.saved_chars, 5_000)
        elided = result.messages[2]
        self.assertIsInstance(elided, ToolMessage)
        self.assertIn("[elided tool output]", elided.content)
        self.assertIn("file_read", elided.content)

    def test_small_tool_output_is_preserved(self) -> None:
        messages = [
            HumanMessage(content="read"),
            ToolMessage(content="small", tool_call_id="call-1", name="file_read"),
        ]
        result = elide_tool_messages(messages, char_threshold=4_000)

        self.assertEqual(result.elided_count, 0)
        self.assertEqual(result.messages[1].content, "small")

    def test_recent_turns_are_protected(self) -> None:
        # Two human turns; only the first turn's tool output should be elided.
        messages = [
            HumanMessage(content="first"),
            ToolMessage(content="x" * 10_000, tool_call_id="c1", name="file_read"),
            HumanMessage(content="second"),
            ToolMessage(content="y" * 10_000, tool_call_id="c2", name="file_read"),
        ]
        result = elide_tool_messages(messages, char_threshold=100, recent_turn_keep=1)

        self.assertEqual(result.elided_count, 1)
        # First turn's output is elided.
        self.assertIn("[elided tool output]", result.messages[1].content)
        # Last turn's output is preserved verbatim.
        self.assertEqual(result.messages[3].content, "y" * 10_000)

    def test_tool_call_pairing_is_preserved(self) -> None:
        messages = [
            HumanMessage(content="do stuff"),
            AIMessage(content="ok", tool_calls=[
                {"id": "call-1", "name": "bash", "args": {"command": "ls"}}
            ]),
            ToolMessage(content="x" * 8_000, tool_call_id="call-1", name="bash"),
        ]
        result = elide_tool_messages(messages, char_threshold=100)

        # AIMessage tool_calls are never modified.
        self.assertEqual(result.messages[1].tool_calls[0]["id"], "call-1")
        # ToolMessage keeps the same tool_call_id.
        self.assertEqual(result.messages[2].tool_call_id, "call-1")

    def test_empty_messages(self) -> None:
        result = elide_tool_messages([])
        self.assertEqual(result.messages, [])
        self.assertEqual(result.elided_count, 0)

    def test_no_human_messages_elides_all(self) -> None:
        messages = [
            ToolMessage(content="x" * 10_000, tool_call_id="c1", name="bash"),
        ]
        result = elide_tool_messages(messages, char_threshold=100)
        # No HumanMessage to mark recent turns -> everything is elidable.
        self.assertEqual(result.elided_count, 1)


if __name__ == "__main__":
    unittest.main()
