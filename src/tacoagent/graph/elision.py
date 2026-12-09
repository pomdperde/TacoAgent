"""T4 stage-1 context management: rule-based elision of bulky tool observations.

Elision replaces oversized ToolMessage payloads with compact stubs while
keeping tool_call / tool_result pairing intact. It is a zero-LLM-cost
operation that runs before the LLM summarization stage (stage-2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from tacoagent.graph.context_monitor_node import message_content_text

# Tool outputs larger than this (in chars) get stubbed. Roughly 1k tokens.
DEFAULT_ELISION_CHAR_THRESHOLD = 4_000

# How many recent turns are protected from elision (keep verbatim).
DEFAULT_RECENT_TURN_KEEP = 4


@dataclass
class ElisionResult:
    messages: list[BaseMessage]
    elided_count: int
    saved_chars: int


def _tool_name(message: BaseMessage) -> str:
    return str(getattr(message, "name", "") or "tool")


def _make_stub(message: ToolMessage, original_length: int) -> str:
    name = _tool_name(message)
    return (
        f"[elided tool output] tool={name} original_length={original_length} chars; "
        "re-run the tool if the full output is needed."
    )


def elide_tool_messages(
    messages: list[BaseMessage],
    char_threshold: int = DEFAULT_ELISION_CHAR_THRESHOLD,
    recent_turn_keep: int = DEFAULT_RECENT_TURN_KEEP,
) -> ElisionResult:
    """Replace oversized ToolMessage contents with stubs.

    Protects the last ``recent_turn_keep`` HumanMessage turns from elision
    so the agent always has verbatim context for its most recent actions.
    AIMessage tool_calls are never modified (preserves pairing).
    """
    if not messages:
        return ElisionResult(list(messages), 0, 0)

    # Find the cut index: the last recent_turn_keep HumanMessage turns stay verbatim.
    human_indices = [
        index for index, message in enumerate(messages)
        if isinstance(message, HumanMessage)
    ]
    if len(human_indices) > recent_turn_keep:
        elide_before = human_indices[-recent_turn_keep]
    else:
        elide_before = len(messages)  # elide nothing

    new_messages: list[BaseMessage] = []
    elided_count = 0
    saved_chars = 0

    for index, message in enumerate(messages):
        if index >= elide_before or not isinstance(message, ToolMessage):
            new_messages.append(message)
            continue
        content_text = message_content_text(message)
        if len(content_text) <= char_threshold:
            new_messages.append(message)
            continue
        stub = _make_stub(message, len(content_text))
        elided_count += 1
        saved_chars += len(content_text) - len(stub)
        # Build a new ToolMessage preserving tool_call_id and name.
        new_messages.append(
            ToolMessage(content=stub, tool_call_id=message.tool_call_id, name=message.name)
        )

    return ElisionResult(new_messages, elided_count, saved_chars)


def elided_token_savings(result: ElisionResult) -> int:
    """Estimate how many tokens elision saved (char-based heuristic)."""
    return max(0, result.saved_chars // 4)
