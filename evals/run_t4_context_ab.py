"""A/B evaluation: T3 (LLM-only summarization) vs T4 (elision + LLM summarization).

Measures token savings, LLM call count, and compression latency on a synthetic
long-horizon coding trajectory with bulky tool outputs.
"""

from __future__ import annotations

from uuid import uuid4
import argparse
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from tacoagent.graph.context_monitor_node import estimate_message_tokens
from tacoagent.graph.elision import elide_tool_messages


# ---------------------------------------------------------------------------
# Synthetic trajectory generator
# ---------------------------------------------------------------------------

TOOL_NAMES = ["file_read", "grep", "bash", "file_edit", "list_dir"]


def _make_tool_output(name: str, size_chars: int) -> str:
    if name == "file_read":
        return f"# {size_chars} char file\n" + "x" * size_chars
    if name == "grep":
        lines = [f"app.py:{i}: function do_thing_{i}():" for i in range(size_chars // 40)]
        return "\n".join(lines)
    if name == "bash":
        return f"$ command\n" + "output line\n" * (size_chars // 12)
    return "y" * size_chars


def build_trajectory(
    num_turns: int = 30,
    large_tool_prob: float = 0.6,
    large_size: int = 8_000,
    small_size: int = 800,
    seed: int = 42,
) -> list[BaseMessage]:
    rng = random.Random(seed)
    messages: list[BaseMessage] = []
    for turn in range(num_turns):
        messages.append(HumanMessage(content=f"task step {turn}: investigate component"))
        tool_name = rng.choice(TOOL_NAMES)
        call_id = f"call-{turn}"
        messages.append(AIMessage(
            content=f"running {tool_name}",
            tool_calls=[{"id": call_id, "name": tool_name, "args": {"path": "app.py"}}],
        ))
        size = large_size if rng.random() < large_tool_prob else small_size
        messages.append(ToolMessage(
            content=_make_tool_output(tool_name, size),
            tool_call_id=call_id,
            name=tool_name,
        ))
    return messages


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------

@dataclass
class TrialResult:
    label: str
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    compression_ms: float = 0.0
    final_token_count: int = 0
    elided_count: int = 0
    notes: list[str] = field(default_factory=list)


def _total_tokens(messages: list[BaseMessage]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def _llm_summarize_tokens(messages: list[BaseMessage]) -> tuple[int, int]:
    """Simulate an LLM summarization call. Returns (input_tokens, output_tokens).

    Input = the messages being summarized; output = a fixed summary size.
    """
    input_tokens = _total_tokens(messages)
    output_tokens = 1_500  # typical summary length
    return input_tokens, output_tokens


# ---------------------------------------------------------------------------
# T3 baseline: LLM-only summarization (no elision)
# ---------------------------------------------------------------------------

def run_t3(messages: list[BaseMessage], hard_threshold: int) -> TrialResult:
    result = TrialResult(label="T3_llm_only")
    start = time.perf_counter()

    token_count = _total_tokens(messages)
    result.notes.append(f"initial_tokens={token_count}")

    if token_count <= hard_threshold:
        result.notes.append("no compression needed (under hard threshold)")
        result.final_token_count = token_count
        result.compression_ms = (time.perf_counter() - start) * 1000
        return result

    # Old logic: always call LLM to summarize.
    keep_recent = 20_000  # tokens
    # Simplified: summarize everything except the last keep_recent tokens.
    suffix = 0
    cut = len(messages)
    for i in range(len(messages) - 1, -1, -1):
        suffix += estimate_message_tokens(messages[i])
        if suffix > keep_recent:
            cut = i + 1
            break
    to_summarize = messages[:cut]
    retained = messages[cut:]

    input_tok, output_tok = _llm_summarize_tokens(to_summarize)
    result.llm_calls = 1
    result.llm_input_tokens = input_tok
    result.llm_output_tokens = output_tok
    # Summary message + retained tail.
    result.final_token_count = output_tok + _total_tokens(retained)
    result.notes.append(f"summarized {len(to_summarize)} messages, retained {len(retained)}")
    result.compression_ms = (time.perf_counter() - start) * 1000
    return result


# ---------------------------------------------------------------------------
# T4: elision first, then LLM summarization only if still over hard threshold
# ---------------------------------------------------------------------------

def run_t4(messages: list[BaseMessage], soft_threshold: int, hard_threshold: int) -> TrialResult:
    result = TrialResult(label="T4_elision_then_llm")
    start = time.perf_counter()

    token_count = _total_tokens(messages)
    result.notes.append(f"initial_tokens={token_count}")

    if token_count <= soft_threshold:
        result.notes.append("no compression needed (under soft threshold)")
        result.final_token_count = token_count
        result.compression_ms = (time.perf_counter() - start) * 1000
        return result

    # Stage 1: elision.
    elision = elide_tool_messages(messages)
    result.elided_count = elision.elided_count
    post_elision_tokens = _total_tokens(elision.messages)
    result.notes.append(
        f"elided {elision.elided_count} tool outputs, saved ~{elision.saved_chars // 4} tokens, "
        f"post_elision_tokens={post_elision_tokens}"
    )

    if post_elision_tokens <= hard_threshold:
        # Elision alone solved it — no LLM call.
        result.notes.append("elision sufficient, no LLM call")
        result.final_token_count = post_elision_tokens
        result.compression_ms = (time.perf_counter() - start) * 1000
        return result

    # Stage 2: LLM summarization on the elided messages.
    keep_recent = 20_000
    suffix = 0
    cut = len(elision.messages)
    for i in range(len(elision.messages) - 1, -1, -1):
        suffix += estimate_message_tokens(elision.messages[i])
        if suffix > keep_recent:
            cut = i + 1
            break
    to_summarize = elision.messages[:cut]
    retained = elision.messages[cut:]

    input_tok, output_tok = _llm_summarize_tokens(to_summarize)
    result.llm_calls = 1
    result.llm_input_tokens = input_tok
    result.llm_output_tokens = output_tok
    result.final_token_count = output_tok + _total_tokens(retained)
    result.notes.append(f"LLM summarize {len(to_summarize)} elided messages")
    result.compression_ms = (time.perf_counter() - start) * 1000
    return result


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def compare(t3: TrialResult, t4: TrialResult) -> dict[str, Any]:
    llm_token_savings = t3.llm_input_tokens + t3.llm_output_tokens - (t4.llm_input_tokens + t4.llm_output_tokens)
    llm_token_saving_pct = (
        (llm_token_savings / (t3.llm_input_tokens + t3.llm_output_tokens) * 100)
        if (t3.llm_input_tokens + t3.llm_output_tokens) > 0 else 0.0
    )
    return {
        "t3": {
            "llm_calls": t3.llm_calls,
            "llm_input_tokens": t3.llm_input_tokens,
            "llm_output_tokens": t3.llm_output_tokens,
            "llm_total_tokens": t3.llm_input_tokens + t3.llm_output_tokens,
            "final_token_count": t3.final_token_count,
            "compression_ms": round(t3.compression_ms, 2),
        },
        "t4": {
            "llm_calls": t4.llm_calls,
            "llm_input_tokens": t4.llm_input_tokens,
            "llm_output_tokens": t4.llm_output_tokens,
            "llm_total_tokens": t4.llm_input_tokens + t4.llm_output_tokens,
            "elided_count": t4.elided_count,
            "final_token_count": t4.final_token_count,
            "compression_ms": round(t4.compression_ms, 2),
        },
        "savings": {
            "llm_calls_avoided": t3.llm_calls - t4.llm_calls,
            "llm_tokens_saved": llm_token_savings,
            "llm_token_saving_pct": round(llm_token_saving_pct, 2),
            "compression_speedup_ms": round(t3.compression_ms - t4.compression_ms, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="T3 vs T4 context management A/B")
    parser.add_argument("--turns", type=int, default=30, help="number of conversation turns")
    parser.add_argument("--large-prob", type=float, default=0.6, help="probability of large tool output")
    parser.add_argument("--large-size", type=int, default=8_000, help="large tool output size in chars")
    parser.add_argument("--token-limit", type=int, default=400_000, help="context window limit")
    parser.add_argument("--ratio", type=float, default=0.65, help="soft threshold ratio")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--output", type=str, default=f"evals/runs/{uuid4().hex}/t4_ab_latest.json", help="output path")
    args = parser.parse_args()

    soft_threshold = int(args.token_limit * args.ratio)
    hard_threshold = args.token_limit - min(16_384, args.token_limit // 5)

    messages = build_trajectory(
        num_turns=args.turns,
        large_tool_prob=args.large_prob,
        large_size=args.large_size,
        seed=args.seed,
    )
    initial_tokens = _total_tokens(messages)

    t3 = run_t3(messages, hard_threshold)
    t4 = run_t4(messages, soft_threshold, hard_threshold)
    report = {
        "config": {
            "turns": args.turns,
            "large_tool_prob": args.large_prob,
            "large_size_chars": args.large_size,
            "token_limit": args.token_limit,
            "soft_threshold": soft_threshold,
            "hard_threshold": hard_threshold,
            "initial_tokens": initial_tokens,
            "message_count": len(messages),
        },
        **compare(t3, t4),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 70)
    print(f"T3 vs T4 A/B — {args.turns} turns, {initial_tokens} initial tokens")
    print("=" * 70)
    print(f"  T3 (LLM-only):  calls={t3.llm_calls}, llm_tokens={t3.llm_input_tokens + t3.llm_output_tokens}, "
          f"final={t3.final_token_count}, {t3.compression_ms:.1f}ms")
    print(f"  T4 (elision+LLM): calls={t4.llm_calls}, elided={t4.elided_count}, "
          f"llm_tokens={t4.llm_input_tokens + t4.llm_output_tokens}, final={t4.final_token_count}, {t4.compression_ms:.1f}ms")
    savings = report["savings"]
    print("-" * 70)
    print(f"  LLM calls avoided: {savings['llm_calls_avoided']}")
    print(f"  LLM tokens saved:  {savings['llm_tokens_saved']} ({savings['llm_token_saving_pct']}%)")
    print(f"  Compression speedup: {savings['compression_speedup_ms']:.1f}ms")
    print("=" * 70)
    print(f"Report: {output_path}")


if __name__ == "__main__":
    main()
