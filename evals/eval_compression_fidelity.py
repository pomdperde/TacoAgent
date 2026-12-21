"""Evaluate whether context compression preserves task-critical information.

Two modes:
  synthetic  Use a built-in fixture with labelled critical terms and run the
             compressor against it (default).
  replay     Read real compaction records from .tacoagent/memory/compactions.jsonl
             and score each summary against its original messages.

Two evaluation dimensions:
  keyword_coverage   Deterministic check that critical file paths, errors,
                     commands, and decisions survive in the summary. No API key.
  llm_judge          Ask an independent model to rate information faithfulness
                     on a 0-5 scale. Requires OPENAI_API_KEY.

Examples:
  python -m evals.eval_compression_fidelity --mode synthetic --mock-compressor
  python -m evals.eval_compression_fidelity --mode synthetic --judge
  python -m evals.eval_compression_fidelity --mode replay \
      --ledger .tacoagent/memory/compactions.jsonl
"""

from __future__ import annotations

from uuid import uuid4
import argparse
import json
import tempfile
from pathlib import Path
from statistics import mean
from typing import Any
from unittest.mock import patch

import tiktoken
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tacoagent.core.runtime import RuntimeState
from tacoagent.graph.context_compressor_node import context_compressor_node


# ---------------------------------------------------------------------------
# Synthetic fixture: a realistic agent transcript with labelled critical terms.
# ---------------------------------------------------------------------------

FIXTURE_CRITICAL_TERMS: dict[str, list[str]] = {
    "files": [
        "src/auth/login.py",
        "src/auth/session.py",
        "tests/test_login.py",
    ],
    "errors": [
        "SessionExpiredError",
        "assert session.token is not None",
    ],
    "commands": [
        "python -m pytest tests/test_login.py -v",
        "pytest tests/test_session.py",
    ],
    "decisions": [
        "rotate refresh token on every login",
        "keep 30-minute idle timeout",
    ],
}

ALL_CRITICAL_TERMS = [term for terms in FIXTURE_CRITICAL_TERMS.values() for term in terms]


def build_synthetic_messages() -> list[Any]:
    return [
        HumanMessage(content=(
            "Fix the login session expiry bug in src/auth/login.py. "
            "The session token is not being rotated on refresh."
        )),
        AIMessage(content="I will inspect the login and session modules."),
        AIMessage(
            content="",
            tool_calls=[{
                "id": "call-read-login",
                "name": "file_read",
                "args": {"path": "src/auth/login.py"},
            }],
        ),
        ToolMessage(
            content="def login(username, password):\n    session = create_session(username)\n    return session",
            tool_call_id="call-read-login",
            name="file_read",
        ),
        AIMessage(
            content="",
            tool_calls=[{
                "id": "call-read-session",
                "name": "file_read",
                "args": {"path": "src/auth/session.py"},
            }],
        ),
        ToolMessage(
            content=(
                "class Session:\n"
                "    def __init__(self, token):\n"
                "        self.token = token\n"
                "        self.expires_at = now() + timedelta(minutes=30)\n"
            ),
            tool_call_id="call-read-session",
            name="file_read",
        ),
        AIMessage(
            content="I will rotate the refresh token on every login and keep the 30-minute idle timeout.",
            tool_calls=[{
                "id": "call-edit-login",
                "name": "file_edit",
                "args": {"path": "src/auth/login.py"},
            }],
        ),
        ToolMessage(
            content="patched src/auth/login.py",
            tool_call_id="call-edit-login",
            name="file_edit",
        ),
        AIMessage(
            content="",
            tool_calls=[{
                "id": "call-test",
                "name": "command_run",
                "args": {"command": "python -m pytest tests/test_login.py -v"},
            }],
        ),
        ToolMessage(
            content=(
                "FAILED tests/test_login.py::test_token_rotation\n"
                "SessionExpiredError: session.token is None after refresh\n"
                "assert session.token is not None"
            ),
            tool_call_id="call-test",
            name="command_run",
        ),
        AIMessage(
            content="",
            tool_calls=[{
                "id": "call-test-session",
                "name": "command_run",
                "args": {"command": "pytest tests/test_session.py"},
            }],
        ),
        ToolMessage(
            content="3 passed",
            tool_call_id="call-test-session",
            name="command_run",
        ),
        HumanMessage(content="Good progress. Make sure the token rotation is applied to all login paths."),
    ]


# ---------------------------------------------------------------------------
# Mock compressor: returns a canned summary so the evaluation logic can be
# exercised without an API key. The summary intentionally drops some terms to
# make the coverage check meaningful.
# ---------------------------------------------------------------------------

class MockCompressionModel:
    def invoke(self, _messages):
        return AIMessage(content=json.dumps({
            "summary": (
                "Working on login session expiry in src/auth/login.py. "
                "Decision: rotate refresh token on every login, keep 30-minute idle timeout. "
                "Ran python -m pytest tests/test_login.py -v which failed with "
                "SessionExpiredError and assert session.token is not None. "
                "tests/test_session.py passed."
            ),
            "active_goal": "fix login session token rotation",
            "completed_work": ["inspected login.py and session.py"],
            "open_todos": ["apply token rotation to all login paths"],
            "important_files": ["src/auth/login.py", "src/auth/session.py"],
            "tool_findings": ["test_login.py failed on token rotation"],
            "sources": [],
            "next_steps": ["fix token rotation in all login paths"],
            "risks": [],
        }))

    def get_num_tokens_from_messages(self, messages):
        text = "".join(str(getattr(m, "content", "")) for m in messages)
        return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Keyword coverage evaluation (deterministic, no API).
# ---------------------------------------------------------------------------

def evaluate_keyword_coverage(summary: str, critical_terms: list[str]) -> dict[str, Any]:
    summary_lower = summary.lower()
    found = [term for term in critical_terms if term.lower() in summary_lower]
    missing = [term for term in critical_terms if term.lower() not in summary_lower]
    total = len(critical_terms)
    return {
        "total_terms": total,
        "found_terms": len(found),
        "missing_terms": missing,
        "coverage_percent": round(100 * len(found) / total, 2) if total else 100.0,
    }


def evaluate_by_category(summary: str) -> dict[str, Any]:
    return {
        category: evaluate_keyword_coverage(summary, terms)
        for category, terms in FIXTURE_CRITICAL_TERMS.items()
    }


# ---------------------------------------------------------------------------
# LLM judge (optional, requires API key).
# ---------------------------------------------------------------------------

JUDGE_PROMPT = """You are a context-compression fidelity evaluator.

Given the ORIGINAL conversation and the COMPRESSED summary, rate how well the
summary preserves information needed to continue the task.

Rate each dimension 0-5 (0 = missing, 5 = fully preserved):
1. task_goal
2. completed_work
3. open_todos
4. important_files
5. errors_and_test_results
6. next_steps

Also list any critical information that was lost.

Return ONLY JSON:
{"scores": {"task_goal": N, "completed_work": N, "open_todos": N, "important_files": N, "errors_and_test_results": N, "next_steps": N}, "lost_information": ["..."], "overall": N}
"""


def run_llm_judge(original_text: str, summary: str) -> dict[str, Any] | None:
    try:
        from tacoagent.core.model import create_model
        model = create_model()
    except Exception as exc:
        return {"error": f"judge model unavailable: {exc}"}
    try:
        response = model.invoke([
            HumanMessage(content=JUDGE_PROMPT),
            HumanMessage(content=f"ORIGINAL:\n{original_text}\n\nCOMPRESSED:\n{summary}"),
        ])
        content = getattr(response, "content", response)
        if isinstance(content, list):
            content = "".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in content)
        parsed = json.loads(str(content))
        scores = parsed.get("scores", {})
        parsed["average_score"] = round(mean(scores.values()), 2) if scores else 0
        return parsed
    except Exception as exc:
        return {"error": f"judge failed: {type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Token accounting.
# ---------------------------------------------------------------------------

_TOKENIZER = None


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = tiktoken.get_encoding("cl100k_base")
    return _TOKENIZER


def count_tokens(text: str) -> int:
    return len(get_tokenizer().encode(text)) if text else 0


# ---------------------------------------------------------------------------
# Synthetic evaluation runner.
# ---------------------------------------------------------------------------

def run_synthetic(*, mock_compressor: bool, judge: bool) -> dict[str, Any]:
    messages = build_synthetic_messages()
    original_text = "\n".join(str(getattr(m, "content", "")) for m in messages)

    with tempfile.TemporaryDirectory() as directory:
        state = {
            "runtime": RuntimeState(directory),
            "messages": messages,
            "context_token_count": count_tokens(original_text),
            "task": "Fix the login session expiry bug",
            "session_id": "fidelity-benchmark",
            "session_turn": 3,
            "plan_summary": "Inspect login/session modules, fix token rotation, verify with tests.",
            "todos": [
                {"id": "t1", "content": "Inspect login.py and session.py", "status": "completed"},
                {"id": "t2", "content": "Fix token rotation", "status": "in_progress"},
                {"id": "t3", "content": "Verify with tests", "status": "pending"},
            ],
            "context_keep_recent_tokens": 200,
            "compression_events": [],
        }

        if mock_compressor:
            with patch("tacoagent.graph.context_compressor_node.create_model", return_value=MockCompressionModel()):
                result = context_compressor_node(state)
        else:
            result = context_compressor_node(state)

    summary = result.get("context_summary", "")
    before_tokens = int(state["context_token_count"])
    after_tokens = int(result.get("context_token_count", 0))

    coverage = evaluate_by_category(summary)
    overall_coverage = evaluate_keyword_coverage(summary, ALL_CRITICAL_TERMS)

    report: dict[str, Any] = {
        "mode": "synthetic",
        "mock_compressor": mock_compressor,
        "token_accounting": {
            "before_tokens": before_tokens,
            "after_tokens": after_tokens,
            "saved_tokens": before_tokens - after_tokens,
            "compression_ratio": round(100 * (before_tokens - after_tokens) / before_tokens, 2) if before_tokens else 0,
        },
        "keyword_coverage": {
            "overall": overall_coverage,
            "by_category": coverage,
        },
    }

    if judge:
        report["llm_judge"] = run_llm_judge(original_text, summary)

    return report


# ---------------------------------------------------------------------------
# Replay evaluation: read compactions.jsonl and score each entry.
# ---------------------------------------------------------------------------

def run_replay(ledger_path: Path, *, judge: bool, limit: int) -> dict[str, Any]:
    if not ledger_path.is_file():
        return {"mode": "replay", "error": f"ledger not found: {ledger_path}"}

    records: list[dict[str, Any]] = []
    with ledger_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if limit > 0:
        records = records[-limit:]

    cases = []
    for record in records:
        compacted = record.get("compacted_messages", [])
        summary = record.get("summary", "")
        original_text = "\n".join(str(m.get("content", "")) for m in compacted if isinstance(m, dict))
        original_tokens = int(record.get("before_tokens", 0)) or count_tokens(original_text)
        after_tokens = int(record.get("after_tokens", 0))

        case = {
            "timestamp": record.get("timestamp", ""),
            "cut_index": record.get("cut_index"),
            "token_accounting": {
                "before_tokens": original_tokens,
                "after_tokens": after_tokens,
                "compression_ratio": round(100 * (original_tokens - after_tokens) / original_tokens, 2) if original_tokens else 0,
            },
            "summary_chars": len(summary),
        }

        # Generic keyword categories for replay: detect file paths, command-like
        # strings, and error patterns in the original and check survival.
        import re
        files_in_original = sorted(set(re.findall(r'[\w./-]+\.py', original_text)))
        if files_in_original:
            case["keyword_coverage"] = evaluate_keyword_coverage(summary, files_in_original[:20])

        if judge:
            case["llm_judge"] = run_llm_judge(original_text, summary)

        cases.append(case)

    aggregate = {}
    if cases:
        ratios = [c["token_accounting"]["compression_ratio"] for c in cases if "token_accounting" in c]
        coverages = [c.get("keyword_coverage", {}).get("coverage_percent", 100) for c in cases if "keyword_coverage" in c]
        aggregate = {
            "case_count": len(cases),
            "avg_compression_ratio": round(mean(ratios), 2) if ratios else 0,
            "avg_keyword_coverage": round(mean(coverages), 2) if coverages else None,
        }

    return {"mode": "replay", "ledger": str(ledger_path), "cases": cases, "aggregate": aggregate}


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["synthetic", "replay"], default="synthetic")
    parser.add_argument("--mock-compressor", action="store_true",
                        help="Use a canned summary instead of calling the real compression model.")
    parser.add_argument("--judge", action="store_true",
                        help="Run the LLM faithfulness judge (requires OPENAI_API_KEY).")
    parser.add_argument("--ledger", default=".tacoagent/memory/compactions.jsonl",
                        help="Path to compactions.jsonl for replay mode.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Max records to evaluate in replay mode (0 = all).")
    parser.add_argument("--output", default=f"evals/runs/{uuid4().hex}/compression_fidelity_latest.json")
    args = parser.parse_args()

    if args.mode == "synthetic":
        report = run_synthetic(mock_compressor=args.mock_compressor, judge=args.judge)
    else:
        report = run_replay(Path(args.ledger), judge=args.judge, limit=args.limit)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
