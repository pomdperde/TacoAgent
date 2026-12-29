"""多 agent 交接上下文（scope）的回归测试。

覆盖：
- 历史交接摘要按“最新优先”取用，并在有余量时用 session snapshot 补足
- 协调工件（契约/计划/当前步骤）随 scope 交给专家，且按字段裁剪
- 没有工件时 scope 不出现空字段
"""

from __future__ import annotations

import json
import unittest

from tacoagent.graph.coordination import (
    build_artifact,
    build_plan_artifact,
    build_step_artifact,
    build_task_contract,
)
from tacoagent.graph.handoff_scope import (
    _prior_handoff_summaries,
    build_code_scope,
    build_search_scope,
)


def _handoff(index: int, *, to_agent: str = "codeAgent") -> dict:
    return {
        "from_agent": "planner",
        "to_agent": to_agent,
        "instruction": f"step {index}",
        "summary": f"summary-{index}",
        "status": "success",
        "cost": {"tokens": 10, "turns": 1, "elapsed_ms": 1},
    }


class PriorHandoffSummaryTests(unittest.TestCase):
    def test_latest_summaries_come_first(self) -> None:
        state = {"agent_handoffs": [_handoff(i) for i in range(1, 13)]}
        self.assertEqual(
            _prior_handoff_summaries(state, limit=3),
            ["summary-12", "summary-11", "summary-10"],
        )

    def test_exclude_target_agent(self) -> None:
        state = {"agent_handoffs": [
            _handoff(1, to_agent="codeAgent"),
            _handoff(2, to_agent="searchAgent"),
            _handoff(3, to_agent="codeAgent"),
        ]}
        self.assertEqual(
            _prior_handoff_summaries(state, exclude_to="codeAgent", limit=3),
            ["summary-2"],
        )

    def test_snapshot_fills_remaining_slots_newest_first(self) -> None:
        snapshot = json.dumps([
            {"summary": "old-1"},
            {"summary": "old-2"},
            {"summary": "old-3"},
        ])
        state = {
            "agent_handoffs": [_handoff(1)],
            "handoff_session_snapshot": snapshot,
        }
        self.assertEqual(
            _prior_handoff_summaries(state, limit=3),
            ["summary-1", "old-3", "old-2"],
        )

    def test_snapshot_is_skipped_when_limit_is_reached(self) -> None:
        state = {
            "agent_handoffs": [_handoff(i) for i in range(1, 4)],
            "handoff_session_snapshot": json.dumps([{"summary": "old"}]),
        }
        self.assertEqual(
            _prior_handoff_summaries(state, limit=3),
            ["summary-3", "summary-2", "summary-1"],
        )


class CoordinationScopeTests(unittest.TestCase):
    def _state(self) -> dict:
        contract = build_task_contract(
            None,
            objective="parser must reject empty input",
            acceptance_criteria=["empty input raises ValueError"],
            verification_commands=["python -m pytest tests/test_parser.py -q"],
        )
        plan = build_plan_artifact(
            None,
            plan_summary="guard the parser entry point",
            todos=[
                {"id": "t1", "content": "add guard", "status": "in_progress"},
                {"id": "t2", "content": "run tests", "status": "pending"},
            ],
        )
        step = build_step_artifact(
            None,
            agent="codeAgent",
            instruction="add the guard",
            status="success",
            changed_files=["parser.py"],
        )
        return {
            "task": "parser must reject empty input",
            "task_contract": contract,
            "plan_artifact": plan,
            "current_step": step,
        }

    def test_code_scope_carries_the_versioned_artifacts(self) -> None:
        scope = build_code_scope(self._state(), "add the guard to parser.py")
        contract = scope["task_contract"]
        self.assertEqual(contract["version"], 1)
        self.assertEqual(contract["objective"], "parser must reject empty input")
        self.assertEqual(
            contract["verification_commands"], ["python -m pytest tests/test_parser.py -q"]
        )
        self.assertEqual(scope["plan"]["steps"][0]["id"], "t1")
        self.assertEqual(scope["current_step"]["agent"], "codeAgent")
        self.assertEqual(scope["current_step"]["changed_files"], ["parser.py"])

    def test_search_scope_carries_the_same_contract(self) -> None:
        scope = build_search_scope(self._state(), "find the parser contract")
        self.assertEqual(scope["task_contract"]["version"], 1)
        self.assertIn("plan", scope)

    def test_scope_omits_absent_artifacts(self) -> None:
        scope = build_search_scope({"task": "plain task"}, "look it up")
        for key in ("task_contract", "plan", "current_step"):
            self.assertNotIn(key, scope)

    def test_plan_steps_are_trimmed(self) -> None:
        state = self._state()
        state["plan_artifact"] = build_artifact(
            None,
            "plan",
            {
                "summary": "long plan",
                "steps": [
                    {"id": f"t{i}", "content": "x" * 400, "status": "pending"}
                    for i in range(15)
                ],
            },
        )
        steps = build_code_scope(state, "do the work")["plan"]["steps"]
        self.assertEqual(len(steps), 8)
        self.assertEqual(len(steps[0]["content"]), 200)


if __name__ == "__main__":
    unittest.main()
