"""阈值触发自动 handoff 的单元测试。

覆盖 handoff_gate 模块的全部核心路径：
- TriggeredAutoHandoff truthiness 语义
- tokens / turns / count 三个阈值的触发判定
- 多条件同时触发时 reasons 列表
- auto_session=False 的禁用路径
- apply_auto_handoff 后的状态变换（accum 归零 / auto_trigger_count +1 / snapshot 写入）
- accumulate / reset 独立函数
- state 里的阈值覆盖
"""

from __future__ import annotations

import json
import unittest

from tacoagent.graph.handoff_gate import (
    DEFAULT_HANDOFF_THRESHOLDS,
    TriggeredAutoHandoff,
    accumulate_handoff_cost,
    apply_auto_handoff,
    build_handoff_session_snapshot,
    check_auto_handoff,
    reset_handoff_accum,
)


def _handoff(*, tokens: int = 0, turns: int = 0, summary: str = "ok") -> dict:
    return {
        "from_agent": "planner",
        "to_agent": "codeAgent",
        "instruction": "build something",
        "summary": summary,
        "cost": {"tokens": tokens, "turns": turns, "elapsed_ms": 0},
        "status": "success",
        "scope": {},
        "turn_index": 1,
        "session_turn": 0,
        "triggered_auto_handoff": False,
    }


class TriggeredAutoHandoffTruthinessTests(unittest.TestCase):
    def test_empty_is_falsy(self) -> None:
        self.assertFalse(bool(TriggeredAutoHandoff()))

    def test_nonempty_is_truthy(self) -> None:
        t = TriggeredAutoHandoff({"triggered": True, "reasons": ["tokens >= 2500"]})
        self.assertTrue(bool(t))
        self.assertEqual(t["triggered"], True)
        self.assertIn("tokens >= 2500", t["reasons"])


class AutoHandoffGateTests(unittest.TestCase):
    """核心：check + apply 的阈值判定链路。"""

    def _new_state(self, **overrides) -> dict:
        state: dict = {
            "task": "test task",
            "agent_handoffs": [],
            "handoff_cost_accum": {"tokens": 0, "turns": 0},
            "handoff_auto_trigger_count": 0,
            "handoff_session_snapshot": "",
        }
        state.update(overrides)
        return state

    # ---- 禁用路径 ----
    def test_no_trigger_when_auto_session_disabled(self) -> None:
        state = self._new_state(handoff_auto_session=False)
        # 即便给超阈值的 cost 也不该触发
        handoff = _handoff(tokens=99999, turns=99)
        state["agent_handoffs"] = [handoff] * 10
        triggered = check_auto_handoff(state, handoff)
        self.assertFalse(bool(triggered))
        self.assertEqual(state["handoff_auto_trigger_count"], 0)

    # ---- 未超阈值 ----
    def test_no_trigger_below_all_thresholds(self) -> None:
        state = self._new_state()
        handoff = _handoff(tokens=100, turns=1)
        state["agent_handoffs"] = [handoff]
        triggered = check_auto_handoff(state, handoff)
        self.assertFalse(bool(triggered))
        # accum 仍应累加（即便没触发）
        self.assertEqual(state["handoff_cost_accum"]["tokens"], 100)
        self.assertEqual(state["handoff_cost_accum"]["turns"], 1)

    # ---- tokens 阈值触发 ----
    def test_trigger_on_tokens_threshold(self) -> None:
        state = self._new_state()
        # 先累加到阈值以下
        prior = _handoff(tokens=2000, turns=2)
        state["agent_handoffs"] = [prior]
        accumulate_handoff_cost(state, prior)
        # 再来一个把 tokens 推过 2500
        handoff = _handoff(tokens=600, turns=2)
        state["agent_handoffs"].append(handoff)
        triggered = check_auto_handoff(state, handoff)
        self.assertTrue(bool(triggered))
        self.assertTrue(any("tokens" in r for r in triggered["reasons"]))
        self.assertEqual(triggered["accum"]["tokens"], 2600)

    # ---- turns 阈值触发 ----
    def test_trigger_on_turns_threshold(self) -> None:
        state = self._new_state()
        for i in range(5):
            handoff = _handoff(tokens=100, turns=1, summary=f"round-{i}")
            state["agent_handoffs"].append(handoff)
            accumulate_handoff_cost(state, handoff)
        # 第 6 次 handoff，turns 累计到 6
        handoff = _handoff(tokens=50, turns=1, summary="round-5")
        state["agent_handoffs"].append(handoff)
        triggered = check_auto_handoff(state, handoff)
        self.assertTrue(bool(triggered))
        self.assertTrue(any("turns" in r for r in triggered["reasons"]))

    # ---- count 阈值触发 ----
    def test_trigger_on_count_threshold(self) -> None:
        state = self._new_state()
        for i in range(4):
            handoff = _handoff(tokens=50, turns=1, summary=f"handoff-{i}")
            state["agent_handoffs"].append(handoff)
        # 第 4 次本身就会触发（len == count_threshold == 4）
        handoff = state["agent_handoffs"][-1]
        triggered = check_auto_handoff(state, handoff)
        self.assertTrue(bool(triggered))
        self.assertTrue(any("handoff count" in r for r in triggered["reasons"]))
        self.assertEqual(triggered["handoff_count"], 4)

    def test_count_threshold_fires_once_per_batch(self) -> None:
        """数量阈值按“距上次换段”计数：触发后下一条不会立刻再触发。"""
        state = self._new_state()
        state["handoff_count_threshold"] = 2
        for i in range(2):
            handoff = _handoff(tokens=10, turns=1, summary=f"h{i}")
            state["agent_handoffs"].append(handoff)
            triggered = check_auto_handoff(state, handoff)
        self.assertTrue(bool(triggered))
        self.assertEqual(triggered["handoff_count"], 2)
        apply_auto_handoff(state, triggered)

        nxt = _handoff(tokens=10, turns=1, summary="next")
        state["agent_handoffs"].append(nxt)
        self.assertFalse(bool(check_auto_handoff(state, nxt)))

        # 再攒够 2 条后重新触发
        following = _handoff(tokens=10, turns=1, summary="following")
        state["agent_handoffs"].append(following)
        self.assertTrue(bool(check_auto_handoff(state, following)))

    # ---- 多条件同时触发 ----
    def test_multi_reason_trigger(self) -> None:
        state = self._new_state()
        # supervisor 的正确调用模式：每次 specialist 结束后都调 check_auto_handoff，
        # 内部 accumulate 那一条的 cost。这里前 3 条先独立累加（模拟前 3 次 check）。
        for i in range(3):
            h = _handoff(tokens=1000, turns=3, summary=f"bulk-{i}")
            state["agent_handoffs"].append(h)
            accumulate_handoff_cost(state, h)  # 前 3 条先各自累加
        self.assertEqual(state["handoff_cost_accum"], {"tokens": 3000, "turns": 9})
        # 第 4 条：count=4, accum.tokens=4000, accum.turns=12 —— 三个阈值全超
        handoff = _handoff(tokens=1000, turns=3, summary="bulk-3")
        state["agent_handoffs"].append(handoff)
        triggered = check_auto_handoff(state, handoff)  # 内部会再 accumulate 这一条
        self.assertTrue(bool(triggered))
        reasons = triggered["reasons"]
        self.assertGreaterEqual(len(reasons), 3)  # tokens, turns, count 全命中
        self.assertEqual(triggered["accum"]["tokens"], 4000)
        self.assertEqual(triggered["accum"]["turns"], 12)
        self.assertEqual(triggered["session_turn"], 1)  # 从 0 递增到 1
        self.assertEqual(triggered["previous_session_turn"], 0)
        self.assertIsInstance(triggered["snapshot"], str)
        self.assertTrue(len(triggered["snapshot"]) > 0)

    # ---- apply 状态变换 ----
    def test_apply_resets_accum_and_increments_session(self) -> None:
        state = self._new_state()
        # 先让 accum 有值，有一些 handoffs
        for i in range(3):
            h = _handoff(tokens=800, turns=2, summary=f"before-{i}")
            state["agent_handoffs"].append(h)
            accumulate_handoff_cost(state, h)
        handoff = _handoff(tokens=800, turns=2, summary="final")
        state["agent_handoffs"].append(handoff)
        triggered = check_auto_handoff(state, handoff)
        self.assertTrue(bool(triggered))
        # apply 前
        self.assertEqual(state["handoff_auto_trigger_count"], 0)
        self.assertNotEqual(state["handoff_cost_accum"], {"tokens": 0, "turns": 0})

        apply_auto_handoff(state, triggered)

        # apply 后状态变换验证
        self.assertEqual(state["handoff_cost_accum"], {"tokens": 0, "turns": 0})
        self.assertEqual(state["handoff_auto_trigger_count"], 1)
        self.assertIsInstance(state["handoff_session_snapshot"], str)
        self.assertTrue(len(state["handoff_session_snapshot"]) > 0)
        # 最后一条 handoff 被标记
        self.assertTrue(state["agent_handoffs"][-1]["triggered_auto_handoff"])

    def test_multiple_auto_handoffs_increment_session_turn(self) -> None:
        """模拟两次 auto handoff：第一次 session_turn=0→1，第二次 1→2。"""
        state = self._new_state()

        # 第一次触发
        h1 = _handoff(tokens=3000, turns=3, summary="first batch")
        state["agent_handoffs"].append(h1)
        triggered1 = check_auto_handoff(state, h1)
        apply_auto_handoff(state, triggered1)
        self.assertEqual(state["handoff_auto_trigger_count"], 1)

        # 第二次触发：再来一批
        state["handoff_cost_accum"] = {"tokens": 0, "turns": 0}  # apply 已做，这里冗余
        h2 = _handoff(tokens=3000, turns=3, summary="second batch")
        state["agent_handoffs"].append(h2)
        triggered2 = check_auto_handoff(state, h2)
        apply_auto_handoff(state, triggered2)
        self.assertEqual(state["handoff_auto_trigger_count"], 2)
        self.assertTrue(state["agent_handoffs"][-1]["triggered_auto_handoff"])

    # ---- 阈值覆盖 ----
    def test_state_threshold_override(self) -> None:
        state = self._new_state()
        state["handoff_token_threshold"] = 100  # 覆盖默认 2500
        handoff = _handoff(tokens=150, turns=1)
        state["agent_handoffs"].append(handoff)
        triggered = check_auto_handoff(state, handoff)
        self.assertTrue(bool(triggered))
        self.assertTrue(any("tokens" in r for r in triggered["reasons"]))

    def test_override_thresholds_param(self) -> None:
        state = self._new_state()
        # 用 override_thresholds 参数把 count 阈值调到 2
        overrides = {"handoff_count_threshold": 2}
        h1 = _handoff(tokens=10, turns=1, summary="a")
        h2 = _handoff(tokens=10, turns=1, summary="b")
        state["agent_handoffs"] = [h1, h2]
        triggered = check_auto_handoff(state, h2, override_thresholds=overrides)
        self.assertTrue(bool(triggered))
        self.assertTrue(any("handoff count" in r for r in triggered["reasons"]))

    # ---- 单独函数 ----
    def test_accumulate_handoff_cost_independent(self) -> None:
        state = self._new_state()
        h1 = _handoff(tokens=100, turns=2)
        h2 = _handoff(tokens=50, turns=3)
        accumulate_handoff_cost(state, h1)
        self.assertEqual(state["handoff_cost_accum"], {"tokens": 100, "turns": 2})
        accumulate_handoff_cost(state, h2)
        self.assertEqual(state["handoff_cost_accum"], {"tokens": 150, "turns": 5})

    def test_reset_handoff_accum_independent(self) -> None:
        state = self._new_state()
        accumulate_handoff_cost(state, _handoff(tokens=500, turns=5))
        self.assertNotEqual(state["handoff_cost_accum"], {"tokens": 0, "turns": 0})
        reset_handoff_accum(state)
        self.assertEqual(state["handoff_cost_accum"], {"tokens": 0, "turns": 0})

    def test_build_snapshot_empty(self) -> None:
        state = self._new_state()
        self.assertEqual(build_handoff_session_snapshot(state), "")

    def test_build_snapshot_nonempty(self) -> None:
        state = self._new_state()
        for i in range(5):
            state["agent_handoffs"].append(
                _handoff(tokens=100 * i, turns=i, summary=f"summary-{i}")
            )
        snap = build_handoff_session_snapshot(state)
        parsed = json.loads(snap)
        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 5)
        # 每条 snapshot 应有关键字段
        for item in parsed:
            self.assertIn("to_agent", item)
            self.assertIn("summary", item)
            self.assertIn("cost", item)
            self.assertIn("triggered_auto_handoff", item)

    def test_apply_noop_on_empty_triggered(self) -> None:
        state = self._new_state()
        # 空 TriggeredAutoHandoff → apply 无效
        apply_auto_handoff(state, TriggeredAutoHandoff())
        self.assertEqual(state["handoff_cost_accum"], {"tokens": 0, "turns": 0})
        self.assertEqual(state["handoff_auto_trigger_count"], 0)

    # ---- DEFAULT_HANDOFF_THRESHOLDS 常量确认 ----
    def test_default_thresholds_shape(self) -> None:
        self.assertEqual(DEFAULT_HANDOFF_THRESHOLDS["handoff_token_threshold"], 2500)
        self.assertEqual(DEFAULT_HANDOFF_THRESHOLDS["handoff_turn_threshold"], 6)
        self.assertEqual(DEFAULT_HANDOFF_THRESHOLDS["handoff_count_threshold"], 4)
        self.assertTrue(DEFAULT_HANDOFF_THRESHOLDS["handoff_auto_session"])


if __name__ == "__main__":
    unittest.main()
