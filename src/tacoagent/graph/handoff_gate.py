from __future__ import annotations

import json
from typing import Any

from tacoagent.graph.state import AgentHandoff, TacoGraphState


DEFAULT_HANDOFF_THRESHOLDS = {
    "handoff_token_threshold": 2_500,
    "handoff_turn_threshold": 6,
    "handoff_count_threshold": 4,
    "handoff_auto_session": True,
}

# 压缩 snapshot 里每条 handoff 留的最大字段长度
_SUMMARY_MAX = 220
_INSTRUCTION_MAX = 160


class TriggeredAutoHandoff(dict):
    """阈值触发自动 handoff 的判定结果。非空表示已触发；空表示未触发。"""


def _current_accum(state: TacoGraphState) -> dict[str, int]:
    current = state.get("handoff_cost_accum") or {}
    return {
        "tokens": int(current.get("tokens", 0) or 0),
        "turns": int(current.get("turns", 0) or 0),
    }


def accumulate_handoff_cost(state: TacoGraphState, handoff: AgentHandoff) -> dict[str, int]:
    """把一个刚完成的 handoff 的 cost 累加到当前 session。"""
    accum = _current_accum(state)
    cost = handoff.get("cost") or {}
    accum["tokens"] += int(cost.get("tokens", 0) or 0)
    accum["turns"] += int(cost.get("turns", 0) or 0)
    state["handoff_cost_accum"] = accum
    return accum


def build_handoff_session_snapshot(state: TacoGraphState, limit: int = 12) -> str:
    """把最近 N 条 handoff 压缩成紧凑 JSON。

    每条只留 to_agent / summary / status / cost / triggered_auto_handoff，
    instruction 不放进 snapshot（已经在上层 scope 里单独处理）。
    """
    handoffs = list(state.get("agent_handoffs", []))
    if not handoffs:
        return ""
    recent = handoffs[-limit:]
    compact = []
    for h in recent:
        summary = str(h.get("summary") or h.get("result") or "").strip()
        compact.append({
            "to_agent": h.get("to_agent"),
            "status": h.get("status", ""),
            "summary": summary[:_SUMMARY_MAX],
            "cost": h.get("cost") or {},
            "triggered_auto_handoff": bool(h.get("triggered_auto_handoff")),
            "turn_index": h.get("turn_index"),
        })
    return json.dumps(compact, ensure_ascii=False, default=str)


def _handoffs_since_last_trigger(state: TacoGraphState) -> int:
    """Count handoffs produced since the last auto handoff.

    Using the lifetime list length would make every handoff after the fourth
    start a new session; the threshold should fire once per N handoffs.
    """
    count = 0
    for item in reversed(state.get("agent_handoffs", [])):
        if item.get("triggered_auto_handoff"):
            break
        count += 1
    return count


def check_auto_handoff(
    state: TacoGraphState,
    handoff: AgentHandoff,
    *,
    override_thresholds: dict[str, Any] | None = None,
) -> TriggeredAutoHandoff:
    """检查刚完成的 handoff 是否触发自动 handoff。

    返回值 truthy 表示触发；为 False 表示继续当前 session。
    """
    config = {**DEFAULT_HANDOFF_THRESHOLDS, **(override_thresholds or {})}
    auto_session = bool(state.get("handoff_auto_session", config["handoff_auto_session"]))
    if not auto_session:
        return TriggeredAutoHandoff()

    accum = accumulate_handoff_cost(state, handoff)
    handoff_count = _handoffs_since_last_trigger(state)

    reasons: list[str] = []
    if accum["tokens"] >= int(state.get("handoff_token_threshold", config["handoff_token_threshold"])):
        reasons.append(f"accumulated tokens {accum['tokens']} >= threshold")
    if accum["turns"] >= int(state.get("handoff_turn_threshold", config["handoff_turn_threshold"])):
        reasons.append(f"accumulated turns {accum['turns']} >= threshold")
    if handoff_count >= int(state.get("handoff_count_threshold", config["handoff_count_threshold"])):
        reasons.append(
            f"handoff count {handoff_count} since the last auto handoff >= threshold"
        )
    if not reasons:
        return TriggeredAutoHandoff()

    snapshot = build_handoff_session_snapshot(state)
    current_session_turn = int(state.get("handoff_auto_trigger_count", 0) or 0)
    return TriggeredAutoHandoff({
        "triggered": True,
        "reasons": reasons,
        "accum": accum,
        "handoff_count": handoff_count,
        "snapshot": snapshot,
        "session_turn": current_session_turn + 1,
        "previous_session_turn": current_session_turn,
    })


def apply_auto_handoff(state: TacoGraphState, triggered: TriggeredAutoHandoff) -> None:
    """把触发后的状态写回 state。调用方应该在 handoff 写入 agent_handoffs 之后再调。"""
    if not triggered:
        return
    # 重置当前 session 的 accum —— 开启新的 session 段
    state["handoff_cost_accum"] = {"tokens": 0, "turns": 0}
    # 递增 auto_trigger_count，让下一次 specialist 的 session_id 带新序号
    state["handoff_auto_trigger_count"] = int(triggered.get("session_turn", 1))
    # 把 snapshot 写入 state，让 scope 构建器下次带上 prior_handoff_summaries
    state["handoff_session_snapshot"] = str(triggered.get("snapshot", ""))
    # 标记最后一条 handoff 已触发自动 handoff
    handoffs = list(state.get("agent_handoffs", []))
    if handoffs:
        handoffs[-1]["triggered_auto_handoff"] = True
        state["agent_handoffs"] = handoffs


def reset_handoff_accum(state: TacoGraphState) -> None:
    """显式重置（用于测试或 context_compressor 之后重新开始一段 session）。"""
    state["handoff_cost_accum"] = {"tokens": 0, "turns": 0}
