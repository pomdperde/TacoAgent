"""Conditional-edge routing for every TacoAgent graph.

Nodes only publish conclusions (``passed``, ``verification_status``,
``attempts``, ``context_should_*``); the decision of where to go next lives
here. Workflow builders reference these functions by name, so a topology
change never requires editing a node.
"""

from __future__ import annotations

from typing import Any, Callable

from langgraph.graph import END

from tacoagent.graph.state import TacoGraphState, node_view

CONTEXT_TARGETS = frozenset({"actor", "verifier", "final"})
# The verifier still reports "actor" for a retry; in the multi-agent profile
# that attempt is owned by the supervisor after the context is compressed.
MULTI_AGENT_TARGETS = {
    "actor": "multi_agent_supervisor",
    "multi_agent_supervisor": "multi_agent_supervisor",
    "verifier": "verifier",
    "final": "final",
}
MULTI_AGENT_DECISION_NODES = (
    "intent_router",
    "chat_responder",
    "multi_agent_supervisor",
    "context_monitor",
    "context_compressor",
    "verifier",
    "final",
)


def _view(state: TacoGraphState | dict[str, Any]) -> dict[str, Any]:
    return node_view(state)


def _after_context(state: dict[str, Any]) -> str:
    target = str(state.get("context_next_node", "verifier"))
    return target if target in CONTEXT_TARGETS else "verifier"


def intent_route(state: TacoGraphState) -> str:
    """Send conversational input to the chat responder, tasks to the workflow."""
    return "workflow" if _view(state).get("intent_route") == "workflow" else "chat"


def context_monitor_route(state: TacoGraphState) -> str:
    """Compress before a node runs when the context budget is exceeded."""
    state = _view(state)
    if state.get("passed"):
        return "final"
    # Route to compressor for either elision (soft) or summarization (hard).
    if state.get("context_should_elide") or state.get("context_should_compress"):
        return "context_compressor"
    return _after_context(state)


def context_compressor_route(state: TacoGraphState) -> str:
    """Resume the interrupted hop once compression finished."""
    state = _view(state)
    if state.get("passed"):
        return "final"
    return _after_context(state)


def actor_route(state: TacoGraphState) -> str:
    """After a mid-run user steer, re-plan instead of verifying stale work."""
    return "replan" if _view(state).get("plan_superseded") else "verify"


def verifier_route(state: TacoGraphState) -> str:
    """Retry only on an actionable failure that still has budget left."""
    state = _view(state)
    if state.get("passed"):
        return "final"
    if state.get("verification_status") in {"blocked", "timed_out", "not_verified"}:
        return "final"
    if int(state.get("attempts", 0)) >= int(state.get("max_attempts", 3)):
        return "final"
    return "actor"


def multi_agent_should_retry(state: TacoGraphState | dict[str, Any]) -> bool:
    """Whether the verifier's failure routing allows another supervisor pass.

    The verifier publishes a structured decision (failure class, repetition
    count, escalation level). Runs that only publish the legacy verdict fall
    back to ``verifier_route`` so the older graph behaviour is preserved.
    """
    view = _view(state)
    if view.get("passed"):
        return False
    decision = view.get("retry_decision")
    if isinstance(decision, dict) and "should_retry" in decision:
        return bool(decision["should_retry"])
    return verifier_route(view) == "actor"


def _multi_agent_context_target(state: dict[str, Any]) -> str:
    """Resume point after the context pipeline, in multi-agent node names."""
    if state.get("passed"):
        return "final"
    target = str(state.get("context_next_node", "verifier"))
    return MULTI_AGENT_TARGETS.get(target, "verifier")


def multi_agent_target(
    node: str,
    state: TacoGraphState | dict[str, Any],
    *,
    after_supervisor: str = "context_monitor",
) -> str:
    """Successor of ``node`` in the edge-free multi-agent graph.

    Every node answers with ``Command(goto=...)``; this table is the only place
    that decides the order, so the topology needs no static edges. A failed
    verification compresses the conversation first, then the supervisor plans
    the next attempt from the compressed context.
    """
    view = _view(state)
    if node == "intent_router":
        return "chat_responder" if intent_route(view) == "chat" else "multi_agent_supervisor"
    if node == "multi_agent_supervisor":
        return after_supervisor
    if node == "approval":
        return "context_monitor"
    if node == "context_monitor":
        if view.get("context_should_elide") or view.get("context_should_compress"):
            return "context_compressor"
        return _multi_agent_context_target(view)
    if node == "context_compressor":
        return _multi_agent_context_target(view)
    if node == "verifier":
        return "context_compressor" if multi_agent_should_retry(view) else "final"
    return END


def multi_agent_decisions(
    *, include_approval: bool = False
) -> dict[str, Callable[[dict[str, Any]], str]]:
    """Build the node -> successor table consumed by ``build_dynamic_graph``."""
    after_supervisor = "approval" if include_approval else "context_monitor"
    names = MULTI_AGENT_DECISION_NODES + (("approval",) if include_approval else ())
    return {
        name: (
            lambda state, _name=name: multi_agent_target(
                _name, state, after_supervisor=after_supervisor
            )
        )
        for name in names
    }


ROUTERS = {
    "intent": intent_route,
    "context_monitor": context_monitor_route,
    "context_compressor": context_compressor_route,
    "actor": actor_route,
    "verifier": verifier_route,
}
