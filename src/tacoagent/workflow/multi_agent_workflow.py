from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from tacoagent.workflow.driver import prepare_workflow_run, stream_graph_workflow
from tacoagent.workflow.single_agent_workflow import _observed_node
from tacoagent.graph.context_compressor_node import context_compressor_node, context_compressor_route
from tacoagent.graph.context_monitor_node import context_monitor_node, context_monitor_route
from tacoagent.graph.final_node import final_node
from tacoagent.graph.verifier_node import verifier_node, verifier_route
from tacoagent.graph.multi_agent_supervisor_node import multi_agent_supervisor_node
from tacoagent.graph.state import TacoGraphState
from tacoagent.workflow.graph_failure import handle_node_error, workflow_failure_node
from tacoagent.graph.entry_nodes import chat_responder_node, intent_route_fn, intent_router_node


def build_multi_agent_workflow() -> CompiledStateGraph:
    graph = StateGraph(TacoGraphState)
    graph.set_node_defaults(error_handler=handle_node_error)
    graph.add_node("workflow_failure", workflow_failure_node, error_handler=None)
    graph.add_edge("workflow_failure", END)
    graph.add_node("intent_router", _observed_node("intent_router", intent_router_node))
    graph.add_node("chat_responder", _observed_node("chat_responder", chat_responder_node))
    graph.add_node(
        "multi_agent_supervisor",
        _observed_node("multi_agent_supervisor", multi_agent_supervisor_node),
    )
    graph.add_node("verifier", _observed_node("verifier", verifier_node))
    graph.add_node("context_monitor", _observed_node("context_monitor", context_monitor_node))
    graph.add_node("context_compressor", _observed_node("context_compressor", context_compressor_node))
    graph.add_node("final", _observed_node("final", final_node))
    graph.add_edge(START, "intent_router")
    graph.add_conditional_edges(
        "intent_router",
        intent_route_fn,
        {"chat": "chat_responder", "workflow": "multi_agent_supervisor"},
    )
    graph.add_edge("chat_responder", END)
    graph.add_edge("multi_agent_supervisor", "context_monitor")
    graph.add_conditional_edges(
        "context_monitor",
        context_monitor_route,
        {
            "context_compressor": "context_compressor",
            "verifier": "verifier",
            "final": "final",
        },
    )
    graph.add_conditional_edges(
        "context_compressor",
        context_compressor_route,
        {"verifier": "verifier", "final": "final"},
    )
    graph.add_conditional_edges(
        "verifier", verifier_route, {
            "actor": "multi_agent_supervisor",
            "final": "final",
        }
    )
    graph.add_edge("final", END)
    return graph.compile()


def _translate_event(node: str, payload: dict[str, Any]) -> dict[str, Any]:
    if node == "intent_router":
        return {"type": "intent_route", **payload}
    if node == "chat_responder":
        return {
            "type": "final_answer",
            "content": payload.get("final_answer", ""),
            "streamed": True,
        }
    if node == "multi_agent_supervisor":
        return {"type": "plan_snapshot", **payload}
    if node == "verifier":
        return {
            "type": "verifier_result",
            "passed": bool(payload.get("passed", False)),
            "attempts": payload.get("attempts", 0),
            "checks": payload.get("verification_checks", []),
            "results": payload.get("verification_results", []),
            "last_error": payload.get("last_error", ""),
        }
    if node == "final":
        return {"type": "final_answer", "content": payload.get("final_answer", "")}
    if node in {"context_monitor", "context_compressor"}:
        return {"type": "context_update", "node": node, **payload}
    return {"type": "node_update", "node": node, "update": payload}


def stream_multi_agent_workflow_events(
    task: str,
    *,
    workspace: str | Path,
    max_attempts: int = 3,
    session_context: str = "",
    session_id: str = "",
    session_turn: int = 0,
    force_workflow: bool = False,
    disable_web_search: bool = False,
    user_channel: Any = None,
    approval_mode: str = "inline",
    approval_handler: Any = None,
) -> Iterator[dict[str, Any]]:
    task = task.strip()
    if not task:
        raise ValueError("Task must not be empty")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be greater than zero")
    runtime, recorder, checkpoint = prepare_workflow_run(
        workspace,
        task,
        approval_mode=approval_mode,
        approval_handler=approval_handler,
    )
    inputs: TacoGraphState = {
        "task": task,
        "messages": [HumanMessage(content=task)],
        "attempts": 0,
        "max_attempts": max_attempts,
        "passed": False,
        "session_context": session_context,
        "session_id": session_id,
        "session_turn": session_turn,
        "force_workflow": force_workflow,
        "disable_web_search": disable_web_search,
        "actor_convergence_limit": 4,
        "user_channel": user_channel,
    }
    yield from stream_graph_workflow(
        task=task,
        workflow="multi-agent",
        record_scope="multi-agent",
        runtime=runtime,
        inputs=inputs,
        recorder=recorder,
        checkpoint=checkpoint,
        graph=build_multi_agent_workflow(),
        translate=_translate_event,
        completed_nodes={"chat_responder", "final"},
        failure_node="workflow_failure",
    )
