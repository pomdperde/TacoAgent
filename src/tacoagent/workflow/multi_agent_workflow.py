from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from tacoagent.core.runtime import RuntimeState
from tacoagent.core.checkpoint import CheckpointManager, merge_checkpoint_update
from tacoagent.core.trace import WorkflowEventRecorder
from tacoagent.workflow.single_agent_workflow import _observed_node
from tacoagent.graph.context_compressor_node import context_compressor_node, context_compressor_route
from tacoagent.graph.context_monitor_node import context_monitor_node, context_monitor_route
from tacoagent.graph.final_node import final_node
from tacoagent.graph.verifier_node import verifier_node, verifier_route
from tacoagent.graph.multi_agent_supervisor_node import multi_agent_supervisor_node
from tacoagent.graph.state import TacoGraphState
from tacoagent.workflow.graph_failure import (
    WorkflowExecutionError, handle_node_error, workflow_failure_node,
)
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
) -> Iterator[dict[str, Any]]:
    task = task.strip()
    if not task:
        raise ValueError("Task must not be empty")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be greater than zero")
    runtime = RuntimeState(workspace)
    recorder = WorkflowEventRecorder(runtime, task=task)
    checkpoint = CheckpointManager(runtime, task=task)
    recorder.start("multi-agent", task)
    inputs: TacoGraphState = {
        "task": task,
        "runtime": runtime,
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
    checkpoint_state: dict[str, Any] = dict(inputs)
    for part in build_multi_agent_workflow().stream(
        inputs, stream_mode=["updates", "custom"], version="v2"
    ):
        mode, event = part["type"], part["data"]
        if mode == "custom":
            recorder.record("multi-agent", event)
            yield event
            continue
        for node, update in event.items():
            payload = update if isinstance(update, dict) else {}
            checkpoint_state = merge_checkpoint_update(checkpoint_state, payload)
            recorder.record_graph_update({node: payload})
            checkpoint_status = (
                "failed" if node == "workflow_failure"
                else "completed" if node in {"chat_responder", "final"}
                else "running"
            )
            checkpoint_event = checkpoint.save(
                checkpoint_state,
                status=checkpoint_status,
                latest_node=node,
                event={"type": "graph_update", "node": node, "update": payload},
                snapshot_workspace=checkpoint_status != "running",
            )
            if checkpoint_event is not None:
                recorder.record("multi-agent", checkpoint_event)
                yield checkpoint_event
            if node == "workflow_failure":
                failure = {"type": "workflow_error", **payload["workflow_error"]}
                recorder.record("multi-agent", failure)
                recorder.end(status="failed", result=payload)
                yield failure
                raise WorkflowExecutionError(payload["final_answer"])
            if node == "intent_router":
                output = {"type": "intent_route", **payload}
            elif node == "chat_responder":
                output = {"type": "final_answer", "content": payload.get("final_answer", "")}
            elif node == "multi_agent_supervisor":
                output = {"type": "plan_snapshot", **payload}
            elif node == "verifier":
                output = {
                    "type": "verifier_result",
                    "passed": bool(payload.get("passed", False)),
                    "attempts": payload.get("attempts", 0),
                    "checks": payload.get("verification_checks", []),
                    "results": payload.get("verification_results", []),
                    "last_error": payload.get("last_error", ""),
                }
            elif node == "final":
                output = {"type": "final_answer", "content": payload.get("final_answer", "")}
            elif node in {"context_monitor", "context_compressor"}:
                output = {"type": "context_update", "node": node, **payload}
            else:
                output = {"type": "node_update", "node": node, "update": payload}
            recorder.record("multi-agent", output)
            if output["type"] == "final_answer":
                recorder.end(status="completed", result=output.get("content", ""))
            yield output
