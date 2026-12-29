from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph

from tacoagent.workflow.driver import prepare_workflow_run, stream_graph_workflow
from tacoagent.workflow.builder import MULTI_AGENT_DYNAMIC, build_dynamic_graph
from tacoagent.graph.approval_node import approval_node
from tacoagent.graph.context_compressor_node import context_compressor_node
from tacoagent.graph.context_monitor_node import context_monitor_node
from tacoagent.graph.final_node import final_node
from tacoagent.graph.orchestration_config import OrchestrationConfig
from tacoagent.graph.routing import (
    multi_agent_decisions,
    multi_agent_should_retry,
)
from tacoagent.graph.saver import process_checkpointer
from tacoagent.graph.verifier_node import verifier_node
from tacoagent.graph.multi_agent_supervisor_node import multi_agent_supervisor_node
from tacoagent.graph.state import TacoGraphState, node_view
from tacoagent.graph.entry_nodes import chat_responder_node, intent_router_node


def multi_agent_verifier_node(state: TacoGraphState) -> dict[str, Any]:
    """Verifier plus the multi-agent retry hint.

    The shared verifier only publishes a verdict and its failure routing. Here
    an allowed retry always goes through the compressor first, so an actionable
    failure records that the next attempt belongs to the supervisor; only this
    profile reads the value. Environment failures and exhausted escalation are
    terminal.
    """
    output = verifier_node(state)
    merged = {**node_view(state), **node_view(output)}
    if multi_agent_should_retry(merged):
        return {**output, "context_next_node": "multi_agent_supervisor"}
    return output


def build_multi_agent_workflow(
    *,
    checkpointer: Any = None,
    include_approval: bool = False,
) -> CompiledStateGraph:
    """Assemble the multi-agent graph with runtime-decided transitions.

    No edges are declared besides ``START -> intent_router``: every node names
    its successor through ``Command(goto=...)``, so the collaboration order is
    a runtime decision rather than a fixed DAG.
    """
    nodes = {
        "intent_router": intent_router_node,
        "chat_responder": chat_responder_node,
        "multi_agent_supervisor": multi_agent_supervisor_node,
        "verifier": multi_agent_verifier_node,
        "context_monitor": context_monitor_node,
        "context_compressor": context_compressor_node,
        "final": final_node,
    }
    if include_approval:
        nodes["approval"] = approval_node
    return build_dynamic_graph(
        MULTI_AGENT_DYNAMIC,
        nodes,
        decisions=multi_agent_decisions(include_approval=include_approval),
        checkpointer=checkpointer,
    )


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
            "failure_class": payload.get("failure_class", ""),
            "failure_repeats": payload.get("failure_repeats", 0),
            "escalation_level": payload.get("escalation_level", 0),
            "retry_decision": payload.get("retry_decision", {}),
            "coordination_phase": payload.get("coordination_phase", ""),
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
    orchestration = OrchestrationConfig(max_attempts=max_attempts)
    suspending = approval_mode == "interrupt"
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
        "actor_convergence_limit": orchestration.actor_convergence_limit,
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
        graph=build_multi_agent_workflow(
            checkpointer=process_checkpointer() if suspending else None,
            include_approval=suspending,
        ),
        translate=_translate_event,
        completed_nodes={"chat_responder", "final"},
        failure_node="workflow_failure",
        orchestration=orchestration,
        thread_id=runtime.trace_id if suspending else "",
    )
