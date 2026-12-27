from __future__ import annotations

from pathlib import Path
from time import monotonic
from typing import Any, Iterator

from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph

from tacoagent.graph.actor_node import actor_node
from tacoagent.graph.context_compressor_node import context_compressor_node
from tacoagent.graph.context_monitor_node import context_monitor_node
from tacoagent.graph.entry_nodes import chat_responder_node, intent_router_node
from tacoagent.graph.final_node import final_node
from tacoagent.graph.orchestration_config import OrchestrationConfig
from tacoagent.graph.routing import actor_route
from tacoagent.graph.saver import process_checkpointer
from tacoagent.graph.single_agent_planner_node import single_agent_planner_node
from tacoagent.graph.state import TacoGraphState
from tacoagent.graph.verifier_node import verifier_node
from tacoagent.workflow.builder import SINGLE_AGENT_TOPOLOGY, build_graph
from tacoagent.workflow.driver import prepare_workflow_run, stream_graph_workflow

__all__ = ["actor_route", "build_workflow", "stream_workflow_events"]


def build_workflow(
    *,
    checkpointer: Any = None,
    include_approval: bool = False,
) -> CompiledStateGraph:
    """Build TacoAgent's default single-agent graph workflow."""
    return build_graph(
        SINGLE_AGENT_TOPOLOGY,
        {
            "intent_router": intent_router_node,
            "chat_responder": chat_responder_node,
            "single_agent_planner": single_agent_planner_node,
            "actor": actor_node,
            "context_monitor": context_monitor_node,
            "context_compressor": context_compressor_node,
            "verifier": verifier_node,
            "final": final_node,
        },
        checkpointer=checkpointer,
        include_approval=include_approval,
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
    if node == "single_agent_planner":
        return {"type": "plan_snapshot", **payload}
    if node == "actor":
        return {
            "type": "actor_summary",
            "content": payload.get("last_actor_summary", ""),
            "todos": payload.get("todos", []),
        }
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


def stream_workflow_events(
    task: str,
    *,
    workspace: str | Path,
    max_attempts: int = 3,
    session_context: str = "",
    session_id: str = "",
    session_turn: int = 0,
    force_workflow: bool = False,
    require_production_patch: bool = False,
    planner_time_budget_seconds: int = 60,
    actor_time_budget_seconds: int = 300,
    actor_provider_timeout_seconds: float = 60,
    actor_token_budget: int = 200_000,
    actor_max_turns: int = 30,
    verifier_time_budget_seconds: int = 120,
    total_time_budget_seconds: int = 600,
    context_token_limit: int = 400_000,
    context_reserve_tokens: int = 16_384,
    context_compression_ratio: float = 0.65,
    context_keep_recent_tokens: int = 20_000,
    memory_profile_mode: str = "node-trimmed",
    verification_docker_image: str = "",
    target_test_commands: list[str] | None = None,
    checkpoint_mode: str = "light",
    user_channel: Any = None,
    approval_mode: str = "inline",
    approval_handler: Any = None,
) -> Iterator[dict[str, Any]]:
    """Run the compiled graph and expose stable events for CLI consumers."""
    task = task.strip()
    if not task:
        raise ValueError("Task must not be empty")
    if max_attempts <= 0:
        raise ValueError("max_attempts must be greater than zero")
    if context_token_limit <= 0:
        raise ValueError("context_token_limit must be greater than zero")
    if not 0 <= context_reserve_tokens < context_token_limit:
        raise ValueError("context_reserve_tokens must be between zero and context_token_limit")
    if not 0 < context_compression_ratio < 1:
        raise ValueError("context_compression_ratio must be between zero and one")
    if context_keep_recent_tokens < 0:
        raise ValueError("context_keep_recent_tokens must not be negative")
    if memory_profile_mode not in {"node-trimmed", "legacy-uniform"}:
        raise ValueError("memory_profile_mode must be node-trimmed or legacy-uniform")

    orchestration = OrchestrationConfig(
        max_attempts=max_attempts,
        context_token_limit=context_token_limit,
        context_reserve_tokens=context_reserve_tokens,
        context_compression_ratio=context_compression_ratio,
        context_keep_recent_tokens=context_keep_recent_tokens,
    )
    suspending = approval_mode == "interrupt"
    runtime, recorder, checkpoint = prepare_workflow_run(
        workspace,
        task,
        checkpoint_mode=checkpoint_mode,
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
        # The configured OpenAI-compatible endpoint regularly needs more than
        # 60 seconds for long SWE-bench prompts. This is a request ceiling;
        # the benchmark runner still owns the hard per-instance deadline.
        "planner_time_budget_seconds": planner_time_budget_seconds,
        "actor_time_budget_seconds": actor_time_budget_seconds,
        "actor_provider_timeout_seconds": actor_provider_timeout_seconds,
        "actor_token_budget": actor_token_budget,
        "actor_max_turns": actor_max_turns,
        "actor_convergence_limit": orchestration.actor_convergence_limit,
        "actor_no_progress_turn_limit": orchestration.actor_no_progress_turn_limit,
        "actor_finalize_reserve_seconds": orchestration.actor_finalize_reserve_seconds(
            actor_time_budget_seconds
        ),
        "verifier_time_budget_seconds": verifier_time_budget_seconds,
        "run_deadline_monotonic": monotonic() + max(1, total_time_budget_seconds),
        "verifier_reserve_seconds": verifier_time_budget_seconds,
        "require_production_patch": require_production_patch,
        "context_token_limit": context_token_limit,
        "context_reserve_tokens": context_reserve_tokens,
        "context_compression_ratio": context_compression_ratio,
        "context_keep_recent_tokens": context_keep_recent_tokens,
        "memory_profile_mode": memory_profile_mode,
        "verification_docker_image": verification_docker_image,
        "target_test_commands": list(target_test_commands or []),
        "user_channel": user_channel,
    }
    yield from stream_graph_workflow(
        task=task,
        workflow="single-agent",
        record_scope="graph",
        runtime=runtime,
        inputs=inputs,
        recorder=recorder,
        checkpoint=checkpoint,
        graph=build_workflow(
            checkpointer=process_checkpointer() if suspending else None,
            include_approval=suspending,
        ),
        translate=_translate_event,
        completed_nodes={"chat_responder", "final"},
        failure_node="workflow_failure",
        orchestration=orchestration,
        thread_id=runtime.trace_id if suspending else "",
    )
