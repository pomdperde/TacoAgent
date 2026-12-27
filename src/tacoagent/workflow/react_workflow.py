from __future__ import annotations

from pathlib import Path
from time import perf_counter
from tacoagent.graph.state import node_view
from typing import Any, Iterator

from langgraph.graph.state import CompiledStateGraph

from tacoagent.core.react import stream_agent_events
from tacoagent.core.runtime import require_runtime
from tacoagent.core.trace import trace_now
from tacoagent.memory import MemoryService, format_layered_memory_for_prompt
from tacoagent.graph.orchestration_config import OrchestrationConfig
from tacoagent.graph.state import TacoGraphState
from tacoagent.graph.entry_nodes import chat_responder_node, intent_router_node
from tacoagent.graph.patch_status import inspect_workspace_patch
from tacoagent.workflow.builder import REACT_TOPOLOGY, build_graph
from tacoagent.workflow.driver import prepare_workflow_run, stream_graph_workflow


def react_node(state: TacoGraphState) -> dict[str, Any]:
    state = node_view(state)
    runtime = require_runtime(state)
    try:
        from langgraph.config import get_stream_writer

        writer = get_stream_writer()
    except Exception:
        writer = lambda _event: None
    memory = MemoryService.from_state(state).emit(writer, node="react")
    started_at, started = trace_now(), perf_counter()
    instruction = state.get("task", "")
    writer({"type": "node_start", "node": "react", "started_at": started_at, "task_goal": instruction, "input_instruction": instruction, "task_status": "running"})
    final_answer, token_usage = "", {}
    try:
        for event in stream_agent_events(
            instruction,
            workspace=runtime.workspace,
            max_loops=int(state.get("react_max_loops", 15)),
            memory_context=format_layered_memory_for_prompt(memory),
            approval_mode=runtime.approval_mode,
            approval_handler=runtime.approval_handler,
        ):
            if event["type"] == "final_answer":
                final_answer = str(event.get("content", ""))
                token_usage = dict(event.get("token_usage", {}))
            else:
                writer(event)
    except Exception as exc:
        writer({"type": "node_output", "node": "react", "started_at": started_at, "ended_at": trace_now(), "duration_ms": round((perf_counter() - started) * 1000, 3), "task_goal": instruction, "input_instruction": instruction, "return_result": {"error": f"{type(exc).__name__}: {exc}"}, "task_status": "failed"})
        raise
    patch_status = inspect_workspace_patch(runtime.workspace)
    output = {
        "final_answer": final_answer,
        "last_actor_summary": final_answer,
        "passed": False,
        "attempts": 1,
        "verification_status": "not_verified",
        "patch_status": patch_status,
        "react_token_usage": token_usage,
    }
    writer({"type": "node_output", "node": "react", "started_at": started_at, "ended_at": trace_now(), "duration_ms": round((perf_counter() - started) * 1000, 3), "task_goal": instruction, "input_instruction": instruction, "return_result": output, "output": output, "task_status": "completed"})
    return output


def build_react_workflow(*, checkpointer: Any = None) -> CompiledStateGraph:
    return build_graph(
        REACT_TOPOLOGY,
        {
            "intent_router": intent_router_node,
            "chat_responder": chat_responder_node,
            "react": react_node,
        },
        checkpointer=checkpointer,
    )


def _translate_event(node: str, update: dict[str, Any]) -> dict[str, Any]:
    if node == "intent_router":
        return {"type": "intent_route", **update}
    if node in {"chat_responder", "react"}:
        return {
            "type": "final_answer",
            "content": update.get("final_answer", ""),
            "token_usage": update.get("react_token_usage", {}),
            "streamed": node == "chat_responder",
        }
    return {"type": "node_update", "node": node, "update": update}


def stream_react_workflow_events(
    task: str,
    *,
    workspace: str | Path,
    max_loops: int = 15,
    session_context: str = "",
    session_id: str = "",
    session_turn: int = 0,
    force_workflow: bool = False,
    approval_mode: str = "inline",
    approval_handler: Any = None,
) -> Iterator[dict[str, Any]]:
    task = task.strip()
    if not task:
        raise ValueError("Task must not be empty")
    if max_loops <= 0:
        raise ValueError("max_loops must be greater than zero")
    orchestration = OrchestrationConfig(max_attempts=max_loops)
    runtime, recorder, checkpoint = prepare_workflow_run(
        workspace,
        task,
        approval_mode=approval_mode,
        approval_handler=approval_handler,
    )
    inputs: TacoGraphState = {
        "task": task,
        "react_max_loops": max_loops,
        "session_context": session_context,
        "session_id": session_id,
        "session_turn": session_turn,
        "force_workflow": force_workflow,
    }
    yield from stream_graph_workflow(
        task=task,
        workflow="react",
        record_scope="react",
        runtime=runtime,
        inputs=inputs,
        recorder=recorder,
        checkpoint=checkpoint,
        graph=build_react_workflow(),
        translate=_translate_event,
        completed_nodes={"chat_responder", "react"},
        stream_version=None,
        orchestration=orchestration,
    )
