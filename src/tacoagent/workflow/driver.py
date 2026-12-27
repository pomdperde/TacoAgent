"""Shared driver for compiled LangGraph workflows.

Every workflow needs the same seven steps around ``graph.stream``: create the
run runtime, start the recorder, merge node deltas into checkpoint state, save
checkpoints, translate node updates into stable events, and finalize the trace.
Keeping that in one place means new workflows only supply their graph, inputs,
and an event translator.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from tacoagent.graph.state import node_view, pack_context
from typing import Any
from uuid import uuid4

from langgraph.types import Command

from tacoagent.core.checkpoint import CheckpointManager, merge_checkpoint_update
from tacoagent.core.run_log import iter_with_run_log
from tacoagent.core.runtime import RuntimeState, bind_runtime
from tacoagent.core.trace import WorkflowEventRecorder
from tacoagent.graph.orchestration_config import OrchestrationConfig
from tacoagent.graph.state import TacoGraphState
from tacoagent.workflow.graph_failure import WorkflowExecutionError

EventTranslator = Callable[[str, dict[str, Any]], dict[str, Any]]


def _interrupt_payload(items: Any) -> dict[str, Any]:
    """Normalize the ``__interrupt__`` chunk into the resume-facing request."""
    for item in items if isinstance(items, (list, tuple)) else [items]:
        value = getattr(item, "value", item)
        if isinstance(value, dict):
            return value
    return {}


def prepare_workflow_run(
    workspace: str | Path,
    task: str,
    *,
    checkpoint_mode: str = "light",
    approval_mode: str = "inline",
    approval_handler: Any = None,
) -> tuple[RuntimeState, WorkflowEventRecorder, CheckpointManager]:
    runtime = RuntimeState(
        workspace,
        checkpoint_mode=checkpoint_mode,
        approval_mode=approval_mode,
        approval_handler=approval_handler,
        trace_id=f"trace-{uuid4().hex[:12]}",
    )
    return (
        runtime,
        WorkflowEventRecorder(runtime, task=task),
        CheckpointManager(runtime, task=task),
    )


def _split_stream_part(part: Any) -> tuple[str, Any] | None:
    """Normalize v2 dict parts and legacy ``(mode, data)`` tuples."""
    if isinstance(part, dict) and "type" in part and "data" in part:
        return str(part["type"]), part["data"]
    if isinstance(part, tuple) and len(part) == 2:
        return str(part[0]), part[1]
    return None


def _checkpoint_status(
    node: str, *, completed_nodes: set[str], failure_node: str | None
) -> str:
    if failure_node is not None and node == failure_node:
        return "failed"
    if node in completed_nodes:
        return "completed"
    return "running"


def stream_graph_workflow(
    *,
    task: str,
    workflow: str,
    record_scope: str,
    runtime: RuntimeState,
    inputs: TacoGraphState,
    recorder: WorkflowEventRecorder,
    checkpoint: CheckpointManager,
    graph: Any,
    translate: EventTranslator,
    completed_nodes: set[str],
    failure_node: str | None = None,
    stream_version: str | None = "v2",
    orchestration: OrchestrationConfig | None = None,
    thread_id: str = "",
    resume: Any = None,
) -> Iterator[dict[str, Any]]:
    """Stream a compiled graph and emit the stable event contract.

    ``thread_id`` is required when the graph carries a checkpointer; ``resume``
    supplies the answer to a suspended ``interrupt`` and continues that thread.
    """
    clean_inputs = dict(inputs)
    clean_inputs.pop("runtime", None)
    with bind_runtime(runtime):
        recorder.start(workflow, task, clean_inputs)
        stream_kwargs: dict[str, Any] = {"stream_mode": ["updates", "custom"]}
        if stream_version is not None:
            stream_kwargs["version"] = stream_version
        config: dict[str, Any] = {}
        if orchestration is not None:
            # The enforced superstep budget is derived, not implicit: log the
            # values that actually apply so a trace explains every cutoff.
            config["recursion_limit"] = orchestration.recursion_limit()
            recorder.record(
                record_scope,
                {"type": "orchestration_config", "workflow": workflow, **orchestration.snapshot()},
            )
        if thread_id:
            config["configurable"] = {"thread_id": thread_id}
        if config:
            stream_kwargs["config"] = config
        graph_input: Any = (
            Command(resume=resume) if resume is not None else pack_context(clean_inputs)
        )
        checkpoint_state: dict[str, Any] = dict(clean_inputs)
        for part in iter_with_run_log(recorder.log, graph.stream(graph_input, **stream_kwargs)):
            split = _split_stream_part(part)
            if split is None:
                continue
            mode, event = split
            if mode == "custom":
                # Token-level deltas are transient UI feedback; recording every
                # chunk would bloat trace files without adding diagnostic value.
                if isinstance(event, dict) and event.get("type") != "ai_delta":
                    recorder.record(record_scope, event)
                yield event
                continue
            if not isinstance(event, dict):
                continue
            if "__interrupt__" in event:
                request = _interrupt_payload(event["__interrupt__"])
                recorder.end(status="interrupted", result=request)
                yield {
                    "type": "approval_required",
                    "thread_id": thread_id,
                    "workflow": workflow,
                    "request": request,
                }
                return
            for node, raw_update in event.items():
                update = node_view(raw_update) if isinstance(raw_update, dict) else {}
                checkpoint_state = merge_checkpoint_update(checkpoint_state, update)
                recorder.record_graph_update({node: update})
                checkpoint_status = _checkpoint_status(
                    node, completed_nodes=completed_nodes, failure_node=failure_node
                )
                checkpoint_event = checkpoint.save(
                    checkpoint_state,
                    status=checkpoint_status,
                    latest_node=node,
                    event={"type": "graph_update", "node": node, "update": update},
                    snapshot_workspace=checkpoint_status != "running",
                )
                if checkpoint_event is not None:
                    recorder.record(record_scope, checkpoint_event)
                    yield checkpoint_event
                if failure_node is not None and node == failure_node:
                    failure = {"type": "workflow_error", **update["workflow_error"]}
                    recorder.record(record_scope, failure)
                    recorder.end(status="failed", result=update)
                    yield failure
                    raise WorkflowExecutionError(update["final_answer"])
                output = translate(node, update)
                recorder.record(record_scope, output)
                if output["type"] == "final_answer":
                    recorder.end(status="completed", result=output.get("content", ""))
                yield output
