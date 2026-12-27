"""Resume a suspended workflow inside the same process.

Approval suspension is in-process by design (see :mod:`tacoagent.graph.saver`):
the checkpoint lives in memory, so the process that paused a run must also
continue it. Durable workspace recovery stays with :mod:`tacoagent.core.checkpoint`.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from tacoagent.graph.orchestration_config import OrchestrationConfig
from tacoagent.graph.saver import process_checkpointer
from tacoagent.workflow.driver import prepare_workflow_run, stream_graph_workflow


def resume_workflow_events(
    workflow_mode: str,
    *,
    workspace: str | Path,
    thread_id: str,
    decision: dict[str, Any] | bool,
    task: str = "",
    max_attempts: int = 3,
) -> Iterator[dict[str, Any]]:
    """Continue a suspended run with the answer to its approval request."""
    if not str(thread_id).strip():
        raise ValueError("thread_id is required to resume a suspended workflow")
    mode = str(workflow_mode).strip().lower()
    orchestration = OrchestrationConfig(max_attempts=max_attempts)
    # The approval node replays on resume, so the mode must still be suspending.
    runtime, recorder, checkpoint = prepare_workflow_run(
        workspace, task, approval_mode="interrupt",
    )
    if mode == "multi-agent":
        from tacoagent.workflow.multi_agent_workflow import (
            _translate_event,
            build_multi_agent_workflow,
        )

        graph = build_multi_agent_workflow(
            checkpointer=process_checkpointer(), include_approval=True
        )
        record_scope, failure_node = "multi-agent", "workflow_failure"
    elif mode == "react":
        from tacoagent.workflow.react_workflow import _translate_event, build_react_workflow

        graph = build_react_workflow(checkpointer=process_checkpointer())
        record_scope, failure_node = "react", None
    elif mode in {"single-agent", "graph"}:
        from tacoagent.workflow.single_agent_workflow import (
            _translate_event,
            build_workflow,
        )

        graph = build_workflow(checkpointer=process_checkpointer(), include_approval=True)
        record_scope, failure_node = "graph", "workflow_failure"
    else:
        raise ValueError(f"Unknown workflow mode: {workflow_mode}")

    yield from stream_graph_workflow(
        task=task,
        workflow=mode,
        record_scope=record_scope,
        runtime=runtime,
        inputs={},
        recorder=recorder,
        checkpoint=checkpoint,
        graph=graph,
        translate=_translate_event,
        completed_nodes={"chat_responder", "final", "react"},
        failure_node=failure_node,
        orchestration=orchestration,
        thread_id=thread_id,
        resume=decision,
    )
