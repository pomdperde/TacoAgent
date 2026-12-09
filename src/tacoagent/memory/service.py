"""Workspace-bound memory facade for graph nodes.

Nodes previously imported a handful of free functions and threaded
``runtime.workspace`` through each call. ``MemoryService`` binds that workspace
once and keeps layered-context assembly next to the storage operations.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from tacoagent.memory.memory import (
    build_layered_memory,
    memory_event,
    prune_task_memories,
    recall_external_memory_index,
    save_task_summary,
    score_task_memories,
    store_external_memory,
)

if TYPE_CHECKING:
    from tacoagent.core.runtime import RuntimeState
    from tacoagent.graph.state import LayeredMemory, TacoGraphState


class MemoryService:
    def __init__(
        self,
        workspace: str | Path,
        *,
        state: TacoGraphState | dict[str, Any] | None = None,
    ) -> None:
        self.workspace = workspace
        self.state: dict[str, Any] = dict(state or {})

    @classmethod
    def from_state(cls, state: TacoGraphState) -> "MemoryService":
        from tacoagent.core.runtime import require_runtime

        return cls(require_runtime(state).workspace, state=state)

    @classmethod
    def from_runtime(
        cls, runtime: RuntimeState, *, state: TacoGraphState | None = None
    ) -> "MemoryService":
        return cls(runtime.workspace, state=state)

    def layered(self, *, node: str = "graph") -> LayeredMemory:
        return build_layered_memory(self.state, node=node)

    def snapshot(self, *, node: str = "graph") -> tuple[LayeredMemory, dict[str, Any]]:
        memory = self.layered(node=node)
        return memory, memory_event(memory, node=node)

    def emit(self, writer: Any, *, node: str = "graph") -> LayeredMemory:
        """Build the node's layered memory and stream its snapshot event."""
        memory, event = self.snapshot(node=node)
        writer(event)
        return memory

    def store_detail(self, detail: dict[str, Any]) -> dict[str, Any]:
        return store_external_memory(self.workspace, detail)

    def recall(
        self,
        query: str,
        *,
        session_id: str = "",
        limit: int = 4,
        semantic: bool = False,
    ) -> list[dict[str, Any]]:
        return recall_external_memory_index(
            self.workspace,
            query,
            session_id=session_id,
            limit=limit,
            semantic=semantic,
        )

    def save_summary(self, summary: dict[str, Any]) -> dict[str, Any]:
        return save_task_summary(self.workspace, summary)

    def prune(self, **kwargs: Any) -> dict[str, Any]:
        return prune_task_memories(self.workspace, **kwargs)

    def score(self, **kwargs: Any) -> list[dict[str, Any]]:
        return score_task_memories(self.workspace, **kwargs)
