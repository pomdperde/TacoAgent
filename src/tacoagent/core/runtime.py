from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .approval import ApprovalDecision, ApprovalRequest, normalize_approval_mode
from .checkpoint import normalize_checkpoint_mode
from .trace import normalize_trace_mode
from .workspace import WorkspaceSandbox


@dataclass(frozen=True, slots=True)
class RuntimeState:
    """Runtime resources shared by TacoAgent graph nodes."""

    workspace: Path
    approval_mode: str
    approval_handler: Callable[[ApprovalRequest], ApprovalDecision | bool] | None
    checkpoint_mode: str
    trace_mode: str
    trace_id: str | None

    def __init__(
        self,
        workspace: str | Path,
        *,
        approval_mode: str = "inline",
        approval_handler: Callable[[ApprovalRequest], ApprovalDecision | bool] | None = None,
        checkpoint_mode: str = "light",
        trace_mode: str = "on",
        trace_id: str | None = None,
    ) -> None:
        sandbox = WorkspaceSandbox(workspace)
        object.__setattr__(self, "workspace", sandbox.root)
        object.__setattr__(self, "approval_mode", normalize_approval_mode(approval_mode))
        object.__setattr__(self, "approval_handler", approval_handler)
        object.__setattr__(self, "checkpoint_mode", normalize_checkpoint_mode(checkpoint_mode))
        object.__setattr__(self, "trace_mode", normalize_trace_mode(trace_mode))
        object.__setattr__(self, "trace_id", trace_id)

    @property
    def sandbox(self) -> WorkspaceSandbox:
        return WorkspaceSandbox(self.workspace)


_runtime_var: ContextVar[RuntimeState | None] = ContextVar(
    "tacoagent_runtime", default=None
)


@contextmanager
def bind_runtime(runtime: RuntimeState | None):
    """Make ``runtime`` visible to graph nodes without storing it in state."""
    token = _runtime_var.set(runtime)
    try:
        yield runtime
    finally:
        _runtime_var.reset(token)


def current_runtime() -> RuntimeState | None:
    return _runtime_var.get()


def require_runtime(state: dict[str, Any] | None = None) -> RuntimeState:
    """Resolve the active runtime, falling back to a legacy in-state copy."""
    runtime = _runtime_var.get()
    if runtime is None and state is not None:
        candidate = state.get("runtime")
        if isinstance(candidate, RuntimeState):
            runtime = candidate
    if runtime is None:
        raise ValueError(
            "Agent runtime is not bound; call bind_runtime() or pass state['runtime']"
        )
    return runtime
