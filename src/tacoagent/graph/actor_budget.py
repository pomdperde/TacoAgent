"""Time, token, turn, and tool-payload budget arithmetic for the actor loop.

The actor treats its configured budgets as soft allocations inside the shared
instance deadline. These helpers keep that arithmetic in one place so nodes do
not re-derive (and drift on) the same margins.
"""

from __future__ import annotations

from time import monotonic
from typing import Any

from tacoagent.core.provider import bounded_request_timeout

DEFAULT_ACTOR_TOKEN_BUDGET = 200_000
DEFAULT_ACTOR_MAX_TURNS = 30
PROGRESS_EXTENSION_SECONDS = 45


def _provider_call_timeout(
    *, configured: float, phase_remaining: float, actor_remaining: float,
    run_remaining: float | None,
) -> float:
    limit = min(float(phase_remaining), float(actor_remaining))
    if run_remaining is not None:
        limit = min(limit, float(run_remaining))
    return bounded_request_timeout(configured, limit=limit)


def _dynamic_actor_window(
    *, run_remaining: float | None, preferred_budget: float,
    verifier_reserve: float,
) -> tuple[float, float]:
    """Return a soft Actor allocation and the instance-bounded maximum window."""
    if run_remaining is None:
        maximum = max(5.0, float(preferred_budget))
    else:
        maximum = max(1.0, float(run_remaining))
    reserve = min(max(0.0, float(verifier_reserve)), max(0.0, maximum - 1.0))
    soft = min(maximum, max(5.0, min(float(preferred_budget), maximum - reserve)))
    return soft, maximum


def _extend_soft_deadline(
    current_deadline: float, *, maximum_deadline: float, made_progress: bool,
    extension_seconds: float = PROGRESS_EXTENSION_SECONDS,
) -> float:
    """Extend a soft allocation only when the preceding turn made progress."""
    if not made_progress:
        return current_deadline
    return min(maximum_deadline, current_deadline + max(0.0, extension_seconds))


def _bound_tool_args(
    name: str, args: dict[str, Any], *, maximum_deadline: float
) -> dict[str, Any]:
    """Bound tool payloads so one call cannot exhaust the context or time budget."""
    bounded = dict(args)
    try:
        if name == "file_read":
            bounded["max_chars"] = min(int(bounded.get("max_chars", 20_000) or 20_000), 20_000)
        elif name == "code_outline":
            bounded["max_items"] = min(int(bounded.get("max_items", 120) or 120), 120)
        elif name == "regex_search":
            bounded["max_results"] = min(int(bounded.get("max_results", 60) or 60), 60)
        elif name == "explorer":
            bounded["max_results"] = min(int(bounded.get("max_results", 40) or 40), 60)
        elif name in {"command_run", "test_runner"}:
            remaining = max(1, int(maximum_deadline - monotonic()))
            default_timeout = 60 if name == "command_run" else 120
            bounded["timeout_seconds"] = min(
                int(bounded.get("timeout_seconds", default_timeout) or default_timeout),
                remaining,
                180,
            )
    except (TypeError, ValueError):
        pass
    return bounded
