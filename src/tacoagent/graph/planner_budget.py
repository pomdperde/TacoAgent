"""Planner time allocation that scales with the task.

The planner used to take a fixed 25% of the remaining instance budget and hand
60% of that to a single provider request, regardless of the task. Tiny tasks sat
on a slow/hung request while a large benchmark issue got no more room. The window
now follows a deterministic complexity label: small tasks yield time back to the
actor sooner, large ones get a longer request.
"""

from __future__ import annotations

NORMAL_TASK_CHARS = 200
COMPLEX_TASK_CHARS = 800
PLANNER_MIN_SECONDS = 5.0

# mode -> (share of the remaining instance budget, share of that window handed
# to the single provider request; the rest covers process start/clean shutdown)
_MODE_SHARES = {
    "simple": (0.15, 0.50),
    "normal": (0.25, 0.60),
    "complex": (0.35, 0.75),
}


def planner_budget_mode(
    *, task_length: int, has_target_commands: bool, has_existing_plan: bool
) -> str:
    """Classify the planning task without another model call."""
    if has_target_commands or task_length >= COMPLEX_TASK_CHARS:
        return "complex"
    if has_existing_plan and task_length >= NORMAL_TASK_CHARS:
        # Re-planning an already-sized task: the first plan proved insufficient.
        return "complex"
    if task_length >= NORMAL_TASK_CHARS or has_existing_plan:
        return "normal"
    return "simple"


def planner_window(
    *, instance_remaining: float, preferred_budget: float, mode: str
) -> tuple[float, float]:
    """Return ``(soft_budget_seconds, request_ratio)`` for one planner call."""
    share, request_ratio = _MODE_SHARES.get(mode, _MODE_SHARES["normal"])
    remaining = max(1.0, float(instance_remaining))
    soft_budget = min(
        max(1.0, float(preferred_budget)),
        max(PLANNER_MIN_SECONDS, remaining * share),
    )
    # Never schedule a window past the hard instance deadline.
    return min(soft_budget, remaining), request_ratio
