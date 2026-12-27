"""The single read side of the run budget.

Actors and verifiers both need the shared instance deadline plus their own soft
allocation. Reading those fields in each node let the two drift apart; this
object is the one place that interprets them.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic
from typing import Any

from tacoagent.graph.actor_budget import DEFAULT_ACTOR_MAX_TURNS, DEFAULT_ACTOR_TOKEN_BUDGET
from tacoagent.graph.actor_progress import NO_PROGRESS_TURN_LIMIT
from tacoagent.graph.orchestration_config import OrchestrationConfig


@dataclass(frozen=True, slots=True)
class RunBudget:
    """Frozen snapshot of the budgets a node may spend."""

    run_deadline: float
    actor_soft_budget_seconds: float
    verifier_reserve_seconds: float
    verifier_budget_seconds: float
    actor_token_budget: int
    actor_max_turns: int
    no_progress_turn_limit: int
    convergence_limit: int

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "RunBudget":
        defaults = OrchestrationConfig()
        return cls(
            run_deadline=float(state.get("run_deadline_monotonic", 0) or 0),
            actor_soft_budget_seconds=float(state.get("actor_time_budget_seconds", 300) or 300),
            verifier_reserve_seconds=float(state.get("verifier_reserve_seconds", 120) or 0),
            verifier_budget_seconds=float(state.get("verifier_time_budget_seconds", 120) or 1),
            actor_token_budget=max(1, int(state.get("actor_token_budget", DEFAULT_ACTOR_TOKEN_BUDGET))),
            actor_max_turns=max(1, int(state.get("actor_max_turns", DEFAULT_ACTOR_MAX_TURNS))),
            no_progress_turn_limit=max(
                1,
                int(state.get("actor_no_progress_turn_limit", NO_PROGRESS_TURN_LIMIT)),
            ),
            convergence_limit=int(
                state.get("actor_convergence_limit", defaults.actor_convergence_limit)
            ),
        )

    def remaining(self, now: float | None = None) -> float | None:
        """Seconds left before the hard instance deadline, if one is set."""
        if not self.run_deadline:
            return None
        return max(0.0, self.run_deadline - (monotonic() if now is None else now))

    # Verifier retries never extend the instance deadline: verification only
    # consumes the time the actor left behind. The decision is published in the
    # verifier's budget event so a trace shows it was deliberate.
    def verifier_soft_budget(self, now: float | None = None) -> tuple[float, float]:
        """Return ``(soft_budget, remaining_run)`` for one verification pass."""
        remaining = self.remaining(now)
        if remaining is None:
            return self.verifier_budget_seconds, self.verifier_budget_seconds
        remaining_run = max(1.0, remaining)
        return min(self.verifier_budget_seconds, remaining_run), remaining_run
