"""One declaration of the orchestration thresholds and graph limits.

Every workflow used to hard-code its own convergence limits, context budgets,
and retry counts. They now come from a single immutable config object, and the
recursion limit that LangGraph actually enforces is derived from the attempt
budget instead of silently defaulting to 25.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Nodes a single correction attempt can execute:
# context_monitor -> actor -> verifier, plus one compressor detour.
STEPS_PER_ATTEMPT = 5
# intent_router + planner/supervisor + first monitor + final + slack.
BASE_STEPS = 10


@dataclass(frozen=True, slots=True)
class OrchestrationConfig:
    max_attempts: int = 3
    actor_convergence_limit: int = 4
    actor_no_progress_turn_limit: int = 2
    context_token_limit: int = 400_000
    context_reserve_tokens: int = 16_384
    context_compression_ratio: float = 0.65
    context_keep_recent_tokens: int = 20_000

    def actor_finalize_reserve_seconds(self, actor_time_budget_seconds: int) -> int:
        return max(15, min(60, actor_time_budget_seconds // 10))

    def recursion_limit(self) -> int:
        """Explicit superstep budget for ``max_attempts`` correction rounds."""
        return BASE_STEPS + max(1, int(self.max_attempts)) * STEPS_PER_ATTEMPT

    def snapshot(self) -> dict[str, Any]:
        """Values written to the run log so a trace shows what really applied."""
        return {**asdict(self), "recursion_limit": self.recursion_limit()}
