"""Why the actor loop stopped.

The loop used to break on nine implicit conditions, each writing a different
untyped string. Callers (verifier, trace readers, evaluations) now get one
enumerated reason that says whether the stop was a success, a budget stop, or a
failure.
"""

from __future__ import annotations

from enum import Enum


class ActorExitReason(str, Enum):
    USER_STEER = "user_steer"
    NATURAL_COMPLETION = "natural_completion"
    INSTANCE_TIME_BUDGET = "instance_time_budget"
    TOKEN_BUDGET = "token_budget"
    SOFT_BUDGET_WITHOUT_PROGRESS = "soft_budget_without_progress"
    NO_PROGRESS = "no_progress"
    TURN_LIMIT = "turn_limit"
    MODEL_ERROR = "model_error"

    @property
    def is_success(self) -> bool:
        return self in {ActorExitReason.NATURAL_COMPLETION, ActorExitReason.USER_STEER}

    @property
    def is_budget_stop(self) -> bool:
        return self in {
            ActorExitReason.INSTANCE_TIME_BUDGET,
            ActorExitReason.TOKEN_BUDGET,
            ActorExitReason.SOFT_BUDGET_WITHOUT_PROGRESS,
            ActorExitReason.NO_PROGRESS,
            ActorExitReason.TURN_LIMIT,
        }


def normalize_actor_exit_reason(value: object) -> str:
    text = str(value or "").strip()
    try:
        return ActorExitReason(text).value
    except ValueError:
        return text
