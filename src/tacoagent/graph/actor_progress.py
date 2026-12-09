"""No-progress and convergence detection for the actor loop.

A turn "made progress" only when a tool produced a new, meaningful result;
repeated reads, policy blocks, and failed calls do not extend the loop.
"""

from __future__ import annotations

import json
from typing import Any

NO_PROGRESS_TURN_LIMIT = 3


class ProgressDetector:
    def __init__(self, *, no_progress_turn_limit: int = NO_PROGRESS_TURN_LIMIT) -> None:
        self._seen: set[str] = set()
        self._limit = max(1, int(no_progress_turn_limit))
        self.no_progress_turns = 0

    def record_tool_result(self, name: str, args: dict[str, Any], result: Any) -> bool:
        """Remember a tool outcome and report whether it is new progress."""
        signature = json.dumps(
            {"name": name, "args": args, "result": result},
            ensure_ascii=False, default=str, sort_keys=True,
        )
        meaningful = not (
            isinstance(result, dict)
            and (result.get("policy_blocked") or result.get("ok") is False)
        )
        if meaningful and signature not in self._seen:
            self._seen.add(signature)
            return True
        return False

    def end_turn(self, made_progress: bool) -> int:
        """Update the consecutive no-progress counter and return its value."""
        self.no_progress_turns = 0 if made_progress else self.no_progress_turns + 1
        return self.no_progress_turns

    def limit_reached(self) -> bool:
        return self.no_progress_turns >= self._limit
