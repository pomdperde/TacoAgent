"""No-progress and convergence detection for the actor loop.

A turn "made progress" only when a tool produced a new, meaningful result;
repeated reads, policy blocks, and failed calls do not extend the loop.

Progress is split into two signals:

* **activity** — any new, successful observation (a different file read, a new
  search result). Activity keeps the loop alive but must not buy extra time.
* **productive progress** — a successful edit or command/test execution. Only
  productive work extends the soft deadline, so exploration cannot run out the
  instance clock.
"""

from __future__ import annotations

import json
from typing import Any

NO_PROGRESS_TURN_LIMIT = 3

PRODUCTIVE_TOOLS = {
    "file_edit",
    "file_create",
    "file_delete",
    "command_run",
    "test_runner",
}


class ProgressDetector:
    def __init__(self, *, no_progress_turn_limit: int = NO_PROGRESS_TURN_LIMIT) -> None:
        self._seen: set[str] = set()
        self._limit = max(1, int(no_progress_turn_limit))
        self.no_progress_turns = 0
        # Whether the most recent recorded result was productive. Callers read
        # this right after ``record_tool_result`` returns True.
        self.last_result_productive = False
        self.has_productive_progress = False
        # Structured signals; ``None`` means "no baseline observed yet".
        self._changed_files: frozenset[str] | None = None
        self._failures: frozenset[str] | None = None

    def record_tool_result(self, name: str, args: dict[str, Any], result: Any) -> bool:
        """Remember a tool outcome and report whether it is new activity."""
        self.last_result_productive = False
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
            if name in PRODUCTIVE_TOOLS:
                self.last_result_productive = True
                self.has_productive_progress = True
            return True
        return False

    def observe_turn(self, *, changed_files: frozenset[str], failures: frozenset[str]) -> bool:
        """Report progress from the workspace and the failing-test set.

        Tool names are only a fallback signal: what actually advances a task is
        a different patch on disk, or a different set of failing tests. The
        first observation only establishes the baseline.
        """
        if self._changed_files is None and self._failures is None:
            self._changed_files, self._failures = changed_files, failures
            return False
        changed = changed_files != self._changed_files
        failures_changed = failures != self._failures
        self._changed_files, self._failures = changed_files, failures
        if changed or failures_changed:
            self.has_productive_progress = True
        return changed or failures_changed

    def end_turn(self, made_progress: bool) -> int:
        """Update the consecutive no-progress counter and return its value."""
        self.no_progress_turns = 0 if made_progress else self.no_progress_turns + 1
        return self.no_progress_turns

    def limit_reached(self) -> bool:
        return self.no_progress_turns >= self._limit
