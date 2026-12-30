"""Budget guidance for tasks requiring production changes."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

DISCOVERY = {"list_workspace_files", "explorer", "glob_search", "regex_search", "code_outline"}


@dataclass
class ExplorationGuard:
    turns: int = 0
    seen: dict[str, int] = field(default_factory=dict)
    last_warning: int = -4
    warned: bool = False
    reserved: bool = False

    def observe(self, calls: list[dict[str, Any]], used: int, budget: int) -> tuple[str, str] | None:
        self.turns += 1
        repeated = False
        for call in calls:
            name = call.get("name")
            if name in DISCOVERY or name == "file_read":
                key = json.dumps([name, call.get("args")], sort_keys=True, default=str)
                repeated |= self.turns - self.seen.get(key, -10) <= 6
                self.seen[key] = self.turns

        if used >= budget:
            return None
        if used >= budget * 0.80 and not self.reserved:
            self.reserved = True
            return "reserve", (
                "Reserve remaining tokens for the first production edit and a focused test. "
                "Broad discovery tools are paused. Read only necessary lines, then edit. "
                "If evidence is insufficient, explain the blocker without guessing."
            )
        if self.reserved:
            return None
        if used >= budget * 0.65 and not self.warned:
            self.warned = True
            self.last_warning = self.turns
            return "converge", "Over 65% spent. Use current evidence for a minimal safe edit, then test."
        if self.turns - self.last_warning >= 4 and (repeated or self.turns >= 6):
            self.last_warning = self.turns
            return ("repeat" if repeated else "no_edit"), (
                "No production patch yet. Avoid repeating searches and reads. "
                "Identify the smallest supported fix or the one missing fact."
            )
        return None
