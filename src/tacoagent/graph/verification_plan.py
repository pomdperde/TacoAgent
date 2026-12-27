"""Decide which verification commands a retry has to execute again.

Every round used to re-run the full command list, so a broad suite that already
passed paid its cost again just to confirm the same thing. A retry now re-runs
the required target tests, the commands that failed, and anything never executed;
commands that already passed reuse their evidence instead. The final allowed
round always runs everything, so acceptance or rejection is never based on
recycled evidence.
"""

from __future__ import annotations

from typing import Any

FAILED_STATUSES = frozenset({"failed", "timed_out", "blocked"})


def select_retry_commands(
    commands: list[str],
    *,
    required: list[str],
    previous_results: list[dict[str, Any]],
    final_round: bool,
) -> tuple[list[str], list[str]]:
    """Return ``(commands_to_run, skipped_commands)`` for this round."""
    if final_round or not previous_results:
        return list(commands), []
    required_set = {str(command).strip() for command in required}
    previous_status = {
        str(item.get("command", "")).strip(): str(item.get("status", ""))
        for item in previous_results
        if str(item.get("command", "")).strip()
    }
    to_run: list[str] = []
    skipped: list[str] = []
    for command in commands:
        status = previous_status.get(command)
        if command in required_set or status is None or status in FAILED_STATUSES:
            to_run.append(command)
        else:
            skipped.append(command)
    return to_run, skipped


def reused_results(
    previous_results: list[dict[str, Any]], skipped: list[str]
) -> list[dict[str, Any]]:
    """Keep the previous evidence for skipped commands in this round's results."""
    skipped_set = set(skipped)
    return [
        {**item, "reused": True}
        for item in previous_results
        if str(item.get("command", "")).strip() in skipped_set
    ]
