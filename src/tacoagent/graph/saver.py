"""Process-wide in-memory checkpoint store for suspended runs.

Approval suspension is intentionally in-process: the checkpoint lives only for
the lifetime of the process, so a paused run is resumed by the same process that
paused it. Durable workspace recovery keeps using :mod:`tacoagent.core.checkpoint`.
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.checkpoint.memory import InMemorySaver


@lru_cache(maxsize=1)
def process_checkpointer() -> InMemorySaver:
    """One saver shared by every graph so a thread can be resumed."""
    return InMemorySaver()
