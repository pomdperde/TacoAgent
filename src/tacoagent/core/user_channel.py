"""FIFO message queue for multi-turn user input.

A single daemon thread owns stdin and forwards each non-empty line into the
queue. The REPL drains the queue between turns, so messages typed while the
agent is still running are kept in order and executed as separate turns once
the current turn ends.
"""

from __future__ import annotations

import queue
import sys
import threading
from typing import Any, TextIO

_CLOSED: Any = object()


class UserChannel:
    def __init__(self) -> None:
        self._queue: queue.Queue[Any] = queue.Queue()
        self._closed = False
        self._pending = 0
        self._lock = threading.Lock()

    def put(self, text: str) -> None:
        text = text.strip()
        if text:
            with self._lock:
                self._queue.put(text)
                self._pending += 1

    @property
    def pending(self) -> int:
        """Number of queued messages that have not been consumed yet."""
        with self._lock:
            return self._pending

    def try_get(self) -> str | None:
        """Non-blocking pop used by graph nodes at round boundaries."""
        try:
            item = self._queue.get_nowait()
        except queue.Empty:
            return None
        return self._unwrap(item)

    def get(self, timeout: float = 0.1) -> str | None:
        """Interruptible blocking pop used by the REPL prompt loop."""
        if self._closed:
            return None
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
        return self._unwrap(item)

    @property
    def closed(self) -> bool:
        """True once stdin reached EOF and every queued line was consumed."""
        return self._closed

    def _unwrap(self, item: Any) -> str | None:
        if item is _CLOSED:
            self._closed = True
            return None
        with self._lock:
            self._pending = max(0, self._pending - 1)
        return str(item)

    def start_stdin_reader(self, stream: TextIO | None = None) -> threading.Thread:
        source = stream if stream is not None else sys.stdin

        def _reader() -> None:
            try:
                for line in source:
                    self.put(line)
            except (OSError, ValueError, EOFError):
                pass
            finally:
                self._queue.put(_CLOSED)

        thread = threading.Thread(target=_reader, daemon=True, name="user-channel-stdin")
        thread.start()
        return thread
