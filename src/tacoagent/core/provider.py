"""One place for provider request settings, deadlines, retries, and usage.

Nodes used to compute their own request timeout, retry policy, and token
normalization.  This module keeps those rules identical: every caller builds
its chat model through :class:`ProviderClient`, which caps the per-request
timeout by the shared run deadline and understands the one retry policy Taco
allows (a timeout before any usable output).
"""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic, sleep
from typing import Any, Callable

from tacoagent.core.model import ModelClient, ModelResponse, create_model, usage_fields

MIN_REQUEST_TIMEOUT = 1.0
DEFAULT_BACKOFF_SECONDS = 0.5
MAX_BACKOFF_SECONDS = 8.0


def bounded_request_timeout(
    configured: float,
    *,
    deadline: float | None = None,
    limit: float | None = None,
    now: float | None = None,
) -> float:
    """Smallest of the configured ceiling, caller limit, and deadline left."""
    current = monotonic() if now is None else float(now)
    limits = [max(MIN_REQUEST_TIMEOUT, float(configured or MIN_REQUEST_TIMEOUT))]
    if limit is not None:
        limits.append(max(MIN_REQUEST_TIMEOUT, float(limit)))
    if deadline:
        limits.append(max(MIN_REQUEST_TIMEOUT, float(deadline) - current))
    return min(limits)


def is_timeout_error(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower()


def usage_event(response: Any, *, node: str) -> dict[str, Any]:
    """Normalize provider-reported token usage for evaluation and tracing."""
    usage = getattr(response, "usage_metadata", None) or {}
    metadata = getattr(response, "response_metadata", None) or {}
    fallback = metadata.get("token_usage", {}) if isinstance(metadata, dict) else {}
    input_tokens = int(usage.get("input_tokens", fallback.get("prompt_tokens", 0)) or 0)
    output_tokens = int(usage.get("output_tokens", fallback.get("completion_tokens", 0)) or 0)
    total_tokens = int(usage.get("total_tokens", fallback.get("total_tokens", 0)) or 0)
    return {
        "type": "model_usage",
        "node": node,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens or input_tokens + output_tokens,
    }


@dataclass
class ProviderClient:
    """Bound provider caller: deadline-aware timeout, retry, normalized usage."""

    model: str | None = None
    dotenv_path: Any = None
    request_timeout: float = 60.0
    deadline: float | None = None
    stream_usage: bool = True
    max_retries: int = 0
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS
    backoff_factor: float = 2.0
    max_backoff_seconds: float = MAX_BACKOFF_SECONDS
    factory: Callable[..., ModelClient] = create_model

    def remaining(self) -> float | None:
        if not self.deadline:
            return None
        return max(0.0, float(self.deadline) - monotonic())

    def timeout(self) -> float:
        return bounded_request_timeout(self.request_timeout, deadline=self.deadline)

    def build(self, *, tools: Any = None, **kwargs: Any) -> ModelClient:
        model = self.factory(
            self.model,
            dotenv_path=self.dotenv_path,
            timeout=self.timeout(),
            max_retries=0,
            stream_usage=self.stream_usage,
            **kwargs,
        )
        if tools is None:
            return model
        bind = getattr(model, "bind_tools", None)
        if bind is None:
            raise TypeError("This model client does not support tool binding")
        return bind(tools)

    def retry_delay(
        self,
        attempt: int,
        exc: BaseException,
        *,
        can_retry: Callable[[BaseException], bool] | None = None,
    ) -> float | None:
        """Return the backoff for another attempt, or ``None`` to stop."""
        if attempt >= self.max_retries:
            return None
        if can_retry is not None and not can_retry(exc):
            return None
        remaining = self.remaining()
        if remaining is not None and remaining <= MIN_REQUEST_TIMEOUT:
            return None
        delay = min(
            self.backoff_seconds * (self.backoff_factor ** attempt),
            self.max_backoff_seconds,
        )
        if remaining is not None:
            delay = min(delay, max(0.0, remaining - MIN_REQUEST_TIMEOUT))
        return max(0.0, delay)

    def invoke(
        self,
        messages: Any,
        *,
        tools: Any = None,
        can_retry: Callable[[BaseException], bool] | None = None,
        sleep_fn: Callable[[float], None] = sleep,
        **kwargs: Any,
    ) -> ModelResponse:
        attempt = 0
        while True:
            try:
                return self.build(tools=tools, **kwargs).invoke(messages)
            except Exception as exc:
                delay = self.retry_delay(attempt, exc, can_retry=can_retry)
                if delay is None:
                    raise
                attempt += 1
                if delay:
                    sleep_fn(delay)
