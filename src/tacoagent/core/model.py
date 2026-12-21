from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import os
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol


from dotenv import dotenv_values, load_dotenv
from langchain_openai import ChatOpenAI

from tacoagent.core.run_log import current_node, current_run_log, serialize_for_log


class ModelResponse(Protocol):
    @property
    def content(self) -> Any: ...

    @property
    def usage_metadata(self) -> Any: ...


class ModelClient(Protocol):
    """Backends return message objects with normalized token usage."""

    def invoke(self, input: Any, /) -> ModelResponse: ...
    def stream(self, input: Any, /) -> Iterator[ModelResponse]: ...


_factory: ContextVar[Callable[..., ModelClient] | None] = ContextVar(
    "taco_model_factory", default=None
)


@contextmanager
def use_model_factory(factory: Callable[..., ModelClient]) -> Iterator[None]:
    """Override all create_model calls for this execution context, including nested nodes."""
    token = _factory.set(factory)
    try:
        yield
    finally:
        _factory.reset(token)


DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
API_KEY_ENV_VARS = ("TACO_API_KEY", "OPENAI_API_KEY")
BASE_URL_ENV_VARS = ("TACO_BASE_URL", "OPENAI_BASE_URL", "OPENAI_API_BASE")
MODEL_ENV_VARS = ("TACO_MODEL", "OPENAI_MODEL")


def _first_env(names: tuple[str, ...], default: str = "") -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


def _find_configured_dotenv(start: Path) -> str:
    """Find the nearest .env that defines a TacoAgent/OpenAI API key."""
    for directory in (start.resolve(), *start.resolve().parents):
        candidate = directory / ".env"
        if not candidate.is_file():
            continue
        values = dotenv_values(candidate)
        if any(str(values.get(name) or "").strip() for name in API_KEY_ENV_VARS):
            return str(candidate)
    return ""


def load_env(dotenv_path: str | Path | None = None) -> str:
    """Load the nearest configured .env without overriding real environment vars."""
    env_file = (
        str(Path(dotenv_path).expanduser().resolve())
        if dotenv_path is not None
        else _find_configured_dotenv(Path.cwd())
    )
    if env_file:
        load_dotenv(env_file, override=False)
    return env_file


def create_model(
    model: str | None = None,
    *,
    dotenv_path: str | Path | None = None,
    **kwargs: Any,
) -> ModelClient:
    """Create ``ChatOpenAI`` from ``TACO_*`` (or legacy ``OPENAI_*``) settings."""
    factory = _factory.get()
    if factory is not None:
        return factory(model, dotenv_path=dotenv_path, **kwargs)
    env_file = load_env(dotenv_path)

    api_key = _first_env(API_KEY_ENV_VARS)
    if not api_key:
        location = env_file or str(Path.cwd() / ".env")
        raise ValueError(
            "Missing OPENAI_API_KEY (or TACO_API_KEY). Add it "
            f"to {location} or the process environment."
        )

    model_name = (model or _first_env(MODEL_ENV_VARS, DEFAULT_MODEL)).strip()
    base_url = _first_env(BASE_URL_ENV_VARS)
    if base_url and "base_url" not in kwargs and "openai_api_base" not in kwargs:
        kwargs["base_url"] = base_url
    return ChatOpenAI(model=model_name, api_key=api_key, **kwargs)


def model_config_summary(dotenv_path: str | Path | None = None) -> dict[str, Any]:
    """Describe the active backend without ever exposing the API key."""
    load_env(dotenv_path)
    key_env = next((name for name in API_KEY_ENV_VARS if os.getenv(name, "").strip()), "")
    return {
        "model": _first_env(MODEL_ENV_VARS, DEFAULT_MODEL),
        "base_url": _first_env(BASE_URL_ENV_VARS, DEFAULT_BASE_URL),
        "api_key_env": key_env,
        "configured": bool(key_env),
    }


def message_text(content: Any) -> str:
    """Normalize string or content-block message payloads into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(item.get("text", "")) if isinstance(item, dict) else str(item)
            for item in content
        )
    return "" if content is None else str(content)


def usage_fields(usage: Any) -> dict[str, Any]:
    """Rename provider usage to the camelCase fields used by the session log."""
    if not isinstance(usage, dict):
        return {}
    pairs = (
        ("inputTokens", "input_tokens"),
        ("outputTokens", "output_tokens"),
        ("totalTokens", "total_tokens"),
        ("cacheReadTokens", "cache_read_tokens"),
        ("cacheWriteTokens", "cache_write_tokens"),
        ("reasoningTokens", "reasoning_tokens"),
    )
    return {key: usage[source] for key, source in pairs if source in usage}


def iter_model_stream(agent: Any, messages: Any) -> Iterator[tuple[str, Any]]:
    """Stream one model call as ``("delta", text)`` then ``("response", message)``.

    Providers that cannot stream (or test doubles without ``stream``) fall back
    to a single ``invoke`` and emit no deltas, so callers behave exactly as
    before. A stream that fails before producing any chunk is also recovered
    with ``invoke``; a stream that dies midway is re-raised so the caller can
    report the failure instead of silently retrying a partially shown answer.

    When a run log is bound, the request boundary is recorded (the exact
    messages handed to the model) plus a response summary, so a run can be
    audited or replayed without re-deriving what the model saw.
    """
    log = current_run_log()
    node = current_node()
    message_list = list(messages) if isinstance(messages, (list, tuple)) else messages
    if log is not None:
        log.append(
            "model_request",
            {
                "type": "model_request",
                "node": node,
                "agent": type(agent).__name__,
                "message_count": len(message_list) if isinstance(message_list, list) else None,
                "messages": serialize_for_log(message_list),
            },
        )

    def _log_response(response: Any) -> None:
        if log is None:
            return
        usage = getattr(response, "usage_metadata", None) or {}
        content = message_text(getattr(response, "content", ""))
        tool_calls = []
        for call in getattr(response, "tool_calls", None) or []:
            if isinstance(call, dict):
                tool_calls.append(
                    {
                        "name": str(call.get("name", "")),
                        "args": serialize_for_log(call.get("args", {})),
                    }
                )
            else:
                tool_calls.append(
                    {
                        "name": str(getattr(call, "name", "")),
                        "args": serialize_for_log(getattr(call, "args", {})),
                    }
                )
        log.append(
            "model_response",
            {
                "type": "model_response",
                "node": node,
                "content": content,
                "usage": usage_fields(usage),
                "content_chars": len(content),
                "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16],
                "tool_calls": tool_calls,
            },
        )

    stream = getattr(agent, "stream", None)
    if not callable(stream):
        response = agent.invoke(messages)
        _log_response(response)
        yield "response", response
        return

    chunks: list[Any] = []
    try:
        for chunk in stream(messages):
            chunks.append(chunk)
            text = message_text(getattr(chunk, "content", ""))
            if text:
                yield "delta", text
    except Exception as exc:
        if chunks:
            if log is not None:
                log.append(
                    "model_error",
                    {"type": "model_error", "node": node, "error": f"{type(exc).__name__}: {exc}"},
                )
            raise
        response = agent.invoke(messages)
        _log_response(response)
        yield "response", response
        return

    if not chunks:
        response = agent.invoke(messages)
        _log_response(response)
        yield "response", response
        return
    combined = chunks[0]
    for chunk in chunks[1:]:
        combined = combined + chunk
    _log_response(combined)
    yield "response", combined
