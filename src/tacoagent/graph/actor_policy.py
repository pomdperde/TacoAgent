"""Tool-call and workspace-path policy for the actor loop.

These gates run before any tool executes, so they are shared evidence rules
rather than actor scheduling concerns.
"""

from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Any

EDIT_TOOLS = {"file_edit", "file_create", "file_delete"}
POLICY_REPROMPT_THRESHOLD = 2

# 测试与测试配置是不可修改的证据；这些路径在工具执行前被硬性拦截。
_PROTECTED_PATH_PARTS = {
    "tests", "test", "testing", "__tests__", "spec", "specs",
    "fixtures", "snapshots", "testdata", "__snapshots__",
}
_PROTECTED_FILENAMES = {
    "conftest.py", "pytest.ini", "tox.ini", "noxfile.py", "setup.cfg",
    ".coveragerc",
}
_PROTECTED_FILENAME_PATTERNS = (
    "test_*.py", "*_test.py",
    "*.spec.ts", "*.spec.tsx", "*.spec.js", "*.spec.jsx",
    "*.test.ts", "*.test.tsx", "*.test.js", "*.test.jsx",
)
_PROTECTED_PREFIXES = (".github/",)


def _response_stop_reason(response: Any) -> str:
    metadata = getattr(response, "response_metadata", None) or {}
    return str(
        metadata.get("finish_reason")
        or metadata.get("stop_reason")
        or getattr(response, "stop_reason", "")
        or ""
    ).lower()


def _tool_calls_are_truncated(response: Any) -> bool:
    return _response_stop_reason(response) in {"length", "max_tokens", "max_output_tokens"}


def _protected_path_reason(file_path: str) -> str:
    """Return a reason when a path is a test, fixture, or test configuration."""
    normalized = str(file_path).replace("\\", "/").strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    normalized = normalized.lstrip("/")
    if not normalized:
        return ""
    lowered = normalized.lower()
    if any(lowered.startswith(prefix) for prefix in _PROTECTED_PREFIXES):
        return f"Refusing to edit protected configuration path: {normalized}."
    parts = [part for part in lowered.split("/") if part]
    name = parts[-1] if parts else ""
    if any(part in _PROTECTED_PATH_PARTS for part in parts[:-1]):
        return f"Refusing to edit test or fixture path: {normalized}."
    if name in _PROTECTED_FILENAMES or any(
        fnmatch.fnmatch(name, pattern) for pattern in _PROTECTED_FILENAME_PATTERNS
    ):
        return f"Refusing to edit test file or test configuration: {normalized}."
    return ""


def _tool_policy_rejection(name: str, args: dict[str, Any]) -> str:
    """Hard policy gate applied before any tool executes."""
    if name not in EDIT_TOOLS:
        return ""
    file_path = str(args.get("file_path", "")).strip()
    if not file_path:
        return "file_path must not be empty."
    if Path(file_path).is_absolute():
        return "Absolute paths are not allowed; use a workspace-relative path."
    protected = _protected_path_reason(file_path)
    if protected:
        return (
            protected
            + " Tests and test configuration are immutable evidence; change production code instead."
        )
    return ""
