from __future__ import annotations

import re
from dataclasses import dataclass

from tacoagent.core.workspace import WorkspaceBoundaryError, WorkspaceSandbox
from tacoagent.tools.command_run import CommandRunTool


_MAX_FAILED_TESTS = 10
_MAX_EVIDENCE_LINES = 20
_MAX_EVIDENCE_CHARS = 300
_MAX_ERROR_SUMMARY_CHARS = 2_000
_MAX_ROOT_CAUSE_CHARS = 500

_PYTEST_FAILED = re.compile(r"^(?:FAILED|ERROR)\s+(\S+)(?:\s+-\s+(.*))?$")
_UNITTEST_FAILED = re.compile(r"^(?:FAIL|ERROR):\s+(\S+)(?:\s+\((.*)\))?$")
_ERROR_HINT = re.compile(r"AssertionError|Error:|Exception|assert |Traceback", re.IGNORECASE)
_EVIDENCE_HINT = re.compile(
    r"FAILED|ERROR|Traceback|assert |AssertionError|Exception", re.IGNORECASE
)


def _trim(value: object, limit: int) -> str:
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 3)].rstrip() + "..."


@dataclass(slots=True)
class ExplorerTool:
    """只读探索工具：返回 file:line 证据，不回传整份文件内容。"""

    workspace: WorkspaceSandbox
    name: str = "explorer"
    description: str = (
        "Read-only code exploration that returns structured findings with file:line "
        "evidence and a confidence score. It never returns whole file contents."
    )

    def invoke(self, **kwargs) -> dict[str, object]:
        query = str(kwargs.get("query", "")).strip()
        if not query:
            raise ValueError("query must not be empty")
        if len(query) > 2000:
            raise ValueError("query must not exceed 2000 characters")
        search_path = str(kwargs.get("path", ".")).strip() or "."
        try:
            max_results = max(1, min(int(kwargs.get("max_results", 40)), 100))
        except (TypeError, ValueError) as exc:
            raise ValueError("max_results must be an integer") from exc
        try:
            context_chars = max(40, min(int(kwargs.get("context_chars", 160)), 400))
        except (TypeError, ValueError) as exc:
            raise ValueError("context_chars must be an integer") from exc

        try:
            expression = re.compile(query, re.IGNORECASE)
        except re.error:
            # 非法正则按字面量处理，避免探索阶段因语法错误直接失败。
            expression = re.compile(re.escape(query), re.IGNORECASE)

        root = self.workspace.resolve(search_path)
        if not root.exists():
            raise FileNotFoundError(
                f"Search path does not exist: {search_path}. "
                "Use list_workspace_files to list real paths, or path='.' for the workspace."
            )

        findings: list[dict[str, object]] = []
        counts: dict[str, int] = {}
        searched_files = 0
        skipped_files = 0

        for candidate in self.workspace.iter_files(root):
            if len(findings) >= max_results:
                break
            if not candidate.is_file():
                continue
            try:
                relative = candidate.relative_to(self.workspace.root)
            except ValueError:
                skipped_files += 1
                continue
            if self.workspace.is_ignored(relative):
                continue
            try:
                safe_candidate = self.workspace.resolve(relative)
            except WorkspaceBoundaryError:
                skipped_files += 1
                continue
            try:
                content = safe_candidate.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                skipped_files += 1
                continue
            searched_files += 1
            relative_name = relative.as_posix()
            for line_number, line in enumerate(content.splitlines(), start=1):
                match = expression.search(line)
                if match is None:
                    continue
                findings.append(
                    {
                        "file": relative_name,
                        "line": line_number,
                        "column": match.start() + 1,
                        "excerpt": _trim(line, context_chars),
                    }
                )
                counts[relative_name] = counts.get(relative_name, 0) + 1
                if len(findings) >= max_results:
                    break

        files = [
            {"file": name, "match_count": count}
            for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        ]
        confidence = (
            round(min(1.0, 0.35 + 0.15 * len(counts) + 0.02 * len(findings)), 2)
            if findings
            else 0.0
        )
        return {
            "ok": True,
            "query": query,
            "path": search_path,
            "findings": findings,
            "files": files,
            "match_count": len(findings),
            "searched_files": searched_files,
            "skipped_files": skipped_files,
            "truncated": len(findings) >= max_results,
            "confidence": confidence,
            "summary": f"{len(findings)} match(es) in {len(counts)} file(s)",
        }


@dataclass(slots=True)
class TestRunnerTool:
    """测试子 agent 工具：只回传失败用例与错误摘要，不返回整段输出。"""

    __test__ = False

    workspace: WorkspaceSandbox
    command_tool: CommandRunTool
    name: str = "test_runner"
    description: str = (
        "Run a focused test command and return only failed cases, an error summary, "
        "and a suspected root cause. Full stdout/stderr is never returned."
    )

    def invoke(self, **kwargs) -> dict[str, object]:
        command = str(kwargs.get("command", "")).strip()
        if not command:
            raise ValueError("command must not be empty")
        try:
            timeout_seconds = float(kwargs.get("timeout_seconds", 120))
        except (TypeError, ValueError) as exc:
            raise ValueError("timeout_seconds must be a number") from exc
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        timeout_seconds = min(timeout_seconds, 300)

        raw = self.command_tool.invoke(
            command=command, timeout_seconds=timeout_seconds
        )
        result = raw if isinstance(raw, dict) else {"ok": False, "error": str(raw)}
        stdout = str(result.get("stdout") or "")
        stderr = str(result.get("stderr") or "")
        combined = f"{stderr}\n{stdout}".strip()
        exit_code = result.get("exit_code")
        ok = bool(result.get("ok", False))

        if bool(result.get("timed_out")):
            status = "timed_out"
        elif bool(result.get("approval_denied")) or (not ok and exit_code is None):
            status = "blocked"
        elif ok:
            status = "passed"
        else:
            status = "failed"

        failed_tests = _parse_failed_tests(combined)
        error_summary = _error_summary(combined, str(result.get("error", "")))
        return {
            "ok": status == "passed",
            "command": command,
            "status": status,
            "exit_code": exit_code,
            "timed_out": bool(result.get("timed_out")),
            "failed_tests": failed_tests,
            "error_summary": error_summary,
            "suspected_root_cause": _suspected_root_cause(combined),
            "evidence": _evidence_lines(combined),
            "output_chars": len(stdout) + len(stderr),
            "truncated": len(stdout) + len(stderr) > 4_000,
        }


def _parse_failed_tests(text: str) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for line in text.splitlines():
        stripped = line.strip()
        match = _PYTEST_FAILED.match(stripped) or _UNITTEST_FAILED.match(stripped)
        if match is None:
            continue
        name = match.group(1)
        message = _trim(match.group(2) or "", 240)
        key = (name, message)
        if key in seen:
            continue
        seen.add(key)
        items.append({"name": name, "message": message})
        if len(items) >= _MAX_FAILED_TESTS:
            break
    return items


def _error_summary(text: str, fallback: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    picked = [line for line in lines if _ERROR_HINT.search(line)]
    if not picked:
        picked = lines[-3:]
    summary = "\n".join(picked[-3:]) or fallback
    return _trim(summary, _MAX_ERROR_SUMMARY_CHARS)


def _suspected_root_cause(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if _ERROR_HINT.search(stripped):
            return _trim(stripped, _MAX_ROOT_CAUSE_CHARS)
    return ""


def _evidence_lines(text: str) -> list[str]:
    evidence: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or not _EVIDENCE_HINT.search(stripped):
            continue
        evidence.append(_trim(stripped, _MAX_EVIDENCE_CHARS))
        if len(evidence) >= _MAX_EVIDENCE_LINES:
            break
    return evidence
