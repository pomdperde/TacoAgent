from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from tacoagent.core.workspace import WorkspaceSandbox
from tacoagent.core.approval import ApprovalDecision, ApprovalRequest

from .ast_outline import CodeOutlineTool
from .command_run import CommandRunTool
from .file_create import FileCreateTool
from .file_delete import FileDeleteTool
from .file_edit import FileEditTool
from .file_read import FileReadTool
from .memory_get import MemoryGetTool
from .regex_search import RegexSearchTool
from .registry import ToolRegistry, build_tool_registry
from .subagent import ExplorerTool, TestRunnerTool
from .workspace import GlobSearchTool, ListWorkspaceFilesTool


class GlobSearchInput(BaseModel):
    pattern: str = Field(default="**/*", description="Path glob relative to path, e.g. **/*.py")
    path: str = "."
    limit: int = Field(default=50, ge=1, le=500)


class ListFilesInput(BaseModel):
    limit: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Maximum number of workspace-relative paths to return",
    )


class FileReadInput(BaseModel):
    file_path: str = Field(description="Workspace-relative file path to read")
    max_chars: int = Field(
        default=100_000,
        gt=0,
        description="Character cap for the returned content; long files are cut on a line boundary",
    )
    start_line: int | None = Field(
        default=None, ge=1, description="Optional first line to return (1-based, inclusive)"
    )
    end_line: int | None = Field(
        default=None, ge=1, description="Optional last line to return (1-based, inclusive)"
    )
    with_line_numbers: bool = Field(
        default=False,
        description=(
            "Prefix every returned line with its 1-based number for navigation; never paste "
            "numbered text into file_edit old_text/expected_text"
        ),
    )


class CodeOutlineInput(BaseModel):
    file_path: str = Field(description="Workspace-relative source file path")
    include_imports: bool = Field(
        default=True, description="Include the file's import statements"
    )
    max_items: int = Field(
        default=200, ge=1, le=500, description="Maximum number of symbols to return"
    )


class FileCreateInput(BaseModel):
    file_path: str = Field(
        description=(
            "Workspace-relative path for the new file; creation fails when the path already "
            "exists (use file_edit for existing files)"
        )
    )
    content: str = Field(default="", description="Complete UTF-8 text content of the new file")


class FileDeleteInput(BaseModel):
    file_path: str = Field(description="Workspace-relative file to delete (not a directory)")


class FileEditInput(BaseModel):
    file_path: str = Field(description="Workspace-relative existing file path")
    mode: Literal["exact", "line", "anchor", "patch"] = Field(
        default="exact",
        description=(
            "exact: replace one unique old_text; line: replace start_line..end_line; "
            "anchor: replace between anchor_before and anchor_after; patch: apply unified hunks"
        ),
    )
    old_text: str = Field(
        default="", description="Text that must occur exactly once in the file (exact mode)"
    )
    new_text: str = Field(
        default="",
        description="Replacement text for exact/line/anchor mode; empty string deletes the range",
    )
    start_line: int | None = Field(
        default=None, ge=1, description="First line to replace, 1-based inclusive (line mode)"
    )
    end_line: int | None = Field(
        default=None,
        ge=1,
        description="Last line to replace, 1-based inclusive (line mode); defaults to start_line",
    )
    expected_text: str = Field(
        default="",
        description="Optional line-mode guard: the exact current text of the replaced range",
    )
    anchor_before: str = Field(
        default="", description="Unique text immediately before the replaced region (anchor mode)"
    )
    anchor_after: str = Field(
        default="", description="Unique text immediately after the replaced region (anchor mode)"
    )
    patch: str = Field(
        default="",
        description="Unified diff hunk(s) for this file, e.g. '@@ -12,3 +12,3 @@'",
    )


class RegexSearchInput(BaseModel):
    pattern: str = Field(description="Python regular expression; write it raw, not shell-escaped")
    path: str = Field(
        default=".", description="Workspace-relative file or directory; '.' searches everything"
    )
    case_sensitive: bool = Field(
        default=True, description="Match case exactly; set false for case-insensitive search"
    )
    max_results: int = Field(
        default=200, ge=1, le=2000, description="Maximum number of match records to return"
    )
    context_lines: int = Field(
        default=0,
        ge=0,
        le=5,
        description="Lines of surrounding context to include with each match (0-5)",
    )


class CommandRunInput(BaseModel):
    command: str = Field(
        description=(
            "Non-interactive shell command run from the workspace root; avoid interactive "
            "REPLs, pagers, and anything that waits for stdin"
        )
    )
    timeout_seconds: float = Field(
        default=30,
        gt=0,
        le=300,
        description="Hard timeout in seconds; the whole process tree is killed on expiry",
    )


class MemoryGetInput(BaseModel):
    memory_id: str = Field(description="Exact memory ID from the layered-memory index")


class ExplorerInput(BaseModel):
    query: str = Field(
        description="Regular expression or literal text to locate; case-insensitive"
    )
    path: str = Field(
        default=".", description="Workspace-relative file or directory; '.' searches everything"
    )
    max_results: int = Field(
        default=40, ge=1, le=100, description="Maximum number of findings to return"
    )


class TestRunnerInput(BaseModel):
    command: str = Field(
        description=(
            "Focused test command, e.g. 'python -m pytest -q tests/test_x.py::test_y'"
        )
    )
    timeout_seconds: float = Field(
        default=120,
        gt=0,
        le=300,
        description="Hard timeout in seconds; the whole process tree is killed on expiry",
    )


def _default_registry(
    sandbox: WorkspaceSandbox,
    *,
    approval_mode: str = "inline",
    approval_handler: Callable[[ApprovalRequest], ApprovalDecision | bool] | None = None,
    approved_commands: frozenset[str] | None = None,
) -> ToolRegistry:
    command_run_tool = CommandRunTool(
        sandbox,
        approval_mode=approval_mode,
        approval_handler=approval_handler,
        approved_commands=approved_commands,
    )
    return build_tool_registry(
        [
            ListWorkspaceFilesTool(sandbox),
            GlobSearchTool(sandbox),
            FileReadTool(sandbox),
            CodeOutlineTool(sandbox),
            ExplorerTool(sandbox),
            FileCreateTool(sandbox),
            FileDeleteTool(sandbox),
            FileEditTool(sandbox),
            RegexSearchTool(sandbox),
            command_run_tool,
            TestRunnerTool(sandbox, command_run_tool),
            MemoryGetTool(sandbox),
        ],
        log_path=sandbox.root / ".tacoagent" / "tool_calls.jsonl",
    )


def build_structured_tools(
    workspace: str | Path | WorkspaceSandbox,
    *,
    task_name: str = "model tool call",
    registry: ToolRegistry | None = None,
    approval_mode: str = "inline",
    approval_handler: Callable[[ApprovalRequest], ApprovalDecision | bool] | None = None,
    approved_commands: frozenset[str] | None = None,
) -> list[StructuredTool]:
    """Create model-bindable tools without bypassing safety or audit layers."""
    sandbox = workspace if isinstance(workspace, WorkspaceSandbox) else WorkspaceSandbox(workspace)
    tool_registry = registry or _default_registry(
        sandbox,
        approval_mode=approval_mode,
        approval_handler=approval_handler,
        approved_commands=approved_commands,
    )

    def glob_search(pattern: str = "**/*", path: str = ".", limit: int = 50):
        return tool_registry.invoke(
            "glob_search", task_name=task_name, pattern=pattern, path=path, limit=limit
        )

    def list_workspace_files(limit: int = 50):
        return tool_registry.invoke(
            "list_workspace_files", task_name=task_name, limit=limit
        )

    def file_read(
        file_path: str, max_chars: int = 100_000,
        start_line: int | None = None, end_line: int | None = None,
        with_line_numbers: bool = False,
    ):
        return tool_registry.invoke(
            "file_read",
            task_name=task_name,
            file_path=file_path,
            max_chars=max_chars,
            start_line=start_line,
            end_line=end_line,
            with_line_numbers=with_line_numbers,
        )

    def code_outline(file_path: str, include_imports: bool = True, max_items: int = 200):
        return tool_registry.invoke(
            "code_outline",
            task_name=task_name,
            file_path=file_path,
            include_imports=include_imports,
            max_items=max_items,
        )

    def file_create(file_path: str, content: str = ""):
        return tool_registry.invoke(
            "file_create", task_name=task_name, file_path=file_path, content=content
        )

    def file_edit(
        file_path: str, mode: str = "exact", old_text: str = "", new_text: str = "",
        start_line: int | None = None, end_line: int | None = None,
        expected_text: str = "", anchor_before: str = "", anchor_after: str = "",
        patch: str = "",
    ):
        return tool_registry.invoke(
            "file_edit",
            task_name=task_name,
            file_path=file_path,
            old_text=old_text,
            new_text=new_text,
            mode=mode,
            start_line=start_line,
            end_line=end_line,
            expected_text=expected_text,
            anchor_before=anchor_before,
            anchor_after=anchor_after,
            patch=patch,
        )

    def regex_search(
        pattern: str,
        path: str = ".",
        case_sensitive: bool = True,
        max_results: int = 200,
        context_lines: int = 0,
    ):
        return tool_registry.invoke(
            "regex_search",
            task_name=task_name,
            pattern=pattern,
            path=path,
            case_sensitive=case_sensitive,
            max_results=max_results,
            context_lines=context_lines,
        )

    def explorer(query: str, path: str = ".", max_results: int = 40):
        return tool_registry.invoke(
            "explorer",
            task_name=task_name,
            query=query,
            path=path,
            max_results=max_results,
        )

    def command_run(command: str, timeout_seconds: float = 30):
        return tool_registry.invoke(
            "command_run",
            task_name=task_name,
            command=command,
            timeout_seconds=timeout_seconds,
        )

    def test_runner(command: str, timeout_seconds: float = 120):
        return tool_registry.invoke(
            "test_runner",
            task_name=task_name,
            command=command,
            timeout_seconds=timeout_seconds,
        )

    def memory_get(memory_id: str):
        return tool_registry.invoke(
            "memory_get", task_name=task_name, memory_id=memory_id
        )

    def file_delete(file_path: str):
        return tool_registry.invoke("file_delete", task_name=task_name, file_path=file_path)

    specifications = [
        (file_delete, "file_delete", "Delete one workspace file with a durable undo record; directories are not supported.", FileDeleteInput),
        (glob_search, "glob_search", "Find files by workspace-relative glob. ** matches recursive paths.", GlobSearchInput),
        (list_workspace_files, "list_workspace_files", "List workspace-relative file paths (up to limit). Use it to orient in an unfamiliar workspace before reading files.", ListFilesInput),
        (file_read, "file_read", "Read a UTF-8 text file inside the workspace, optionally by 1-based line range. Set with_line_numbers=true before line-mode edits; when content is cut, use next_start_line to continue.", FileReadInput),
        (code_outline, "code_outline", "Outline classes, functions, methods, signatures, line ranges and imports without reading the whole file. Python uses ast; JS/TS/Java/Go/Rust/C/C++/C#/Ruby/PHP use tree-sitter when installed. Use it first when you need the shape of a large source file.", CodeOutlineInput),
        (file_create, "file_create", "Create a new text file inside the workspace. Fails when the path already exists; use file_edit to change an existing file.", FileCreateInput),
        (file_edit, "file_edit", "Edit one existing file by exact text, line range, stable anchors, or unified patch hunks. Prefer mode=line with expected_text after reading; failures return a numbered excerpt plus retry modes.", FileEditInput),
        (regex_search, "regex_search", "Run a Python regular-expression search over workspace text files and return path:line:column matches with optional context lines. Use it to confirm exact strings; use explorer for semantic discovery.", RegexSearchInput),
        (explorer, "explorer", "Read-only code exploration: returns file:line findings and a confidence score without dumping file contents.", ExplorerInput),
        (command_run, "command_run", "Run a non-interactive shell command from the workspace root with timeout control and credential-free environment. Use test_runner for test suites.", CommandRunInput),
        (test_runner, "test_runner", "Run a focused test command and return only failed cases, an error summary, and a suspected root cause.", TestRunnerInput),
        (memory_get, "memory_get", "Fetch detailed local task memory using an exact memory_id from the memory index.", MemoryGetInput),
    ]
    return [
        StructuredTool.from_function(
            func=function,
            name=name,
            description=description,
            args_schema=schema,
        )
        for function, name, description, schema in specifications
    ]


def create_tools(
    workspace: str | Path | WorkspaceSandbox,
    *,
    task_name: str = "model tool call",
    registry: ToolRegistry | None = None,
    approval_mode: str = "inline",
    approval_handler: Callable[[ApprovalRequest], ApprovalDecision | bool] | None = None,
    approved_commands: frozenset[str] | None = None,
) -> list[StructuredTool]:
    """Compatibility alias for callers that prefer a concise factory name."""
    return build_structured_tools(
        workspace,
        task_name=task_name,
        registry=registry,
        approval_mode=approval_mode,
        approval_handler=approval_handler,
        approved_commands=approved_commands,
    )
