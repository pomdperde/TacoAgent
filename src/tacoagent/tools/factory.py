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
from .workspace import ListWorkspaceFilesTool


class ListFilesInput(BaseModel):
    limit: int = Field(default=50, ge=1, le=500)


class FileReadInput(BaseModel):
    file_path: str = Field(description="Workspace-relative file path")
    max_chars: int = Field(default=100_000, gt=0)
    start_line: int | None = Field(default=None, ge=1, description="Optional first line to return (1-based)")
    end_line: int | None = Field(default=None, ge=1, description="Optional last line to return (inclusive)")


class CodeOutlineInput(BaseModel):
    file_path: str = Field(description="Workspace-relative source file path")
    include_imports: bool = True
    max_items: int = Field(default=200, ge=1, le=500)


class FileCreateInput(BaseModel):
    file_path: str = Field(description="Workspace-relative path for the new file")
    content: str = Field(default="", description="UTF-8 text content")


class FileDeleteInput(BaseModel):
    file_path: str = Field(description="Workspace-relative file to delete (not a directory)")


class FileEditInput(BaseModel):
    file_path: str = Field(description="Workspace-relative existing file path")
    mode: Literal["exact", "line", "anchor", "patch"] = "exact"
    old_text: str = Field(default="", description="Unique text for exact mode")
    new_text: str = Field(default="", description="Replacement text for exact/line/anchor mode")
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    expected_text: str = Field(default="", description="Optional stale-write guard for line mode")
    anchor_before: str = ""
    anchor_after: str = ""
    patch: str = Field(default="", description="Unified diff hunk(s) for the specified file")


class RegexSearchInput(BaseModel):
    pattern: str = Field(description="Python regular expression")
    path: str = Field(default=".", description="Workspace-relative file or directory")
    case_sensitive: bool = True
    max_results: int = Field(default=200, ge=1, le=2000)


class CommandRunInput(BaseModel):
    command: str = Field(description="Shell command to run from the workspace")
    timeout_seconds: float = Field(default=30, gt=0, le=300)


class MemoryGetInput(BaseModel):
    memory_id: str = Field(description="Exact memory ID from the layered-memory index")


class ExplorerInput(BaseModel):
    query: str = Field(description="Regular expression or literal text to locate")
    path: str = Field(default=".", description="Workspace-relative file or directory")
    max_results: int = Field(default=40, ge=1, le=100)


class TestRunnerInput(BaseModel):
    command: str = Field(description="Focused test command to run from the workspace")
    timeout_seconds: float = Field(default=120, gt=0, le=300)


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

    def list_workspace_files(limit: int = 50):
        return tool_registry.invoke(
            "list_workspace_files", task_name=task_name, limit=limit
        )

    def file_read(
        file_path: str, max_chars: int = 100_000,
        start_line: int | None = None, end_line: int | None = None,
    ):
        return tool_registry.invoke(
            "file_read",
            task_name=task_name,
            file_path=file_path,
            max_chars=max_chars,
            start_line=start_line,
            end_line=end_line,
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
    ):
        return tool_registry.invoke(
            "regex_search",
            task_name=task_name,
            pattern=pattern,
            path=path,
            case_sensitive=case_sensitive,
            max_results=max_results,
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
        (file_delete, "file_delete", "Delete one workspace file with a durable undo record.", FileDeleteInput),
        (list_workspace_files, "list_workspace_files", "List files in the current TacoAgent workspace.", ListFilesInput),
        (file_read, "file_read", "Read a UTF-8 text file inside the TacoAgent workspace. Supports an optional 1-based line range.", FileReadInput),
        (code_outline, "code_outline", "Outline classes, functions, methods, signatures, line ranges and imports without reading the whole file. Python uses ast; JS/TS/Java/Go/Rust/C/C++/C#/Ruby/PHP use tree-sitter when installed.", CodeOutlineInput),
        (file_create, "file_create", "Create a new text file inside the TacoAgent workspace.", FileCreateInput),
        (file_edit, "file_edit", "Edit one file by exact text, line range, stable anchors, or unified patch hunks.", FileEditInput),
        (regex_search, "regex_search", "Run a regular-expression search over workspace text files.", RegexSearchInput),
        (explorer, "explorer", "Read-only code exploration: returns file:line findings and a confidence score without dumping file contents.", ExplorerInput),
        (command_run, "command_run", "Run a shell command from the workspace with timeout control.", CommandRunInput),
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
