from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tacoagent.core.workspace import WorkspaceSandbox

from .code_intel import SUPPORTED_LANGUAGES, UnsupportedLanguageError, outline_source


@dataclass(slots=True)
class CodeOutlineTool:
    """Outline code structure through a language-aware adapter."""

    workspace: WorkspaceSandbox
    name: str = "code_outline"
    description: str = (
        "Outline a source file's structure: classes, functions, methods, signatures and "
        "line ranges. Python uses ast; JS/TS/Java/Go/Rust/C/C++/C#/Ruby/PHP use tree-sitter "
        "when the multilang extra is installed."
    )

    def invoke(self, **kwargs) -> dict[str, Any]:
        file_path = str(kwargs.get("file_path", "")).strip()
        if not file_path:
            raise ValueError("file_path must not be empty")
        include_imports = bool(kwargs.get("include_imports", True))
        try:
            max_items = int(kwargs.get("max_items", 200))
        except (TypeError, ValueError) as exc:
            raise ValueError("max_items must be an integer") from exc
        max_items = max(1, min(max_items, 500))

        path = self.workspace.resolve(file_path)
        if not path.exists():
            raise FileNotFoundError(
                f"File does not exist: {file_path}. "
                "Use list_workspace_files or regex_search to find the real path."
            )
        if not path.is_file():
            raise IsADirectoryError(f"Path is not a file: {file_path}")

        source = path.read_text(encoding="utf-8")
        try:
            outline = outline_source(path, source)
        except UnsupportedLanguageError as exc:
            return {
                "ok": False,
                "path": self.workspace.relative(path),
                "error": str(exc),
                "supported_languages": sorted(
                    language for language in SUPPORTED_LANGUAGES if language != "python"
                ),
            }

        symbols = outline["symbols"]
        truncated = len(symbols) > max_items
        return {
            "ok": True,
            "path": self.workspace.relative(path),
            "language": outline["language"],
            "adapter": outline["adapter"],
            "confidence": outline["confidence"],
            "total_lines": len(source.splitlines()),
            "symbols": symbols[:max_items],
            "imports": outline["imports"] if include_imports else [],
            "item_count": min(len(symbols), max_items),
            "truncated": truncated,
            "parse_errors": outline["parse_errors"],
        }
