from __future__ import annotations

from dataclasses import dataclass

from tacoagent.core.workspace import WorkspaceSandbox
from tacoagent.core.file_journal import FileJournal


@dataclass(slots=True)
class FileCreateTool:
    """Create a new UTF-8 file without allowing workspace escapes or overwrite."""

    workspace: WorkspaceSandbox
    name: str = "file_create"
    description: str = (
        "Create a new text file inside the TacoAgent workspace; existing files are never "
        "overwritten, so use file_edit for them."
    )

    def invoke(self, **kwargs) -> dict[str, object]:
        file_path = str(kwargs.get("file_path", "")).strip()
        if not file_path:
            raise ValueError("file_path must not be empty")
        content = str(kwargs.get("content", ""))

        # This rejects absolute paths, traversal, and existing symlink chains
        # whose resolved destination is outside the workspace.
        path = self.workspace.resolve(file_path)
        if path.exists():
            raise FileExistsError(
                f"File already exists: {file_path}. "
                "Use file_read to inspect it or file_edit to change it; "
                "file_create never overwrites."
            )

        change_id = FileJournal(self.workspace).change(file_path, None, content.encode("utf-8"))
        return {
            "ok": True,
            "change_id": change_id,
            "path": self.workspace.relative(path),
            "characters": len(content),
            "created": True,
        }
