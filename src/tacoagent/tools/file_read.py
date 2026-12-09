from __future__ import annotations

from dataclasses import dataclass

from tacoagent.core.workspace import WorkspaceSandbox


@dataclass(slots=True)
class FileReadTool:
    """Read a UTF-8 text file after enforcing the workspace boundary."""

    workspace: WorkspaceSandbox
    name: str = "file_read"
    description: str = "Read a UTF-8 text file, optionally by 1-based line range."

    def invoke(self, **kwargs) -> dict[str, object]:
        file_path = str(kwargs.get("file_path", "")).strip()
        if not file_path:
            raise ValueError("file_path must not be empty")
        try:
            max_chars = int(kwargs.get("max_chars", 100_000))
        except (TypeError, ValueError) as exc:
            raise ValueError("max_chars must be an integer") from exc
        if max_chars <= 0:
            raise ValueError("max_chars must be greater than zero")
        try:
            start_line = kwargs.get("start_line")
            start_line = int(start_line) if start_line is not None else None
            end_line = kwargs.get("end_line")
            end_line = int(end_line) if end_line is not None else None
        except (TypeError, ValueError) as exc:
            raise ValueError("start_line and end_line must be integers") from exc
        if start_line is not None and start_line < 1:
            raise ValueError("start_line must be greater than zero")
        if end_line is not None and end_line < 1:
            raise ValueError("end_line must be greater than zero")
        if start_line is not None and end_line is not None and end_line < start_line:
            raise ValueError("end_line must not be smaller than start_line")

        # resolve() rejects absolute paths, traversal, and symlinks whose final
        # target is outside the configured workspace.
        path = self.workspace.resolve(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File does not exist: {file_path}")
        if not path.is_file():
            raise IsADirectoryError(f"Path is not a file: {file_path}")

        text = path.read_text(encoding="utf-8")
        total_lines = len(text.splitlines())
        if start_line is not None or end_line is not None:
            if total_lines == 0:
                raise ValueError(f"File is empty: {file_path}")
            begin = (start_line or 1) - 1
            if begin >= total_lines:
                raise ValueError(
                    f"start_line {begin + 1} exceeds file length {total_lines}"
                )
            finish = end_line if end_line is not None else total_lines
            text = "\n".join(text.splitlines()[begin:finish])
            effective_start, effective_end = begin + 1, min(finish, total_lines)
        else:
            effective_start, effective_end = 1, total_lines

        truncated = len(text) > max_chars
        if truncated:
            text = text[:max_chars]
        return {
            "ok": True,
            "path": self.workspace.relative(path),
            "content": text,
            "truncated": truncated,
            "characters": len(text),
            "total_lines": total_lines,
            "start_line": effective_start,
            "end_line": effective_end,
        }
