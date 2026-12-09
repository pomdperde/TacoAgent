from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

IGNORED_DIRECTORIES = frozenset({
    ".tacoagent",
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
    ".tox",
})


class WorkspaceBoundaryError(ValueError):
    """Raised when an operation attempts to leave the configured workspace."""


@dataclass(frozen=True, slots=True)
class WorkspaceSandbox:
    root: Path

    def __init__(self, root: str | Path) -> None:
        resolved = Path(root).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        if not resolved.is_dir():
            raise ValueError(f"Workspace must be a directory: {resolved}")
        object.__setattr__(self, "root", resolved)

    def resolve(self, path: str | Path = ".") -> Path:
        """Resolve a relative path and reject anything outside the sandbox."""
        requested = Path(path)
        if requested.is_absolute():
            raise WorkspaceBoundaryError("Workspace paths must be relative")
        resolved = (self.root / requested).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise WorkspaceBoundaryError(
                f"Path leaves the TacoAgent workspace: {path}"
            ) from exc
        return resolved

    def relative(self, path: str | Path) -> str:
        resolved = Path(path).expanduser().resolve()
        try:
            return resolved.relative_to(self.root).as_posix()
        except ValueError as exc:
            raise WorkspaceBoundaryError(
                f"Path is outside the TacoAgent workspace: {path}"
            ) from exc

    def is_ignored(self, relative: Path) -> bool:
        """Whether a workspace-relative path lives under an ignored directory."""
        return any(part in IGNORED_DIRECTORIES for part in relative.parts)

    def iter_files(self, root: Path | None = None):
        """Yield workspace files in sorted order, pruning ignored directories."""
        base = root or self.root
        if base.is_file():
            yield base
            return
        for directory, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(
                name for name in dirnames if name not in IGNORED_DIRECTORIES
            )
            for name in sorted(filenames):
                yield Path(directory) / name

    def files(self, *, limit: int = 50) -> list[str]:
        maximum = max(1, min(int(limit), 500))
        files = []
        for path in self.iter_files():
            relative = path.relative_to(self.root)
            if path.is_file() and not self.is_ignored(relative):
                files.append(relative.as_posix())
        return files[:maximum]
