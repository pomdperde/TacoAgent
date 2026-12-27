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

# Version-control metadata is never a legitimate agent target. Reading it can
# leak credentials (``.git/config`` remotes) and writing it corrupts the repo.
# ``.tacoagent`` stays readable because task memory lives there on purpose.
PROTECTED_DIRECTORIES = frozenset({".git", ".hg", ".svn"})
_PROTECTED_CASEFOLD = frozenset(name.casefold() for name in PROTECTED_DIRECTORIES)
_IGNORED_CASEFOLD = frozenset(name.casefold() for name in IGNORED_DIRECTORIES)

# Windows resolves device names such as ``NUL``/``CON.txt`` to devices and
# strips trailing dots and spaces, which would bypass a plain string check.
_WINDOWS_RESERVED_NAMES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)


class WorkspaceBoundaryError(ValueError):
    """Raised when an operation attempts to leave the configured workspace."""


def _validate_requested_path(requested: Path) -> None:
    """Reject relative paths that can dodge the boundary check on Windows."""
    if requested.is_absolute() or requested.drive:
        raise WorkspaceBoundaryError("Workspace paths must be relative")
    for part in requested.parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise WorkspaceBoundaryError("Workspace paths must not contain '..'")
        if os.name != "nt":
            continue
        if ":" in part:
            raise WorkspaceBoundaryError(
                f"Workspace paths must not contain ':' (alternate data streams): {requested}"
            )
        if part[-1] in (" ", "."):
            raise WorkspaceBoundaryError(
                f"Workspace paths must not end with a space or dot: {requested}"
            )
        if part.split(".", 1)[0].lower() in _WINDOWS_RESERVED_NAMES:
            raise WorkspaceBoundaryError(
                f"Workspace paths must not use a reserved device name: {requested}"
            )


def _is_within(root: Path, target: Path) -> bool:
    """Case-insensitive containment check that also handles drive changes."""
    root_text = os.path.normcase(os.path.abspath(str(root)))
    target_text = os.path.normcase(os.path.abspath(str(target)))
    try:
        return os.path.commonpath([root_text, target_text]) == root_text
    except ValueError:
        return False


def _is_protected_name(name: str) -> bool:
    if os.name == "nt":
        return name.casefold() in _PROTECTED_CASEFOLD
    return name in PROTECTED_DIRECTORIES


def _is_ignored_name(name: str) -> bool:
    if os.name == "nt":
        return name.casefold() in _IGNORED_CASEFOLD
    return name in IGNORED_DIRECTORIES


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
        _validate_requested_path(requested)
        resolved = (self.root / requested).resolve()
        if not _is_within(self.root, resolved):
            raise WorkspaceBoundaryError(
                f"Path leaves the TacoAgent workspace: {path}"
            )
        for part in Path(os.path.relpath(str(resolved), str(self.root))).parts:
            if _is_protected_name(part):
                raise WorkspaceBoundaryError(
                    f"Path targets protected version-control metadata: {path}"
                )
        return resolved

    def relative(self, path: str | Path) -> str:
        resolved = Path(path).expanduser().resolve()
        if not _is_within(self.root, resolved):
            raise WorkspaceBoundaryError(
                f"Path is outside the TacoAgent workspace: {path}"
            )
        return Path(os.path.relpath(str(resolved), str(self.root))).as_posix()

    def is_ignored(self, relative: Path) -> bool:
        """Whether a workspace-relative path lives under an ignored directory."""
        return any(_is_ignored_name(part) for part in relative.parts)

    def iter_files(self, root: Path | None = None):
        """Yield workspace files in sorted order, pruning ignored directories."""
        base = root or self.root
        if base.is_file():
            yield base
            return
        for directory, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(
                name for name in dirnames if not _is_ignored_name(name)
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
