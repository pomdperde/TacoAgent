"""Read-only repository facts handed to the planner.

The planner used to guess test commands from the task text alone, so the first
verification round often ran nothing useful. A bounded probe of the workspace
(language mix, existing test directories, the project's own test entry points)
gives it commands that actually exist, and gives the fallback plan something
better than an empty command list.

Everything here is read-only and size-bounded: no writes, no recursive reads of
large files, and a hard cap on how many files are inspected.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

MAX_TOP_LEVEL_ENTRIES = 25
MAX_SCANNED_FILES = 400
MAX_CONFIG_READ_BYTES = 8_192

SKIP_DIRECTORIES = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules", "__pycache__",
    ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "build", "dist",
    ".next", "target", "vendor",
}

KNOWN_CONFIG_FILES = (
    "pyproject.toml", "pytest.ini", "tox.ini", "setup.cfg", "setup.py",
    "package.json", "Makefile", "Cargo.toml", "go.mod", "pom.xml",
    "build.gradle", "build.gradle.kts", "Gemfile", "composer.json",
)

TEST_DIRECTORIES = ("tests", "test", "spec", "__tests__", "src/test")

LANGUAGES_BY_SUFFIX = {
    ".py": "Python", ".js": "JavaScript", ".jsx": "JavaScript", ".mjs": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript", ".go": "Go", ".rs": "Rust",
    ".java": "Java", ".kt": "Kotlin", ".rb": "Ruby", ".php": "PHP", ".cs": "C#",
    ".c": "C", ".cc": "C++", ".cpp": "C++", ".h": "C/C++", ".swift": "Swift",
    ".scala": "Scala", ".sh": "Shell",
}


def _read_head(path: Path) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return handle.read(MAX_CONFIG_READ_BYTES)
    except OSError:
        return ""


def _package_json_test_command(text: str) -> str | None:
    try:
        scripts = json.loads(text).get("scripts") or {}
    except (ValueError, AttributeError):
        return None
    test_script = scripts.get("test")
    return "npm test" if isinstance(test_script, str) and test_script.strip() else None


def _pytest_command(root: Path) -> str:
    for name in TEST_DIRECTORIES:
        if (root / name).is_dir():
            return f"python -m pytest {name} -q"
    return "python -m pytest -q"


def _detect_test_commands(root: Path) -> list[str]:
    """Prefer commands the repository itself declares, then framework defaults."""
    if (root / "django/__init__.py").is_file() and (root / "tests/runtests.py").is_file():
        return ["python tests/runtests.py --settings=test_sqlite --parallel=1"]
    commands: list[str] = []
    for name in KNOWN_CONFIG_FILES:
        path = root / name
        if not path.is_file():
            continue
        if name == "package.json":
            command = _package_json_test_command(_read_head(path))
            if command:
                commands.append(command)
        elif name == "Makefile":
            if any(
                line.startswith("test:") or line.startswith("test :")
                for line in _read_head(path).splitlines()
            ):
                commands.append("make test")
        elif name == "tox.ini":
            if "[testenv" in _read_head(path):
                commands.append("python -m tox")
        elif name == "setup.py":
            if "test_suite" in _read_head(path):
                commands.append("python -m pytest -q")
        elif name == "Cargo.toml":
            commands.append("cargo test")
        elif name == "go.mod":
            commands.append("go test ./...")
        elif name == "pom.xml":
            commands.append("mvn -q test")
        elif name.startswith("build.gradle"):
            if (root / "gradlew").is_file():
                commands.append("./gradlew test")
            else:
                commands.append("gradle test")
        elif name == "Gemfile":
            if "rspec" in _read_head(path):
                commands.append("bundle exec rspec")
        elif name in {"pyproject.toml", "pytest.ini", "setup.cfg"}:
            if "pytest" in _read_head(path):
                commands.append(_pytest_command(root))
    return list(dict.fromkeys(commands))


def _language_mix(root: Path) -> list[str]:
    counts: Counter[str] = Counter()
    scanned = 0
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            name for name in dirnames
            if name not in SKIP_DIRECTORIES and not name.startswith(".")
        ]
        for filename in filenames:
            language = LANGUAGES_BY_SUFFIX.get(Path(filename).suffix.lower())
            if language:
                counts[language] += 1
            scanned += 1
            if scanned >= MAX_SCANNED_FILES:
                break
        if scanned >= MAX_SCANNED_FILES:
            break
    return [language for language, _ in counts.most_common(3)]


def probe_repository(workspace: Any) -> dict[str, Any]:
    """Describe the workspace well enough to pick a real verification command."""
    root = Path(workspace)
    if not root.is_dir():
        return {"available": False, "reason": "workspace is not a readable directory"}
    try:
        top_level = sorted(
            entry.name for entry in root.iterdir()
            if not entry.name.startswith(".")
        )[:MAX_TOP_LEVEL_ENTRIES]
    except OSError as exc:
        return {"available": False, "reason": f"cannot list workspace: {exc}"}
    return {
        "available": True,
        "top_level_entries": top_level,
        "config_files": [name for name in KNOWN_CONFIG_FILES if (root / name).is_file()],
        "test_directories": [name for name in TEST_DIRECTORIES if (root / name).is_dir()],
        "test_commands": _detect_test_commands(root),
        "languages": _language_mix(root),
    }
