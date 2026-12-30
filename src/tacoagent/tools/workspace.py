from __future__ import annotations

from dataclasses import dataclass
from fnmatch import translate
import re

from tacoagent.core.workspace import WorkspaceSandbox


@dataclass(slots=True)
class GlobSearchTool:
    workspace: WorkspaceSandbox
    name: str = "glob_search"
    description: str = "Find workspace files by path pattern."

    def invoke(self, pattern: str = "**/*", path: str = ".", limit: int = 50) -> list[str]:
        root = self.workspace.resolve(path)
        parts = pattern.replace(chr(92), "/").split("/")
        if not all(parts) or ".." in parts:
            raise ValueError("Use a relative glob such as **/*.py")
        # Match path components separately so '*' cannot cross directories.
        tokens = [None if part == "**" else re.compile(translate(part)) for part in parts]
        hits = []
        for file in self.workspace.iter_files(root):
            relative = file.relative_to(self.workspace.root)
            if file.is_symlink() or self.workspace.is_ignored(relative):
                continue
            states = {0}
            for component in file.relative_to(root).parts:
                following = set()
                for index in states:
                    while index < len(tokens) and tokens[index] is None:
                        following.add(index)
                        index += 1
                    if index < len(tokens) and tokens[index].fullmatch(component):
                        following.add(index + 1)
                states = following
                if not states:
                    break
            if any(all(token is None for token in tokens[i:]) for i in states):
                hits.append(relative.as_posix())
                if len(hits) >= max(1, min(limit, 500)):
                    break
        return hits


@dataclass(slots=True)
class ListWorkspaceFilesTool:
    workspace: WorkspaceSandbox
    name: str = "list_workspace_files"
    description: str = "List files in the current TacoAgent workspace."

    def invoke(self, **kwargs) -> list[str]:
        limit = max(1, min(int(kwargs.get("limit", 50)), 500))
        return self.workspace.files(limit=limit)
