from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from langgraph.graph.message import add_messages

from tacoagent.core.codec import (
    decode_state,
    decode_update,
    encode_state,
    encode_value,
)
from tacoagent.core.run_log import get_run_log, run_log_for_runtime, trace_dir

VALID_CHECKPOINT_MODES = {"light", "strict", "off"}


def normalize_checkpoint_mode(mode: str | None) -> str:
    value = str(mode or "").strip().lower()
    return value if value in VALID_CHECKPOINT_MODES else "light"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_file(path: Path, payload: Any, *, indent: int | None = None) -> None:
    """Stream JSON to disk instead of materialising one huge string."""
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=indent)


def workspace_manifest(workspace: Path) -> list[dict[str, Any]]:
    manifest = []
    for path in sorted(workspace.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(workspace)
        if relative.parts[:1] in {(".git",), (".tacoagent",)}:
            continue
        try:
            data = path.read_bytes()
            stat = path.stat()
        except OSError:
            continue
        manifest.append(
            {
                "path": relative.as_posix(),
                "size": stat.st_size,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    return manifest


def _git(args: list[str], *, git_dir: Path, workspace: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", f"--git-dir={git_dir}", f"--work-tree={workspace}", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def snapshot_workspace_git(workspace: Path, root: Path) -> str | None:
    """Commit a workspace snapshot to an isolated checkpoint Git directory."""
    git_dir = root / "workspace.git"
    if not git_dir.exists():
        try:
            initialized = subprocess.run(
                ["git", "init", "--bare", str(git_dir)],
                capture_output=True,
                text=True,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if initialized.returncode != 0:
            return None
        exclude = git_dir / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        exclude.write_text(".git/\n.tacoagent/\n", encoding="utf-8")
    try:
        if _git(["add", "-A", "."], git_dir=git_dir, workspace=workspace).returncode != 0:
            return None
        changed = _git(["diff", "--cached", "--quiet"], git_dir=git_dir, workspace=workspace)
        head = _git(["rev-parse", "HEAD"], git_dir=git_dir, workspace=workspace)
    except (OSError, subprocess.SubprocessError):
        return None
    if changed.returncode == 0 and head.returncode == 0:
        return head.stdout.strip()
    try:
        commit = _git(
            [
                "-c", "user.name=TacoAgent Checkpoint",
                "-c", "user.email=checkpoint@tacoagent.local",
                "commit", "-m", f"checkpoint {_now()}",
            ],
            git_dir=git_dir,
            workspace=workspace,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if commit.returncode != 0:
        return None
    try:
        result = _git(["rev-parse", "HEAD"], git_dir=git_dir, workspace=workspace)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def restore_workspace_git(workspace: Path, root: Path, commit: str) -> bool:
    """Legacy snapshots lack write provenance; never force-checkout user files.

    Use FileJournal.rollback(change_id) for attributable, version-checked undo.
    State resume can still report workspace_restored=False to its caller.
    """
    return False


def _add_messages_reducer(current: Any, value: Any) -> Any:
    return add_messages(current if current is not None else [], value or [])


# Field-level merge semantics shared by the live checkpoint accumulator and
# run-log replay. Any field not listed replaces the previous value; reducer-
# backed fields (currently only ``messages``) must be declared here so both
# paths stay identical as the state grows.
REDUCERS: dict[str, Callable[[Any, Any], Any]] = {
    "messages": _add_messages_reducer,
}


def apply_update(
    state: dict[str, Any], update: dict[str, Any]
) -> dict[str, Any]:
    """Apply a LangGraph node update to a state using the reducer registry."""
    merged = dict(state)
    for key, value in update.items():
        reducer = REDUCERS.get(key)
        merged[key] = reducer(merged.get(key), value) if reducer else value
    return merged


def merge_checkpoint_update(
    state: dict[str, Any], update: dict[str, Any]
) -> dict[str, Any]:
    """Backward-compatible name for :func:`apply_update`."""
    return apply_update(state, update)


def rebuild_state_from_run_log(
    log: Any,
    base_state: dict[str, Any] | None = None,
    *,
    since_seq: int = 0,
    until_seq: int | None = None,
    include_run_start: bool = False,
) -> dict[str, Any]:
    """Replay graph updates from the append-only log onto a base state.

    The checkpoint snapshot is a cache: events recorded after it was written
    are replayed here so a crash between the last checkpoint and now cannot
    silently lose state. With ``include_run_start`` the log alone is enough to
    rebuild the run (used when no snapshot survives). ``until_seq`` caps the
    replay at a rewind/fork boundary.
    """
    state = dict(base_state or {})
    for record in log.iter_events(until_seq=until_seq):
        seq = int(record.get("seq", 0) or 0)
        if seq <= since_seq:
            continue
        event_type = str(record.get("type") or "")
        kind = str(record.get("kind") or "")
        data = record.get("data") if isinstance(record.get("data"), dict) else record
        if event_type == "turn/start" or kind == "run_start":
            inputs = data.get("inputs")
            if include_run_start and isinstance(inputs, dict):
                state = decode_state(inputs)
            continue
        if event_type != "state/update" and kind != "graph_update":
            continue
        update = data.get("update")
        if isinstance(update, dict):
            # record_graph_update stores ``{node: node_update}``; apply the
            # node payload the same way the live checkpoint accumulator does.
            for node_update in update.values():
                if isinstance(node_update, dict):
                    state = apply_update(
                        state, decode_update(node_update)
                    )
    return state


def _replay_resume_state(
    workspace: Path, payload: dict[str, Any], inputs: dict[str, Any]
) -> dict[str, Any]:
    """Apply log events newer than the snapshot referenced by ``payload``."""
    trace_id = str(payload.get("trace_id") or "")
    if not trace_id:
        return inputs
    log = get_run_log(trace_dir(workspace, trace_id), trace_id)
    if not log.exists():
        return inputs
    has_snapshot = bool(payload.get("resume_state"))
    base_seq = payload.get("base_seq")
    if has_snapshot:
        # Older checkpoints have no sequence marker; replaying everything
        # would duplicate messages already folded into the snapshot.
        if base_seq is None:
            return inputs
        return rebuild_state_from_run_log(log, inputs, since_seq=int(base_seq))
    return rebuild_state_from_run_log(log, None, since_seq=-1, include_run_start=True)


def resume_command(workspace: Path) -> str:
    return f"tacoagent --resume {shlex.quote(str(workspace.resolve()))}"


def build_recovery_markdown(payload: dict[str, Any]) -> str:
    files = payload.get("workspace_manifest", [])
    file_lines = "\n".join(f"- `{item.get('path', '')}`" for item in files) or "- None"
    return (
        "# TacoAgent Recovery\n\n"
        f"- Task: {payload.get('task', '')}\n"
        f"- Status: {payload.get('status', '')}\n"
        f"- Latest node: {payload.get('latest_node') or 'unknown'}\n"
        f"- Git commit: {payload.get('git_commit') or 'unavailable'}\n"
        f"- Saved at: {payload.get('saved_at', '')}\n\n"
        "## Workspace files\n\n"
        f"{file_lines}\n\n"
        "## Resume command\n\n"
        f"```bash\n{payload.get('resume_command', '')}\n```\n"
    )


class CheckpointManager:
    def __init__(self, runtime, task: str = ""):
        self.runtime = runtime
        self.workspace = runtime.workspace
        self.mode = normalize_checkpoint_mode(runtime.checkpoint_mode)
        self.task = task
        self.root = self.workspace / ".tacoagent" / "checkpoints"
        # Cached so intermediate (state-only) saves never have to re-parse the
        # full checkpoint file just to reuse its manifest and git commit.
        self._manifest_cache: list[dict[str, Any]] | None = None
        self._commit_cache: str | None = None

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def save(
        self,
        state: dict[str, Any],
        *,
        status: str = "running",
        latest_node: str | None = None,
        event: Any = None,
        snapshot_workspace: bool = True,
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        self.root.mkdir(parents=True, exist_ok=True)
        serialized = encode_state(state)
        run_log = run_log_for_runtime(self.runtime)
        if self.mode == "strict":
            _write_json_file(self.root / "state.json", serialized, indent=2)
            if event is not None:
                with (self.root / "events.jsonl").open("a", encoding="utf-8") as stream:
                    json.dump(
                        {"timestamp": _now(), "event": encode_value(event, limit=None)},
                        stream,
                        ensure_ascii=False,
                    )
                    stream.write("\n")
        previous: dict[str, Any] = {}
        checkpoint_path = self.root / "checkpoint.json"
        if not snapshot_workspace and self._manifest_cache is None and checkpoint_path.is_file():
            try:
                previous = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                previous = {}
            self._manifest_cache = previous.get("workspace_manifest", [])
            self._commit_cache = previous.get("git_commit")
        manifest = (
            workspace_manifest(self.workspace)
            if snapshot_workspace
            else (self._manifest_cache or [])
        )
        commit = (
            snapshot_workspace_git(self.workspace, self.root)
            if snapshot_workspace
            else self._commit_cache
        )
        self._manifest_cache = manifest
        self._commit_cache = commit
        payload = {
            "version": 1,
            "task": state.get("task") or self.task,
            "status": status,
            "latest_node": latest_node,
            "saved_at": _now(),
            "mode": self.mode,
            "git_commit": commit,
            "workspace_manifest": manifest,
            "resume_command": resume_command(self.workspace),
            "resume_state": serialized,
            # Log position this snapshot was derived from. On resume, events
            # after this sequence are replayed on top of the snapshot.
            "trace_id": str(self.runtime.trace_id or ""),
            "base_seq": run_log.last_seq if run_log is not None else 0,
            "base_event_id": run_log.last_event_id if run_log is not None else None,
        }
        checkpoint_path = self.root / "checkpoint.json"
        _write_json_file(checkpoint_path, payload, indent=2)
        (self.root / "RECOVERY.md").write_text(
            build_recovery_markdown(payload), encoding="utf-8"
        )
        if run_log is not None:
            run_log.sync()
        return {
            "type": "checkpoint_saved",
            "status": status,
            "latest_node": latest_node,
            "path": str(self.root / "checkpoint.json"),
            "git_commit": commit,
            "mode": self.mode,
        }

    @classmethod
    def load_resume_inputs(cls, runtime, task: str | None = None, max_attempts: int = 3):
        manager = cls(runtime, task=task or "")
        checkpoint_path = manager.root / "checkpoint.json"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        commit = str(payload.get("git_commit") or "")
        restored = restore_workspace_git(manager.workspace, manager.root, commit)
        serialized = payload.get("resume_state", {})
        inputs = decode_state(serialized) if isinstance(serialized, dict) else {}
        inputs = _replay_resume_state(manager.workspace, payload, inputs)
        inputs["task"] = task or inputs.get("task") or payload.get("task", "")
        inputs["max_attempts"] = int(inputs.get("max_attempts", max_attempts))
        inputs["attempts"] = int(inputs.get("attempts", 0))
        event = {
            "type": "checkpoint_resumed",
            "path": str(checkpoint_path),
            "git_commit": commit or None,
            "workspace_restored": restored,
            "latest_node": payload.get("latest_node"),
            "status": payload.get("status"),
        }
        return inputs, event
