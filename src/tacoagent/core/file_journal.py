"""Durable, conservative undo for attributable file-tool writes.

All participating writers share a process lock. External writers are checked
again after capturing the destination; installation never overwrites a path.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from uuid import UUID, uuid4

from tacoagent.core.session_space import workspace_lease
from tacoagent.core.workspace import WorkspaceSandbox

_ATOMIC_RETRY_ATTEMPTS = 6
_ATOMIC_RETRY_BACKOFF_SECONDS = 0.05
_ATOMIC_RETRY_BACKOFF_CAP_SECONDS = 0.8


def _retry_permission_error(action: Callable[[], None]) -> None:
    """Run one atomic file move again while a scanner briefly holds a handle.

    Windows reports ``PermissionError`` (sharing violation) when antivirus or
    the search indexer still has the just-written file open. The move is a
    single syscall, so a retry cannot duplicate work.
    """
    delay = _ATOMIC_RETRY_BACKOFF_SECONDS
    for attempt in range(_ATOMIC_RETRY_ATTEMPTS):
        try:
            action()
            return
        except PermissionError:
            if attempt == _ATOMIC_RETRY_ATTEMPTS - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 2, _ATOMIC_RETRY_BACKOFF_CAP_SECONDS)


class FileConflictError(RuntimeError):
    pass


def version(path: Path):
    try:
        before = path.lstat()
    except FileNotFoundError:
        return None, None
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise FileConflictError("Only ordinary files without hard links are supported")
    data = path.read_bytes()
    after = path.lstat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise FileConflictError("File changed while reading")
    return data, {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data),
                  "mtime_ns": after.st_mtime_ns, "inode": after.st_ino,
                  "mode": stat.S_IMODE(after.st_mode)}


class FileJournal:
    def __init__(self, workspace):
        self.sandbox = workspace if isinstance(workspace, WorkspaceSandbox) else WorkspaceSandbox(workspace)
        self.root = self.sandbox.root / ".tacoagent" / "undo"
        self._no_links(self.root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _no_links(self, path):
        current = self.sandbox.root
        for part in path.relative_to(current).parts:
            current /= part
            if current.is_symlink() or getattr(current, "is_junction", lambda: False)():
                raise FileConflictError("Linked paths cannot be journaled or restored")

    def path(self, relative):
        requested = Path(relative)
        if requested.is_absolute() or ".." in requested.parts or not requested.parts:
            raise ValueError("Expected a workspace-relative file path")
        if requested.parts[0].casefold() in {".git", ".tacoagent"}:
            raise ValueError("Internal metadata cannot be edited through file tools")
        path = self.sandbox.root / requested
        self._no_links(path)
        self.sandbox.resolve(relative)
        return path

    def _save(self, record):
        target = self.root / (record["id"] + ".json")
        fd, temporary = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(record, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            _retry_permission_error(lambda: os.replace(temporary, target))
        finally:
            try:
                Path(temporary).unlink(missing_ok=True)
            except OSError:
                # A scanner may still hold the temp file; never mask the real
                # failure (or the successful replace) with this cleanup.
                pass

    def _install(self, path, data, mode):
        """Exclusively create ``path`` and never replace a concurrent writer.

        Publication uses ``O_EXCL`` instead of linking a temporary name. A
        linked temporary can be relocated by an external cleaner before it is
        unlinked, which leaves the destination with ``st_nlink == 2`` forever;
        every later edit then fails the ``version`` hard-link check.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self._no_links(path)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        try:
            fd = os.open(path, flags, 0o600)
        except FileExistsError:
            raise FileConflictError("File was created concurrently") from None
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if mode is not None:
                os.chmod(path, mode)
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    def _exchange(self, relative, expected, data, mode, record):
        path = self.path(relative)
        if version(path)[1] != expected:
            raise FileConflictError("Current file version differs from the recorded version")
        captured = self.root / (record["id"] + "." + str(uuid4()) + ".captured")
        if expected is not None:
            record.setdefault("captured_paths", []).append(captured.name)
            self._save(record)
        moved = False
        try:
            if expected is not None:
                _retry_permission_error(lambda: os.rename(path, captured))
                moved = True
                if version(captured)[1] != expected:
                    raise FileConflictError("File changed during the operation")
            if data is not None:
                self._install(path, data, mode)
            elif path.exists() or path.is_symlink():
                raise FileConflictError("File was recreated during deletion")
        except BaseException:
            if moved:
                try:
                    self._install(path, captured.read_bytes(), mode)
                except (OSError, FileConflictError):
                    # Keep the displaced content when a concurrent writer owns path.
                    pass
            raise
        # Retain the displaced inode: an external editor may still have an open
        # handle to it. Never discard those late writes; manual recovery can
        # inspect captured_paths even after a successful operation.
        actual, result = version(path)
        if actual != data:
            raise FileConflictError("File changed after publication; operation is uncertain")
        return result

    def change(self, relative, before, after, *, expected_version=None):
        with workspace_lease(self.root):
            path = self.path(relative)
            current, token = version(path)
            if current != before or (expected_version is not None and token != expected_version):
                raise FileConflictError("File changed since it was read; read it again")
            record = {"id": str(uuid4()), "path": path.relative_to(self.sandbox.root).as_posix(),
                      "status": "prepared", "before": None if before is None else base64.b64encode(before).decode(),
                      "before_version": token, "after_version": None,
                      "operation": "create" if before is None else "delete" if after is None else "edit"}
            self._save(record)  # Durable before image precedes disk mutation.
            try:
                record["after_version"] = self._exchange(relative, token, after,
                    token["mode"] if token else None, record)
            except BaseException:
                record["status"] = "uncertain"
                self._save(record)
                raise
            record["status"] = "applied"
            self._save(record)
            return record["id"]

    def entries(self):
        self._no_links(self.root)
        records = []
        for path in sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime_ns):
            self._no_links(path)
            records.append(json.loads(path.read_text(encoding="utf-8")))
        return records

    def rollback(self, change_id):
        change_id = str(UUID(change_id))
        with workspace_lease(self.root):
            entry = self.root / (change_id + ".json")
            self._no_links(entry)
            record = json.loads(entry.read_text(encoding="utf-8"))
            if record["id"] != change_id:
                raise ValueError("Journal identity mismatch")
            if record["status"] == "rolled_back":
                return {"ok": True, "id": change_id, "status": "already_rolled_back"}
            if record["status"] != "applied":
                return {"ok": False, "id": change_id, "status": "conflict", "error": "Incomplete operation requires manual recovery"}
            before = None if record["before"] is None else base64.b64decode(record["before"], validate=True)
            token = record["before_version"]
            if before is not None and hashlib.sha256(before).hexdigest() != token["sha256"]:
                raise ValueError("Before image checksum mismatch")
            try:
                restored_token = self._exchange(record["path"], record["after_version"], before,
                                               token["mode"] if token else None, record)
            except (OSError, ValueError, FileConflictError) as exc:
                return {"ok": False, "id": change_id, "path": record["path"], "status": "conflict", "error": str(exc)}
            record["status"] = "rolled_back"
            self._save(record)
            # Permit reverse-order undo of an uninterrupted chain of agent edits.
            # Equality includes the original inode and timestamp, not just bytes.
            if token is not None:
                for prior in self.entries():
                    if (prior["status"] == "applied" and prior["path"] == record["path"]
                            and prior["after_version"] == token):
                        prior["after_version"] = restored_token
                        self._save(prior)
            return {"ok": True, "id": change_id, "path": record["path"], "status": "rolled_back"}
