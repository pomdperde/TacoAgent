"""Change-footprint overlap detection tests.

Each test creates a tiny source project, spins up two sibling sessions via
``SessionSpace.create()`` (which also emits a baseline manifest), then drives
``FileJournal.change()`` on each side and checks the resulting overlap
classification through the pure-read helpers in ``core.change_footprint``.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from tacoagent.core.change_footprint import (
    compare_footprints,
    extract_footprint,
    summarize_conflicts,
)
from tacoagent.core.file_journal import FileJournal
from tacoagent.core.session_space import SessionSpace


@pytest.fixture
def workdir():
    """Short, disposable project root for one test.

    pytest's ``tmp_path`` sits under ``%TEMP%\\pytest-of-<user>``; on Windows
    that prefix can be long enough that the nested
    ``.tacoagent/sessions/<id>/workspace/.tacoagent/undo`` journal paths exceed
    MAX_PATH. The rest of the suite already uses short ``TemporaryDirectory``
    roots, so follow the same convention here.
    """
    with tempfile.TemporaryDirectory(
        prefix="taco-fp-", ignore_cleanup_errors=True
    ) as directory:
        yield Path(directory)


def _make_source_project(workdir: Path) -> Path:
    project = workdir / "project"
    project.mkdir()
    (project / "alpha.py").write_text("x = 1\n", encoding="utf-8")
    (project / "beta.py").write_text("y = 2\n", encoding="utf-8")
    (project / "gamma.py").write_text("z = 3\n", encoding="utf-8")
    return project


def _edit(workspace: Path, path: str, old: bytes, new: bytes) -> str:
    """Perform one edit and return the resulting journal entry id."""
    journal = FileJournal(workspace)
    raw = (workspace / path).read_bytes()
    updated = raw.replace(old, new, 1)
    return journal.change(path, raw, updated)


# ---------------------------------------------------------------------------
# SessionSpace.create() baseline manifest capture
# ---------------------------------------------------------------------------


def test_baseline_manifest_written_on_create(workdir):
    project = _make_source_project(workdir)
    _, ws_a = SessionSpace(project, "alice").create()
    baseline = (ws_a / ".tacoagent" / "baseline.json")
    assert baseline.is_file(), "baseline manifest must be written at creation time"
    content = baseline.read_text(encoding="utf-8")
    assert "alpha.py" in content
    assert "beta.py" in content
    assert "gamma.py" in content


def test_baseline_stops_at_dot_tacoagent(workdir):
    project = _make_source_project(workdir)
    _, ws = SessionSpace(project, "alice").create()
    manifest = extract_footprint(ws)
    # A cleanly-created session has no changes yet.
    assert manifest == {}


# ---------------------------------------------------------------------------
# extract_footprint / compare_footprints / summarize_conflicts
# ---------------------------------------------------------------------------


def test_extract_footprint_shows_only_touched_paths(workdir):
    project = _make_source_project(workdir)
    _, ws = SessionSpace(project, "alice").create()
    _edit(ws, "alpha.py", b"x = 1", b"x = 10")
    _edit(ws, "beta.py", b"y = 2", b"y = 20")
    fp = extract_footprint(ws)
    assert set(fp) == {"alpha.py", "beta.py"}
    # gamma.py untouched → not included
    assert "gamma.py" not in fp
    # base sha must equal what was in the source project
    assert fp["alpha.py"]["base"] is not None
    assert fp["alpha.py"]["changed"] is True


def test_compare_footprints_hard_conflict(workdir):
    """Both sessions touch the same path but land different content → hard."""
    project = _make_source_project(workdir)
    _, ws_a = SessionSpace(project, "alice").create()
    _, ws_b = SessionSpace(project, "bob").create()

    _edit(ws_a, "alpha.py", b"x = 1", b"x = 999")
    _edit(ws_b, "alpha.py", b"x = 1", b"x = 42")
    _edit(ws_a, "beta.py", b"y = 2", b"y = 20")  # disjoint with bob
    _edit(ws_b, "gamma.py", b"z = 3", b"z = 30")  # disjoint with alice

    cls = compare_footprints(extract_footprint(ws_a), extract_footprint(ws_b))
    assert cls["alpha.py"] == "hard"
    assert cls["beta.py"] == "a_only"
    assert cls["gamma.py"] == "b_only"
    summary = summarize_conflicts(cls)
    assert summary["has_conflict"] is True
    assert summary["hard_conflicts"] == ["alpha.py"]


def test_compare_footprints_soft_risk_same_change(workdir):
    """Both sessions touch the same path and land the same content → soft."""
    project = _make_source_project(workdir)
    _, ws_a = SessionSpace(project, "alice").create()
    _, ws_b = SessionSpace(project, "bob").create()

    _edit(ws_a, "alpha.py", b"x = 1", b"x = 10")
    _edit(ws_b, "alpha.py", b"x = 1", b"x = 10")  # identical

    cls = compare_footprints(extract_footprint(ws_a), extract_footprint(ws_b))
    assert cls["alpha.py"] == "soft"
    summary = summarize_conflicts(cls)
    assert summary["has_conflict"] is False
    assert summary["has_soft_risk"] is True
    assert summary["soft_risks"] == ["alpha.py"]


def test_compare_footprints_disjoint_paths(workdir):
    """Completely disjoint path sets → no overlap."""
    project = _make_source_project(workdir)
    _, ws_a = SessionSpace(project, "alice").create()
    _, ws_b = SessionSpace(project, "bob").create()

    _edit(ws_a, "alpha.py", b"x = 1", b"x = 10")
    _edit(ws_b, "beta.py", b"y = 2", b"y = 20")

    cls = compare_footprints(extract_footprint(ws_a), extract_footprint(ws_b))
    assert cls["alpha.py"] == "a_only"
    assert cls["beta.py"] == "b_only"
    summary = summarize_conflicts(cls)
    assert summary["has_conflict"] is False
    assert summary["has_soft_risk"] is False


def test_compare_footprints_delete_vs_edit_is_soft(workdir):
    """One side deletes, the other edits → soft (not hard; both are net-zero
    different but neither side's content dominates)."""
    from tacoagent.core.file_journal import FileJournal

    project = _make_source_project(workdir)
    _, ws_a = SessionSpace(project, "alice").create()
    _, ws_b = SessionSpace(project, "bob").create()

    # A edits alpha.py
    _edit(ws_a, "alpha.py", b"x = 1", b"x = 10")
    # B deletes alpha.py
    journal_b = FileJournal(ws_b)
    journal_b.change("alpha.py", (ws_b / "alpha.py").read_bytes(), None)

    cls = compare_footprints(extract_footprint(ws_a), extract_footprint(ws_b))
    assert cls["alpha.py"] == "soft"
    summary = summarize_conflicts(cls)
    assert summary["has_conflict"] is False
    assert summary["has_soft_risk"] is True


def test_no_journal_entries_is_clean(workdir):
    """A session whose workspace has no journal entries should extract to {}.

    Baseline files were copied by ``SessionSpace.create()`` but none were
    touched, so the footprint should be empty.
    """
    project = _make_source_project(workdir)
    _, ws = SessionSpace(project, "alice").create()
    assert extract_footprint(ws) == {}


def test_rolled_back_entry_excluded_from_footprint(workdir):
    """A rolled-back edit should not contribute a final footprint."""
    from tacoagent.core.file_journal import FileJournal

    project = _make_source_project(workdir)
    _, ws = SessionSpace(project, "alice").create()

    journal = FileJournal(ws)
    raw = (ws / "alpha.py").read_bytes()
    updated = raw.replace(b"x = 1", b"x = 10", 1)
    cid = journal.change("alpha.py", raw, updated)
    # Roll it back immediately.
    journal.rollback(cid)

    # After rollback the session has a journal record whose status is
    # "rolled_back"; ``_read_final_per_path`` deliberately skips those.
    fp = extract_footprint(ws)
    assert "alpha.py" not in fp
