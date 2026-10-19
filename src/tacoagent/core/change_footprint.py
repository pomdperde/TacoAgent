"""Pure-read change-footprint overlap detection for multi-session coordination.

Design follows three-layer event separation (see project memory):

* hard_conflict  — same path, different final content, confirmed collision
                   → surfaces as a red flag in propose_merge reports
* soft_risk      — same path, same final content (redundant work) OR one
                   side deleted while the other edited → advisory only
* created_only   — new path introduced by one side; harmless on its own but
                   useful for the operator to eyeball during review

Every function here is pure-read: it does not call FileJournal.change, does
not take ``workspace_lease``, and treats journal entries as immutable facts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_baseline(workspace: Path) -> dict[str, str]:
    manifest_path = workspace / ".tacoagent" / "baseline.json"
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return {str(k): str(v) for k, v in data.items()}


def _read_final_per_path(workspace: Path) -> dict[str, dict[str, Any]]:
    """Walk every journal entry and keep the latest applied after_version per path.

    Returns ``{rel_path: {"base": sha|None, "final": sha|None, "status": op}}``
    where ``op`` is one of ``{"create", "edit", "delete", "unknown"}``.
    Entries marked ``uncertain`` or ``rolled_back`` are deliberately skipped:
    uncertain entries did not finish and should not contribute a footprint;
    rolled_back entries reversed an earlier change so their net effect is zero.
    """
    root = workspace / ".tacoagent" / "undo"
    if not root.is_dir():
        return {}
    per_path: dict[str, dict[str, Any]] = {}
    for entry_path in sorted(root.glob("*.json")):
        if entry_path.name.startswith("."):
            continue
        try:
            record = json.loads(entry_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        status = str(record.get("status", ""))
        if status != "applied":
            continue
        rel = str(record.get("path", "")).replace("\\", "/")
        if not rel:
            continue
        after = record.get("after_version") or {}
        after_sha = after.get("sha256")
        # ``delete`` entries carry ``before`` but leave ``after_version`` empty.
        op = str(record.get("operation", "unknown"))
        per_path[rel] = {"base": None, "final": after_sha, "status": op}
    return per_path


def extract_footprint(workspace: str | Path) -> dict[str, dict[str, Any]]:
    """Return a per-path change summary for one session workspace.

    The returned dict keys are workspace-relative POSIX paths; values carry
    the baseline sha (pre-edit snapshot) and the final sha (after all journal
    entries resolved, rolling edits together per path). Paths untouched by
    any journal entry are **not** included — the footprint only describes
    files this session actually changed.
    """
    workspace = Path(workspace).resolve()
    baseline = _load_baseline(workspace)
    final = _read_final_per_path(workspace)
    footprint: dict[str, dict[str, Any]] = {}
    for rel, info in final.items():
        base = baseline.get(rel)
        footprint[rel] = {
            "base": base,
            "final": info["final"],
            "status": info["status"],
            "changed": info["final"] != base,
        }
    return footprint


# ---------------------------------------------------------------------------
# Comparators
# ---------------------------------------------------------------------------


def compare_footprints(
    a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]]
) -> dict[str, str]:
    """Classify pairwise overlap on the same (or comparable) footprints.

    Return map values follow the three-layer separation described in the
    module docstring plus two obvious "one side touched" helpers:

    * ``"hard"``          — confirmed collision, same path, different final sha
    * ``"soft"``          — advisory: identical final content (redundant work)
                            or delete-versus-edit on the same path
    * ``"a_only"``        — path exists only in A
    * ``"b_only"``        — path exists only in B
    * ``"a_created_only"`` / ``"b_created_only"`` — brand-new path introduced
                            by one side that the baseline shared; pure additive
                            changes (path not present in the other footprint)
    """
    paths = set(a) | set(b)
    out: dict[str, str] = {}
    for rel in sorted(paths):
        left, right = a.get(rel), b.get(rel)
        if left is None and right is not None:
            out[rel] = "b_only"
            continue
        if right is None and left is not None:
            out[rel] = "a_only"
            continue
        # Both sides touched the same path.
        a_final, b_final = left["final"], right["final"]
        a_base, b_base = left["base"], right["base"]
        # Same final content → redundant work, not a conflict.
        if a_final == b_final:
            out[rel] = "soft"
            continue
        # Deletion asymmetry: one side removed it, the other modified it.
        if (a_final is None) != (b_final is None):
            out[rel] = "soft"
            continue
        # Both sides landed the path but with different content → hard.
        out[rel] = "hard"
    return out


def summarize_conflicts(classification: dict[str, str]) -> dict[str, Any]:
    """Collapse per-path labels into a report-friendly structure."""
    hard = [p for p, v in classification.items() if v == "hard"]
    soft = [p for p, v in classification.items() if v == "soft"]
    a_only = [p for p, v in classification.items() if v == "a_only"]
    b_only = [p for p, v in classification.items() if v == "b_only"]
    return {
        "hard_conflicts": hard,
        "soft_risks": soft,
        "a_only": a_only,
        "b_only": b_only,
        "has_conflict": bool(hard),
        "has_soft_risk": bool(soft),
    }
