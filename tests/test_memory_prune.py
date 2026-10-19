import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tacoagent.memory import (
    LATEST_TASK_SUMMARY_FILE,
    TASK_MEMORY_FILE,
    TASK_MEMORY_ROOT,
    generate_task_summary,
    get_external_memory,
    load_external_memory_index,
    load_task_summaries,
    prune_task_memories,
    save_task_summary,
    score_task_memories,
)


class MemoryPruneTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mem0_patch = patch(
            "tacoagent.memory.memory.add_mem0_task_memory",
            return_value={"ok": False, "stored": False, "error": "disabled in unit test"},
        )
        self.mem0_patch.start()
        self.mem0_search_patch = patch(
            "tacoagent.memory.memory.search_mem0_task_memories", return_value=[]
        )
        self.mem0_search_patch.start()
        self.mem0_delete_patch = patch(
            "tacoagent.memory.memory._delete_mem0_entries",
            return_value={"removed": 0, "errors": []},
        )
        self.mem0_delete_patch.start()

    def tearDown(self) -> None:
        self.mem0_delete_patch.stop()
        self.mem0_search_patch.stop()
        self.mem0_patch.stop()

    def _seed(self, directory: str, count: int) -> list[dict]:
        summaries = []
        for i in range(count):
            summary = generate_task_summary(
                f"task {i}",
                [{"type": "tool_call", "name": "file_create", "args": {"file_path": f"{i}.py"}}],
                final_answer=f"done {i}",
            )
            summaries.append(save_task_summary(directory, summary))
        return summaries

    def test_no_selector_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = prune_task_memories(directory)
        self.assertFalse(report["ok"])
        self.assertIn("selector", report["error"])

    def test_dry_run_shows_what_would_delete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._seed(directory, 10)
            report = prune_task_memories(directory, keep_latest=4, dry_run=True)
        self.assertTrue(report["ok"])
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["kept"], 6)
        self.assertEqual(len(report["deleted_ids"]), 4)

    def test_keep_latest_respects_min_retained(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._seed(directory, 8)
            report = prune_task_memories(directory, keep_latest=2, dry_run=True)
        self.assertEqual(report["kept"], 6)
        self.assertEqual(len(report["deleted_ids"]), 2)

    def test_before_selector_filters_by_time(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summaries = self._seed(directory, 8)
            old_time = summaries[2]["created_at"]
            report = prune_task_memories(directory, before=old_time, dry_run=False)
        self.assertTrue(report["ok"])
        # Strictly-before cutoff: records 0 and 1 are older than summaries[2].
        self.assertEqual(report["removed"]["jsonl"], 2)

    def test_explicit_memory_ids_bypass_retention(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summaries = self._seed(directory, 5)
            target_id = summaries[4]["memory_id"]
            report = prune_task_memories(
                directory, memory_ids=[target_id], dry_run=False
            )
        self.assertEqual(report["removed"]["jsonl"], 1)
        self.assertEqual(report["kept"], 4)
        ids = {s["memory_id"] for s in load_task_summaries(directory, limit=10)}
        self.assertNotIn(target_id, ids)

    def test_prune_removes_from_external_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summaries = self._seed(directory, 8)
            victim = summaries[0]["memory_id"]
            before = prune_task_memories(directory, memory_ids=[victim], dry_run=False)
            self.assertEqual(before["removed"]["sqlite"], 1)
            detail = get_external_memory(directory, victim)
            self.assertFalse(detail["ok"])

    def test_prune_rewrites_jsonl_and_latest_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._seed(directory, 8)
            root = Path(directory) / TASK_MEMORY_ROOT
            jsonl = root / TASK_MEMORY_FILE
            original_lines = jsonl.read_text(encoding="utf-8").splitlines()
            report = prune_task_memories(directory, keep_latest=6, dry_run=False)
            remaining = jsonl.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(remaining), report["kept"])
            self.assertEqual(len(remaining), len(original_lines) - 2)
            latest = root / LATEST_TASK_SUMMARY_FILE
            self.assertTrue(latest.is_file())
            self.assertIn("task 7", latest.read_text(encoding="utf-8"))

    def test_prune_latest_snapshot_removed_when_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summary = generate_task_summary("single", [], final_answer="ok")
            save_task_summary(directory, summary)
            root = Path(directory) / TASK_MEMORY_ROOT
            latest = root / LATEST_TASK_SUMMARY_FILE
            report = prune_task_memories(
                directory, memory_ids=[summary["memory_id"]], dry_run=False
            )
            self.assertEqual(report["kept"], 0)
            self.assertFalse(latest.is_file())

    def test_missing_explicit_ids_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._seed(directory, 4)
            report = prune_task_memories(
                directory, memory_ids=["memory-missing"], dry_run=True
            )
        self.assertEqual(report["missing_ids"], ["memory-missing"])
        self.assertEqual(report["deleted_ids"], [])

    def test_invalid_before_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            prune_task_memories(".", before="not-a-date")

    def test_prune_keeps_prompt_window_intact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self._seed(directory, 8)
            prune_task_memories(directory, keep_latest=4, dry_run=False)
            remaining = load_task_summaries(directory, limit=10)
            self.assertEqual(len(remaining), 6)

    def test_multiple_selectors_can_combine(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summaries = self._seed(directory, 8)
            old_time = summaries[4]["created_at"]
            report = prune_task_memories(
                directory, keep_latest=2, before=old_time, dry_run=True
            )
        self.assertTrue(report["ok"])
        # keep_latest=2 protects the newest 6; before=summary[4] also hits the
        # oldest 2 that keep_latest already selected. Result = 2 deletions.
        self.assertEqual(len(report["deleted_ids"]), 2)


class MemoryScoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mem0_patch = patch(
            "tacoagent.memory.memory.add_mem0_task_memory",
            return_value={"ok": False, "stored": False, "error": "disabled in unit test"},
        )
        self.mem0_patch.start()
        self.mem0_search_patch = patch(
            "tacoagent.memory.memory.search_mem0_task_memories", return_value=[]
        )
        self.mem0_search_patch.start()
        self.mem0_delete_patch = patch(
            "tacoagent.memory.memory._delete_mem0_entries",
            return_value={"removed": 0, "errors": []},
        )
        self.mem0_delete_patch.start()

    def tearDown(self) -> None:
        self.mem0_delete_patch.stop()
        self.mem0_search_patch.stop()
        self.mem0_patch.stop()

    def _save(self, directory: str, task: str, *, passed=None, error: str = "",
              files: list[str] | None = None, created_at: str | None = None) -> dict:
        events: list[dict] = [
            {"type": "tool_call", "name": "file_edit", "args": {"file_path": path}}
            for path in (files or [])
        ]
        if passed is not None:
            events.append({"type": "verifier_result", "passed": passed, "last_error": error, "checks": []})
        summary = generate_task_summary(task, events, final_answer=f"result of {task}")
        if created_at:
            summary["created_at"] = created_at
        return save_task_summary(directory, summary)

    def test_empty_workspace_scores_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(score_task_memories(directory), [])

    def test_passed_memory_with_live_files_outranks_failed_stale_one(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "real.py").write_text("x = 1\n", encoding="utf-8")
            good = self._save(directory, "fix parser", passed=True, files=["real.py"])
            bad = self._save(
                directory, "abandoned experiment", passed=False,
                files=["gone.py"], created_at="2020-01-01T00:00:00+00:00",
            )
            scored = {item["memory_id"]: item for item in score_task_memories(directory)}
        self.assertGreater(scored[good["memory_id"]]["score"], scored[bad["memory_id"]]["score"])
        self.assertEqual(scored[good["memory_id"]]["dimensions"]["outcome"], 1.0)
        self.assertEqual(scored[good["memory_id"]]["dimensions"]["file_relevance"], 1.0)
        self.assertEqual(scored[bad["memory_id"]]["dimensions"]["file_relevance"], 0.0)
        self.assertLess(scored[bad["memory_id"]]["dimensions"]["recency"], 0.01)

    def test_failed_with_error_scores_as_lesson_not_noise(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            lesson = self._save(directory, "lesson task", passed=False, error="assertion failed")
            noise = self._save(directory, "noise task", passed=False)
            scored = {item["memory_id"]: item for item in score_task_memories(directory)}
        self.assertEqual(scored[lesson["memory_id"]]["dimensions"]["outcome"], 0.7)
        self.assertEqual(scored[noise["memory_id"]]["dimensions"]["outcome"], 0.3)

    def test_duplicate_tasks_keep_best_representative(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = self._save(directory, "same task", passed=False)
            second = self._save(directory, "same task", passed=True)
            scored = {item["memory_id"]: item for item in score_task_memories(directory)}
        self.assertEqual(scored[second["memory_id"]]["dimensions"]["uniqueness"], 1.0)
        self.assertEqual(scored[first["memory_id"]]["dimensions"]["uniqueness"], 0.3)

    def test_recall_counts_activate_reserved_dimension(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            saved = self._save(directory, "recalled task", passed=True)
            baseline = score_task_memories(directory)[0]
            boosted = score_task_memories(
                directory, recall_counts={saved["memory_id"]: 10}
            )[0]
        self.assertEqual(baseline["dimensions"]["recall"], 0.0)
        self.assertEqual(boosted["dimensions"]["recall"], 1.0)
        self.assertGreater(boosted["score"], baseline["score"])

    def test_min_value_selector_prunes_low_scores_with_window_protection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for i in range(8):
                self._save(
                    directory, f"stale failure {i}", passed=False,
                    files=[f"missing_{i}.py"], created_at="2020-01-01T00:00:00+00:00",
                )
            report = prune_task_memories(directory, min_value=0.9, dry_run=False)
            remaining = load_task_summaries(directory, limit=50)
        self.assertTrue(report["ok"])
        # All 8 are low-value, but the newest 6 are protected.
        self.assertEqual(len(report["deleted_ids"]), 2)
        self.assertEqual(len(remaining), 6)

    def test_min_value_keeps_high_scores(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "real.py").write_text("x = 1\n", encoding="utf-8")
            for i in range(8):
                self._save(directory, f"valuable {i}", passed=True, files=["real.py"])
            report = prune_task_memories(directory, min_value=0.3, dry_run=True)
        self.assertEqual(report["deleted_ids"], [])


if __name__ == "__main__":
    unittest.main()
