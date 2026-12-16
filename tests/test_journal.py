import json
import stat
import tempfile
import unittest
from pathlib import Path

from core.agent import TaskRun, TaskStepRecord
from core.journal import (
    write_cycle_execution_note,
    write_cycle_note,
    write_learning_path_doc,
    write_task_report,
)
from memory.paths import LearningPath, LearningStep


class JournalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_writes_private_create_once_note_with_clear_provenance(self) -> None:
        cycle = {
            "cycle_date": "2026-12-16",
            "system_snapshot": json.dumps(
                {
                    "hostname": "test-host",
                    "operating_system": "Linux-test",
                    "architecture": "x86_64",
                    "memory_total_bytes": 1024,
                    "home_disk": {"free_bytes": 2048},
                    "network": {
                        "active_interface_count": 1,
                        "has_default_route": True,
                        "interfaces": [{"name": "wlan0", "state": "up"}],
                    },
                    "installed_applications": {"count": 5},
                }
            ),
            "desktop_report": json.dumps(
                {
                    "indexed": 1,
                    "updated": 0,
                    "unchanged": 10,
                    "skipped": 0,
                    "reviewed_paths": ["/home/test/Desktop/note.md"],
                }
            ),
            "reflection": "Unverified <script>alert('x')</script>",
        }

        first = write_cycle_note(cycle, self.root)
        note_path = Path(first["path"])
        contents = note_path.read_text(encoding="utf-8")
        file_mode = stat.S_IMODE(note_path.stat().st_mode)

        second = write_cycle_note(
            {**cycle, "reflection": "replacement must not overwrite"},
            self.root,
        )

        self.assertTrue(first["created"])
        self.assertFalse(second["created"])
        self.assertEqual(file_mode, 0o600)
        self.assertIn("test-host", contents)
        self.assertIn("/home/test/Desktop/note.md", contents)
        self.assertIn("Model reflection: UNVERIFIED", contents)
        self.assertIn("&lt;script&gt;", contents)
        self.assertNotIn("replacement must not overwrite", contents)

    def test_writes_task_path_and_cycle_execution_docs(self) -> None:
        task_run = TaskRun(
            id=7,
            goal="Inspect local workspace",
            status="completed",
            summary="Inspected files cleanly.",
            steps=(
                TaskStepRecord(
                    step_index=1,
                    tool_name="list_dir",
                    arguments={"path": "."},
                    result={"ok": True, "entries": []},
                    success=True,
                    assistant_note="Checking directory",
                ),
            ),
            started_at="2026-12-16T00:00:00+00:00",
            completed_at="2026-12-16T00:01:00+00:00",
        )
        task_doc = write_task_report(
            task_run,
            self.root,
            self_score={"score": 90, "passed": True, "concept": "Dir layout", "evidence": "Listed", "assessment": "Good"},
        )
        self.assertIn("Inspect local workspace", Path(task_doc["path"]).read_text(encoding="utf-8"))

        path_obj = LearningPath(
            id=2,
            title="Local Mastery",
            goal="Learn tooling",
            rationale="Improve autonomy",
            status="active",
            priority=2,
            steps=(
                LearningStep(
                    id=1,
                    path_id=2,
                    step_order=1,
                    title="Step One",
                    objective="List dir",
                    task_prompt="List files",
                    status="completed",
                    attempts=1,
                    self_score=90,
                    self_assessment="Solid",
                    evidence="Listed",
                    learned_concept="Dir layout",
                    completed_at="2026-12-16T00:01:00+00:00",
                ),
            ),
            created_at="2026-12-16T00:00:00+00:00",
            completed_at=None,
        )
        path_doc = write_learning_path_doc(path_obj, self.root)
        self.assertIn("Local Mastery", Path(path_doc["path"]).read_text(encoding="utf-8"))

        cycle_doc = write_cycle_execution_note(
            {"cycle_id": "20261216T040000Z", "date": "2026-12-16", "status": "completed", "vitality": 95, "condition": "HEALTHY"},
            self.root,
        )
        self.assertIn("95/100 (HEALTHY)", Path(cycle_doc["path"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()