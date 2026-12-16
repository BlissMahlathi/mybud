import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from brain.ollama import OllamaResponse
from core.agent import TaskRun, TaskStepRecord
from core.survival import evaluate, initialize, status
from memory.paths import (
    get_learning_path,
    get_next_pending_step,
    list_learning_paths,
    plan_learning_path,
    self_score_step,
)


class ScriptedJsonClient:
    def __init__(self, payloads: list[dict]) -> None:
        self.payloads = list(payloads)
        self.calls = 0

    def chat(self, messages, tools=None, format_json=False, max_predict=1024) -> OllamaResponse:
        payload = self.payloads[self.calls]
        self.calls += 1
        return OllamaResponse(content=json.dumps(payload))


class LearningPathsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "myBud.db"
        self.start = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
        initialize(self.db_path, today=self.start.date(), now=self.start)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_plan_and_self_score_completes_path_and_rewards_vitality(self) -> None:
        planner = ScriptedJsonClient(
            [
                {
                    "title": "Systemd introspection",
                    "goal": "Understand local user services",
                    "rationale": "Know how myBud timer runs",
                    "priority": 2,
                    "steps": [
                        {
                            "title": "Inspect timer",
                            "objective": "Verify systemd timer syntax",
                            "task_prompt": "Inspect deploy/systemd/mybud-cycle.timer",
                        }
                    ],
                }
            ]
        )
        path = plan_learning_path(client=planner, db_path=self.db_path)
        self.assertEqual(path.title, "Systemd introspection")
        self.assertEqual(len(path.steps), 1)

        # Lose 12 vitality first so we can verify self-scored learning boosts it back
        t1 = self.start + timedelta(hours=8)
        evaluate(self.db_path, now=t1)
        self.assertEqual(status(self.db_path)[0]["vitality"], 88)

        active_path, step = get_next_pending_step(self.db_path)
        self.assertEqual(active_path.id, path.id)

        fake_run = TaskRun(
            id=1,
            goal=step.task_prompt,
            status="completed",
            summary="Verified timer runs every 3h.",
            steps=(
                TaskStepRecord(
                    step_index=1,
                    tool_name="read_file",
                    arguments={"path": "deploy/systemd/mybud-cycle.timer"},
                    result={"ok": True, "content": "OnUnitActiveSec=3h"},
                    success=True,
                    assistant_note="Read timer file",
                ),
            ),
            started_at=t1.isoformat(),
            completed_at=t1.isoformat(),
            path_id=path.id,
            step_id=step.id,
        )
        scorer = ScriptedJsonClient(
            [
                {
                    "score": 88,
                    "passed": True,
                    "concept": "Systemd timer cadence",
                    "evidence": "Read deploy/systemd/mybud-cycle.timer showing OnUnitActiveSec=3h.",
                    "assessment": "Direct file read verified timer interval.",
                }
            ]
        )
        verdict = self_score_step(scorer, step, fake_run, db_path=self.db_path, now=t1)

        self.assertTrue(verdict["passed"])
        self.assertTrue(verdict["learning_recorded"])
        self.assertEqual(status(self.db_path)[0]["vitality"], 94)

        updated_path = get_learning_path(path.id, self.db_path)
        self.assertEqual(updated_path.status, "completed")
        self.assertEqual(updated_path.steps[0].status, "completed")
        self.assertEqual(updated_path.steps[0].self_score, 88)
        self.assertIsNone(get_next_pending_step(self.db_path))

    def test_failed_self_score_retries_once_then_marks_failed(self) -> None:
        planner = ScriptedJsonClient(
            [
                {
                    "title": "Failing path",
                    "goal": "Test failure handling",
                    "rationale": "Ensure failing tasks do not reward vitality",
                    "steps": [
                        {
                            "title": "Broken step",
                            "objective": "Run missing command",
                            "task_prompt": "Run broken command",
                        }
                    ],
                }
            ]
        )
        path = plan_learning_path(client=planner, db_path=self.db_path)
        fake_run = TaskRun(
            id=1,
            goal="Run broken command",
            status="failed",
            summary="Command failed",
            steps=(),
            started_at=self.start.isoformat(),
            completed_at=self.start.isoformat(),
        )
        scorer = ScriptedJsonClient(
            [
                {"score": 20, "passed": False, "concept": "None", "evidence": "Failed", "assessment": "Retry"},
                {"score": 15, "passed": False, "concept": "None", "evidence": "Failed", "assessment": "Aborted"},
            ]
        )

        _, step1 = get_next_pending_step(self.db_path)
        first = self_score_step(scorer, step1, fake_run, db_path=self.db_path, now=self.start)
        self.assertFalse(first["passed"])
        self.assertEqual(first["step_status"], "pending")

        _, step2 = get_next_pending_step(self.db_path)
        second = self_score_step(scorer, step2, fake_run, db_path=self.db_path, now=self.start)
        self.assertFalse(second["passed"])
        self.assertEqual(second["step_status"], "failed")
        self.assertEqual(list_learning_paths(self.db_path, status="completed")[0].id, path.id)


if __name__ == "__main__":
    unittest.main()
