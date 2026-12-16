import json
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from brain.ollama import OllamaError, OllamaResponse, OllamaToolCall
from core.autonomy import get_cycle_status, run_cycle
from core.survival import ExtinctError, evaluate, initialize
from core.tools import build_default_registry
from memory.paths import list_learning_paths
from perception.desktop import observe_desktop
from perception.obsidian import observe_obsidian


class FakeClient:
    def __init__(self) -> None:
        self.calls = 0
        self.documents = []

    def ask(self, prompt: str, documents=()) -> str:
        self.calls += 1
        self.documents = list(documents)
        return "Observed changed notes; conclusions remain unverified."


class UnavailableClient:
    def ask(self, prompt: str, documents=()) -> str:
        raise OllamaError("Ollama is unavailable")


class AutonomousAgentClient:
    def __init__(self, target_file: Path) -> None:
        self.target_file = target_file
        self.chat_calls = 0
        self.ask_calls = 0

    def chat(self, messages, tools=None, format_json=False, max_predict=1024) -> OllamaResponse:
        self.chat_calls += 1
        system_msg = messages[0]["content"]
        if "curriculum architect" in system_msg:
            return OllamaResponse(
                content=json.dumps(
                    {
                        "title": "Workspace Exploration",
                        "goal": "Create and verify local documentation",
                        "rationale": "Build autonomous verification habits",
                        "priority": 1,
                        "steps": [
                            {
                                "title": "Write probe file",
                                "objective": "Create a probe artifact and verify it",
                                "task_prompt": f"Write 'autonomous-ok' to {self.target_file}",
                            }
                        ],
                    }
                )
            )
        if "strict self-evaluator" in system_msg:
            return OllamaResponse(
                content=json.dumps(
                    {
                        "score": 92,
                        "passed": True,
                        "concept": "Autonomous file verification",
                        "evidence": f"Wrote and verified {self.target_file}.",
                        "assessment": "Completed cleanly.",
                    }
                )
            )
        if not any(m["role"] == "tool" for m in messages):
            return OllamaResponse(
                content="Writing probe file.",
                tool_calls=(
                    OllamaToolCall(
                        name="write_file",
                        arguments={"path": str(self.target_file), "content": "autonomous-ok\n"},
                        call_id="call_1",
                    ),
                ),
            )
        return OllamaResponse(content=f"Wrote {self.target_file} successfully.")

    def ask(self, prompt: str, documents=()) -> str:
        self.ask_calls += 1
        return "Cycle completed autonomous step and verified artifact."


class AutonomyCycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.desktop = self.root / "Desktop"
        self.desktop.mkdir()
        self.db_path = self.root / "myBud.db"
        self.journal_root = self.root / "journal"
        self.cycle_day = date(2026, 12, 16)
        for index in range(5):
            (self.desktop / f"note-{index}.md").write_text(
                f"A distinct changed note about concept {index}.",
                encoding="utf-8",
            )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    @patch("core.autonomy.collect_system_snapshot", return_value={"network": {"has_default_route": True}})
    def test_cycle_is_bounded_and_runs_once_per_day(self, _snapshot_mock) -> None:
        observe_desktop(self.desktop, self.db_path)
        client = FakeClient()
        result = run_cycle(
            db_path=self.db_path,
            desktop_root=self.desktop,
            cycle_day=self.cycle_day,
            client=client,
            journal_root=self.journal_root,
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["changed_documents_considered"], 3)
        self.assertEqual(len(client.documents), 3)
        self.assertEqual(client.calls, 1)
        self.assertEqual(get_cycle_status(self.db_path)["reflection_status"], "UNVERIFIED")

        repeated = run_cycle(
            db_path=self.db_path,
            desktop_root=self.desktop,
            cycle_day=self.cycle_day,
            client=client,
            journal_root=self.journal_root,
        )
        self.assertEqual(repeated["status"], "already_completed")
        self.assertEqual(client.calls, 1)

    @patch("core.autonomy.collect_system_snapshot", return_value={"network": {}})
    def test_unavailable_model_does_not_retry_the_same_day(self, _snapshot_mock) -> None:
        result = run_cycle(
            db_path=self.db_path,
            desktop_root=self.desktop,
            cycle_day=self.cycle_day,
            client=UnavailableClient(),
            journal_root=self.journal_root,
        )

        self.assertEqual(result["status"], "model_unavailable")
        self.assertEqual(get_cycle_status(self.db_path)["status"], "model_unavailable")
        repeated = run_cycle(
            db_path=self.db_path,
            desktop_root=self.desktop,
            cycle_day=self.cycle_day,
            client=UnavailableClient(),
            journal_root=self.journal_root,
        )
        self.assertEqual(repeated["status"], "already_completed")

    @patch("core.autonomy.collect_system_snapshot", return_value={"network": {}})
    def test_cycle_refreshes_only_an_explicitly_approved_obsidian_vault(
        self,
        _snapshot_mock,
    ) -> None:
        vault = self.root / "vault"
        vault.mkdir()
        (vault / "topic.md").write_text(
            "A new note about local botany and moss.",
            encoding="utf-8",
        )
        observe_obsidian(vault, self.db_path)
        client = FakeClient()

        result = run_cycle(
            db_path=self.db_path,
            desktop_root=self.desktop,
            cycle_day=self.cycle_day,
            client=client,
            journal_root=self.journal_root,
        )

        self.assertEqual(result["status"], "completed")
        self.assertTrue(any(document.source == "Obsidian" for document in client.documents))

    @patch("core.autonomy.collect_system_snapshot", return_value={"network": {}})
    def test_autonomous_cycle_plans_executes_scores_and_documents(self, _snapshot_mock) -> None:
        start = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
        initialize(self.db_path, today=start.date(), now=start)
        probe_file = self.root / "probe.txt"
        client = AutonomousAgentClient(probe_file)
        registry = build_default_registry(
            db_path=self.db_path,
            default_cwd=self.root,
            backup_root=self.root / "backups",
        )

        result = run_cycle(
            db_path=self.db_path,
            desktop_root=self.desktop,
            now=start + timedelta(hours=8),
            client=client,
            registry=registry,
            journal_root=self.journal_root,
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["reflection_status"], "SELF_VERIFIED")
        self.assertEqual(result["vitality"], 94)  # 100 - 12 (8h decay) + 6 (self-verified learning)
        self.assertEqual(probe_file.read_text(encoding="utf-8"), "autonomous-ok\n")
        self.assertTrue(Path(result["task_report"]["path"]).exists())
        self.assertTrue(Path(result["path_doc"]["path"]).exists())
        self.assertTrue(Path(result["execution_journal"]["path"]).exists())
        self.assertEqual(list_learning_paths(self.db_path, status="completed")[0].title, "Workspace Exploration")

    @patch("core.autonomy.collect_system_snapshot", return_value={"network": {}})
    def test_cycle_locks_out_when_extinct(self, _snapshot_mock) -> None:
        start = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
        initialize(self.db_path, today=start.date(), now=start)
        evaluate(self.db_path, now=start + timedelta(hours=72))
        with self.assertRaises(ExtinctError):
            run_cycle(
                db_path=self.db_path,
                desktop_root=self.desktop,
                now=start + timedelta(hours=73),
                client=FakeClient(),
                journal_root=self.journal_root,
            )


if __name__ == "__main__":
    unittest.main()
