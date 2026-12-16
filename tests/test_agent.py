import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from brain.ollama import OllamaResponse, OllamaToolCall
from core.agent import get_recent_tasks, run_task
from core.survival import ExtinctError, evaluate, initialize
from core.tools import build_default_registry


class ScriptedAgentClient:
    def __init__(self, responses: list[OllamaResponse]) -> None:
        self.responses = list(responses)
        self.calls = 0

    def chat(self, messages, tools=None, format_json=False, max_predict=1024) -> OllamaResponse:
        response = self.responses[self.calls]
        self.calls += 1
        return response


class AgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_path = self.root / "myBud.db"
        self.start = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
        initialize(self.db_path, today=self.start.date(), now=self.start)
        self.registry = build_default_registry(
            db_path=self.db_path,
            default_cwd=self.root,
            backup_root=self.root / "backups",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_run_task_executes_tool_calls_and_records_audit_steps(self) -> None:
        output_file = self.root / "artifact.txt"
        client = ScriptedAgentClient(
            [
                OllamaResponse(
                    content="Writing output file first.",
                    tool_calls=(
                        OllamaToolCall(
                            name="write_file",
                            arguments={"path": str(output_file), "content": "worked!\n"},
                            call_id="c1",
                        ),
                    ),
                ),
                OllamaResponse(
                    content="Verifying via shell.",
                    tool_calls=(
                        OllamaToolCall(
                            name="run_shell",
                            arguments={"command": f"cat {output_file}"},
                            call_id="c2",
                        ),
                    ),
                ),
                OllamaResponse(
                    content="Created artifact.txt and verified its contents.",
                    tool_calls=(),
                ),
            ]
        )

        task_run = run_task(
            goal="Create and verify artifact.txt",
            client=client,
            registry=self.registry,
            db_path=self.db_path,
        )

        self.assertEqual(task_run.status, "completed")
        self.assertEqual(len(task_run.steps), 2)
        self.assertTrue(all(step.success for step in task_run.steps))
        self.assertEqual(output_file.read_text(encoding="utf-8"), "worked!\n")
        self.assertEqual(len(get_recent_tasks(self.db_path)), 1)

    def test_run_task_rejects_when_organism_is_extinct(self) -> None:
        evaluate(self.db_path, now=self.start + timedelta(hours=72))
        client = ScriptedAgentClient([OllamaResponse(content="Should not run")])
        with self.assertRaises(ExtinctError):
            run_task("Do work", client=client, registry=self.registry, db_path=self.db_path)
        self.assertEqual(client.calls, 0)

    def test_run_task_retries_malformed_tool_json_once(self) -> None:
        client = ScriptedAgentClient(
            [
                OllamaResponse(content='{"tool": "run_shell", "arguments": {"command": "echo "bad""}}'),
                OllamaResponse(
                    content="Fixed JSON.",
                    tool_calls=(
                        OllamaToolCall(
                            name="run_shell",
                            arguments={"command": "echo ok"},
                            call_id="c1",
                        ),
                    ),
                ),
                OllamaResponse(content="Ran echo ok successfully."),
            ]
        )
        task_run = run_task("Echo ok", client=client, registry=self.registry, db_path=self.db_path)
        self.assertEqual(task_run.status, "completed")
        self.assertEqual(len(task_run.steps), 1)
        self.assertTrue(task_run.steps[0].success)

    def test_run_task_blocks_duplicate_tool_execution(self) -> None:
        counter_file = self.root / "count.txt"
        client = ScriptedAgentClient(
            [
                OllamaResponse(
                    content="",
                    tool_calls=(
                        OllamaToolCall(
                            name="write_file",
                            arguments={"path": str(counter_file), "content": "a", "append": True},
                            call_id="c1",
                        ),
                    ),
                ),
                OllamaResponse(
                    content="",
                    tool_calls=(
                        OllamaToolCall(
                            name="write_file",
                            arguments={"path": str(counter_file), "content": "a", "append": True},
                            call_id="c2",
                        ),
                    ),
                ),
                OllamaResponse(content="Finished without duplicating."),
            ]
        )
        task_run = run_task("Append once", client=client, registry=self.registry, db_path=self.db_path)
        self.assertEqual(task_run.status, "completed")
        self.assertEqual(counter_file.read_text(encoding="utf-8"), "a")
        self.assertFalse(task_run.steps[1].success)


if __name__ == "__main__":
    unittest.main()
