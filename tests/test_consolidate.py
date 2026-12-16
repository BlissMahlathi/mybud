import json
import tempfile
import unittest
from pathlib import Path

from brain.ollama import OllamaResponse
from core.agent import run_task
from core.survival import initialize
from core.tools import build_default_registry
from memory.consolidate import consolidate_memory, repair_executable_skill
from memory.executable_skills import list_executable_skills, save_executable_skill
from memory.knowledge import search_knowledge


class ConsolidationAndRepairTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_path = self.root / "myBud.db"
        self.skills_dir = self.root / "skills_bin"
        initialize(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_repair_executable_skill_fixes_broken_skill(self) -> None:
        broken = save_executable_skill(
            name="adder",
            description="Add two numbers",
            code="def bad(:\n",
            skills_dir=self.skills_dir,
            db_path=self.db_path,
        )
        self.assertFalse(broken.verified)

        class FixClient:
            def chat(self, messages, tools=None, format_json=False, max_predict=1024):
                return OllamaResponse(
                    content=json.dumps(
                        {
                            "code": (
                                "import json, sys\n"
                                "args = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}\n"
                                "print(json.dumps({'sum': int(args.get('a', 0)) + int(args.get('b', 0))}))\n"
                            ),
                            "test_code": (
                                "import json, subprocess, sys\n"
                                "out = subprocess.check_output([sys.executable, 'adder.py', json.dumps({'a': 2, 'b': 3})], text=True)\n"
                                "assert json.loads(out)['sum'] == 5\n"
                            ),
                            "notes": "Fixed syntax and JSON handling.",
                        }
                    )
                )

        res = repair_executable_skill(
            "adder",
            client=FixClient(),
            db_path=self.db_path,
            skills_dir=self.skills_dir,
        )
        self.assertTrue(res["verified"])
        self.assertEqual(len(list_executable_skills(self.db_path, verified_only=True)), 1)

    def test_consolidate_memory_distills_completed_tasks(self) -> None:
        class TaskClient:
            def chat(self, messages, tools=None, format_json=False, max_predict=1024):
                system_msg = messages[0]["content"]
                if "Distill these completed task logs" in system_msg:
                    return OllamaResponse(
                        content=json.dumps(
                            {
                                "summary": "Distilled local inspection tasks.",
                                "lessons": [
                                    {
                                        "concept": "Consolidated workspace habit",
                                        "evidence": "Verified multiple tasks cleanly.",
                                    }
                                ],
                            }
                        )
                    )
                return OllamaResponse(content="Completed task.")

        client = TaskClient()
        reg = build_default_registry(db_path=self.db_path, default_cwd=self.root, skills_dir=self.skills_dir)
        for idx in range(2):
            run_task(f"Task {idx}", client=client, registry=reg, db_path=self.db_path)

        result = consolidate_memory(
            db_path=self.db_path,
            client=client,
            min_tasks=2,
            skills_dir=self.skills_dir,
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["concepts_added"], 1)
        hits = search_knowledge("Consolidated workspace habit", db_path=self.db_path)
        self.assertEqual(len(hits), 1)


if __name__ == "__main__":
    unittest.main()
