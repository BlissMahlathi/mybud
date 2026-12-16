import tempfile
import unittest
from pathlib import Path

from core.survival import initialize, record_learning
from core.tools import build_default_registry


class ToolRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_path = self.root / "myBud.db"
        self.backups = self.root / "backups"
        initialize(self.db_path)
        self.registry = build_default_registry(
            db_path=self.db_path,
            default_cwd=self.root,
            backup_root=self.backups,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_write_read_edit_and_backup_across_paths(self) -> None:
        external_dir = self.root / "outside_workspace"
        target = external_dir / "script.py"

        write_res = self.registry.execute(
            "write_file",
            {"path": str(target), "content": "x = 1\nprint(x)\n"},
        )
        self.assertTrue(write_res["ok"])
        self.assertTrue(target.exists())

        edit_res = self.registry.execute(
            "edit_file",
            {"path": str(target), "target": "x = 1", "replacement": "x = 42"},
        )
        self.assertTrue(edit_res["ok"])
        self.assertTrue(Path(edit_res["backup_path"]).exists())

        read_res = self.registry.execute("read_file", {"path": str(target)})
        self.assertTrue(read_res["ok"])
        self.assertIn("x = 42", read_res["content"])

    def test_run_shell_and_list_dir(self) -> None:
        shell_res = self.registry.execute(
            "run_shell",
            {"command": "python3 -c \"print('hello-tool')\""},
        )
        self.assertTrue(shell_res["ok"])
        self.assertEqual(shell_res["exit_code"], 0)
        self.assertIn("hello-tool", shell_res["stdout"])

        list_res = self.registry.execute("list_dir", {"path": str(self.root)})
        self.assertTrue(list_res["ok"])
        self.assertTrue(any(item["name"] == "myBud.db" for item in list_res["entries"]))

    def test_search_memory_and_create_skill_candidate(self) -> None:
        record_learning(
            "SQLite WAL mode",
            "local test",
            "Improves concurrent reads.",
            confirmed=True,
            db_path=self.db_path,
        )
        mem_res = self.registry.execute("search_memory", {"query": "SQLite"})
        self.assertTrue(mem_res["ok"])
        self.assertEqual(len(mem_res["memories"]), 1)

        skill_res = self.registry.execute(
            "create_skill_candidate",
            {
                "name": "Check python script",
                "trigger": "After writing a python helper",
                "workflow": ["Run python3 on the script", "Inspect exit code"],
                "verification": ["Exit code equals zero"],
            },
        )
        self.assertTrue(skill_res["ok"])
        self.assertEqual(skill_res["status"], "candidate")


if __name__ == "__main__":
    unittest.main()
