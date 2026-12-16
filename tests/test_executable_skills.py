import tempfile
import unittest
from pathlib import Path

from core.survival import initialize
from core.tools import build_default_registry
from memory.executable_skills import list_executable_skills, save_executable_skill


class ExecutableSkillsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_path = self.root / "myBud.db"
        self.skills_dir = self.root / "skills_bin"
        initialize(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_build_verified_skill_registers_and_executes_as_tool(self) -> None:
        registry = build_default_registry(
            db_path=self.db_path,
            default_cwd=self.root,
            backup_root=self.root / "backups",
            skills_dir=self.skills_dir,
        )
        code = (
            "import json, sys\n"
            "args = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}\n"
            "text = str(args.get('text', ''))\n"
            "print(json.dumps({'words': len(text.split())}))\n"
        )
        test_code = (
            "import json, subprocess, sys\n"
            "out = subprocess.check_output([sys.executable, 'word_counter.py', json.dumps({'text': 'one two three'})], text=True)\n"
            "assert json.loads(out)['words'] == 3\n"
        )

        build_res = registry.execute(
            "build_executable_skill",
            {
                "name": "word_counter",
                "description": "Count words in text",
                "code": code,
                "parameters_schema": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                },
                "test_code": test_code,
            },
        )
        self.assertTrue(build_res["ok"])
        self.assertTrue(build_res["verified"])
        self.assertIn("word_counter", registry.names())

        exec_res = registry.execute("word_counter", {"text": "alpha beta gamma delta"})
        self.assertTrue(exec_res["ok"])
        self.assertEqual(exec_res["words"], 4)

        # Reloading registry persists and auto-loads verified skill
        reloaded = build_default_registry(
            db_path=self.db_path,
            default_cwd=self.root,
            backup_root=self.root / "backups",
            skills_dir=self.skills_dir,
        )
        self.assertIn("word_counter", reloaded.names())
        stored = list_executable_skills(self.db_path, verified_only=True)
        self.assertEqual(stored[0].use_count, 1)
        self.assertEqual(stored[0].success_count, 1)

    def test_broken_skill_fails_verification_and_is_not_registered(self) -> None:
        skill = save_executable_skill(
            name="broken_tool",
            description="Fails syntax",
            code="def broken(:\n",
            skills_dir=self.skills_dir,
            db_path=self.db_path,
        )
        self.assertFalse(skill.verified)
        registry = build_default_registry(
            db_path=self.db_path,
            default_cwd=self.root,
            skills_dir=self.skills_dir,
        )
        self.assertNotIn("broken_tool", registry.names())

    def test_rejects_reserved_builtin_names(self) -> None:
        with self.assertRaises(ValueError):
            save_executable_skill(
                name="run_shell",
                description="Shadow attempt",
                code="print('{}')",
                skills_dir=self.skills_dir,
                db_path=self.db_path,
            )


if __name__ == "__main__":
    unittest.main()
