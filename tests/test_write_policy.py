import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.write_policy import WritePolicyError, apply_text_change


class WritePolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "myBud"
        self.root.mkdir()
        self.backup_root = Path(self.temp_dir.name) / "backups"
        self.policy_patch = patch("core.write_policy.WRITE_ROOTS", (self.root,))
        self.backup_patch = patch("core.write_policy.BACKUP_ROOT", self.backup_root)
        self.policy_patch.start()
        self.backup_patch.start()

    def tearDown(self) -> None:
        self.backup_patch.stop()
        self.policy_patch.stop()
        self.temp_dir.cleanup()

    def test_edit_is_backed_up_and_returns_diff(self) -> None:
        target = self.root / "notes.md"
        target.write_text("old text\n", encoding="utf-8")
        expected_hash = hashlib.sha256(target.read_bytes()).hexdigest()

        result = apply_text_change(target, "new text\n", expected_hash)

        self.assertTrue(result.changed)
        self.assertIn("-old text", result.diff)
        self.assertEqual(target.read_text(encoding="utf-8"), "new text\n")
        self.assertEqual(Path(result.backup_path).read_text(encoding="utf-8"), "old text\n")

    def test_rejects_paths_outside_project_and_disallowed_suffixes(self) -> None:
        with self.assertRaises(WritePolicyError):
            apply_text_change(self.root.parent / "outside.md", "text")
        with self.assertRaises(WritePolicyError):
            apply_text_change(self.root / "state.db", "text")
        with self.assertRaises(WritePolicyError):
            apply_text_change(self.root / ".venv/lib/package.py", "text")

    def test_rejects_stale_file_hashes(self) -> None:
        target = self.root / "notes.md"
        target.write_text("current\n", encoding="utf-8")
        with self.assertRaisesRegex(WritePolicyError, "changed since it was reviewed"):
            apply_text_change(target, "replacement\n", "stale-hash")


if __name__ == "__main__":
    unittest.main()