import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from brain.ollama import OllamaClient
from perception.desktop import (
    list_read_roots,
    observe_desktop,
    observe_permitted_roots,
    permit_read_root,
    revoke_read_root,
    search_desktop,
)


class DesktopObservationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "Desktop"
        self.root.mkdir()
        self.db_path = Path(self.temp_dir.name) / "myBud.db"
        self.note = self.root / "Hydrology.md"
        self.note.write_text(
            "Groundwater moves through connected pores in porous rock.",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_indexes_supported_visible_files_and_searches_excerpts(self) -> None:
        hidden_dir = self.root / ".private"
        hidden_dir.mkdir()
        (hidden_dir / "hidden.md").write_text("groundwater", encoding="utf-8")
        (self.root / "archive.bin").write_bytes(b"\x00\x01")

        report = observe_desktop(self.root, self.db_path)
        results = search_desktop("groundwater porous rock", self.db_path)

        self.assertEqual(report["indexed"], 1)
        self.assertGreaterEqual(report["skipped"], 1)
        self.assertEqual(len(results), 1)
        self.assertEqual(Path(results[0].path).name, "Hydrology.md")
        self.assertIn("connected pores", results[0].excerpt)

    def test_changed_files_are_reindexed_and_removed_files_are_not_searched(self) -> None:
        observe_desktop(self.root, self.db_path)
        self.note.write_text("Different notes about river sediment.", encoding="utf-8")
        report = observe_desktop(self.root, self.db_path)

        self.assertEqual(report["updated"], 1)
        self.assertEqual(search_desktop("groundwater porous rock", self.db_path), [])
        self.note.unlink()
        observe_desktop(self.root, self.db_path)
        self.assertEqual(search_desktop("river sediment", self.db_path), [])

    def test_generic_desktop_summary_does_not_match_incidental_words(self) -> None:
        (self.root / "general.md").write_text(
            "Desktop notes mention workflows but no specific topic.",
            encoding="utf-8",
        )
        observe_desktop(self.root, self.db_path)

        results = search_desktop(
            "Summarize relevant notes on my Desktop",
            self.db_path,
        )

        self.assertEqual(results, [])

    def test_desktop_excerpts_are_labeled_unverified_in_model_context(self) -> None:
        observe_desktop(self.root, self.db_path)
        excerpt = search_desktop("groundwater porous rock", self.db_path)[0]
        response = io.BytesIO(
            b'{"message":{"role":"assistant","content":"Found the note."}}'
        )
        with patch("brain.ollama.urlopen", return_value=response) as urlopen_mock:
            OllamaClient().ask("Summarize groundwater notes", documents=[excerpt])

        payload = json.loads(urlopen_mock.call_args.args[0].data)
        system_message = payload["messages"][0]["content"]
        self.assertIn("unverified source material", system_message)
        self.assertIn("Hydrology.md", system_message)

    def test_permitted_roots_allow_home_and_system_dirs_while_blocking_secrets(self) -> None:
        fake_home = Path(self.temp_dir.name) / "home"
        docs = fake_home / "Documents"
        docs.mkdir(parents=True)
        (docs / "guide.md").write_text("Linux Mint system administration guide.", encoding="utf-8")
        ssh_dir = fake_home / ".ssh"
        ssh_dir.mkdir()
        (ssh_dir / "id_rsa").write_text("SECRETKEY", encoding="utf-8")
        (fake_home / ".bash_history").write_text("secret cmd", encoding="utf-8")

        permit_read_root(fake_home, self.db_path, label="Home")
        permit_read_root(docs, self.db_path)  # nested under fake_home; should deduplicate
        self.assertEqual(len(list_read_roots(self.db_path)), 2)

        report = observe_permitted_roots(db_path=self.db_path, default_root=self.root)
        self.assertEqual(report["roots"], [str(fake_home.resolve())])
        self.assertEqual(report["indexed"], 1)

        hits = search_desktop("administration guide", self.db_path)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].source, "Home")
        self.assertEqual(search_desktop("SECRETKEY", self.db_path), [])

        with self.assertRaises(ValueError):
            permit_read_root("/proc", self.db_path)

        self.assertTrue(revoke_read_root(fake_home, self.db_path))
        self.assertTrue(revoke_read_root(docs, self.db_path))
        self.assertEqual(search_desktop("administration guide", self.db_path), [])


if __name__ == "__main__":
    unittest.main()