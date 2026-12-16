import tempfile
import unittest
from pathlib import Path

from core.survival import connect
from perception.obsidian import (
    approved_vaults,
    observe_obsidian,
    search_obsidian,
    vault_graph,
)


class ObsidianTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.vault = self.root / "vault"
        self.vault.mkdir()
        self.db_path = self.root / "myBud.db"
        self.note = self.vault / "Groundwater.md"
        self.note.write_text(
            "# Groundwater\n"
            "Groundwater moves through porous rock and connects to [[Aquifers|aquifer systems]].\n"
            "Related note: [[Water#Cycle]] #geology #hydrology\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_indexes_markdown_links_tags_and_retrieves_with_source_label(self) -> None:
        hidden = self.vault / ".obsidian"
        hidden.mkdir()
        (hidden / "settings.md").write_text("private metadata", encoding="utf-8")
        (self.vault / "image.png").write_bytes(b"not a note")

        report = observe_obsidian(self.vault, self.db_path)
        results = search_obsidian("groundwater aquifers geology", self.db_path)
        edges = vault_graph(self.vault, self.db_path)

        self.assertEqual(report["indexed"], 1)
        self.assertEqual(report["links"], 2)
        self.assertEqual(report["tags"], 2)
        self.assertGreaterEqual(report["skipped"], 1)
        self.assertEqual(approved_vaults(self.db_path), [self.vault.resolve()])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].source, "Obsidian")
        self.assertIn("Tags: geology, hydrology", results[0].excerpt)
        self.assertEqual(len(edges), 2)

    def test_removed_notes_are_no_longer_searchable(self) -> None:
        observe_obsidian(self.vault, self.db_path)
        self.note.unlink()
        observe_obsidian(self.vault, self.db_path)

        self.assertEqual(search_obsidian("groundwater aquifers", self.db_path), [])

    def test_vault_root_symlink_is_rejected(self) -> None:
        link = self.root / "vault-link"
        link.symlink_to(self.vault, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            observe_obsidian(link, self.db_path)

    def test_unmatched_and_code_block_wikilinks_do_not_create_false_edges(self) -> None:
        self.note.write_text(
            "An unmatched opener [[ must not consume\n"
            "the next line's [[Real Note|alias]].\n"
            "```markdown\n[[Code Example]]\n```\n"
            "Inline `[[Inline Example]]` is code too.\n",
            encoding="utf-8",
        )
        observe_obsidian(self.vault, self.db_path)

        edges = vault_graph(self.vault, self.db_path)

        self.assertEqual([edge["target"] for edge in edges], ["Real Note"])

    def test_unchanged_note_refreshes_parsed_link_metadata(self) -> None:
        observe_obsidian(self.vault, self.db_path)
        with connect(self.db_path) as db:
            db.execute(
                "UPDATE obsidian_notes SET links = '[\"stale target\"]' WHERE path = ?",
                (str(self.note.resolve()),),
            )

        report = observe_obsidian(self.vault, self.db_path)
        edges = vault_graph(self.vault, self.db_path)

        self.assertEqual(report["unchanged"], 1)
        self.assertEqual(
            [edge["target"] for edge in edges],
            ["Aquifers", "Water"],
        )


if __name__ == "__main__":
    unittest.main()