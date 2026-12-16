import tempfile
import unittest
from datetime import date
from pathlib import Path

from core.survival import initialize, record_learning
from memory.knowledge import search_knowledge


class KnowledgeSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "myBud.db"
        self.today = date(2026, 12, 16)
        initialize(self.db_path, today=self.today)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_returns_matching_validated_records_only(self) -> None:
        record_learning(
            "Groundwater movement in porous rock",
            "Obsidian/Hydrology.md",
            "Water can move through connected pores in geological materials.",
            confirmed=True,
            db_path=self.db_path,
            today=self.today,
        )
        record_learning(
            "Unverified groundwater claim",
            "draft notes",
            "This has not been checked against evidence.",
            db_path=self.db_path,
            today=self.today,
        )
        record_learning(
            "A validated unrelated concept",
            "reference book",
            "A separate topic with no matching terms.",
            confirmed=True,
            db_path=self.db_path,
            today=self.today,
        )

        results = search_knowledge(
            "How does water move through porous rock?",
            db_path=self.db_path,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].concept, "Groundwater movement in porous rock")

    def test_empty_query_returns_no_records(self) -> None:
        self.assertEqual(search_knowledge("and the but", db_path=self.db_path), [])

    def test_fts5_porter_stemming_matches_inflected_terms(self) -> None:
        record_learning(
            "Caching compiled python modules",
            "local notes",
            "Python compiles bytecode files automatically.",
            confirmed=True,
            db_path=self.db_path,
            today=self.today,
        )
        results = search_knowledge("compile cache", db_path=self.db_path)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].concept, "Caching compiled python modules")


if __name__ == "__main__":
    unittest.main()