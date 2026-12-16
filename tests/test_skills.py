import tempfile
import unittest
from pathlib import Path

from memory.skills import (
    approve_skill,
    parse_skill_draft,
    save_candidate_skill,
    search_approved_skills,
)


class SkillRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "myBud.db"
        self.skill_data = {
            "name": "Grounded graph summaries",
            "trigger": "Summarize links in an Obsidian graph",
            "workflow": [
                "List only explicit source-to-target links.",
                "Cite the source note for each link.",
            ],
            "verification": [
                "Check each reported edge against retrieved link metadata."
            ],
        }

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_candidate_is_not_retrieved_until_caretaker_approves(self) -> None:
        candidate = save_candidate_skill(
            self.skill_data,
            source_task="Summarize Obsidian project links",
            db_path=self.db_path,
        )

        self.assertEqual(candidate.status, "candidate")
        self.assertEqual(
            search_approved_skills("Obsidian graph summaries", self.db_path),
            [],
        )

        approved = approve_skill(candidate.id, self.db_path)
        matches = search_approved_skills("Obsidian graph summaries", self.db_path)

        self.assertEqual(approved.status, "approved")
        self.assertEqual([skill.id for skill in matches], [candidate.id])

    def test_duplicate_skill_is_not_inserted_twice(self) -> None:
        first = save_candidate_skill(self.skill_data, "Task one", self.db_path)
        duplicate = save_candidate_skill(self.skill_data, "Task two", self.db_path)

        self.assertEqual(first.id, duplicate.id)

    def test_model_draft_must_be_valid_json(self) -> None:
        parsed = parse_skill_draft(
            '```json\n{"name":"Example"}\n```'
        )
        self.assertEqual(parsed, {"name": "Example"})
        with self.assertRaisesRegex(ValueError, "valid JSON"):
            parse_skill_draft("not a skill card")

    def test_string_workflow_and_bullets_are_normalized(self) -> None:
        skill_data = {
            **self.skill_data,
            "workflow": "1. List direct links.\n2. Cite source paths.",
            "verification": "- Check each claim against the graph.",
        }
        skill = save_candidate_skill(
            skill_data,
            source_task="Summarize graph links",
            db_path=self.db_path,
        )

        self.assertEqual(skill.workflow, ("List direct links.", "Cite source paths."))
        self.assertEqual(
            skill.verification,
            ("Check each claim against the graph.",),
        )

    def test_skill_fields_are_bounded(self) -> None:
        unsafe_size = {**self.skill_data, "workflow": ["x" * 241]}
        with self.assertRaisesRegex(ValueError, "1 to 240"):
            save_candidate_skill(unsafe_size, "Task", self.db_path)


if __name__ == "__main__":
    unittest.main()