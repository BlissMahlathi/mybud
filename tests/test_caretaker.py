import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.caretaker import get_caretaker, send_caretaker_alert, set_caretaker


class CaretakerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "myBud.db"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_stores_and_updates_caretaker_profile(self) -> None:
        self.assertIsNone(get_caretaker(self.db_path))
        saved = set_caretaker(
            github="ExampleUser",
            email="user@example.com",
            phone="0000000000",
            db_path=self.db_path,
        )
        self.assertEqual(saved["github"], "ExampleUser")
        self.assertEqual(saved["email"], "user@example.com")

        updated = set_caretaker(email="new@example.com", db_path=self.db_path)
        self.assertEqual(updated["github"], "ExampleUser")
        self.assertEqual(updated["email"], "new@example.com")

    def test_alert_reports_missing_smtp_cleanly(self) -> None:
        set_caretaker(email="user@example.com", db_path=self.db_path)
        with patch("core.caretaker.shutil.which", return_value=None):
            res = send_caretaker_alert("Alert", "Test body", db_path=self.db_path)
        self.assertFalse(res["desktop_sent"])
        self.assertFalse(res["email_sent"])
        self.assertIn("SMTP env vars", res["email_reason"])


if __name__ == "__main__":
    unittest.main()
