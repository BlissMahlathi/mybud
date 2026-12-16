import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from core.survival import initialize
from interface.web import create_server


class WebInterfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_path = self.root / "myBud.db"
        self.journal = self.root / "journal"
        initialize(self.db_path)
        self.server = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.db_path,
            journal_root=self.journal,
        )
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.temp_dir.cleanup()

    def test_serves_dashboard_and_state_and_caretaker_api(self) -> None:
        with urlopen(f"http://127.0.0.1:{self.port}/") as resp:
            html_body = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("myBud Control Center", html_body)

        req = Request(
            f"http://127.0.0.1:{self.port}/api/caretaker",
            data=json.dumps({"github": "TestUser", "email": "t@example.com"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            saved = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(saved["caretaker"]["github"], "TestUser")

        with urlopen(f"http://127.0.0.1:{self.port}/api/state") as resp:
            state = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(state["organism"]["condition"], "HEALTHY")
            self.assertEqual(state["caretaker"]["github"], "TestUser")


if __name__ == "__main__":
    unittest.main()
