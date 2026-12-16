import tempfile
import unittest
from pathlib import Path

from perception.system import collect_system_snapshot


class SystemPerceptionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.proc = self.root / "proc"
        (self.proc / "net").mkdir(parents=True)
        (self.proc / "meminfo").write_text("MemTotal:       1024 kB\n", encoding="ascii")
        (self.proc / "net/route").write_text(
            "Iface Destination Gateway Flags RefCnt Use Metric Mask\n"
            "wlan0 00000000 0101A8C0 0001 0 0 600 00000000\n",
            encoding="ascii",
        )
        self.sys = self.root / "sys"
        interface = self.sys / "class/net/wlan0"
        interface.mkdir(parents=True)
        (interface / "operstate").write_text("up\n", encoding="ascii")
        self.applications = self.root / "applications"
        self.applications.mkdir()
        (self.applications / "editor.desktop").write_text(
            "[Desktop Entry]\nName=Local Editor\nExec=editor\n",
            encoding="utf-8",
        )
        (self.applications / "hidden.desktop").write_text(
            "[Desktop Entry]\nName=Hidden Tool\nNoDisplay=true\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_reads_passive_local_status_without_network_addresses(self) -> None:
        snapshot = collect_system_snapshot(
            home_path=self.home,
            proc_root=self.proc,
            sys_root=self.sys,
            application_roots=(self.applications,),
        )

        self.assertEqual(snapshot["memory_total_bytes"], 1024 * 1024)
        self.assertEqual(snapshot["network"]["active_interface_count"], 1)
        self.assertTrue(snapshot["network"]["has_default_route"])
        self.assertEqual(snapshot["installed_applications"]["names"], ["Local Editor"])
        self.assertNotIn("addresses", snapshot["network"])
        self.assertNotIn("mac", snapshot["network"])


if __name__ == "__main__":
    unittest.main()