import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from core.autonomy import run_cycle
from core.survival import initialize
from perception.mint import collect_mint_snapshot
from perception.system import check_resource_budget


class MintAndResourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.home = self.root / "home"
        (self.home / ".config/obsidian").mkdir(parents=True)
        (self.home / ".config/Code").mkdir(parents=True)
        self.etc = self.root / "etc"
        (self.etc / "linuxmint").mkdir(parents=True)
        (self.etc / "linuxmint/info").write_text(
            'CODENAME=wilma\nEDITION="Cinnamon"\nDESCRIPTION="Linux Mint 22 Wilma"\n',
            encoding="utf-8",
        )
        self.proc = self.root / "proc"
        self.proc.mkdir()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_collect_mint_snapshot_reads_distro_and_config_apps(self) -> None:
        with patch(
            "perception.mint._run_short_command",
            side_effect=[["ollama.service active"], ["Obsidian\tmd.obsidian.Obsidian"]],
        ):
            snap = collect_mint_snapshot(home_path=self.home, etc_root=self.etc)
        self.assertEqual(snap["distro"], "Linux Mint 22 Wilma")
        self.assertEqual(snap["mint_codename"], "wilma")
        self.assertEqual(snap["mint_edition"], "Cinnamon")
        self.assertEqual(snap["config_app_dirs"], ["Code", "obsidian"])
        self.assertEqual(snap["running_user_services"], ["ollama.service"])
        self.assertEqual(snap["flatpak_apps"], ["Obsidian\tmd.obsidian.Obsidian"])

    def test_resource_budget_flags_low_ram_and_defers_cycle(self) -> None:
        (self.proc / "meminfo").write_text(
            "MemTotal:        8000000 kB\nMemAvailable:     200000 kB\n",
            encoding="ascii",
        )
        (self.proc / "loadavg").write_text("0.50 0.40 0.30 1/200 1234\n", encoding="ascii")
        budget = check_resource_budget(proc_root=self.proc, min_free_mb=768)
        self.assertFalse(budget["ok"])
        self.assertIn("available RAM", budget["reason"])

        db_path = self.root / "myBud.db"
        desktop = self.root / "Desktop"
        desktop.mkdir()
        now = datetime(2026, 12, 16, 4, 0, tzinfo=timezone.utc)
        initialize(db_path, today=now.date(), now=now)
        with patch("core.autonomy.check_resource_budget", return_value=budget):
            res = run_cycle(db_path=db_path, desktop_root=desktop, now=now)
        self.assertEqual(res["status"], "deferred_low_resources")


if __name__ == "__main__":
    unittest.main()
