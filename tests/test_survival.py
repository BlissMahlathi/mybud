import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from core.survival import (
    DECAY_INTERVAL_HOURS,
    DECAY_PER_INTERVAL,
    ExtinctError,
    LEARNING_REWARD,
    evaluate,
    initialize,
    record_learning,
    require_alive,
    revive,
    stage,
    status,
)


class SurvivalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "myBud.db"
        self.start_dt = datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)
        self.start = self.start_dt.date()
        initialize(self.db_path, today=self.start, now=self.start_dt)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_fast_interval_decay_kills_organism_within_three_days(self) -> None:
        after_one_interval = self.start_dt + timedelta(hours=DECAY_INTERVAL_HOURS)
        evaluate(self.db_path, now=after_one_interval)
        organism, _ = status(self.db_path)
        self.assertEqual(organism["vitality"], 100 - DECAY_PER_INTERVAL)

        after_24h = self.start_dt + timedelta(hours=24)
        evaluate(self.db_path, now=after_24h)
        organism, history = status(self.db_path)
        self.assertEqual(organism["vitality"], 64)
        self.assertEqual(len(history), 1)

        after_72h = self.start_dt + timedelta(hours=72)
        report = evaluate(self.db_path, now=after_72h)
        organism, _ = status(self.db_path)
        self.assertEqual(organism["vitality"], 0)
        self.assertEqual(organism["condition"], "EXTINCT")
        self.assertTrue(report)

    def test_confirmed_learning_rewards_vitality_and_resets_decay_clock(self) -> None:
        # Decay after 8 hours (2 intervals -> -12 vitality -> 88)
        t1 = self.start_dt + timedelta(hours=8)
        evaluate(self.db_path, now=t1)
        organism, _ = status(self.db_path)
        self.assertEqual(organism["vitality"], 88)

        # Confirmed learning grants +LEARNING_REWARD and resets decay clock to t1
        self.assertTrue(
            record_learning(
                "Verified concept",
                "self-path:1",
                "tested and observed output",
                confirmed=True,
                db_path=self.db_path,
                now=t1,
            )
        )
        organism, _ = status(self.db_path)
        self.assertEqual(organism["vitality"], 88 + LEARNING_REWARD)

        # Duplicate concept does not reward again
        self.assertFalse(
            record_learning(
                "VERIFIED CONCEPT",
                "other source",
                "duplicate evidence",
                confirmed=True,
                db_path=self.db_path,
                now=t1 + timedelta(hours=1),
            )
        )
        organism, _ = status(self.db_path)
        self.assertEqual(organism["vitality"], 88 + LEARNING_REWARD)

        # Unverified learning does not reward vitality
        self.assertTrue(
            record_learning(
                "Unverified claim",
                "notes",
                "guess only",
                confirmed=False,
                db_path=self.db_path,
                now=t1 + timedelta(hours=1),
            )
        )
        organism, _ = status(self.db_path)
        self.assertEqual(organism["vitality"], 88 + LEARNING_REWARD)

        # 2 hours after confirmed learning (< DECAY_INTERVAL_HOURS), no decay occurs
        evaluate(self.db_path, now=t1 + timedelta(hours=2))
        organism, _ = status(self.db_path)
        self.assertEqual(organism["vitality"], 88 + LEARNING_REWARD)

    def test_extinct_organism_is_locked_until_revived(self) -> None:
        evaluate(self.db_path, now=self.start_dt + timedelta(hours=72))
        with self.assertRaises(ExtinctError):
            require_alive(self.db_path)
        with self.assertRaises(ExtinctError):
            record_learning(
                "Too late",
                "notes",
                "evidence",
                confirmed=True,
                db_path=self.db_path,
                now=self.start_dt + timedelta(hours=73),
            )

        revived = revive(self.db_path, now=self.start_dt + timedelta(hours=74))
        self.assertEqual(revived["vitality"], 100)
        self.assertEqual(revived["condition"], "HEALTHY")
        self.assertEqual(require_alive(self.db_path)["condition"], "HEALTHY")

    def test_vitality_stages(self) -> None:
        self.assertEqual(stage(100), "HEALTHY")
        self.assertEqual(stage(79), "STABLE")
        self.assertEqual(stage(59), "WEAK")
        self.assertEqual(stage(39), "CRITICAL")
        self.assertEqual(stage(19), "NEAR_EXTINCTION")
        self.assertEqual(stage(0), "EXTINCT")


if __name__ == "__main__":
    unittest.main()
