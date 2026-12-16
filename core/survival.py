import hashlib
import os
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Iterator

DB_PATH = Path(
    os.environ.get("MYBUD_DB_PATH") or (Path.home() / ".local/share/myBud/myBud.db")
).expanduser()

MAX_SCORE = 100
DECAY_INTERVAL_HOURS = 4
DECAY_PER_INTERVAL = 6  # 36 vitality lost per 24h without validated learning (~67h to EXTINCT)
LEARNING_REWARD = 6
MAX_DAILY_REWARD = 30


class ExtinctError(RuntimeError):
    """Raised when an operation requires a living organism but myBud is EXTINCT."""


@contextmanager
def connect(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def stage(score: int) -> str:
    if score == 0:
        return "EXTINCT"
    if score < 20:
        return "NEAR_EXTINCTION"
    if score < 40:
        return "CRITICAL"
    if score < 60:
        return "WEAK"
    if score < 80:
        return "STABLE"
    return "HEALTHY"


def _resolve_now(today: date | None = None, now: datetime | None = None) -> datetime:
    if now is not None:
        return now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)
    if today is not None:
        return datetime.combine(today, time.min, tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


def _parse_timestamp(value: str | None, fallback_day: date) -> datetime:
    if not value:
        return datetime.combine(fallback_day, time.min, tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(value)
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _ensure_organism_columns(db: sqlite3.Connection) -> None:
    columns = {
        row["name"]
        for row in db.execute("PRAGMA table_info(organism)").fetchall()
    }
    if "last_decay_at" not in columns:
        db.execute("ALTER TABLE organism ADD COLUMN last_decay_at TEXT")
    if "last_learned_at" not in columns:
        db.execute("ALTER TABLE organism ADD COLUMN last_learned_at TEXT")


def initialize(
    db_path: Path | str = DB_PATH,
    today: date | None = None,
    now: datetime | None = None,
) -> None:
    current_dt = _resolve_now(today=today, now=now)
    current_day = today or current_dt.date()
    initial_decay_at = current_dt.isoformat()
    with connect(db_path) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS organism (
                id INTEGER PRIMARY KEY CHECK(id = 1),
                name TEXT NOT NULL,
                vitality INTEGER NOT NULL CHECK(vitality BETWEEN 0 AND 100),
                condition TEXT NOT NULL,
                last_evaluated DATE NOT NULL,
                last_decay_at TEXT,
                last_learned_at TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        _ensure_organism_columns(db)
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS learning_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                concept TEXT NOT NULL,
                concept_key TEXT NOT NULL UNIQUE,
                source TEXT NOT NULL,
                evidence TEXT NOT NULL,
                validated INTEGER NOT NULL DEFAULT 0 CHECK(validated IN (0, 1)),
                learned_on DATE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS daily_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                evaluation_date DATE NOT NULL UNIQUE,
                learning_count INTEGER NOT NULL,
                reward INTEGER NOT NULL,
                deterioration INTEGER NOT NULL,
                resulting_vitality INTEGER NOT NULL,
                condition TEXT NOT NULL
            )
            """
        )
        db.execute(
            """
            INSERT OR IGNORE INTO organism
            (id, name, vitality, condition, last_evaluated, last_decay_at, last_learned_at)
            VALUES (1, 'myBud', 100, 'HEALTHY', ?, ?, ?)
            """,
            ((current_day - timedelta(days=1)).isoformat(), initial_decay_at, initial_decay_at),
        )
        db.execute(
            """
            UPDATE organism
            SET last_decay_at = COALESCE(last_decay_at, ?),
                last_learned_at = COALESCE(last_learned_at, ?)
            WHERE id = 1
            """,
            (initial_decay_at, initial_decay_at),
        )


def require_alive(db_path: Path | str = DB_PATH) -> dict[str, object]:
    with connect(db_path) as db:
        table_exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'organism'"
        ).fetchone()
        if table_exists is None:
            raise RuntimeError("myBud is not initialized; run `python main.py init`")
        organism = db.execute("SELECT * FROM organism WHERE id = 1").fetchone()
        if organism is None:
            raise RuntimeError("myBud is not initialized; run `python main.py init`")
        if organism["condition"] == "EXTINCT" or organism["vitality"] <= 0:
            raise ExtinctError(
                "myBud is EXTINCT and locked because it failed to learn in time. "
                "Run `python main.py revive` to restart."
            )
        return dict(organism)


def revive(
    db_path: Path | str = DB_PATH,
    now: datetime | None = None,
) -> dict[str, object]:
    current_dt = _resolve_now(now=now)
    current_day = current_dt.date()
    with connect(db_path) as db:
        table_exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'organism'"
        ).fetchone()
        if table_exists is None:
            raise RuntimeError("myBud is not initialized; run `python main.py init`")
        _ensure_organism_columns(db)
        organism = db.execute("SELECT * FROM organism WHERE id = 1").fetchone()
        if organism is None:
            raise RuntimeError("myBud is not initialized; run `python main.py init`")
        db.execute(
            """
            UPDATE organism
            SET vitality = ?,
                condition = 'HEALTHY',
                last_evaluated = ?,
                last_decay_at = ?,
                last_learned_at = ?
            WHERE id = 1
            """,
            (
                MAX_SCORE,
                (current_day - timedelta(days=1)).isoformat(),
                current_dt.isoformat(),
                current_dt.isoformat(),
            ),
        )
        updated = db.execute("SELECT * FROM organism WHERE id = 1").fetchone()
    return dict(updated)


def record_learning(
    concept: str,
    source: str,
    evidence: str,
    confirmed: bool = False,
    db_path: Path | str = DB_PATH,
    today: date | None = None,
    now: datetime | None = None,
) -> bool:
    concept = concept.strip()
    source = source.strip()
    evidence = evidence.strip()
    if not concept or not source or not evidence:
        raise ValueError("concept, source, and evidence must not be empty")

    current_dt = _resolve_now(today=today, now=now)
    current_day = today or current_dt.date()
    key = hashlib.sha256(concept.casefold().encode("utf-8")).hexdigest()

    with connect(db_path) as db:
        _ensure_organism_columns(db)
        organism = db.execute("SELECT * FROM organism WHERE id = 1").fetchone()
        if organism is None:
            raise RuntimeError("myBud is not initialized; run `python main.py init`")
        if organism["condition"] == "EXTINCT" or organism["vitality"] <= 0:
            raise ExtinctError(
                "myBud is EXTINCT and cannot learn until revived (`python main.py revive`)."
            )

        existing = db.execute(
            "SELECT validated FROM learning_events WHERE concept_key = ?",
            (key,),
        ).fetchone()

        recorded = False
        if existing:
            if confirmed and not existing["validated"]:
                db.execute(
                    """
                    UPDATE learning_events
                    SET source = ?, evidence = ?, validated = 1, learned_on = ?
                    WHERE concept_key = ?
                    """,
                    (source, evidence, current_day.isoformat(), key),
                )
                recorded = True
        else:
            db.execute(
                """
                INSERT INTO learning_events
                (concept, concept_key, source, evidence, validated, learned_on)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (concept, key, source, evidence, int(confirmed), current_day.isoformat()),
            )
            recorded = True

        if recorded and confirmed:
            validated_today = db.execute(
                """
                SELECT COUNT(*) FROM learning_events
                WHERE learned_on = ? AND validated = 1
                """,
                (current_day.isoformat(),),
            ).fetchone()[0]
            prior_reward = min(max(0, validated_today - 1) * LEARNING_REWARD, MAX_DAILY_REWARD)
            new_reward = min(validated_today * LEARNING_REWARD, MAX_DAILY_REWARD)
            delta = max(0, new_reward - prior_reward)
            new_vitality = min(MAX_SCORE, organism["vitality"] + delta)
            db.execute(
                """
                UPDATE organism
                SET vitality = ?,
                    condition = ?,
                    last_decay_at = ?,
                    last_learned_at = ?
                WHERE id = 1
                """,
                (
                    new_vitality,
                    stage(new_vitality),
                    current_dt.isoformat(),
                    current_dt.isoformat(),
                ),
            )

    return recorded


def evaluate(
    db_path: Path | str = DB_PATH,
    today: date | None = None,
    now: datetime | None = None,
) -> list[dict[str, int | str]]:
    current_dt = _resolve_now(today=today, now=now)
    current_day = today or current_dt.date()
    reports: list[dict[str, int | str]] = []

    with connect(db_path) as db:
        _ensure_organism_columns(db)
        organism = db.execute("SELECT * FROM organism WHERE id = 1").fetchone()
        if organism is None:
            raise RuntimeError("myBud is not initialized; run `python main.py init`")
        if organism["condition"] == "EXTINCT" or organism["vitality"] <= 0:
            return [{"status": "EXTINCT"}]

        vitality = int(organism["vitality"])
        last_evaluated = date.fromisoformat(organism["last_evaluated"])
        last_decay_at = _parse_timestamp(organism["last_decay_at"], last_evaluated + timedelta(days=1))

        # Apply fast interval decay since last learning / decay timestamp
        interval = timedelta(hours=DECAY_INTERVAL_HOURS)
        elapsed = current_dt - last_decay_at
        intervals_missed = max(0, int(elapsed // interval))
        total_decay = 0
        if intervals_missed > 0:
            total_decay = min(vitality, intervals_missed * DECAY_PER_INTERVAL)
            vitality = max(0, vitality - total_decay)
            last_decay_at = last_decay_at + interval * intervals_missed

        # Record closed calendar days in daily_history for longitudinal tracking
        latest_closed_day = current_day - timedelta(days=1)
        while last_evaluated < latest_closed_day:
            evaluation_day = last_evaluated + timedelta(days=1)
            count = db.execute(
                """
                SELECT COUNT(*) FROM learning_events
                WHERE learned_on = ? AND validated = 1
                """,
                (evaluation_day.isoformat(),),
            ).fetchone()[0]
            reward = min(count * LEARNING_REWARD, MAX_DAILY_REWARD)
            day_decay = total_decay if evaluation_day == latest_closed_day else (
                0 if count else min(MAX_SCORE, (24 // DECAY_INTERVAL_HOURS) * DECAY_PER_INTERVAL)
            )
            condition = stage(vitality)

            db.execute(
                """
                INSERT OR IGNORE INTO daily_history
                (evaluation_date, learning_count, reward, deterioration,
                 resulting_vitality, condition)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (evaluation_day.isoformat(), count, reward, day_decay, vitality, condition),
            )
            reports.append(
                {
                    "date": evaluation_day.isoformat(),
                    "learning": count,
                    "reward": reward,
                    "decay": day_decay,
                    "vitality": vitality,
                    "condition": condition,
                }
            )
            last_evaluated = evaluation_day

        if not reports and intervals_missed > 0:
            reports.append(
                {
                    "date": current_day.isoformat(),
                    "learning": 0,
                    "reward": 0,
                    "decay": total_decay,
                    "vitality": vitality,
                    "condition": stage(vitality),
                }
            )

        db.execute(
            """
            UPDATE organism
            SET vitality = ?, condition = ?, last_evaluated = ?, last_decay_at = ?
            WHERE id = 1
            """,
            (
                vitality,
                stage(vitality),
                last_evaluated.isoformat(),
                last_decay_at.isoformat(),
            ),
        )

    return reports


def status(
    db_path: Path | str = DB_PATH,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    with connect(db_path) as db:
        organism = db.execute("SELECT * FROM organism WHERE id = 1").fetchone()
        if organism is None:
            raise RuntimeError("myBud is not initialized; run `python main.py init`")
        history = db.execute(
            "SELECT * FROM daily_history ORDER BY evaluation_date DESC LIMIT 7"
        ).fetchall()
    return dict(organism), [dict(row) for row in history]
