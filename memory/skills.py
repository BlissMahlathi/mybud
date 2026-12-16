import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from core.survival import DB_PATH, connect

MAX_NAME_LENGTH = 80
MAX_TRIGGER_LENGTH = 240
MAX_TASK_LENGTH = 500
MAX_SKILL_STEPS = 5
MAX_STEP_LENGTH = 240


@dataclass(frozen=True)
class TaskSkill:
    id: int
    name: str
    trigger: str
    workflow: tuple[str, ...]
    verification: tuple[str, ...]
    source_task: str
    status: str


def _ensure_schema(db_path: Path | str) -> None:
    with connect(db_path) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS task_skills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                trigger_text TEXT NOT NULL,
                workflow TEXT NOT NULL,
                verification TEXT NOT NULL,
                source_task TEXT NOT NULL,
                fingerprint TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL CHECK(status IN ('candidate', 'approved', 'retired')),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                approved_at TIMESTAMP
            )
            """
        )


def _clean_text(value: object, field: str, max_length: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text")
    cleaned = " ".join(value.split())
    if not cleaned or len(cleaned) > max_length:
        raise ValueError(f"{field} must contain 1 to {max_length} characters")
    return cleaned


def _clean_steps(value: object, field: str) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [line for line in value.splitlines() if line.strip()]
        if len(value) == 1 and ";" in value[0]:
            value = value[0].split(";")
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_SKILL_STEPS:
        raise ValueError(f"{field} must be a list of 1 to {MAX_SKILL_STEPS} items")

    cleaned_steps = []
    for step in value:
        if isinstance(step, str):
            step = re.sub(r"^\s*(?:(?:step\s*)?\d+[.):]|[-*])\s*", "", step, flags=re.IGNORECASE)
            step = step.replace("\u2022", "")
        cleaned_steps.append(_clean_text(step, field, MAX_STEP_LENGTH))
    return tuple(cleaned_steps)


def save_candidate_skill(
    skill_data: dict[str, object],
    source_task: str,
    db_path: Path | str = DB_PATH,
) -> TaskSkill:
    name = _clean_text(skill_data.get("name"), "name", MAX_NAME_LENGTH)
    trigger = _clean_text(skill_data.get("trigger"), "trigger", MAX_TRIGGER_LENGTH)
    workflow = _clean_steps(skill_data.get("workflow"), "workflow")
    verification = _clean_steps(skill_data.get("verification"), "verification")
    task = _clean_text(source_task, "source_task", MAX_TASK_LENGTH)

    fingerprint_data = {
        "name": name.casefold(),
        "trigger": trigger.casefold(),
        "workflow": [step.casefold() for step in workflow],
        "verification": [step.casefold() for step in verification],
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_data, sort_keys=True).encode("utf-8")
    ).hexdigest()

    _ensure_schema(db_path)
    with connect(db_path) as db:
        db.execute(
            """
            INSERT OR IGNORE INTO task_skills
            (name, trigger_text, workflow, verification, source_task, fingerprint, status)
            VALUES (?, ?, ?, ?, ?, ?, 'candidate')
            """,
            (
                name,
                trigger,
                json.dumps(workflow, ensure_ascii=False),
                json.dumps(verification, ensure_ascii=False),
                task,
                fingerprint,
            ),
        )
        row = db.execute(
            "SELECT * FROM task_skills WHERE fingerprint = ?",
            (fingerprint,),
        ).fetchone()
    return _row_to_skill(row)


def parse_skill_draft(response: str) -> dict[str, object]:
    text = response.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("model response was not a valid JSON skill card") from error
    if not isinstance(value, dict):
        raise ValueError("model response must be a JSON object")
    return value


def _row_to_skill(row) -> TaskSkill:
    return TaskSkill(
        id=row["id"],
        name=row["name"],
        trigger=row["trigger_text"],
        workflow=tuple(json.loads(row["workflow"])),
        verification=tuple(json.loads(row["verification"])),
        source_task=row["source_task"],
        status=row["status"],
    )


def list_skills(
    db_path: Path | str = DB_PATH,
    status: str | None = None,
) -> list[TaskSkill]:
    _ensure_schema(db_path)
    with connect(db_path) as db:
        if status is None:
            rows = db.execute("SELECT * FROM task_skills ORDER BY id").fetchall()
        else:
            if status not in {"candidate", "approved", "retired"}:
                raise ValueError("status must be candidate, approved, or retired")
            rows = db.execute(
                "SELECT * FROM task_skills WHERE status = ? ORDER BY id",
                (status,),
            ).fetchall()
    return [_row_to_skill(row) for row in rows]


def approve_skill(skill_id: int, db_path: Path | str = DB_PATH) -> TaskSkill:
    _ensure_schema(db_path)
    with connect(db_path) as db:
        cursor = db.execute(
            """
            UPDATE task_skills
            SET status = 'approved', approved_at = CURRENT_TIMESTAMP
            WHERE id = ? AND status = 'candidate'
            """,
            (skill_id,),
        )
        if cursor.rowcount != 1:
            raise ValueError("candidate skill was not found or is no longer a candidate")
        row = db.execute("SELECT * FROM task_skills WHERE id = ?", (skill_id,)).fetchone()
    return _row_to_skill(row)


def search_approved_skills(
    query: str,
    db_path: Path | str = DB_PATH,
    limit: int = 3,
) -> list[TaskSkill]:
    terms = [
        term
        for term in dict.fromkeys(re.findall(r"[\w-]+", query.casefold()))
        if len(term) > 2
    ]
    if not terms or limit <= 0:
        return []

    _ensure_schema(db_path)
    with connect(db_path) as db:
        rows = db.execute(
            "SELECT * FROM task_skills WHERE status = 'approved'"
        ).fetchall()

    ranked: list[tuple[int, int, TaskSkill]] = []
    for row in rows:
        skill = _row_to_skill(row)
        searchable = " ".join(
            (skill.name, skill.trigger, skill.source_task, *skill.workflow)
        ).casefold()
        score = sum(searchable.count(term) for term in terms)
        if score:
            ranked.append((score, skill.id, skill))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [skill for _, _, skill in ranked[:limit]]