import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from brain.ollama import parse_json_response
from brain.provider import get_brain_client
from core.survival import DB_PATH, connect, record_learning, require_alive
from memory.executable_skills import (
    SKILLS_BIN_DIR,
    ensure_executable_skill_table,
    save_executable_skill,
)


def _ensure_consolidation_table(db_path: Path | str) -> None:
    with connect(db_path) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_consolidations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                last_task_id INTEGER NOT NULL,
                concepts_added INTEGER NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def find_skills_needing_repair(db_path: Path | str = DB_PATH) -> list[dict[str, Any]]:
    ensure_executable_skill_table(db_path)
    with connect(db_path) as db:
        rows = db.execute(
            """
            SELECT name, description, script_path, test_path, verified,
                   verification_output, use_count, success_count
            FROM executable_skills
            WHERE verified = 0 OR (use_count >= 2 AND success_count < use_count)
            ORDER BY id ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def repair_executable_skill(
    skill_name: str,
    client: Any | None = None,
    db_path: Path | str = DB_PATH,
    skills_dir: Path | str = SKILLS_BIN_DIR,
) -> dict[str, Any]:
    require_alive(db_path)
    ensure_executable_skill_table(db_path)
    with connect(db_path) as db:
        row = db.execute(
            "SELECT * FROM executable_skills WHERE name = ?",
            (skill_name,),
        ).fetchone()
    if row is None:
        raise ValueError(f"Executable skill '{skill_name}' not found")

    script_path = Path(row["script_path"])
    test_path = Path(row["test_path"]) if row["test_path"] else None
    code = script_path.read_text(encoding="utf-8") if script_path.is_file() else ""
    test_code = test_path.read_text(encoding="utf-8") if (test_path and test_path.is_file()) else ""

    active_client = client or get_brain_client()
    payload = {
        "name": row["name"],
        "description": row["description"],
        "current_code": code,
        "current_test_code": test_code,
        "verification_output": row["verification_output"],
        "use_count": row["use_count"],
        "success_count": row["success_count"],
    }
    response = active_client.chat(
        [
            {
                "role": "system",
                "content": (
                    "Fix this standalone Python executable skill so it compiles, handles edge cases, "
                    "reads JSON args from sys.argv[1] or stdin, prints JSON, and passes tests. "
                    'Respond ONLY with JSON: {"code": "...", "test_code": "...", "notes": "..."}.'
                ),
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        format_json=True,
    )
    fixed = parse_json_response(response.content)
    updated = save_executable_skill(
        name=row["name"],
        description=row["description"],
        code=str(fixed.get("code") or code),
        parameters_schema=json.loads(row["parameters_json"]),
        test_code=str(fixed.get("test_code") or test_code) or None,
        skills_dir=skills_dir,
        db_path=db_path,
    )
    return {
        "name": updated.name,
        "verified": updated.verified,
        "verification_output": updated.verification_output,
        "notes": str(fixed.get("notes") or ""),
    }


def consolidate_memory(
    db_path: Path | str = DB_PATH,
    client: Any | None = None,
    min_tasks: int = 5,
    skills_dir: Path | str = SKILLS_BIN_DIR,
) -> dict[str, Any]:
    require_alive(db_path)
    _ensure_consolidation_table(db_path)

    with connect(db_path) as db:
        has_tasks = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'task_runs'"
        ).fetchone()
        if has_tasks is None:
            return {"status": "skipped", "reason": "no task history yet", "concepts_added": 0}

        last_row = db.execute(
            "SELECT last_task_id FROM memory_consolidations ORDER BY id DESC LIMIT 1"
        ).fetchone()
        last_task_id = int(last_row["last_task_id"]) if last_row else 0
        tasks = db.execute(
            """
            SELECT id, goal, status, summary
            FROM task_runs
            WHERE id > ? AND status = 'completed'
            ORDER BY id ASC
            LIMIT 20
            """,
            (last_task_id,),
        ).fetchall()

    degraded_skills = find_skills_needing_repair(db_path)
    repaired: list[dict[str, Any]] = []
    active_client = client or get_brain_client()

    for skill in degraded_skills[:2]:
        try:
            repaired.append(
                repair_executable_skill(
                    skill["name"],
                    client=active_client,
                    db_path=db_path,
                    skills_dir=skills_dir,
                )
            )
        except Exception as error:
            repaired.append({"name": skill["name"], "verified": False, "error": str(error)})

    if len(tasks) < min_tasks:
        return {
            "status": "skipped",
            "reason": f"only {len(tasks)} completed tasks since last consolidation (need {min_tasks})",
            "concepts_added": 0,
            "skills_repaired": repaired,
        }

    task_digest = [
        {"id": t["id"], "goal": t["goal"], "summary": t["summary"][:400]}
        for t in tasks
    ]
    response = active_client.chat(
        [
            {
                "role": "system",
                "content": (
                    "Distill these completed task logs into at most 3 concise, durable local facts "
                    "worth remembering in compact 4K context. Respond ONLY with JSON:\n"
                    '{"summary": "...", "lessons": [{"concept": "...", "evidence": "..."}]}'
                ),
            },
            {"role": "user", "content": json.dumps(task_digest, ensure_ascii=False)},
        ],
        format_json=True,
    )
    data = parse_json_response(response.content)
    lessons = list(data.get("lessons") or [])
    added = 0
    for item in lessons[:3]:
        if not isinstance(item, dict):
            continue
        concept = str(item.get("concept", "")).strip()
        evidence = str(item.get("evidence", "")).strip()
        if concept and evidence:
            if record_learning(
                concept=concept,
                source="memory-consolidation",
                evidence=evidence,
                confirmed=True,
                db_path=db_path,
            ):
                added += 1

    max_task_id = max(int(t["id"]) for t in tasks)
    summary = str(data.get("summary") or f"Consolidated {len(tasks)} task runs.").strip()
    with connect(db_path) as db:
        db.execute(
            """
            INSERT INTO memory_consolidations (last_task_id, concepts_added, summary, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (max_task_id, added, summary, datetime.now(timezone.utc).isoformat()),
        )

    return {
        "status": "completed",
        "tasks_consolidated": len(tasks),
        "concepts_added": added,
        "summary": summary,
        "skills_repaired": repaired,
    }
