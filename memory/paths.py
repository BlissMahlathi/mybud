import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from brain.ollama import OllamaResponse, parse_json_response
from brain.provider import get_brain_client
from core.agent import TaskRun
from core.survival import DB_PATH, connect, record_learning, require_alive
from memory.knowledge import KnowledgeRecord

MAX_ACTIVE_PATHS = 3
MAX_STEPS_PER_PATH = 5
MAX_STEP_ATTEMPTS = 2
SELF_SCORE_PASS_THRESHOLD = 60


class JsonChatClient(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        format_json: bool = False,
        max_predict: int = 1024,
    ) -> OllamaResponse: ...


@dataclass(frozen=True)
class LearningStep:
    id: int
    path_id: int
    step_order: int
    title: str
    objective: str
    task_prompt: str
    status: str
    attempts: int
    self_score: int | None
    self_assessment: str
    evidence: str
    learned_concept: str
    completed_at: str | None


@dataclass(frozen=True)
class LearningPath:
    id: int
    title: str
    goal: str
    rationale: str
    status: str
    priority: int
    steps: tuple[LearningStep, ...]
    created_at: str
    completed_at: str | None


def ensure_path_tables(db_path: Path | str = DB_PATH) -> None:
    with connect(db_path) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS learning_paths (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                title_key TEXT NOT NULL,
                goal TEXT NOT NULL,
                rationale TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('active', 'completed', 'paused', 'abandoned')),
                priority INTEGER NOT NULL DEFAULT 3 CHECK(priority BETWEEN 1 AND 5),
                created_at TEXT NOT NULL,
                completed_at TEXT
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS learning_steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path_id INTEGER NOT NULL,
                step_order INTEGER NOT NULL,
                title TEXT NOT NULL,
                objective TEXT NOT NULL,
                task_prompt TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending', 'in_progress', 'completed', 'failed')),
                attempts INTEGER NOT NULL DEFAULT 0,
                self_score INTEGER,
                self_assessment TEXT NOT NULL DEFAULT '',
                evidence TEXT NOT NULL DEFAULT '',
                learned_concept TEXT NOT NULL DEFAULT '',
                completed_at TEXT,
                FOREIGN KEY(path_id) REFERENCES learning_paths(id)
            )
            """
        )


def _row_to_step(row) -> LearningStep:
    return LearningStep(
        id=row["id"],
        path_id=row["path_id"],
        step_order=row["step_order"],
        title=row["title"],
        objective=row["objective"],
        task_prompt=row["task_prompt"],
        status=row["status"],
        attempts=row["attempts"],
        self_score=row["self_score"],
        self_assessment=row["self_assessment"],
        evidence=row["evidence"],
        learned_concept=row["learned_concept"],
        completed_at=row["completed_at"],
    )


def get_learning_path(path_id: int, db_path: Path | str = DB_PATH) -> LearningPath:
    ensure_path_tables(db_path)
    with connect(db_path) as db:
        row = db.execute("SELECT * FROM learning_paths WHERE id = ?", (path_id,)).fetchone()
        if row is None:
            raise ValueError(f"Learning path {path_id} not found")
        step_rows = db.execute(
            "SELECT * FROM learning_steps WHERE path_id = ? ORDER BY step_order, id",
            (path_id,),
        ).fetchall()
    return LearningPath(
        id=row["id"],
        title=row["title"],
        goal=row["goal"],
        rationale=row["rationale"],
        status=row["status"],
        priority=row["priority"],
        steps=tuple(_row_to_step(step) for step in step_rows),
        created_at=row["created_at"],
        completed_at=row["completed_at"],
    )


def list_learning_paths(
    db_path: Path | str = DB_PATH,
    status: str | None = None,
) -> list[LearningPath]:
    ensure_path_tables(db_path)
    with connect(db_path) as db:
        if status is None:
            rows = db.execute(
                "SELECT id FROM learning_paths ORDER BY CASE status WHEN 'active' THEN 0 ELSE 1 END, priority ASC, id ASC"
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT id FROM learning_paths WHERE status = ? ORDER BY priority ASC, id ASC",
                (status,),
            ).fetchall()
    return [get_learning_path(row["id"], db_path) for row in rows]


def create_learning_path(
    title: str,
    goal: str,
    rationale: str,
    steps: list[dict[str, str]],
    priority: int = 3,
    db_path: Path | str = DB_PATH,
) -> LearningPath:
    title = " ".join(title.split())
    goal = " ".join(goal.split())
    rationale = " ".join(rationale.split())
    if not title or not goal:
        raise ValueError("title and goal must not be empty")
    if not steps or not isinstance(steps, list):
        raise ValueError("learning path must include at least one step")

    cleaned_steps: list[tuple[str, str, str]] = []
    for raw_step in steps[:MAX_STEPS_PER_PATH]:
        if not isinstance(raw_step, dict):
            continue
        s_title = " ".join(str(raw_step.get("title", "")).split())
        s_obj = " ".join(str(raw_step.get("objective", "")).split())
        s_prompt = " ".join(str(raw_step.get("task_prompt") or s_obj).split())
        if s_title and s_obj:
            cleaned_steps.append((s_title, s_obj, s_prompt))
    if not cleaned_steps:
        raise ValueError("learning path did not contain any valid steps")

    clamped_priority = max(1, min(5, int(priority)))
    title_key = title.casefold()
    now_iso = datetime.now(timezone.utc).isoformat()
    ensure_path_tables(db_path)

    with connect(db_path) as db:
        existing = db.execute(
            "SELECT id FROM learning_paths WHERE title_key = ? AND status IN ('active', 'completed')",
            (title_key,),
        ).fetchone()
        if existing is not None:
            return get_learning_path(existing["id"], db_path)

        cursor = db.execute(
            """
            INSERT INTO learning_paths
            (title, title_key, goal, rationale, status, priority, created_at)
            VALUES (?, ?, ?, ?, 'active', ?, ?)
            """,
            (title, title_key, goal, rationale or goal, clamped_priority, now_iso),
        )
        path_id = int(cursor.lastrowid)
        for index, (s_title, s_obj, s_prompt) in enumerate(cleaned_steps, start=1):
            db.execute(
                """
                INSERT INTO learning_steps
                (path_id, step_order, title, objective, task_prompt, status)
                VALUES (?, ?, ?, ?, ?, 'pending')
                """,
                (path_id, index, s_title, s_obj, s_prompt),
            )
    return get_learning_path(path_id, db_path)


def get_next_pending_step(
    db_path: Path | str = DB_PATH,
) -> tuple[LearningPath, LearningStep] | None:
    for path in list_learning_paths(db_path, status="active"):
        for step in path.steps:
            if step.status == "pending":
                return path, step
    return None


def plan_learning_path(
    client: JsonChatClient | None = None,
    db_path: Path | str = DB_PATH,
    context: dict[str, Any] | None = None,
    focus: str | None = None,
) -> LearningPath:
    require_alive(db_path)
    ensure_path_tables(db_path)
    active_client = client or get_brain_client()

    existing_paths = [
        {"id": p.id, "title": p.title, "status": p.status, "goal": p.goal}
        for p in list_learning_paths(db_path)
    ]
    with connect(db_path) as db:
        learned = [
            dict(row)
            for row in db.execute(
                "SELECT concept, source, learned_on FROM learning_events WHERE validated = 1 ORDER BY id DESC LIMIT 10"
            ).fetchall()
        ]

    prompt_payload = {
        "focus": focus or "autonomous growth, local system mastery, coding/automation skills, and knowledge synthesis",
        "existing_learning_paths": existing_paths,
        "recent_learned_concepts": learned,
        "context": context or {},
    }
    messages = [
        {
            "role": "system",
            "content": (
                "You are myBud's curriculum architect. Create one NEW, non-duplicate learning path "
                "that myBud can pursue autonomously using local shell, file, and memory tools. "
                "Respond ONLY with a valid JSON object matching:\n"
                '{"title": "...", "goal": "...", "rationale": "...", "priority": 2, '
                '"steps": [{"title": "...", "objective": "...", "task_prompt": "..."}]}\n'
                "Include 2 to 3 concise sequential steps. Keep strings brief so the JSON finishes cleanly."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(prompt_payload, ensure_ascii=False),
        },
    ]
    response = active_client.chat(messages, format_json=True, max_predict=768)
    data = parse_json_response(response.content)
    return create_learning_path(
        title=str(data.get("title", "")),
        goal=str(data.get("goal", "")),
        rationale=str(data.get("rationale", "")),
        steps=list(data.get("steps") or []),
        priority=int(data.get("priority", 3)) if str(data.get("priority", "")).isdigit() else 3,
        db_path=db_path,
    )


def self_score_step(
    client: JsonChatClient | None,
    step: LearningStep,
    task_run: TaskRun,
    db_path: Path | str = DB_PATH,
    now: datetime | None = None,
) -> dict[str, Any]:
    require_alive(db_path)
    ensure_path_tables(db_path)
    active_client = client or get_brain_client()

    step_logs = [
        {
            "step": s.step_index,
            "tool": s.tool_name,
            "args": s.arguments,
            "ok": s.success,
            "result": s.result,
        }
        for s in task_run.steps
    ]
    eval_payload = {
        "learning_step": {
            "title": step.title,
            "objective": step.objective,
            "task_prompt": step.task_prompt,
        },
        "execution": {
            "status": task_run.status,
            "summary": task_run.summary,
            "error": task_run.error,
            "tool_steps": step_logs,
        },
    }
    messages = [
        {
            "role": "system",
            "content": (
                "You are myBud's strict self-evaluator. Score whether execution.tool_steps achieved "
                "the learning_step objective using an integer score from 0 to 100 (NOT 1-5 or 1-10): "
                "0-39 = failed, 40-59 = incomplete, 60-100 = succeeded with verified tool evidence. "
                "If execution.status is 'completed' and tool_steps succeeded (ok: true), score 75-95 and set passed: true. "
                "Respond ONLY with JSON matching this example:\n"
                '{"score": 85, "passed": true, "concept": "Local file verification", '
                '"evidence": "write_file returned ok: true", "assessment": "Objective achieved and verified."}'
            ),
        },
        {
            "role": "user",
            "content": json.dumps(eval_payload, ensure_ascii=False),
        },
    ]

    response = active_client.chat(messages, format_json=True, max_predict=256)
    verdict = parse_json_response(response.content)
    raw_score = verdict.get("score", 0)
    try:
        score = max(0, min(100, int(raw_score)))
    except (TypeError, ValueError):
        score = 0
    passed = bool(verdict.get("passed", False)) and score >= SELF_SCORE_PASS_THRESHOLD
    concept = " ".join(str(verdict.get("concept") or step.title).split())
    evidence = " ".join(str(verdict.get("evidence") or task_run.summary).split())
    assessment = " ".join(str(verdict.get("assessment") or "").split())

    now_dt = now or datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    new_attempts = step.attempts + 1

    if passed:
        step_status = "completed"
        completed_at: str | None = now_iso
    elif new_attempts >= MAX_STEP_ATTEMPTS:
        step_status = "failed"
        completed_at = now_iso
    else:
        step_status = "pending"
        completed_at = None

    with connect(db_path) as db:
        db.execute(
            """
            UPDATE learning_steps
            SET status = ?,
                attempts = ?,
                self_score = ?,
                self_assessment = ?,
                evidence = ?,
                learned_concept = ?,
                completed_at = ?
            WHERE id = ?
            """,
            (
                step_status,
                new_attempts,
                score,
                assessment,
                evidence[:1500],
                concept[:200],
                completed_at,
                step.id,
            ),
        )
        remaining = db.execute(
            "SELECT COUNT(*) FROM learning_steps WHERE path_id = ? AND status IN ('pending', 'in_progress')",
            (step.path_id,),
        ).fetchone()[0]
        if remaining == 0:
            db.execute(
                "UPDATE learning_paths SET status = 'completed', completed_at = ? WHERE id = ?",
                (now_iso, step.path_id),
            )

    learning_recorded = False
    if passed and concept and evidence:
        learning_recorded = record_learning(
            concept=concept,
            source=f"learning-path:{step.path_id}/step:{step.id}",
            evidence=evidence,
            confirmed=True,
            db_path=db_path,
            now=now_dt,
        )

    return {
        "step_id": step.id,
        "path_id": step.path_id,
        "score": score,
        "passed": passed,
        "step_status": step_status,
        "concept": concept,
        "evidence": evidence,
        "assessment": assessment,
        "learning_recorded": learning_recorded,
    }
