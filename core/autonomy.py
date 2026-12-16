import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

from brain.ollama import OllamaError
from brain.provider import get_brain_client
from core.agent import run_task
from core.caretaker import send_caretaker_alert
from core.journal import (
    JOURNAL_ROOT,
    write_cycle_execution_note,
    write_cycle_note,
    write_learning_path_doc,
    write_task_report,
)
from core.survival import DB_PATH, ExtinctError, connect, evaluate, initialize, require_alive, status as survival_status
from core.tools import ToolRegistry, build_default_registry
from memory.consolidate import consolidate_memory
from memory.paths import (
    MAX_ACTIVE_PATHS,
    get_learning_path,
    get_next_pending_step,
    list_learning_paths,
    plan_learning_path,
    self_score_step,
)
from perception.desktop import (
    DESKTOP_ROOT,
    DesktopExcerpt,
    MAX_EXCERPT_LENGTH,
    observe_permitted_roots,
)
from perception.mint import collect_mint_snapshot
from perception.obsidian import approved_vaults, observe_obsidian
from perception.system import check_resource_budget, collect_system_snapshot

MAX_CHANGED_DOCUMENTS_PER_CYCLE = 3
DEFAULT_CYCLE_COOLDOWN_HOURS = 3.0


class ReflectionClient(Protocol):
    def ask(self, prompt: str, documents: list[object]) -> str: ...


def _ensure_cycle_table(db_path: Path | str) -> None:
    with connect(db_path) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS autonomy_cycles (
                cycle_date DATE PRIMARY KEY,
                status TEXT NOT NULL,
                reflection_status TEXT NOT NULL,
                system_snapshot TEXT,
                desktop_report TEXT,
                reflection TEXT,
                error TEXT,
                started_at TEXT NOT NULL,
                completed_at TEXT
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS autonomy_document_reviews (
                path TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                cycle_date DATE NOT NULL,
                PRIMARY KEY(path, fingerprint)
            )
            """
        )


def _unreviewed_documents(
    db_path: Path | str,
    limit: int,
) -> tuple[list[DesktopExcerpt], list[tuple[str, str]]]:
    with connect(db_path) as db:
        columns = {
            row["name"]
            for row in db.execute("PRAGMA table_info(observed_documents)").fetchall()
        }
        source_expr = "COALESCE(source_label, 'Desktop')" if "source_label" in columns else "'Desktop'"
        rows = db.execute(
            f"""
            SELECT path, content, modified_at, fingerprint, {source_expr} AS source
            FROM observed_documents WHERE active = 1
            """
        ).fetchall()
        has_obsidian = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'obsidian_notes'"
        ).fetchone()
        if has_obsidian:
            rows.extend(
                db.execute(
                    """
                    SELECT path, content, modified_at, fingerprint, 'Obsidian' AS source
                    FROM obsidian_notes WHERE active = 1
                    """
                ).fetchall()
            )
        reviewed = {
            (row["path"], row["fingerprint"])
            for row in db.execute(
                "SELECT path, fingerprint FROM autonomy_document_reviews"
            ).fetchall()
        }

    rows = [row for row in rows if (row["path"], row["fingerprint"]) not in reviewed]
    rows.sort(key=lambda row: (row["modified_at"], row["path"]), reverse=True)
    rows = rows[:limit]

    documents = []
    fingerprints = []
    for row in rows:
        content = row["content"]
        excerpt = content[:MAX_EXCERPT_LENGTH]
        if len(content) > MAX_EXCERPT_LENGTH:
            excerpt += "..."
        documents.append(
            DesktopExcerpt(row["path"], excerpt, row["modified_at"], row["source"])
        )
        fingerprints.append((row["path"], row["fingerprint"]))
    return documents, fingerprints


def get_cycle_status(db_path: Path | str = DB_PATH) -> dict[str, object] | None:
    with connect(db_path) as db:
        table_exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'autonomy_cycles'"
        ).fetchone()
        if table_exists is None:
            return None
        row = db.execute(
            "SELECT * FROM autonomy_cycles ORDER BY completed_at DESC, cycle_date DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None


def _get_cycle_record(
    db_path: Path | str,
    cycle_day: date,
) -> dict[str, object] | None:
    with connect(db_path) as db:
        row = db.execute(
            "SELECT * FROM autonomy_cycles WHERE cycle_date = ?",
            (cycle_day.isoformat(),),
        ).fetchone()
    return dict(row) if row else None


def _resolve_cycle_clock(
    cycle_day: date | None,
    now: datetime | None,
) -> tuple[date, datetime]:
    if now is not None:
        dt = now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)
        return cycle_day or dt.date(), dt
    if cycle_day is not None:
        return cycle_day, datetime.combine(cycle_day, time.min, tzinfo=timezone.utc)
    dt = datetime.now(timezone.utc)
    return dt.date(), dt


def _within_cooldown(
    existing: dict[str, object] | None,
    current_dt: datetime,
    now_explicit: bool,
    min_interval_hours: float,
) -> bool:
    if not existing or existing.get("status") not in {"completed", "model_unavailable"}:
        return False
    if not now_explicit:
        return True
    completed_at_raw = existing.get("completed_at")
    if not isinstance(completed_at_raw, str) or not completed_at_raw:
        return True
    completed_dt = datetime.fromisoformat(completed_at_raw)
    if completed_dt.tzinfo is None:
        completed_dt = completed_dt.replace(tzinfo=timezone.utc)
    return (current_dt - completed_dt) < timedelta(hours=min_interval_hours)


def _notify_if_low_vitality(
    organism_state: dict[str, object],
    db_path: Path | str = DB_PATH,
) -> None:
    condition = str(organism_state.get("condition", ""))
    if condition not in {"CRITICAL", "NEAR_EXTINCTION", "EXTINCT"}:
        return
    send_caretaker_alert(
        subject=f"myBud Vitality {condition}",
        body=(
            f"myBud vitality is {organism_state.get('vitality')}/100 ({condition}). "
            "Run `python main.py cycle --force` or `learn` to keep it alive."
        ),
        urgency="critical",
        db_path=db_path,
    )


def run_cycle(
    db_path: Path | str = DB_PATH,
    desktop_root: Path | str = DESKTOP_ROOT,
    cycle_day: date | None = None,
    now: datetime | None = None,
    client: ReflectionClient | Any | None = None,
    registry: ToolRegistry | None = None,
    journal_root: Path | str = JOURNAL_ROOT,
    force: bool = False,
    min_interval_hours: float = DEFAULT_CYCLE_COOLDOWN_HOURS,
    ignore_resource_guard: bool = False,
) -> dict[str, object]:
    now_explicit = now is not None or cycle_day is None
    cycle_day, current_dt = _resolve_cycle_clock(cycle_day, now)
    initialize(db_path, today=cycle_day, now=current_dt)
    _ensure_cycle_table(db_path)

    try:
        require_alive(db_path)
        survival_report = evaluate(db_path, today=cycle_day, now=current_dt)
        require_alive(db_path)
    except ExtinctError:
        organism_state, _ = survival_status(db_path)
        _notify_if_low_vitality(organism_state, db_path)
        raise

    if not force and not ignore_resource_guard:
        budget = check_resource_budget()
        if not budget["ok"]:
            organism_state, _ = survival_status(db_path)
            _notify_if_low_vitality(organism_state, db_path)
            return {
                "date": cycle_day.isoformat(),
                "status": "deferred_low_resources",
                "vitality": organism_state["vitality"],
                "condition": organism_state["condition"],
                "resource_budget": budget,
            }

    with connect(db_path) as db:
        existing_row = db.execute(
            "SELECT * FROM autonomy_cycles WHERE cycle_date = ?",
            (cycle_day.isoformat(),),
        ).fetchone()
        existing = dict(existing_row) if existing_row else None
        if not force and _within_cooldown(existing, current_dt, now_explicit, min_interval_hours):
            journal = write_cycle_note(existing, journal_root) if existing else None
            return {
                "date": cycle_day.isoformat(),
                "status": "already_completed",
                "journal": journal,
            }

        db.execute(
            """
            INSERT INTO autonomy_cycles
            (cycle_date, status, reflection_status, started_at)
            VALUES (?, 'running', 'UNVERIFIED', ?)
            ON CONFLICT(cycle_date) DO UPDATE SET
                status = 'running',
                error = NULL,
                started_at = excluded.started_at,
                completed_at = NULL
            """,
            (cycle_day.isoformat(), current_dt.isoformat()),
        )

    active_client = client or get_brain_client()
    active_registry = registry or build_default_registry(db_path=db_path)
    planned_path_info: dict[str, Any] | None = None
    executed_step_info: dict[str, Any] | None = None
    self_score_info: dict[str, Any] | None = None
    task_doc: dict[str, Any] | None = None
    path_doc: dict[str, Any] | None = None

    try:
        system_snapshot = collect_system_snapshot()
        system_snapshot["mint"] = collect_mint_snapshot(include_commands=False)
        desktop_report = observe_permitted_roots(db_path=db_path, default_root=desktop_root)
        desktop_report.pop("changed_paths", None)
        obsidian_reports = [
            observe_obsidian(vault, db_path)
            for vault in approved_vaults(db_path)
        ]
        desktop_report["obsidian_vaults"] = obsidian_reports
        changed_documents, reviewed_fingerprints = _unreviewed_documents(
            db_path,
            limit=MAX_CHANGED_DOCUMENTS_PER_CYCLE,
        )
        desktop_report["reviewed_paths"] = [
            {"source": document.source, "path": document.path}
            for document in changed_documents
        ]

        reflection = ""
        status_value = "completed"
        reflection_status = "UNVERIFIED"
        error_message: str | None = None

        try:
            if hasattr(active_client, "chat"):
                active_paths = list_learning_paths(db_path, status="active")
                if len(active_paths) == 0 or (
                    len(active_paths) < MAX_ACTIVE_PATHS
                    and get_next_pending_step(db_path) is None
                ):
                    mint_info = system_snapshot.get("mint") if isinstance(system_snapshot, dict) else {}
                    plan_context = {
                        "os": mint_info.get("distro") if isinstance(mint_info, dict) else system_snapshot.get("operating_system"),
                        "desktop_env": mint_info.get("desktop_environment") if isinstance(mint_info, dict) else None,
                        "desktop_files": {
                            "indexed": desktop_report.get("indexed", 0),
                            "updated": desktop_report.get("updated", 0),
                            "unchanged": desktop_report.get("unchanged", 0),
                        },
                        "changed_documents": [
                            {"source": d.source, "path": d.path, "excerpt": d.excerpt[:180]}
                            for d in changed_documents
                        ],
                    }
                    new_path = plan_learning_path(
                        client=active_client,
                        db_path=db_path,
                        context=plan_context,
                    )
                    path_doc = write_learning_path_doc(new_path, journal_root)
                    planned_path_info = {
                        "id": new_path.id,
                        "title": new_path.title,
                        "steps": len(new_path.steps),
                    }

                next_item = get_next_pending_step(db_path)
                if next_item is not None:
                    active_path, next_step = next_item
                    task_run = run_task(
                        goal=next_step.task_prompt,
                        client=active_client,
                        registry=active_registry,
                        db_path=db_path,
                        context_notes=(
                            f"Learning Path: {active_path.title}\n"
                            f"Path Goal: {active_path.goal}\n"
                            f"Step Objective: {next_step.objective}"
                        ),
                        path_id=active_path.id,
                        step_id=next_step.id,
                    )
                    self_score_info = self_score_step(
                        client=active_client,
                        step=next_step,
                        task_run=task_run,
                        db_path=db_path,
                        now=current_dt,
                    )
                    if self_score_info.get("passed"):
                        reflection_status = "SELF_VERIFIED"
                    task_doc = write_task_report(
                        task_run,
                        journal_root=journal_root,
                        self_score=self_score_info,
                    )
                    updated_path = get_learning_path(active_path.id, db_path)
                    path_doc = write_learning_path_doc(updated_path, journal_root)
                    executed_step_info = {
                        "path_id": active_path.id,
                        "step_id": next_step.id,
                        "task_id": task_run.id,
                        "task_status": task_run.status,
                        "summary": task_run.summary,
                    }

            if hasattr(active_client, "ask"):
                prompt = (
                    "You are running one autonomous learning cycle for myBud. Summarize direct "
                    "observations from the changed local notes and any completed learning-path task. "
                    "List at most 3 next questions worth exploring.\n\n"
                    "System summary (JSON):\n"
                    + json.dumps(
                        {
                            "os": system_snapshot.get("operating_system"),
                            "mem_available_bytes": system_snapshot.get("memory_available_bytes"),
                            "survival": survival_report,
                            "planned_path": planned_path_info,
                            "executed_step": executed_step_info,
                            "self_score": self_score_info,
                        },
                        ensure_ascii=False,
                    )
                )
                reflection = active_client.ask(prompt, documents=changed_documents)
            elif executed_step_info:
                reflection = str(executed_step_info.get("summary") or "Cycle task completed.")
        except OllamaError as error:
            reflection = ""
            status_value = "model_unavailable"
            reflection_status = "NOT_GENERATED"
            error_message = str(error)

        with connect(db_path) as db:
            if status_value == "completed" and (reflection or executed_step_info):
                db.executemany(
                    """
                    INSERT OR IGNORE INTO autonomy_document_reviews
                    (path, fingerprint, cycle_date)
                    VALUES (?, ?, ?)
                    """,
                    [
                        (path, fingerprint, cycle_day.isoformat())
                        for path, fingerprint in reviewed_fingerprints
                    ],
                )
            db.execute(
                """
                UPDATE autonomy_cycles
                SET status = ?, reflection_status = ?, system_snapshot = ?,
                    desktop_report = ?, reflection = ?, error = ?, completed_at = ?
                WHERE cycle_date = ?
                """,
                (
                    status_value,
                    reflection_status,
                    json.dumps(system_snapshot, ensure_ascii=False),
                    json.dumps(desktop_report, ensure_ascii=False),
                    reflection,
                    error_message,
                    current_dt.isoformat(),
                    cycle_day.isoformat(),
                ),
            )
    except ExtinctError:
        raise
    except Exception as error:
        with connect(db_path) as db:
            db.execute(
                """
                UPDATE autonomy_cycles
                SET status = 'failed', error = ?, completed_at = ?
                WHERE cycle_date = ?
                """,
                (
                    f"{type(error).__name__}: {error}",
                    current_dt.isoformat(),
                    cycle_day.isoformat(),
                ),
            )
        return {
            "date": cycle_day.isoformat(),
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
        }

    organism_state, _ = survival_status(db_path)
    _notify_if_low_vitality(organism_state, db_path)
    consolidation_info: dict[str, Any] | None = None
    if status_value == "completed" and hasattr(active_client, "chat"):
        try:
            consolidation_info = consolidate_memory(
                db_path=db_path,
                client=active_client,
                min_tasks=10,
            )
        except Exception:
            consolidation_info = None
    journal = None
    execution_journal = None
    cycle_id = current_dt.strftime("%Y%m%dT%H%M%SZ")
    try:
        cycle_record = _get_cycle_record(db_path, cycle_day)
        if cycle_record:
            journal = write_cycle_note(cycle_record, journal_root)
        execution_journal = write_cycle_execution_note(
            {
                "cycle_id": cycle_id,
                "date": cycle_day.isoformat(),
                "status": status_value,
                "vitality": organism_state["vitality"],
                "condition": organism_state["condition"],
                "planned_path": planned_path_info,
                "executed_step": executed_step_info,
                "self_score": self_score_info,
                "reflection": reflection,
            },
            journal_root=journal_root,
        )
    except (OSError, ValueError) as error:
        journal = {"error": f"{type(error).__name__}: {error}"}

    return {
        "date": cycle_day.isoformat(),
        "cycle_id": cycle_id,
        "status": status_value,
        "reflection_status": reflection_status,
        "vitality": organism_state["vitality"],
        "condition": organism_state["condition"],
        "desktop": desktop_report,
        "changed_documents_considered": len(changed_documents),
        "planned_path": planned_path_info,
        "executed_step": executed_step_info,
        "self_score": self_score_info,
        "task_report": task_doc,
        "path_doc": path_doc,
        "reflection": reflection,
        "journal": journal,
        "execution_journal": execution_journal,
        "consolidation": consolidation_info,
        "error": error_message,
    }
