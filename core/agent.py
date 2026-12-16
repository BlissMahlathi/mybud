import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from brain.ollama import OllamaResponse
from brain.provider import get_brain_client
from core.caretaker import get_caretaker
from core.survival import DB_PATH, connect, require_alive
from core.tools import ToolRegistry, build_default_registry

DEFAULT_MAX_STEPS = 8


class ChatClient(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        format_json: bool = False,
        max_predict: int = 1024,
    ) -> OllamaResponse: ...


@dataclass(frozen=True)
class TaskStepRecord:
    step_index: int
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    success: bool
    assistant_note: str


@dataclass(frozen=True)
class TaskRun:
    id: int
    goal: str
    status: str
    summary: str
    steps: tuple[TaskStepRecord, ...]
    started_at: str
    completed_at: str | None
    path_id: int | None = None
    step_id: int | None = None
    error: str | None = None


def ensure_task_tables(db_path: Path | str = DB_PATH) -> None:
    with connect(db_path) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS task_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                goal TEXT NOT NULL,
                status TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                path_id INTEGER,
                step_id INTEGER,
                error TEXT,
                started_at TEXT NOT NULL,
                completed_at TEXT
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS task_steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id INTEGER NOT NULL,
                step_index INTEGER NOT NULL,
                tool_name TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                result_json TEXT NOT NULL,
                success INTEGER NOT NULL CHECK(success IN (0, 1)),
                assistant_note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY(task_id) REFERENCES task_runs(id)
            )
            """
        )


def _load_task_run(db_path: Path | str, task_id: int) -> TaskRun:
    with connect(db_path) as db:
        row = db.execute("SELECT * FROM task_runs WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            raise ValueError(f"Task {task_id} not found")
        step_rows = db.execute(
            "SELECT * FROM task_steps WHERE task_id = ? ORDER BY step_index, id",
            (task_id,),
        ).fetchall()
    steps = tuple(
        TaskStepRecord(
            step_index=step["step_index"],
            tool_name=step["tool_name"],
            arguments=json.loads(step["arguments_json"]),
            result=json.loads(step["result_json"]),
            success=bool(step["success"]),
            assistant_note=step["assistant_note"],
        )
        for step in step_rows
    )
    return TaskRun(
        id=row["id"],
        goal=row["goal"],
        status=row["status"],
        summary=row["summary"],
        steps=steps,
        started_at=row["started_at"],
        completed_at=row["completed_at"],
        path_id=row["path_id"],
        step_id=row["step_id"],
        error=row["error"],
    )


def get_recent_tasks(
    db_path: Path | str = DB_PATH,
    limit: int = 10,
) -> list[TaskRun]:
    ensure_task_tables(db_path)
    with connect(db_path) as db:
        rows = db.execute(
            "SELECT id FROM task_runs ORDER BY id DESC LIMIT ?",
            (max(1, limit),),
        ).fetchall()
    return [_load_task_run(db_path, row["id"]) for row in rows]


def run_task(
    goal: str,
    client: ChatClient | None = None,
    registry: ToolRegistry | None = None,
    db_path: Path | str = DB_PATH,
    max_steps: int = DEFAULT_MAX_STEPS,
    context_notes: str = "",
    path_id: int | None = None,
    step_id: int | None = None,
) -> TaskRun:
    goal = goal.strip()
    if not goal:
        raise ValueError("Task goal must not be empty")

    require_alive(db_path)
    ensure_task_tables(db_path)

    active_client = client or get_brain_client()
    active_registry = registry or build_default_registry(db_path=db_path)
    tools_schema = active_registry.to_ollama_tools()
    started_at = datetime.now(timezone.utc).isoformat()

    with connect(db_path) as db:
        cursor = db.execute(
            """
            INSERT INTO task_runs (goal, status, summary, path_id, step_id, started_at)
            VALUES (?, 'running', '', ?, ?, ?)
            """,
            (goal, path_id, step_id, started_at),
        )
        task_id = int(cursor.lastrowid)

    home_dir = Path.home()
    experiments_dir = home_dir / "myBud/experiments"
    caretaker = get_caretaker(db_path)
    caretaker_line = ""
    if caretaker:
        caretaker_line = (
            f"Caretaker profile: github={caretaker.get('github')}, "
            f"email={caretaker.get('email')}, phone={caretaker.get('phone')}. "
        )

    system_prompt = (
        "You are myBud, an autonomous local agent executing a concrete task on the user's machine. "
        f"Home directory: {home_dir}. Workspace scripts directory: {experiments_dir}. "
        f"{caretaker_line}"
        "Use the provided tools to inspect files, run commands, create or edit scripts/notes, and verify your work. "
        f"NEVER use placeholder paths like '/path/to/...' — write new scripts/files inside {experiments_dir} or {home_dir}. "
        "NEVER guess or invent personal details, emails, file paths, or command results that did not appear in tool outputs. "
        "Only call open_desktop_target or notify_user when the task explicitly asks to open a URL/file or send a notification. "
        "If the caretaker profile or prior tool output already gives the verified answer, reply directly in plain text without extra tool calls. "
        f"Available tools: {', '.join(active_registry.names())}. "
        "If you call a tool, either emit a native tool call or respond ONLY with valid JSON: "
        '{"tool": "<name>", "arguments": {...}}. '
        "When the task is complete and verified, respond in plain text (not JSON) summarizing "
        "exact actions taken, files modified, commands run, and verified results."
    )
    user_message = f"Task goal:\n{goal}"
    if context_notes.strip():
        user_message += f"\n\nContext:\n{context_notes.strip()}"

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    final_summary = ""
    status_value = "completed"
    error_message: str | None = None
    any_step_executed = False
    last_step_ok = True
    malformed_retries = 0
    seen_calls: dict[tuple[str, str], int] = {}
    force_text_next = False

    try:
        for step_index in range(1, max(1, max_steps) + 1):
            response = active_client.chat(
                messages,
                tools=None if force_text_next else tools_schema,
            )
            if not response.tool_calls or (
                force_text_next
                and all(
                    seen_calls.get(
                        (c.name, json.dumps(c.arguments, sort_keys=True, ensure_ascii=False)),
                        0,
                    )
                    >= 1
                    for c in response.tool_calls
                )
            ):
                raw_text = response.content.strip()
                if force_text_next and response.tool_calls:
                    final_summary = (
                        f"Stopped repeated tool loop after {len(seen_calls)} distinct tool calls."
                    )
                    break
                looks_like_broken_tool_json = (
                    '"tool"' in raw_text or '"arguments"' in raw_text
                ) and raw_text.lstrip().startswith(("{", "```"))
                if looks_like_broken_tool_json and malformed_retries < 1 and step_index < max_steps:
                    malformed_retries += 1
                    messages.append({"role": "assistant", "content": raw_text})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your tool call JSON was invalid (likely unescaped quotes). "
                                "Either fix the JSON escaping and retry the tool call, or summarize in plain text."
                            ),
                        }
                    )
                    continue

                final_summary = raw_text or "Task finished without summary."
                if any_step_executed and not last_step_ok and raw_text.lstrip().startswith(("{", "```")):
                    status_value = "failed"
                break

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response.content,
                "tool_calls": [
                    {
                        "id": call.call_id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call.arguments,
                        },
                    }
                    for call in response.tool_calls
                ],
            }
            messages.append(assistant_msg)

            for call in response.tool_calls:
                call_sig = (call.name, json.dumps(call.arguments, sort_keys=True, ensure_ascii=False))
                repeat_count = seen_calls.get(call_sig, 0)
                seen_calls[call_sig] = repeat_count + 1
                if repeat_count >= 1:
                    result = {
                        "ok": False,
                        "error": "Duplicate tool call blocked; already executed with identical arguments.",
                    }
                    force_text_next = True
                else:
                    result = active_registry.execute(call.name, call.arguments)
                success = bool(result.get("ok", False))
                any_step_executed = True
                last_step_ok = success
                with connect(db_path) as db:
                    db.execute(
                        """
                        INSERT INTO task_steps
                        (task_id, step_index, tool_name, arguments_json, result_json,
                         success, assistant_note, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            task_id,
                            step_index,
                            call.name,
                            json.dumps(call.arguments, ensure_ascii=False),
                            json.dumps(result, ensure_ascii=False),
                            int(success),
                            response.content[:500],
                            datetime.now(timezone.utc).isoformat(),
                        ),
                    )
                messages.append(
                    {
                        "role": "tool",
                        "name": call.name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
                if repeat_count >= 1:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Duplicate tool call was blocked. Do not call tools again; "
                                "summarize what you found in plain text now."
                            ),
                        }
                    )
        else:
            status_value = "max_steps_reached"
            final_summary = (
                f"Reached step limit ({max_steps}) while working on: {goal}."
            )
    except Exception as error:
        status_value = "failed"
        error_message = f"{type(error).__name__}: {error}"
        final_summary = f"Task failed: {error_message}"

    completed_at = datetime.now(timezone.utc).isoformat()
    with connect(db_path) as db:
        db.execute(
            """
            UPDATE task_runs
            SET status = ?, summary = ?, error = ?, completed_at = ?
            WHERE id = ?
            """,
            (status_value, final_summary, error_message, completed_at, task_id),
        )
    return _load_task_run(db_path, task_id)


def task_run_to_dict(task_run: TaskRun) -> dict[str, Any]:
    return asdict(task_run)
