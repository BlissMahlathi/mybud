import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.survival import DB_PATH, connect

SKILLS_BIN_DIR = Path.home() / "myBud/skills_bin"
SKILL_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,48}$")
RESERVED_TOOL_NAMES = {
    "run_shell",
    "read_file",
    "write_file",
    "edit_file",
    "list_dir",
    "search_memory",
    "create_skill_candidate",
    "build_executable_skill",
    "list_executable_skills",
    "notify_user",
    "open_desktop_target",
    "clipboard_read",
    "clipboard_write",
    "inspect_mint_environment",
}


@dataclass(frozen=True)
class ExecutableSkill:
    id: int
    name: str
    description: str
    script_path: str
    test_path: str | None
    parameters: dict[str, Any]
    verified: bool
    verification_output: str
    use_count: int
    success_count: int
    created_at: str


def ensure_executable_skill_table(db_path: Path | str = DB_PATH) -> None:
    with connect(db_path) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS executable_skills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                description TEXT NOT NULL,
                script_path TEXT NOT NULL,
                test_path TEXT,
                parameters_json TEXT NOT NULL,
                verified INTEGER NOT NULL DEFAULT 0 CHECK(verified IN (0, 1)),
                verification_output TEXT NOT NULL DEFAULT '',
                use_count INTEGER NOT NULL DEFAULT 0,
                success_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )


def _row_to_skill(row) -> ExecutableSkill:
    return ExecutableSkill(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        script_path=row["script_path"],
        test_path=row["test_path"],
        parameters=json.loads(row["parameters_json"]),
        verified=bool(row["verified"]),
        verification_output=row["verification_output"],
        use_count=row["use_count"],
        success_count=row["success_count"],
        created_at=row["created_at"],
    )


def save_executable_skill(
    name: str,
    description: str,
    code: str,
    parameters_schema: dict[str, Any] | None = None,
    test_code: str | None = None,
    skills_dir: Path | str = SKILLS_BIN_DIR,
    db_path: Path | str = DB_PATH,
) -> ExecutableSkill:
    cleaned_name = name.strip()
    if not SKILL_NAME_PATTERN.fullmatch(cleaned_name):
        raise ValueError("Skill name must match ^[a-z][a-z0-9_]{1,48}$")
    if cleaned_name in RESERVED_TOOL_NAMES:
        raise ValueError(f"Skill name '{cleaned_name}' collides with a built-in tool")

    cleaned_desc = " ".join(description.split())
    if not cleaned_desc:
        raise ValueError("description must not be empty")
    if not isinstance(code, str) or not code.strip():
        raise ValueError("code must not be empty")

    params = parameters_schema if isinstance(parameters_schema, dict) else {
        "type": "object",
        "properties": {},
    }
    if "type" not in params:
        params = {"type": "object", "properties": params}

    target_dir = Path(skills_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    script_path = target_dir / f"{cleaned_name}.py"
    script_path.write_text(code, encoding="utf-8")

    test_path: Path | None = None
    if isinstance(test_code, str) and test_code.strip():
        test_path = target_dir / f"test_{cleaned_name}.py"
        test_path.write_text(test_code, encoding="utf-8")

    # Verify syntax and execution
    compile_res = subprocess.run(
        [sys.executable, "-m", "py_compile", str(script_path)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if compile_res.returncode != 0:
        verified = False
        verification_output = f"py_compile failed: {compile_res.stderr.strip()}"
    else:
        verify_cmd = (
            [sys.executable, str(test_path)]
            if test_path is not None
            else [sys.executable, str(script_path), "{}"]
        )
        verify_res = subprocess.run(
            verify_cmd,
            cwd=str(target_dir),
            capture_output=True,
            text=True,
            timeout=30,
        )
        verified = verify_res.returncode == 0
        verification_output = (
            verify_res.stdout.strip() or verify_res.stderr.strip() or f"exit_code={verify_res.returncode}"
        )[:1500]

    ensure_executable_skill_table(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    with connect(db_path) as db:
        db.execute(
            """
            INSERT INTO executable_skills
            (name, description, script_path, test_path, parameters_json,
             verified, verification_output, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                description = excluded.description,
                script_path = excluded.script_path,
                test_path = excluded.test_path,
                parameters_json = excluded.parameters_json,
                verified = excluded.verified,
                verification_output = excluded.verification_output
            """,
            (
                cleaned_name,
                cleaned_desc,
                str(script_path),
                str(test_path) if test_path else None,
                json.dumps(params, ensure_ascii=False),
                int(verified),
                verification_output,
                now_iso,
            ),
        )
        row = db.execute(
            "SELECT * FROM executable_skills WHERE name = ?",
            (cleaned_name,),
        ).fetchone()
    return _row_to_skill(row)


def list_executable_skills(
    db_path: Path | str = DB_PATH,
    verified_only: bool = False,
) -> list[ExecutableSkill]:
    ensure_executable_skill_table(db_path)
    with connect(db_path) as db:
        if verified_only:
            rows = db.execute(
                "SELECT * FROM executable_skills WHERE verified = 1 ORDER BY id"
            ).fetchall()
        else:
            rows = db.execute("SELECT * FROM executable_skills ORDER BY id").fetchall()
    return [_row_to_skill(row) for row in rows]


def execute_skill_tool(
    name: str,
    arguments: dict[str, Any],
    db_path: Path | str = DB_PATH,
    timeout: int = 30,
) -> dict[str, Any]:
    ensure_executable_skill_table(db_path)
    with connect(db_path) as db:
        row = db.execute(
            "SELECT * FROM executable_skills WHERE name = ? AND verified = 1",
            (name,),
        ).fetchone()
    if row is None:
        return {"ok": False, "error": f"Verified executable skill '{name}' not found"}

    script_path = Path(row["script_path"])
    if not script_path.is_file():
        return {"ok": False, "error": f"Skill script missing: {script_path}"}

    args_json = json.dumps(arguments or {}, ensure_ascii=False)
    completed = subprocess.run(
        [sys.executable, str(script_path), args_json],
        input=args_json,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    ok = completed.returncode == 0
    with connect(db_path) as db:
        db.execute(
            """
            UPDATE executable_skills
            SET use_count = use_count + 1,
                success_count = success_count + ?
            WHERE name = ?
            """,
            (int(ok), name),
        )

    stdout = completed.stdout.strip()
    parsed_output: Any = stdout
    if stdout:
        try:
            parsed_output = json.loads(stdout)
        except json.JSONDecodeError:
            parsed_output = stdout[:4000]

    if isinstance(parsed_output, dict):
        return {"ok": ok, **parsed_output, "exit_code": completed.returncode}
    return {
        "ok": ok,
        "exit_code": completed.returncode,
        "output": parsed_output,
        "stderr": completed.stderr.strip()[:2000],
    }
