import json
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from core.caretaker import get_caretaker
from core.survival import DB_PATH
from memory.executable_skills import (
    SKILLS_BIN_DIR,
    execute_skill_tool,
    list_executable_skills,
    save_executable_skill,
)
from memory.knowledge import search_knowledge
from memory.skills import save_candidate_skill, search_approved_skills
from perception.desktop import list_read_roots, search_desktop
from perception.mint import collect_mint_snapshot
from perception.obsidian import search_obsidian

BACKUP_ROOT = Path.home() / ".local/share/myBud/backups"
MAX_SHELL_OUTPUT_CHARS = 6000
MAX_READ_CHARS = 8000
DEFAULT_SHELL_TIMEOUT = 60
MAX_SHELL_TIMEOUT = 300


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]

    def to_ollama_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def to_ollama_tools(self) -> list[dict[str, Any]]:
        return [spec.to_ollama_tool() for spec in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        try:
            result = spec.handler(arguments or {})
            if "ok" not in result:
                result["ok"] = True
            return result
        except Exception as error:
            return {"ok": False, "error": f"{type(error).__name__}: {error}"}


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def _backup_existing(target: Path, backup_root: Path) -> str | None:
    if not target.is_file():
        return None
    backup_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_path = backup_root / f"{timestamp}-{uuid.uuid4().hex}-{target.name}.bak"
    shutil.copy2(target, backup_path)
    return str(backup_path)


def _resolve_path(raw_path: str, default_root: Path | None = None) -> Path:
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        base = default_root or Path.cwd()
        candidate = base / candidate
    return Path(os.path.abspath(candidate))


def build_default_registry(
    db_path: Path | str = DB_PATH,
    default_cwd: Path | str | None = None,
    backup_root: Path | str = BACKUP_ROOT,
    skills_dir: Path | str = SKILLS_BIN_DIR,
) -> ToolRegistry:
    work_dir = Path(default_cwd).expanduser() if default_cwd else Path.cwd()
    backups = Path(backup_root).expanduser()
    skills_root = Path(skills_dir).expanduser()
    registry = ToolRegistry()

    def handle_run_shell(args: dict[str, Any]) -> dict[str, Any]:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        raw_cwd = args.get("cwd")
        cwd = _resolve_path(raw_cwd, work_dir) if isinstance(raw_cwd, str) and raw_cwd.strip() else work_dir
        if not cwd.is_dir():
            raise NotADirectoryError(f"cwd does not exist: {cwd}")
        timeout_val = args.get("timeout", DEFAULT_SHELL_TIMEOUT)
        try:
            timeout = max(1, min(MAX_SHELL_TIMEOUT, int(timeout_val)))
        except (TypeError, ValueError):
            timeout = DEFAULT_SHELL_TIMEOUT

        completed = subprocess.run(
            command,
            shell=True,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "ok": completed.returncode == 0,
            "exit_code": completed.returncode,
            "cwd": str(cwd),
            "stdout": _truncate(completed.stdout, MAX_SHELL_OUTPUT_CHARS),
            "stderr": _truncate(completed.stderr, MAX_SHELL_OUTPUT_CHARS),
        }

    def handle_read_file(args: dict[str, Any]) -> dict[str, Any]:
        raw_path = args.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("path must be a non-empty string")
        target = _resolve_path(raw_path, work_dir)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {target}")
        start_line = max(1, int(args.get("start_line", 1)))
        max_lines = max(1, min(400, int(args.get("max_lines", 200))))
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        selected = lines[start_line - 1 : start_line - 1 + max_lines]
        numbered = "\n".join(
            f"{start_line + offset}: {line}" for offset, line in enumerate(selected)
        )
        return {
            "ok": True,
            "path": str(target),
            "total_lines": len(lines),
            "start_line": start_line,
            "end_line": start_line + len(selected) - 1 if selected else start_line - 1,
            "content": _truncate(numbered, MAX_READ_CHARS),
        }

    def handle_write_file(args: dict[str, Any]) -> dict[str, Any]:
        raw_path = args.get("path")
        content = args.get("content")
        append = bool(args.get("append", False))
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("path must be a non-empty string")
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        target = _resolve_path(raw_path, work_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        backup_path = _backup_existing(target, backups)
        if append and target.exists():
            existing = target.read_text(encoding="utf-8")
            target.write_text(existing + content, encoding="utf-8")
        else:
            target.write_text(content, encoding="utf-8")
        return {
            "ok": True,
            "path": str(target),
            "bytes_written": len(content.encode("utf-8")),
            "backup_path": backup_path,
            "appended": append,
        }

    def handle_edit_file(args: dict[str, Any]) -> dict[str, Any]:
        raw_path = args.get("path")
        target_text = args.get("target")
        replacement = args.get("replacement")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("path must be a non-empty string")
        if not isinstance(target_text, str) or not target_text:
            raise ValueError("target must be a non-empty string")
        if not isinstance(replacement, str):
            raise ValueError("replacement must be a string")
        file_path = _resolve_path(raw_path, work_dir)
        if not file_path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")
        original = file_path.read_text(encoding="utf-8")
        occurrences = original.count(target_text)
        if occurrences == 0:
            return {"ok": False, "path": str(file_path), "error": "target text not found in file"}
        backup_path = _backup_existing(file_path, backups)
        updated = original.replace(target_text, replacement, 1)
        file_path.write_text(updated, encoding="utf-8")
        return {
            "ok": True,
            "path": str(file_path),
            "occurrences_found": occurrences,
            "backup_path": backup_path,
        }

    def handle_list_dir(args: dict[str, Any]) -> dict[str, Any]:
        raw_path = args.get("path", ".")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raw_path = "."
        target = _resolve_path(raw_path, work_dir)
        if not target.is_dir():
            raise NotADirectoryError(f"Directory not found: {target}")
        max_entries = max(1, min(300, int(args.get("max_entries", 100))))
        entries = []
        for entry in sorted(target.iterdir(), key=lambda item: (not item.is_dir(), item.name.casefold())):
            entries.append(
                {
                    "name": entry.name,
                    "type": "dir" if entry.is_dir() else "file",
                }
            )
            if len(entries) >= max_entries:
                break
        return {"ok": True, "path": str(target), "entries": entries}

    def handle_search_memory(args: dict[str, Any]) -> dict[str, Any]:
        query = args.get("query")
        if isinstance(query, dict):
            query = query.get("query")
        if not isinstance(query, str) or not query.strip():
            caretaker = get_caretaker(db_path)
            read_roots = [r["root"] for r in list_read_roots(db_path)]
            return {
                "ok": True,
                "caretaker": caretaker,
                "permitted_read_roots": read_roots,
                "memories": [],
                "documents": [],
                "skills": [],
            }
        memories = [
            {
                "concept": m.concept,
                "source": m.source,
                "evidence": m.evidence[:400],
                "learned_on": m.learned_on,
            }
            for m in search_knowledge(query, db_path=db_path, limit=5)
        ]
        desktop_hits = [
            {"source": d.source, "path": d.path, "excerpt": d.excerpt[:400]}
            for d in search_desktop(query, db_path=db_path, limit=3)
        ]
        obsidian_hits = [
            {"source": d.source, "path": d.path, "excerpt": d.excerpt[:400]}
            for d in search_obsidian(query, db_path=db_path, limit=3)
        ]
        skills = [
            {"id": s.id, "name": s.name, "trigger": s.trigger, "workflow": list(s.workflow)}
            for s in search_approved_skills(query, db_path=db_path, limit=3)
        ]
        caretaker = get_caretaker(db_path)
        read_roots = [r["root"] for r in list_read_roots(db_path)]
        return {
            "ok": True,
            "caretaker": caretaker,
            "permitted_read_roots": read_roots,
            "memories": memories,
            "documents": desktop_hits + obsidian_hits,
            "skills": skills,
        }

    def handle_create_skill_candidate(args: dict[str, Any]) -> dict[str, Any]:
        skill = save_candidate_skill(
            {
                "name": args.get("name"),
                "trigger": args.get("trigger"),
                "workflow": args.get("workflow"),
                "verification": args.get("verification"),
            },
            source_task=str(args.get("source_task") or "autonomous task"),
            db_path=db_path,
        )
        return {
            "ok": True,
            "skill_id": skill.id,
            "name": skill.name,
            "status": skill.status,
        }

    def _register_skill_spec(skill) -> None:
        skill_name = skill.name

        def _skill_handler(args: dict[str, Any], _name: str = skill_name) -> dict[str, Any]:
            return execute_skill_tool(_name, args, db_path=db_path)

        registry.register(
            ToolSpec(
                name=skill_name,
                description=f"[Self-built skill] {skill.description}",
                parameters=skill.parameters,
                handler=_skill_handler,
            )
        )

    def handle_build_executable_skill(args: dict[str, Any]) -> dict[str, Any]:
        skill = save_executable_skill(
            name=str(args.get("name", "")),
            description=str(args.get("description", "")),
            code=str(args.get("code", "")),
            parameters_schema=args.get("parameters_schema"),
            test_code=args.get("test_code"),
            skills_dir=skills_root,
            db_path=db_path,
        )
        if skill.verified:
            _register_skill_spec(skill)
        return {
            "ok": skill.verified,
            "skill_id": skill.id,
            "name": skill.name,
            "verified": skill.verified,
            "script_path": skill.script_path,
            "verification_output": skill.verification_output,
        }

    def handle_list_executable_skills(_args: dict[str, Any]) -> dict[str, Any]:
        skills = list_executable_skills(db_path=db_path)
        return {
            "ok": True,
            "skills": [
                {
                    "name": s.name,
                    "description": s.description,
                    "verified": s.verified,
                    "use_count": s.use_count,
                    "success_count": s.success_count,
                    "script_path": s.script_path,
                }
                for s in skills
            ],
        }

    def handle_inspect_mint_environment(_args: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True, "mint": collect_mint_snapshot()}

    def handle_notify_user(args: dict[str, Any]) -> dict[str, Any]:
        title = str(args.get("title", "myBud")).strip() or "myBud"
        message = str(args.get("message", "")).strip()
        if not message:
            raise ValueError("message must not be empty")
        urgency = str(args.get("urgency", "normal")).strip().casefold()
        if urgency not in {"low", "normal", "critical"}:
            urgency = "normal"
        binary = shutil.which("notify-send")
        if not binary:
            return {"ok": False, "error": "notify-send is not installed"}
        completed = subprocess.run(
            [binary, "-u", urgency, title, message],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return {
            "ok": completed.returncode == 0,
            "exit_code": completed.returncode,
            "stderr": completed.stderr.strip(),
        }

    def handle_open_desktop_target(args: dict[str, Any]) -> dict[str, Any]:
        target = str(args.get("target", "")).strip()
        if not target:
            raise ValueError("target must not be empty")
        if target.endswith(".desktop") and "/" not in target:
            launcher = shutil.which("gtk-launch")
            if not launcher:
                return {"ok": False, "error": "gtk-launch is not installed"}
            cmd = [launcher, target]
        else:
            opener = shutil.which("xdg-open")
            if not opener:
                return {"ok": False, "error": "xdg-open is not installed"}
            cmd = [opener, str(_resolve_path(target, work_dir)) if not target.startswith(("http://", "https://")) else target]
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return {"ok": True, "launched": cmd}

    def handle_clipboard_read(_args: dict[str, Any]) -> dict[str, Any]:
        candidates = (
            (["xclip", "-o", "-selection", "clipboard"], "xclip"),
            (["xsel", "--clipboard", "--output"], "xsel"),
            (["wl-paste", "--no-newline"], "wl-paste"),
        )
        for cmd, tool_name in candidates:
            if shutil.which(tool_name):
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                return {
                    "ok": res.returncode == 0,
                    "tool": tool_name,
                    "text": _truncate(res.stdout, MAX_READ_CHARS),
                }
        return {"ok": False, "error": "No clipboard reader (xclip/xsel/wl-paste) found"}

    def handle_clipboard_write(args: dict[str, Any]) -> dict[str, Any]:
        text = args.get("text")
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        candidates = (
            (["xclip", "-i", "-selection", "clipboard"], "xclip"),
            (["xsel", "--clipboard", "--input"], "xsel"),
            (["wl-copy"], "wl-copy"),
        )
        for cmd, tool_name in candidates:
            if shutil.which(tool_name):
                res = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=5)
                return {"ok": res.returncode == 0, "tool": tool_name}
        return {"ok": False, "error": "No clipboard writer (xclip/xsel/wl-copy) found"}

    registry.register(
        ToolSpec(
            name="run_shell",
            description="Execute a local shell command and capture exit code, stdout, and stderr.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "cwd": {"type": "string", "description": "Optional working directory."},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 60)."},
                },
                "required": ["command"],
            },
            handler=handle_run_shell,
        )
    )
    registry.register(
        ToolSpec(
            name="read_file",
            description="Read lines from a local text file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read."},
                    "start_line": {"type": "integer", "description": "1-based start line."},
                    "max_lines": {"type": "integer", "description": "Maximum lines to read."},
                },
                "required": ["path"],
            },
            handler=handle_read_file,
        )
    )
    registry.register(
        ToolSpec(
            name="write_file",
            description="Write or append UTF-8 text to a local file (backs up existing files).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Destination file path."},
                    "content": {"type": "string", "description": "Text content to write."},
                    "append": {"type": "boolean", "description": "Append instead of overwriting."},
                },
                "required": ["path", "content"],
            },
            handler=handle_write_file,
        )
    )
    registry.register(
        ToolSpec(
            name="edit_file",
            description="Replace the first matching target substring in an existing UTF-8 file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to edit."},
                    "target": {"type": "string", "description": "Exact existing text to replace."},
                    "replacement": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "target", "replacement"],
            },
            handler=handle_edit_file,
        )
    )
    registry.register(
        ToolSpec(
            name="list_dir",
            description="List files and directories inside a local path.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default '.')."},
                    "max_entries": {"type": "integer", "description": "Max entries to return."},
                },
            },
            handler=handle_list_dir,
        )
    )
    registry.register(
        ToolSpec(
            name="search_memory",
            description="Search myBud's validated memories, indexed Desktop/Obsidian notes, and approved skills.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search keywords."},
                },
                "required": ["query"],
            },
            handler=handle_search_memory,
        )
    )
    registry.register(
        ToolSpec(
            name="create_skill_candidate",
            description="Save a reusable plain-language workflow skill candidate learned from a task.",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "trigger": {"type": "string"},
                    "workflow": {"type": "array", "items": {"type": "string"}},
                    "verification": {"type": "array", "items": {"type": "string"}},
                    "source_task": {"type": "string"},
                },
                "required": ["name", "trigger", "workflow", "verification"],
            },
            handler=handle_create_skill_candidate,
        )
    )
    registry.register(
        ToolSpec(
            name="build_executable_skill",
            description=(
                "Write, verify, and permanently register a new Python tool script in skills_bin/. "
                "The script should read JSON args from sys.argv[1] (or stdin) and print JSON output."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "snake_case tool name."},
                    "description": {"type": "string", "description": "What this tool does."},
                    "code": {"type": "string", "description": "Python script source code."},
                    "parameters_schema": {"type": "object", "description": "JSON Schema for arguments."},
                    "test_code": {"type": "string", "description": "Optional Python test script that exits 0 on pass."},
                },
                "required": ["name", "description", "code"],
            },
            handler=handle_build_executable_skill,
        )
    )
    registry.register(
        ToolSpec(
            name="list_executable_skills",
            description="List all self-built Python executable skill tools and their verification/usage stats.",
            parameters={"type": "object", "properties": {}},
            handler=handle_list_executable_skills,
        )
    )
    registry.register(
        ToolSpec(
            name="inspect_mint_environment",
            description="Inspect Linux Mint desktop environment, running user services, Flatpaks, and ~/.config app directories.",
            parameters={"type": "object", "properties": {}},
            handler=handle_inspect_mint_environment,
        )
    )
    registry.register(
        ToolSpec(
            name="notify_user",
            description="Send a desktop notification via notify-send on Linux Mint.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "message": {"type": "string"},
                    "urgency": {"type": "string", "enum": ["low", "normal", "critical"]},
                },
                "required": ["title", "message"],
            },
            handler=handle_notify_user,
        )
    )
    registry.register(
        ToolSpec(
            name="open_desktop_target",
            description="Open a local file, URL, or .desktop app via xdg-open or gtk-launch.",
            parameters={
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                },
                "required": ["target"],
            },
            handler=handle_open_desktop_target,
        )
    )
    registry.register(
        ToolSpec(
            name="clipboard_read",
            description="Read current desktop clipboard contents.",
            parameters={"type": "object", "properties": {}},
            handler=handle_clipboard_read,
        )
    )
    registry.register(
        ToolSpec(
            name="clipboard_write",
            description="Write text to the desktop clipboard.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            handler=handle_clipboard_write,
        )
    )

    for verified_skill in list_executable_skills(db_path=db_path, verified_only=True):
        _register_skill_spec(verified_skill)

    return registry
