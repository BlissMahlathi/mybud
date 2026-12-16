import json
import os
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

JOURNAL_ROOT = Path.home() / "myBud/data/journal"


def _safe_reflection(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")
    return (slug[:max_len].rstrip("-")) or "item"


def _ensure_safe_dir(directory: Path) -> Path:
    root = directory.expanduser()
    if root.is_symlink():
        raise ValueError(f"journal directory must not be a symbolic link: {root}")
    root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    return root


def _format_snapshot(snapshot_text: str | None) -> str:
    if not snapshot_text:
        return "No system snapshot was recorded."
    try:
        snapshot = json.loads(snapshot_text)
    except json.JSONDecodeError:
        return "Snapshot data could not be decoded."

    network = snapshot.get("network", {})
    disk = snapshot.get("home_disk") or {}
    applications = snapshot.get("installed_applications", {})
    lines = [
        f"- Host: {snapshot.get('hostname', 'unknown')}",
        f"- OS: {snapshot.get('operating_system', 'unknown')}",
        f"- Architecture: {snapshot.get('architecture', 'unknown')}",
        f"- Total memory bytes: {snapshot.get('memory_total_bytes', 'unknown')}",
        f"- Home disk free bytes: {disk.get('free_bytes', 'unknown')}",
        f"- Active network interfaces: {network.get('active_interface_count', 'unknown')}",
        f"- Default route present: {network.get('has_default_route', 'unknown')}",
        f"- Installed application entries: {applications.get('count', 'unknown')}",
    ]
    for interface in network.get("interfaces", []):
        lines.append(
            "- Interface: "
            f"{interface.get('name', 'unknown')} ({interface.get('state', 'unknown')})"
        )
    return "\n".join(lines)


def render_cycle_note(cycle: dict[str, object]) -> str:
    cycle_day = date.fromisoformat(str(cycle["cycle_date"]))
    try:
        desktop_report = json.loads(cycle.get("desktop_report") or "{}")
    except json.JSONDecodeError:
        desktop_report = {}
    try:
        snapshot_text = cycle.get("system_snapshot")
        snapshot = json.loads(snapshot_text) if snapshot_text else {}
    except json.JSONDecodeError:
        snapshot = {}

    reviewed_paths = desktop_report.get("reviewed_paths", [])
    if reviewed_paths:
        reviewed_section = "\n".join(
            f"- {item.get('source', 'Local')}: `{item.get('path', 'unknown')}`"
            if isinstance(item, dict)
            else f"- `{item}`"
            for item in reviewed_paths
        )
    else:
        reviewed_section = "No Desktop files were reviewed in this cycle."

    reflection = str(cycle.get("reflection") or "").strip()
    if not reflection:
        reflection = "No model reflection was generated."

    return (
        f"# myBud cycle: {cycle_day.isoformat()}\n\n"
        "## Observed machine state\n\n"
        "Collected from local operating-system metadata; not independently audited.\n\n"
        f"{_format_snapshot(json.dumps(snapshot, ensure_ascii=False))}\n\n"
        "## Desktop index\n\n"
        f"- Indexed: {desktop_report.get('indexed', 0)}\n"
        f"- Updated: {desktop_report.get('updated', 0)}\n"
        f"- Unchanged: {desktop_report.get('unchanged', 0)}\n"
        f"- Skipped: {desktop_report.get('skipped', 0)}\n\n"
        "### Files reviewed\n\n"
        f"{reviewed_section}\n\n"
        "## Model reflection: UNVERIFIED\n\n"
        f"{_safe_reflection(reflection)}\n\n"
        "Model-generated text is a hypothesis or observation only. It is not "
        "validated knowledge and does not authorize actions or code changes.\n"
    )


def write_cycle_note(
    cycle: dict[str, object],
    journal_root: Path | str = JOURNAL_ROOT,
) -> dict[str, object]:
    day_text = str(cycle["cycle_date"])
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day_text):
        raise ValueError("cycle date must use YYYY-MM-DD format")
    date.fromisoformat(day_text)

    root = _ensure_safe_dir(Path(journal_root))
    target = root / f"{day_text}.md"
    content = render_cycle_note(cycle)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(target, flags, 0o600)
    except FileExistsError:
        return {"path": str(target), "created": False}

    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as note_file:
            note_file.write(content)
            note_file.flush()
            os.fsync(note_file.fileno())
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return {"path": str(target), "created": True}


def write_task_report(
    task_run: Any,
    journal_root: Path | str = JOURNAL_ROOT,
    self_score: dict[str, Any] | None = None,
) -> dict[str, object]:
    tasks_dir = _ensure_safe_dir(Path(journal_root) / "tasks")
    filename = f"task-{task_run.id:04d}-{_slugify(task_run.goal)}.md"
    target = tasks_dir / filename

    lines = [
        f"# Task #{task_run.id}: {task_run.goal}",
        "",
        f"- **Status**: `{task_run.status}`",
        f"- **Started**: `{task_run.started_at}`",
        f"- **Completed**: `{task_run.completed_at or 'in-progress'}`",
    ]
    if task_run.path_id is not None:
        lines.append(f"- **Learning Path**: Path #{task_run.path_id}, Step #{task_run.step_id}")
    if task_run.error:
        lines.append(f"- **Error**: `{task_run.error}`")

    lines.extend(["", "## Execution Steps", ""])
    if not task_run.steps:
        lines.append("No tool steps were executed.")
    else:
        for step in task_run.steps:
            status_tag = "OK" if step.success else "FAILED"
            lines.append(f"### Step {step.step_index}: `{step.tool_name}` ({status_tag})")
            lines.append("")
            if step.assistant_note:
                lines.append(f"Note: {_safe_reflection(step.assistant_note)}")
                lines.append("")
            lines.append("Arguments:")
            lines.append("```json")
            lines.append(json.dumps(step.arguments, indent=2, ensure_ascii=False))
            lines.append("```")
            lines.append("Result:")
            lines.append("```json")
            lines.append(json.dumps(step.result, indent=2, ensure_ascii=False)[:3000])
            lines.append("```")
            lines.append("")

    if self_score:
        lines.extend(
            [
                "## Self-Evaluation",
                "",
                f"- **Score**: {self_score.get('score')}/100 (passed={self_score.get('passed')})",
                f"- **Learned Concept**: {self_score.get('concept')}",
                f"- **Evidence**: {self_score.get('evidence')}",
                f"- **Assessment**: {self_score.get('assessment')}",
                "",
            ]
        )

    lines.extend(["## Final Summary", "", _safe_reflection(task_run.summary or ""), ""])
    target.write_text("\n".join(lines), encoding="utf-8")
    os.chmod(target, 0o600)
    return {"path": str(target), "task_id": task_run.id}


def write_learning_path_doc(
    path_record: Any,
    journal_root: Path | str = JOURNAL_ROOT,
) -> dict[str, object]:
    paths_dir = _ensure_safe_dir(Path(journal_root) / "paths")
    filename = f"path-{path_record.id:04d}-{_slugify(path_record.title)}.md"
    target = paths_dir / filename

    lines = [
        f"# Learning Path #{path_record.id}: {path_record.title}",
        "",
        f"- **Status**: `{path_record.status}`",
        f"- **Priority**: {path_record.priority}/5",
        f"- **Created**: `{path_record.created_at}`",
        f"- **Completed**: `{path_record.completed_at or 'active'}`",
        "",
        "## Goal",
        "",
        path_record.goal,
        "",
        "## Rationale",
        "",
        path_record.rationale,
        "",
        "## Steps",
        "",
    ]
    for step in path_record.steps:
        mark = "x" if step.status == "completed" else ("!" if step.status == "failed" else " ")
        lines.append(f"### [{mark}] Step {step.step_order}: {step.title} (`{step.status}`)")
        lines.append(f"- **Objective**: {step.objective}")
        lines.append(f"- **Task Prompt**: {step.task_prompt}")
        lines.append(f"- **Attempts**: {step.attempts}")
        if step.self_score is not None:
            lines.append(f"- **Self-Score**: {step.self_score}/100")
        if step.learned_concept:
            lines.append(f"- **Learned Concept**: {step.learned_concept}")
        if step.evidence:
            lines.append(f"- **Evidence**: {step.evidence}")
        if step.self_assessment:
            lines.append(f"- **Assessment**: {step.self_assessment}")
        lines.append("")

    target.write_text("\n".join(lines), encoding="utf-8")
    os.chmod(target, 0o600)
    return {"path": str(target), "path_id": path_record.id}


def write_cycle_execution_note(
    cycle_report: dict[str, Any],
    journal_root: Path | str = JOURNAL_ROOT,
) -> dict[str, object]:
    cycles_dir = _ensure_safe_dir(Path(journal_root) / "cycles")
    stamp = str(cycle_report.get("cycle_id") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    safe_stamp = re.sub(r"[^A-Za-z0-9._-]", "_", stamp)
    target = cycles_dir / f"{safe_stamp}.md"

    lines = [
        f"# myBud Autonomous Cycle `{safe_stamp}`",
        "",
        f"- **Status**: `{cycle_report.get('status')}`",
        f"- **Date**: `{cycle_report.get('date')}`",
        f"- **Vitality**: {cycle_report.get('vitality')}/100 ({cycle_report.get('condition')})",
        "",
        "## Learning Path & Task Execution",
        "",
        "```json",
        json.dumps(
            {
                "planned_path": cycle_report.get("planned_path"),
                "executed_step": cycle_report.get("executed_step"),
                "self_score": cycle_report.get("self_score"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        "```",
        "",
        "## Reflection",
        "",
        _safe_reflection(str(cycle_report.get("reflection") or "No reflection generated.")),
        "",
    ]
    target.write_text("\n".join(lines), encoding="utf-8")
    os.chmod(target, 0o600)
    return {"path": str(target)}
