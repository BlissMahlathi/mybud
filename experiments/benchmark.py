import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from brain.ollama import OllamaError
from brain.provider import get_brain_client
from core.agent import run_task
from core.journal import JOURNAL_ROOT, _ensure_safe_dir
from core.survival import initialize, record_learning
from core.tools import build_default_registry
from memory.executable_skills import save_executable_skill
from memory.knowledge import search_knowledge
from memory.paths import LearningStep, plan_learning_path, self_score_step


def _timed(fn) -> tuple[bool, float, Any]:
    started = time.monotonic()
    try:
        detail = fn()
        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        return True, elapsed_ms, detail
    except Exception as error:
        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        return False, elapsed_ms, f"{type(error).__name__}: {error}"


def run_benchmark(
    client: Any | None = None,
    include_live_model: bool = True,
    journal_root: Path | str = JOURNAL_ROOT,
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = root / "bench.db"
        skills_dir = root / "skills_bin"
        initialize(db_path)

        # 1. Offline FTS5 stemming check
        def case_fts5() -> str:
            record_learning(
                "Caching compiled modules",
                "bench",
                "Python caches bytecode automatically.",
                confirmed=True,
                db_path=db_path,
            )
            hits = search_knowledge("compile cache", db_path=db_path)
            if not hits or hits[0].concept != "Caching compiled modules":
                raise AssertionError("FTS5 recall failed")
            return f"matched={hits[0].concept}"

        ok, ms, detail = _timed(case_fts5)
        cases.append({"name": "fts5_recall", "passed": ok, "duration_ms": ms, "detail": detail})

        # 2. Offline executable skill compile + verify + run
        def case_exec_skill() -> str:
            code = (
                "import json, sys\n"
                "args = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}\n"
                "print(json.dumps({'double': int(args.get('n', 0)) * 2}))\n"
            )
            test_code = (
                "import json, subprocess, sys\n"
                "out = subprocess.check_output([sys.executable, 'doubler.py', json.dumps({'n': 7})], text=True)\n"
                "assert json.loads(out)['double'] == 14\n"
            )
            skill = save_executable_skill(
                "doubler",
                "Double an integer",
                code,
                test_code=test_code,
                skills_dir=skills_dir,
                db_path=db_path,
            )
            if not skill.verified:
                raise AssertionError(f"Skill failed verification: {skill.verification_output}")
            reg = build_default_registry(db_path=db_path, default_cwd=root, skills_dir=skills_dir)
            res = reg.execute("doubler", {"n": 9})
            if not res.get("ok") or res.get("double") != 18:
                raise AssertionError(f"Unexpected tool output: {res}")
            return "verified and executed"

        ok, ms, detail = _timed(case_exec_skill)
        cases.append({"name": "executable_skill_roundtrip", "passed": ok, "duration_ms": ms, "detail": detail})

        if include_live_model:
            active_client = client or get_brain_client()
            registry = build_default_registry(
                db_path=db_path,
                default_cwd=root,
                backup_root=root / "backups",
                skills_dir=skills_dir,
            )

            # 3. Live learning path planning (JSON resilience)
            planned_path_holder: dict[str, Any] = {}

            def case_plan() -> str:
                path = plan_learning_path(
                    client=active_client,
                    db_path=db_path,
                    focus="inspecting local directory contents",
                )
                planned_path_holder["path"] = path
                return f"title={path.title}, steps={len(path.steps)}"

            ok, ms, detail = _timed(case_plan)
            cases.append({"name": "live_json_planning", "passed": ok, "duration_ms": ms, "detail": detail})

            # 4. Live tool calling
            probe_file = root / "bench_probe.txt"

            def case_tool_call() -> str:
                task_run = run_task(
                    goal=f"Write 'bench-ok' to {probe_file} and finish.",
                    client=active_client,
                    registry=registry,
                    db_path=db_path,
                    max_steps=4,
                )
                if not probe_file.is_file() or "bench-ok" not in probe_file.read_text(encoding="utf-8"):
                    raise AssertionError(f"Probe file not written; task_status={task_run.status}")
                planned_path_holder["task_run"] = task_run
                return f"steps={len(task_run.steps)}, status={task_run.status}"

            ok, ms, detail = _timed(case_tool_call)
            cases.append({"name": "live_tool_calling", "passed": ok, "duration_ms": ms, "detail": detail})

            # 5. Live self-scoring
            def case_self_score() -> str:
                path = planned_path_holder.get("path")
                task_run = planned_path_holder.get("task_run")
                if not task_run:
                    raise OllamaError("Skipped because prerequisite tool calling task failed")
                step = (
                    path.steps[0]
                    if path
                    else LearningStep(
                        id=1,
                        path_id=1,
                        step_order=1,
                        title="Write probe file",
                        objective="Write 'bench-ok' to the probe file",
                        task_prompt=f"Write 'bench-ok' to {probe_file} and finish.",
                        status="pending",
                        attempts=0,
                        self_score=None,
                        self_assessment="",
                        evidence="",
                        learned_concept="",
                        completed_at=None,
                    )
                )
                verdict = self_score_step(
                    active_client,
                    step,
                    task_run,
                    db_path=db_path,
                )
                if not verdict["passed"]:
                    raise AssertionError(
                        f"Expected passed=True for successful task, got score={verdict['score']} ({verdict['assessment']})"
                    )
                return f"score={verdict['score']}, passed={verdict['passed']}"

            ok, ms, detail = _timed(case_self_score)
            cases.append({"name": "live_self_scoring", "passed": ok, "duration_ms": ms, "detail": detail})

    passed_count = sum(1 for c in cases if c["passed"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "timestamp": stamp,
        "passed": passed_count,
        "total": len(cases),
        "pass_rate": round(passed_count / len(cases), 2) if cases else 0.0,
        "cases": cases,
    }

    bench_dir = _ensure_safe_dir(Path(journal_root) / "benchmarks")
    report_path = bench_dir / f"benchmark-{stamp}.md"
    lines = [
        f"# myBud Benchmark `{stamp}`",
        "",
        f"- **Pass Rate**: {passed_count}/{len(cases)} ({int(report['pass_rate'] * 100)}%)",
        "",
        "## Cases",
        "",
    ]
    for case in cases:
        mark = "PASS" if case["passed"] else "FAIL"
        lines.append(f"- **{case['name']}**: `{mark}` ({case['duration_ms']} ms) — {case['detail']}")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    return report
