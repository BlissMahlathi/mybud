import argparse
import json
from dataclasses import asdict

from brain.ollama import OllamaError
from brain.provider import get_brain_client
from core.agent import get_recent_tasks, run_task, task_run_to_dict
from core.autonomy import get_cycle_status, run_cycle
from core.caretaker import get_caretaker, set_caretaker
from core.journal import write_learning_path_doc, write_task_report
from core.survival import (
    ExtinctError,
    evaluate,
    initialize,
    record_learning,
    require_alive,
    revive,
    status,
)
from experiments.benchmark import run_benchmark
from interface.web import create_server
from memory.consolidate import consolidate_memory, repair_executable_skill
from memory.executable_skills import list_executable_skills
from memory.knowledge import KnowledgeRecord, search_knowledge
from memory.paths import list_learning_paths, plan_learning_path
from memory.skills import (
    approve_skill,
    list_skills,
    parse_skill_draft,
    save_candidate_skill,
    search_approved_skills,
)
from perception.desktop import (
    list_read_roots,
    observe_desktop,
    observe_permitted_roots,
    permit_read_root,
    revoke_read_root,
    search_desktop,
)
from perception.mint import collect_mint_snapshot
from perception.obsidian import observe_obsidian, search_obsidian, vault_graph
from perception.system import check_resource_budget


def main() -> None:
    parser = argparse.ArgumentParser(description="myBud - Autonomous Local AI Organism")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("init")
    commands.add_parser("revive")
    commands.add_parser("status")
    commands.add_parser("tick")
    commands.add_parser("observe-desktop")
    commands.add_parser("observe-all")
    commands.add_parser("read-roots")
    permit_cmd = commands.add_parser("permit-read")
    permit_cmd.add_argument("--path", required=True)
    revoke_cmd = commands.add_parser("revoke-read")
    revoke_cmd.add_argument("--path", required=True)
    commands.add_parser("observe-mint")
    commands.add_parser("exec-skills")

    cycle_cmd = commands.add_parser("cycle")
    cycle_cmd.add_argument(
        "--force",
        action="store_true",
        help="Run a cycle immediately even within the cooldown window",
    )
    commands.add_parser("cycle-status")

    obsidian_scan = commands.add_parser("observe-obsidian")
    obsidian_scan.add_argument("--vault", required=True)

    obsidian_graph = commands.add_parser("obsidian-graph")
    obsidian_graph.add_argument("--vault", required=True)

    ask = commands.add_parser("ask")
    ask.add_argument("--prompt", required=True)

    do_cmd = commands.add_parser("do")
    do_cmd.add_argument("--task", required=True)
    do_cmd.add_argument("--max-steps", type=int, default=8)

    plan_path_cmd = commands.add_parser("plan-path")
    plan_path_cmd.add_argument("--focus", default=None)

    paths_cmd = commands.add_parser("paths")
    paths_cmd.add_argument("--status", choices=["active", "completed", "paused", "abandoned"], default=None)

    tasks_cmd = commands.add_parser("tasks")
    tasks_cmd.add_argument("--limit", type=int, default=10)

    skill_draft = commands.add_parser("skill-draft")
    skill_draft.add_argument("--task", required=True)
    skill_draft.add_argument("--worked", required=True)
    skill_draft.add_argument("--verification", required=True)

    commands.add_parser("skills")
    skill_approve = commands.add_parser("skill-approve")
    skill_approve.add_argument("--id", required=True, type=int)

    learn = commands.add_parser("learn")
    learn.add_argument("--concept", required=True)
    learn.add_argument("--source", required=True)
    learn.add_argument("--evidence", required=True)
    learn.add_argument(
        "--confirm",
        action="store_true",
        help="Confirm that this knowledge has been verified",
    )

    caretaker_cmd = commands.add_parser("caretaker")
    caretaker_cmd.add_argument("--github", default="")
    caretaker_cmd.add_argument("--email", default="")
    caretaker_cmd.add_argument("--phone", default="")

    consolidate_cmd = commands.add_parser("consolidate")
    consolidate_cmd.add_argument("--min-tasks", type=int, default=5)

    repair_cmd = commands.add_parser("repair-skill")
    repair_cmd.add_argument("--name", required=True)

    bench_cmd = commands.add_parser("benchmark")
    bench_cmd.add_argument("--offline", action="store_true", help="Skip live LLM checks")

    serve_cmd = commands.add_parser("serve")
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8765)

    args = parser.parse_args()

    try:
        if args.command == "init":
            initialize()
            print("myBud organism initialized.")
        elif args.command == "revive":
            organism = revive()
            print(
                f"myBud revived: {organism['vitality']}/100 ({organism['condition']})."
            )
        elif args.command == "learn":
            require_alive()
            recorded = record_learning(
                concept=args.concept,
                source=args.source,
                evidence=args.evidence,
                confirmed=args.confirm,
            )
            print(
                "Learning event recorded."
                if recorded
                else "Concept already recorded; no new learning event."
            )
        elif args.command == "tick":
            print(json.dumps(evaluate(), indent=2))
        elif args.command == "observe-desktop":
            require_alive()
            try:
                report = observe_desktop()
                report.pop("changed_paths", None)
                print(json.dumps(report, indent=2))
            except (OSError, ValueError) as error:
                parser.exit(1, f"myBud: Desktop scan failed: {error}\n")
        elif args.command == "observe-all":
            require_alive()
            try:
                report = observe_permitted_roots()
                report.pop("changed_paths", None)
                print(json.dumps(report, indent=2))
            except (OSError, ValueError) as error:
                parser.exit(1, f"myBud: Read-root scan failed: {error}\n")
        elif args.command == "permit-read":
            require_alive()
            try:
                print(json.dumps(permit_read_root(args.path), indent=2))
            except (OSError, ValueError) as error:
                parser.exit(1, f"myBud: Could not permit read path: {error}\n")
        elif args.command == "revoke-read":
            print(json.dumps({"revoked": revoke_read_root(args.path)}, indent=2))
        elif args.command == "read-roots":
            print(json.dumps(list_read_roots(), indent=2))
        elif args.command == "observe-mint":
            require_alive()
            print(json.dumps(collect_mint_snapshot(), indent=2))
        elif args.command == "exec-skills":
            print(json.dumps([asdict(s) for s in list_executable_skills()], indent=2))
        elif args.command == "observe-obsidian":
            require_alive()
            try:
                print(json.dumps(observe_obsidian(args.vault), indent=2))
            except (OSError, ValueError) as error:
                parser.exit(1, f"myBud: Obsidian scan failed: {error}\n")
        elif args.command == "obsidian-graph":
            try:
                print(json.dumps(vault_graph(args.vault), indent=2))
            except (OSError, ValueError) as error:
                parser.exit(1, f"myBud: Obsidian graph failed: {error}\n")
        elif args.command == "cycle":
            print(json.dumps(run_cycle(force=args.force), indent=2))
        elif args.command == "cycle-status":
            print(json.dumps(get_cycle_status(), indent=2))
        elif args.command == "do":
            require_alive()
            try:
                task_run = run_task(args.task, max_steps=args.max_steps)
                report = write_task_report(task_run)
                print(
                    json.dumps(
                        {"task": task_run_to_dict(task_run), "report": report},
                        indent=2,
                    )
                )
            except (OllamaError, ValueError) as error:
                parser.exit(1, f"myBud: task failed: {error}\n")
        elif args.command == "plan-path":
            require_alive()
            try:
                path = plan_learning_path(focus=args.focus)
                doc = write_learning_path_doc(path)
                print(json.dumps({"path": asdict(path), "doc": doc}, indent=2))
            except (OllamaError, ValueError) as error:
                parser.exit(1, f"myBud: could not plan learning path: {error}\n")
        elif args.command == "paths":
            paths = list_learning_paths(status=args.status)
            print(json.dumps([asdict(path) for path in paths], indent=2))
        elif args.command == "tasks":
            recent = get_recent_tasks(limit=args.limit)
            print(json.dumps([task_run_to_dict(task) for task in recent], indent=2))
        elif args.command == "caretaker":
            if args.github or args.email or args.phone:
                profile = set_caretaker(
                    github=args.github,
                    email=args.email,
                    phone=args.phone,
                )
            else:
                profile = get_caretaker()
            print(json.dumps(profile, indent=2))
        elif args.command == "consolidate":
            print(json.dumps(consolidate_memory(min_tasks=args.min_tasks), indent=2))
        elif args.command == "repair-skill":
            try:
                print(json.dumps(repair_executable_skill(args.name), indent=2))
            except (OllamaError, ValueError) as error:
                parser.exit(1, f"myBud: could not repair skill: {error}\n")
        elif args.command == "benchmark":
            print(json.dumps(run_benchmark(include_live_model=not args.offline), indent=2))
        elif args.command == "serve":
            server = create_server(host=args.host, port=args.port)
            print(f"myBud Control Center listening on http://{args.host}:{args.port}")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\nmyBud Control Center stopped.")
            finally:
                server.server_close()
        elif args.command == "skills":
            print(json.dumps([asdict(skill) for skill in list_skills()], indent=2))
        elif args.command == "skill-approve":
            require_alive()
            try:
                skill = approve_skill(args.id)
                print(json.dumps(asdict(skill), indent=2))
            except ValueError as error:
                parser.exit(2, f"myBud: {error}\n")
        elif args.command == "skill-draft":
            require_alive()
            draft_prompt = (
                "Create a reusable, non-executable workflow skill from this task. "
                "Return only a JSON object with exactly these fields: name, trigger, "
                "workflow, verification. Use 1-5 brief plain-language items for both "
                "workflow and verification. Do not include shell commands, code, "
                "credentials, permission changes, or claims not supported by the input.\n"
                f"Task: {args.task}\nWhat worked: {args.worked}\n"
                f"How success was checked: {args.verification}"
            )
            try:
                response = get_brain_client().ask(draft_prompt)
                skill_data = parse_skill_draft(response)
                skill = save_candidate_skill(skill_data, source_task=args.task)
                print(json.dumps(asdict(skill), indent=2))
            except (OllamaError, ValueError) as error:
                parser.exit(1, f"myBud: could not create a skill candidate: {error}\n")
        elif args.command == "ask":
            require_alive()
            try:
                if "<topic>" in args.prompt.casefold():
                    parser.exit(2, "myBud: replace the <topic> placeholder with a real subject.\n")
                memories = search_knowledge(args.prompt)
                caretaker = get_caretaker()
                if caretaker:
                    memories = [
                        KnowledgeRecord(
                            concept="Caretaker identity and contact profile",
                            source="caretaker_profile",
                            evidence=(
                                f"github={caretaker.get('github')}, "
                                f"email={caretaker.get('email')}, "
                                f"phone={caretaker.get('phone')}"
                            ),
                            learned_on=str(caretaker.get("updated_at", ""))[:10],
                        ),
                        *memories,
                    ]
                documents = search_desktop(args.prompt, limit=3)
                documents.extend(search_obsidian(args.prompt, limit=2))
                skills = search_approved_skills(args.prompt)
                print(
                    get_brain_client().ask(
                        args.prompt,
                        memories=memories,
                        documents=documents,
                        skills=skills,
                    )
                )
            except OllamaError as error:
                parser.exit(1, f"myBud: {error}\n")
            except KeyboardInterrupt:
                parser.exit(130, "myBud: request cancelled.\n")
        elif args.command == "status":
            organism, history = status()
            active_paths = list_learning_paths(status="active")
            recent_tasks = get_recent_tasks(limit=5)
            exec_skills = list_executable_skills(verified_only=True)
            budget = check_resource_budget()
            print("\n--- myBud ORGANISM ---")
            print(f"Name: {organism['name']}")
            print(f"Vitality: {organism['vitality']}/100")
            print(f"Condition: {organism['condition']}")
            print(f"Last evaluated: {organism['last_evaluated']}")
            if organism.get("last_learned_at"):
                print(f"Last learned at: {organism['last_learned_at']}")
            print(f"Active learning paths: {len(active_paths)}")
            print(f"Self-built verified tools: {len(exec_skills)}")
            print(f"Recent autonomous tasks: {len(recent_tasks)}")
            if budget.get("mem_available_mb") is not None:
                print(
                    f"System budget: {budget['mem_available_mb']} MB free RAM, "
                    f"load/core={budget['load_per_cpu']} (ok={budget['ok']})"
                )
            cycle = get_cycle_status()
            if cycle:
                print(f"Last learning cycle: {cycle['cycle_date']} ({cycle['status']})")
            print("\n--- RECENT HISTORY ---")
            for day in history:
                print(day["evaluation_date"], day["condition"], day["resulting_vitality"])
    except ExtinctError as error:
        parser.exit(3, f"myBud: {error}\n")


if __name__ == "__main__":
    main()
