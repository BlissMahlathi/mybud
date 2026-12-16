import html
import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from brain.ollama import OllamaError
from brain.provider import get_brain_client
from core.agent import get_recent_tasks, run_task, task_run_to_dict
from core.autonomy import get_cycle_status, run_cycle
from core.caretaker import get_caretaker, set_caretaker
from core.journal import JOURNAL_ROOT, write_learning_path_doc, write_task_report
from core.survival import (
    DB_PATH,
    DECAY_INTERVAL_HOURS,
    DECAY_PER_INTERVAL,
    ExtinctError,
    initialize,
    require_alive,
    revive,
    status as survival_status,
)
from memory.executable_skills import list_executable_skills
from memory.knowledge import KnowledgeRecord, search_knowledge
from memory.paths import list_learning_paths, plan_learning_path
from memory.skills import search_approved_skills
from perception.desktop import list_read_roots, search_desktop
from perception.obsidian import search_obsidian
from perception.system import check_resource_budget


def _recent_journal_files(journal_root: Path | str, limit: int = 12) -> list[dict[str, str]]:
    root = Path(journal_root).expanduser()
    if not root.is_dir():
        return []
    files = sorted(
        (p for p in root.rglob("*.md") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:limit]
    return [
        {
            "name": str(p.relative_to(root)),
            "preview": p.read_text(encoding="utf-8", errors="replace")[:1200],
        }
        for p in files
    ]


def build_dashboard_state(
    db_path: Path | str = DB_PATH,
    journal_root: Path | str = JOURNAL_ROOT,
) -> dict[str, Any]:
    initialize(db_path)
    organism, history = survival_status(db_path)
    paths = [asdict(p) for p in list_learning_paths(db_path)]
    tasks = [task_run_to_dict(t) for t in get_recent_tasks(db_path, limit=10)]
    exec_skills = [asdict(s) for s in list_executable_skills(db_path)]
    budget = check_resource_budget()
    caretaker = get_caretaker(db_path)
    read_roots = list_read_roots(db_path)
    cycle = get_cycle_status(db_path)
    journals = _recent_journal_files(journal_root)

    return {
        "organism": organism,
        "decay_policy": {
            "interval_hours": DECAY_INTERVAL_HOURS,
            "decay_per_interval": DECAY_PER_INTERVAL,
        },
        "history": history,
        "paths": paths,
        "tasks": tasks,
        "executable_skills": exec_skills,
        "resource_budget": budget,
        "caretaker": caretaker,
        "read_roots": read_roots,
        "last_cycle": cycle,
        "journals": journals,
    }


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>myBud Control Center</title>
  <style>
    :root {
      --bg: #0d1117; --card: #161b22; --border: #30363d;
      --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff;
      --green: #3fb950; --yellow: #d29922; --red: #f85149;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }
    main { max-width: 1200px; margin: 0 auto; padding: 20px; display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
    .full { grid-column: 1 / -1; }
    h1, h2, h3 { margin: 0 0 10px 0; }
    h1 { font-size: 1.25rem; }
    h2 { font-size: 1rem; color: var(--accent); }
    .muted { color: var(--muted); font-size: 0.9rem; }
    .bar { height: 12px; background: #21262d; border-radius: 999px; overflow: hidden; margin: 8px 0; }
    .bar > div { height: 100%; background: var(--green); transition: width 0.25s; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.8rem; border: 1px solid var(--border); }
    .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    button { background: #21262d; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px 12px; cursor: pointer; }
    button:hover { border-color: var(--accent); }
    button.primary { background: #1f6feb; border-color: #1f6feb; }
    input, textarea { width: 100%; background: #0d1117; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px; margin-bottom: 8px; font-family: inherit; }
    pre { background: #0d1117; border: 1px solid var(--border); border-radius: 6px; padding: 10px; overflow-x: auto; font-size: 0.82rem; white-space: pre-wrap; max-height: 260px; }
    .item { border-top: 1px solid var(--border); padding-top: 8px; margin-top: 8px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>myBud — Autonomous Local Organism</h1>
      <div class="muted" id="meta">Loading...</div>
    </div>
    <div class="row">
      <button class="primary" onclick="postAction('/api/cycle', {force: true})">Run Cycle</button>
      <button onclick="postAction('/api/plan-path', {})">Plan New Path</button>
      <button onclick="postAction('/api/revive', {})">Revive</button>
      <button onclick="refresh()">Refresh</button>
    </div>
  </header>
  <main>
    <section class="card">
      <h2>Vitality & Survival</h2>
      <div id="vitality-text"></div>
      <div class="bar"><div id="vitality-bar" style="width:0%"></div></div>
      <div class="muted" id="decay-info"></div>
      <div class="item muted" id="budget-info"></div>
      <div class="item muted" id="caretaker-info"></div>
    </section>

    <section class="card">
      <h2>Command Console</h2>
      <input id="ask-input" placeholder="Ask myBud a question..." />
      <button onclick="sendAsk()">Ask</button>
      <div style="height:10px"></div>
      <input id="task-input" placeholder="Give myBud an autonomous task to execute..." />
      <button class="primary" onclick="sendTask()">Execute Task</button>
      <pre id="console-out">Ready.</pre>
    </section>

    <section class="card">
      <h2>Self-Created Learning Paths</h2>
      <div id="paths-list" class="muted">None yet.</div>
    </section>

    <section class="card">
      <h2>Self-Built Executable Skills (skills_bin/)</h2>
      <div id="skills-list" class="muted">None yet.</div>
    </section>

    <section class="card full">
      <h2>Recent Autonomous Tasks & Work Logs</h2>
      <div id="tasks-list" class="muted">No tasks yet.</div>
    </section>

    <section class="card full">
      <h2>Latest Journal Notes</h2>
      <div id="journals-list" class="muted">No journal notes yet.</div>
    </section>
  </main>
  <script>
    function esc(s) {
      return String(s ?? '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
    }
    async function refresh() {
      const res = await fetch('/api/state');
      const data = await res.json();
      const org = data.organism;
      document.getElementById('meta').textContent =
        `Last evaluated: ${org.last_evaluated} | Last learned: ${org.last_learned_at || 'never'}`;
      document.getElementById('vitality-text').innerHTML =
        `<strong>${org.vitality}/100</strong> <span class="badge">${esc(org.condition)}</span>`;
      const bar = document.getElementById('vitality-bar');
      bar.style.width = `${org.vitality}%`;
      bar.style.background = org.vitality < 40 ? 'var(--red)' : (org.vitality < 70 ? 'var(--yellow)' : 'var(--green)');
      document.getElementById('decay-info').textContent =
        `Decay: -${data.decay_policy.decay_per_interval} every ${data.decay_policy.interval_hours}h without validated learning.`;
      const b = data.resource_budget || {};
      document.getElementById('budget-info').textContent =
        `RAM free: ${b.mem_available_mb ?? '?'} MB | Load/core: ${b.load_per_cpu ?? '?'} | Guard OK: ${b.ok}`;
      const c = data.caretaker;
      document.getElementById('caretaker-info').textContent = c
        ? `Caretaker: ${c.github || '—'} | ${c.email || '—'} | ${c.phone || '—'}`
        : 'Caretaker: not configured';

      document.getElementById('paths-list').innerHTML = data.paths.length
        ? data.paths.map(p => `<div class="item"><strong>#${p.id} ${esc(p.title)}</strong> <span class="badge">${esc(p.status)}</span><div class="muted">${esc(p.goal)}</div>` +
            p.steps.map(s => `<div>• [${esc(s.status)}] ${esc(s.title)} ${s.self_score != null ? `(${s.self_score}/100)` : ''}</div>`).join('') + `</div>`).join('')
        : 'No learning paths yet.';

      document.getElementById('skills-list').innerHTML = data.executable_skills.length
        ? data.executable_skills.map(s => `<div class="item"><strong>${esc(s.name)}</strong> <span class="badge">${s.verified ? 'verified' : 'unverified'}</span><div class="muted">${esc(s.description)} (uses: ${s.use_count}, ok: ${s.success_count})</div></div>`).join('')
        : 'No executable skills built yet.';

      document.getElementById('tasks-list').innerHTML = data.tasks.length
        ? data.tasks.map(t => `<div class="item"><strong>#${t.id} ${esc(t.goal)}</strong> <span class="badge">${esc(t.status)}</span><div>${esc(t.summary)}</div></div>`).join('')
        : 'No autonomous tasks executed yet.';

      document.getElementById('journals-list').innerHTML = data.journals.length
        ? data.journals.map(j => `<div class="item"><strong>${esc(j.name)}</strong><pre>${esc(j.preview)}</pre></div>`).join('')
        : 'No journal entries yet.';
    }
    async function postAction(url, body) {
      const out = document.getElementById('console-out');
      out.textContent = 'Running...';
      const res = await fetch(url, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body),
      });
      const data = await res.json();
      out.textContent = JSON.stringify(data, null, 2);
      await refresh();
    }
    function sendAsk() {
      const prompt = document.getElementById('ask-input').value.trim();
      if (prompt) postAction('/api/ask', {prompt});
    }
    function sendTask() {
      const task = document.getElementById('task-input').value.trim();
      if (task) postAction('/api/do', {task});
    }
    refresh();
  </script>
</body>
</html>
"""


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: Path | str = DB_PATH,
    journal_root: Path | str = JOURNAL_ROOT,
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, status_code: int, payload: Any) -> None:
            raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(min(length, 262_144))
            try:
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                return {}

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                raw = _INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/api/state":
                self._send_json(200, build_dashboard_state(db_path=db_path, journal_root=journal_root))
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            body = self._read_json()
            try:
                if self.path == "/api/revive":
                    self._send_json(200, {"organism": revive(db_path=db_path)})
                elif self.path == "/api/caretaker":
                    profile = set_caretaker(
                        github=str(body.get("github", "")),
                        email=str(body.get("email", "")),
                        phone=str(body.get("phone", "")),
                        db_path=db_path,
                    )
                    self._send_json(200, {"caretaker": profile})
                elif self.path == "/api/cycle":
                    res = run_cycle(
                        db_path=db_path,
                        journal_root=journal_root,
                        force=bool(body.get("force", False)),
                    )
                    self._send_json(200, res)
                elif self.path == "/api/plan-path":
                    require_alive(db_path)
                    path = plan_learning_path(db_path=db_path, focus=body.get("focus"))
                    doc = write_learning_path_doc(path, journal_root=journal_root)
                    self._send_json(200, {"path": asdict(path), "doc": doc})
                elif self.path == "/api/do":
                    require_alive(db_path)
                    task_text = str(body.get("task", "")).strip()
                    if not task_text:
                        self._send_json(400, {"error": "task is required"})
                        return
                    task_run = run_task(task_text, db_path=db_path)
                    report = write_task_report(task_run, journal_root=journal_root)
                    self._send_json(200, {"task": task_run_to_dict(task_run), "report": report})
                elif self.path == "/api/ask":
                    require_alive(db_path)
                    prompt = str(body.get("prompt", "")).strip()
                    if not prompt:
                        self._send_json(400, {"error": "prompt is required"})
                        return
                    memories = search_knowledge(prompt, db_path=db_path)
                    caretaker = get_caretaker(db_path)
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
                    answer = get_brain_client().ask(
                        prompt,
                        memories=memories,
                        documents=(
                            search_desktop(prompt, db_path=db_path, limit=3)
                            + search_obsidian(prompt, db_path=db_path, limit=2)
                        ),
                        skills=search_approved_skills(prompt, db_path=db_path),
                    )
                    self._send_json(200, {"answer": answer})
                else:
                    self._send_json(404, {"error": "Not found"})
            except ExtinctError as error:
                self._send_json(409, {"error": str(error), "extinct": True})
            except (OllamaError, ValueError) as error:
                self._send_json(502, {"error": str(error)})

    return ThreadingHTTPServer((host, port), Handler)
