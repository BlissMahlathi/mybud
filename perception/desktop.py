import hashlib
import os
import re
import sqlite3
import stat
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from core.survival import DB_PATH, connect
from memory.fts import build_fts_query, ensure_fts_table

DESKTOP_ROOT = Path.home() / "Desktop"
MAX_FILE_BYTES = 1_000_000
MAX_EXCERPT_LENGTH = 1000
DEFAULT_MAX_FILES_PER_SCAN = 25_000
_PRIORITY_DIR_ORDER = {
    "documents": 0,
    "desktop": 1,
    "mybud": 2,
    "downloads": 3,
    "projects": 4,
    "python": 5,
    "notes": 6,
}
_IGNORED_DIR_PREFIXES = ("gradle-",)
_IGNORED_DIR_SUFFIXES = ("-apk", ".apk")
SUPPORTED_SUFFIXES = {
    ".conf", ".css", ".csv", ".html", ".ini", ".js", ".json", ".log",
    ".markdown", ".md", ".py", ".rst", ".sh", ".sql", ".toml", ".ts",
    ".tsx", ".txt", ".xml", ".yaml", ".yml",
}
IGNORED_DIRECTORIES = {
    ".android", ".bun", ".cache", ".cargo", ".dart-tool", ".dartServer",
    ".docker", ".dotnet", ".expo", ".flet", ".git", ".gnupg", ".gradle",
    ".npm", ".nvm", ".ollama", ".pc-mcp-secure", ".pki", ".pub-cache",
    ".rustup", ".ssh", ".supabase", ".thunderbird", ".venv", ".vscode",
    ".vscode-react-native", ".vscode-shared", ".wine", "Android", "__pycache__",
    "build", "dist", "lost+found", "node_modules", "venv",
}
BLOCKED_SYSTEM_PATHS = {"/proc", "/sys", "/dev", "/run", "/tmp", "/var/cache"}
IGNORED_FILENAMES = {
    ".bash_history", ".env", ".netrc", ".psql_history", ".python_history",
    ".xauthority", "authorized_keys", "credentials.json", "gshadow",
    "id_ed25519", "id_rsa", "secrets.json", "shadow", "sudoers",
}
SENSITIVE_SUFFIXES = {".key", ".p12", ".pem", ".pfx"}
STOP_WORDS = {
    "about", "after", "again", "also", "and", "are", "because", "been",
    "before", "being", "but", "can", "could", "from", "have", "into", "just",
    "more", "most", "not", "our", "out", "over", "same", "should", "some",
    "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "under", "very", "was", "were", "what",
    "when", "where", "which", "while", "will", "with", "would", "your",
    "desktop", "document", "documents", "file", "files", "notes", "relevant",
    "summarize", "summarise", "summary",
}


@dataclass(frozen=True)
class DesktopExcerpt:
    path: str
    excerpt: str
    modified_at: str
    source: str = "Desktop"


def _ensure_observed_tables(db: sqlite3.Connection) -> None:
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS observed_documents (
            path TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            size INTEGER NOT NULL,
            modified_at TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            source_label TEXT NOT NULL DEFAULT 'Desktop',
            indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    columns = {
        row["name"]
        for row in db.execute("PRAGMA table_info(observed_documents)").fetchall()
    }
    if "source_label" not in columns:
        db.execute(
            "ALTER TABLE observed_documents ADD COLUMN source_label TEXT NOT NULL DEFAULT 'Desktop'"
        )
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS approved_read_roots (
            root TEXT PRIMARY KEY,
            label TEXT NOT NULL DEFAULT 'Permitted',
            active INTEGER NOT NULL DEFAULT 1,
            approved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def _classify_root_label(resolved_root: Path) -> str:
    home = Path.home().resolve()
    desktop = (home / "Desktop").resolve() if (home / "Desktop").exists() else home / "Desktop"
    if resolved_root == desktop:
        return "Desktop"
    if resolved_root == home:
        return "Home"
    try:
        resolved_root.relative_to(home)
        return f"Home/{resolved_root.name}"
    except ValueError:
        return "System"


def permit_read_root(
    root: Path | str,
    db_path: Path | str = DB_PATH,
    label: str | None = None,
) -> dict[str, object]:
    requested = Path(root).expanduser()
    if requested.is_symlink():
        raise ValueError("Permitted root must not be a symbolic link")
    resolved = requested.resolve(strict=True)
    if not resolved.is_dir():
        raise NotADirectoryError(resolved)
    resolved_str = str(resolved)
    if resolved_str in BLOCKED_SYSTEM_PATHS:
        raise ValueError(f"System pseudo-filesystem is blocked: {resolved_str}")

    root_label = label or _classify_root_label(resolved)
    with connect(db_path) as db:
        _ensure_observed_tables(db)
        db.execute(
            """
            INSERT INTO approved_read_roots (root, label, active)
            VALUES (?, ?, 1)
            ON CONFLICT(root) DO UPDATE SET
                label = excluded.label,
                active = 1
            """,
            (resolved_str, root_label),
        )
    return {"root": resolved_str, "label": root_label, "active": True}


def revoke_read_root(root: Path | str, db_path: Path | str = DB_PATH) -> bool:
    resolved_str = str(Path(root).expanduser().resolve())
    with connect(db_path) as db:
        _ensure_observed_tables(db)
        cursor = db.execute(
            "UPDATE approved_read_roots SET active = 0 WHERE root = ?",
            (resolved_str,),
        )
        db.execute(
            "UPDATE observed_documents SET active = 0 WHERE path = ? OR path LIKE ?",
            (resolved_str, resolved_str.rstrip("/") + "/%"),
        )
        _sync_desktop_fts(db)
    return cursor.rowcount > 0


def list_read_roots(db_path: Path | str = DB_PATH) -> list[dict[str, str]]:
    with connect(db_path) as db:
        table_exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'approved_read_roots'"
        ).fetchone()
        if table_exists is None:
            return []
        rows = db.execute(
            "SELECT root, label, approved_at FROM approved_read_roots WHERE active = 1 ORDER BY root"
        ).fetchall()
    return [dict(row) for row in rows]


def _deduplicate_nested_roots(roots: list[tuple[Path, str]]) -> list[tuple[Path, str]]:
    ordered = sorted(roots, key=lambda item: len(item[0].parts))
    selected: list[tuple[Path, str]] = []
    for path, label in ordered:
        covered = False
        for parent, _ in selected:
            try:
                path.relative_to(parent)
                covered = True
                break
            except ValueError:
                continue
        if not covered:
            selected.append((path, label))
    return selected


def _scan_root(
    db: sqlite3.Connection,
    resolved_root: Path,
    source_label: str,
    report: dict[str, object],
    max_files: int,
) -> int:
    seen_files = 0
    for current, directory_names, filenames in os.walk(
        resolved_root,
        topdown=True,
        followlinks=False,
        onerror=lambda _err: None,
    ):
        current_path = Path(current)
        filtered_dirs: list[str] = []
        for name in directory_names:
            child = current_path / name
            child_str = str(child)
            folded = name.casefold()
            if (
                name.startswith(".")
                or name in IGNORED_DIRECTORIES
                or folded.startswith(_IGNORED_DIR_PREFIXES)
                or folded.endswith(_IGNORED_DIR_SUFFIXES)
                or child_str in BLOCKED_SYSTEM_PATHS
                or child.is_symlink()
            ):
                continue
            filtered_dirs.append(name)
        filtered_dirs.sort(key=lambda d: (_PRIORITY_DIR_ORDER.get(d.casefold(), 50), d.casefold()))
        directory_names[:] = filtered_dirs

        for filename in filenames:
            if seen_files >= max_files:
                report["truncated"] = True
                return seen_files

            file_path = current_path / filename
            folded_name = filename.casefold()
            suffix = file_path.suffix.casefold()
            if (
                filename.startswith(".")
                or folded_name in IGNORED_FILENAMES
                or suffix in SENSITIVE_SUFFIXES
                or suffix not in SUPPORTED_SUFFIXES
                or file_path.is_symlink()
            ):
                report["skipped"] += 1
                continue

            try:
                file_stat = file_path.lstat()
                if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_size > MAX_FILE_BYTES:
                    report["skipped"] += 1
                    continue
                absolute_path = str(file_path.resolve())
                modified_at = datetime.fromtimestamp(
                    file_stat.st_mtime,
                    tz=timezone.utc,
                ).isoformat()

                existing = db.execute(
                    "SELECT fingerprint, size, modified_at FROM observed_documents WHERE path = ?",
                    (absolute_path,),
                ).fetchone()

                if (
                    existing
                    and existing["size"] == file_stat.st_size
                    and existing["modified_at"] == modified_at
                ):
                    db.execute(
                        "UPDATE observed_documents SET active = 1, source_label = ? WHERE path = ?",
                        (source_label, absolute_path),
                    )
                    report["unchanged"] += 1
                    seen_files += 1
                    continue

                raw_content = file_path.read_bytes()
                if b"\x00" in raw_content:
                    report["skipped"] += 1
                    continue
                content = raw_content.decode("utf-8")
            except (OSError, UnicodeDecodeError):
                report["skipped"] += 1
                continue

            seen_files += 1

            fingerprint = hashlib.sha256(raw_content).hexdigest()
            if existing and existing["fingerprint"] == fingerprint:
                db.execute(
                    """
                    UPDATE observed_documents
                    SET active = 1, size = ?, modified_at = ?, source_label = ?
                    WHERE path = ?
                    """,
                    (file_stat.st_size, modified_at, source_label, absolute_path),
                )
                report["unchanged"] += 1
            else:
                db.execute(
                    """
                    INSERT INTO observed_documents
                    (path, content, fingerprint, size, modified_at, active, source_label)
                    VALUES (?, ?, ?, ?, ?, 1, ?)
                    ON CONFLICT(path) DO UPDATE SET
                        content = excluded.content,
                        fingerprint = excluded.fingerprint,
                        size = excluded.size,
                        modified_at = excluded.modified_at,
                        active = 1,
                        source_label = excluded.source_label,
                        indexed_at = CURRENT_TIMESTAMP
                    """,
                    (
                        absolute_path,
                        content,
                        fingerprint,
                        file_stat.st_size,
                        modified_at,
                        source_label,
                    ),
                )
                report["updated" if existing else "indexed"] += 1
                report["changed_paths"].append(absolute_path)

    return seen_files


def observe_desktop(
    root: Path | str = DESKTOP_ROOT,
    db_path: Path | str = DB_PATH,
    max_files: int = DEFAULT_MAX_FILES_PER_SCAN,
) -> dict[str, int | str]:
    requested_root = Path(root).expanduser()
    if requested_root.is_symlink():
        raise ValueError("Desktop root must not be a symbolic link")
    resolved_root = requested_root.resolve(strict=True)
    if not resolved_root.is_dir():
        raise NotADirectoryError(resolved_root)

    source_label = _classify_root_label(resolved_root)
    report: dict[str, object] = {
        "root": str(resolved_root),
        "indexed": 0,
        "updated": 0,
        "unchanged": 0,
        "skipped": 0,
        "changed_paths": [],
    }

    with connect(db_path) as db:
        _ensure_observed_tables(db)
        db.execute("UPDATE observed_documents SET active = 0")
        _scan_root(db, resolved_root, source_label, report, max_files=max_files)
        _sync_desktop_fts(db)

    report["changed_paths"].sort()
    return report


def observe_permitted_roots(
    db_path: Path | str = DB_PATH,
    default_root: Path | str = DESKTOP_ROOT,
    max_files: int = DEFAULT_MAX_FILES_PER_SCAN,
) -> dict[str, object]:
    configured = list_read_roots(db_path)
    roots_to_scan: list[tuple[Path, str]] = []
    for entry in configured:
        candidate = Path(entry["root"])
        if candidate.is_dir() and not candidate.is_symlink():
            roots_to_scan.append((candidate, entry["label"]))

    if not roots_to_scan:
        fallback = Path(default_root).expanduser()
        if fallback.is_symlink():
            raise ValueError("Default read root must not be a symbolic link")
        resolved = fallback.resolve(strict=True)
        if not resolved.is_dir():
            raise NotADirectoryError(resolved)
        roots_to_scan = [(resolved, _classify_root_label(resolved))]

    deduped = _deduplicate_nested_roots(roots_to_scan)
    report: dict[str, object] = {
        "roots": [str(path) for path, _ in deduped],
        "root": str(deduped[0][0]) if deduped else "",
        "indexed": 0,
        "updated": 0,
        "unchanged": 0,
        "skipped": 0,
        "changed_paths": [],
    }

    remaining = max_files
    with connect(db_path) as db:
        _ensure_observed_tables(db)
        db.execute("UPDATE observed_documents SET active = 0")
        for root_path, label in deduped:
            if remaining <= 0:
                report["truncated"] = True
                break
            used = _scan_root(db, root_path, label, report, max_files=remaining)
            remaining -= used
        _sync_desktop_fts(db)

    report["changed_paths"].sort()
    return report


def _sync_desktop_fts(db: sqlite3.Connection) -> None:
    ensure_fts_table(db, "observed_documents_fts", "path", ("content",))
    db.execute("DELETE FROM observed_documents_fts")
    db.execute(
        """
        INSERT INTO observed_documents_fts(path, content)
        SELECT path, content FROM observed_documents WHERE active = 1
        """
    )


def read_observed_documents(
    paths: list[str],
    db_path: Path | str = DB_PATH,
    limit: int = 3,
) -> list[DesktopExcerpt]:
    selected_paths = list(dict.fromkeys(paths))[:max(0, limit)]
    if not selected_paths:
        return []

    placeholders = ", ".join("?" for _ in selected_paths)
    with connect(db_path) as db:
        _ensure_observed_tables(db)
        rows = db.execute(
            f"""
            SELECT path, content, modified_at, source_label
            FROM observed_documents
            WHERE active = 1 AND path IN ({placeholders})
            """,
            selected_paths,
        ).fetchall()

    by_path = {row["path"]: row for row in rows}
    documents: list[DesktopExcerpt] = []
    for path in selected_paths:
        row = by_path.get(path)
        if row is None:
            continue
        content = row["content"]
        excerpt = content[:MAX_EXCERPT_LENGTH]
        if len(content) > MAX_EXCERPT_LENGTH:
            excerpt += "..."
        documents.append(
            DesktopExcerpt(path, excerpt, row["modified_at"], row["source_label"])
        )
    return documents


def search_desktop(
    query: str,
    db_path: Path | str = DB_PATH,
    limit: int = 3,
) -> list[DesktopExcerpt]:
    terms = [
        term
        for term in dict.fromkeys(re.findall(r"[\w-]+", query.casefold()))
        if len(term) > 2 and term not in STOP_WORDS
    ][:20]
    fts_query = build_fts_query(terms)
    if not terms or not fts_query or limit <= 0:
        return []

    with connect(db_path) as db:
        table_exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'observed_documents'"
        ).fetchone()
        if table_exists is None:
            return []
        _ensure_observed_tables(db)
        fts_exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'observed_documents_fts'"
        ).fetchone()
        if fts_exists is None:
            _sync_desktop_fts(db)
        rows = db.execute(
            """
            SELECT od.path, od.content, od.modified_at, od.source_label,
                   bm25(observed_documents_fts) AS rank
            FROM observed_documents_fts
            JOIN observed_documents od ON od.path = observed_documents_fts.path
            WHERE observed_documents_fts MATCH ? AND od.active = 1
            ORDER BY rank ASC, od.modified_at DESC
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()

    results: list[DesktopExcerpt] = []
    for row in rows:
        content = row["content"]
        folded_content = content.casefold()
        match_positions = [
            folded_content.find(term)
            for term in terms
            if folded_content.find(term) >= 0
        ]
        start = max(0, (min(match_positions) if match_positions else 0) - MAX_EXCERPT_LENGTH // 4)
        end = min(len(content), start + MAX_EXCERPT_LENGTH)
        excerpt = content[start:end]
        if start:
            excerpt = "..." + excerpt
        if end < len(content):
            excerpt += "..."
        results.append(
            DesktopExcerpt(row["path"], excerpt, row["modified_at"], row["source_label"])
        )
    return results
