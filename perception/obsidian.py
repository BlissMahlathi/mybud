import hashlib
import json
import os
import re
import sqlite3
import stat
from datetime import datetime, timezone
from pathlib import Path

from core.survival import DB_PATH, connect
from memory.fts import build_fts_query, ensure_fts_table
from perception.desktop import DesktopExcerpt, MAX_EXCERPT_LENGTH, STOP_WORDS

MAX_NOTE_BYTES = 1_000_000
WIKILINK_PATTERN = re.compile(
    r"\[\[([^\[\]|#\r\n]+)(?:#[^\[\]|\r\n]+)?(?:\|[^\[\]\r\n]+)?\]\]"
)
TAG_PATTERN = re.compile(r"(?<![\w#])#([A-Za-z][\w/-]*)")


def _ensure_schema(db_path: Path | str) -> None:
    with connect(db_path) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS approved_obsidian_vaults (
                root TEXT PRIMARY KEY,
                approved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                active INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS obsidian_notes (
                root TEXT NOT NULL,
                path TEXT NOT NULL,
                content TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                links TEXT NOT NULL,
                tags TEXT NOT NULL,
                modified_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(root, path)
            )
            """
        )


def _extract_wikilinks(content: str) -> list[str]:
    links: set[str] = set()
    fence_marker: str | None = None
    for line in content.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            marker = stripped[:3]
            if fence_marker is None:
                fence_marker = marker
            elif marker == fence_marker:
                fence_marker = None
            continue
        if fence_marker is not None:
            continue
        without_inline_code = re.sub(r"`[^`]*`", "", line)
        links.update(
            target.strip()
            for target in WIKILINK_PATTERN.findall(without_inline_code)
            if target.strip()
        )
    return sorted(links)


def approved_vaults(db_path: Path | str = DB_PATH) -> list[Path]:
    with connect(db_path) as db:
        table_exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'approved_obsidian_vaults'"
        ).fetchone()
        if table_exists is None:
            return []
        rows = db.execute(
            "SELECT root FROM approved_obsidian_vaults WHERE active = 1 ORDER BY root"
        ).fetchall()
    return [Path(row["root"]) for row in rows]


def observe_obsidian(
    vault_root: Path | str,
    db_path: Path | str = DB_PATH,
) -> dict[str, int | str]:
    requested_root = Path(vault_root).expanduser()
    if requested_root.is_symlink():
        raise ValueError("Obsidian vault root must not be a symbolic link")
    root = requested_root.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)

    _ensure_schema(db_path)
    root_text = str(root)
    report: dict[str, int | str] = {
        "root": root_text,
        "indexed": 0,
        "updated": 0,
        "unchanged": 0,
        "skipped": 0,
        "links": 0,
        "tags": 0,
    }

    with connect(db_path) as db:
        db.execute(
            """
            INSERT INTO approved_obsidian_vaults(root, active)
            VALUES (?, 1)
            ON CONFLICT(root) DO UPDATE SET active = 1
            """,
            (root_text,),
        )
        db.execute("UPDATE obsidian_notes SET active = 0 WHERE root = ?", (root_text,))

        for current, directory_names, filenames in os.walk(
            root,
            topdown=True,
            followlinks=False,
        ):
            current_path = Path(current)
            directory_names[:] = [
                name
                for name in directory_names
                if not name.startswith(".")
                and name.casefold() not in {".obsidian", ".trash", ".git"}
                and not (current_path / name).is_symlink()
            ]

            for filename in filenames:
                file_path = current_path / filename
                if (
                    filename.startswith(".")
                    or file_path.suffix.casefold() != ".md"
                    or file_path.is_symlink()
                ):
                    report["skipped"] += 1
                    continue

                try:
                    file_stat = file_path.lstat()
                    if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_size > MAX_NOTE_BYTES:
                        report["skipped"] += 1
                        continue
                    raw_content = file_path.read_bytes()
                    if b"\x00" in raw_content:
                        report["skipped"] += 1
                        continue
                    content = raw_content.decode("utf-8")
                except (OSError, UnicodeDecodeError):
                    report["skipped"] += 1
                    continue

                path_text = str(file_path.resolve())
                fingerprint = hashlib.sha256(raw_content).hexdigest()
                modified_at = datetime.fromtimestamp(
                    file_stat.st_mtime,
                    tz=timezone.utc,
                ).isoformat()
                links = _extract_wikilinks(content)
                tags = sorted(
                    {
                        tag
                        for line in content.splitlines()
                        if not line.lstrip().startswith("# ")
                        for tag in TAG_PATTERN.findall(line)
                    }
                )
                report["links"] += len(links)
                report["tags"] += len(tags)
                existing = db.execute(
                    """
                    SELECT fingerprint FROM obsidian_notes
                    WHERE root = ? AND path = ?
                    """,
                    (root_text, path_text),
                ).fetchone()

                if existing and existing["fingerprint"] == fingerprint:
                    db.execute(
                        """
                        UPDATE obsidian_notes
                        SET active = 1, modified_at = ?, links = ?, tags = ?
                        WHERE root = ? AND path = ?
                        """,
                        (
                            modified_at,
                            json.dumps(links, ensure_ascii=False),
                            json.dumps(tags, ensure_ascii=False),
                            root_text,
                            path_text,
                        ),
                    )
                    report["unchanged"] += 1
                else:
                    db.execute(
                        """
                        INSERT INTO obsidian_notes
                        (root, path, content, fingerprint, links, tags, modified_at, active)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                        ON CONFLICT(root, path) DO UPDATE SET
                            content = excluded.content,
                            fingerprint = excluded.fingerprint,
                            links = excluded.links,
                            tags = excluded.tags,
                            modified_at = excluded.modified_at,
                            active = 1,
                            indexed_at = CURRENT_TIMESTAMP
                        """,
                        (
                            root_text,
                            path_text,
                            content,
                            fingerprint,
                            json.dumps(links, ensure_ascii=False),
                            json.dumps(tags, ensure_ascii=False),
                            modified_at,
                        ),
                    )
                    report["updated" if existing else "indexed"] += 1

        _sync_obsidian_fts(db)

    return report


def _sync_obsidian_fts(db: sqlite3.Connection) -> None:
    ensure_fts_table(db, "obsidian_notes_fts", "path", ("content", "links", "tags"))
    db.execute("DELETE FROM obsidian_notes_fts")
    db.execute(
        """
        INSERT INTO obsidian_notes_fts(path, content, links, tags)
        SELECT path, content, links, tags
        FROM obsidian_notes
        WHERE active = 1
        """
    )


def search_obsidian(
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
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'obsidian_notes'"
        ).fetchone()
        if table_exists is None:
            return []
        fts_exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'obsidian_notes_fts'"
        ).fetchone()
        if fts_exists is None:
            _sync_obsidian_fts(db)
        rows = db.execute(
            """
            SELECT onote.path, onote.content, onote.modified_at, onote.links, onote.tags,
                   bm25(obsidian_notes_fts, 1.0, 1.5, 1.5) AS rank
            FROM obsidian_notes_fts
            JOIN obsidian_notes onote ON onote.path = obsidian_notes_fts.path
            WHERE obsidian_notes_fts MATCH ? AND onote.active = 1
            ORDER BY rank ASC, onote.modified_at DESC
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()

    results: list[DesktopExcerpt] = []
    for row in rows:
        folded_content = row["content"].casefold()
        position = min(
            (folded_content.find(term) for term in terms if term in folded_content),
            default=0,
        )
        start = max(0, position - MAX_EXCERPT_LENGTH // 4)
        end = min(len(row["content"]), start + MAX_EXCERPT_LENGTH)
        excerpt = row["content"][start:end]
        if start:
            excerpt = "..." + excerpt
        if end < len(row["content"]):
            excerpt += "..."
        metadata = []
        links = json.loads(row["links"])
        tags = json.loads(row["tags"])
        if links:
            metadata.append("Links: " + ", ".join(links[:20]))
        if tags:
            metadata.append("Tags: " + ", ".join(tags[:20]))
        if metadata:
            excerpt += "\n" + "\n".join(metadata)
        results.append(DesktopExcerpt(row["path"], excerpt, row["modified_at"], "Obsidian"))

    return results


def vault_graph(
    vault_root: Path | str,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, str]]:
    root = Path(vault_root).expanduser().resolve(strict=True)
    with connect(db_path) as db:
        rows = db.execute(
            "SELECT path, links FROM obsidian_notes WHERE root = ? AND active = 1",
            (str(root),),
        ).fetchall()

    edges = []
    for row in rows:
        for target in json.loads(row["links"]):
            edges.append({"source": row["path"], "target": target})
    return edges