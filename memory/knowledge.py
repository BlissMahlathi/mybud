import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from core.survival import DB_PATH, connect
from memory.fts import build_fts_query, ensure_fts_table

_STOP_WORDS = {
    "about", "after", "again", "also", "and", "are", "because", "been",
    "before", "being", "but", "can", "could", "from", "have", "into",
    "just", "more", "most", "not", "our", "out", "over", "same", "should",
    "some", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "under", "very", "was",
    "were", "what", "when", "where", "which", "while", "will", "with",
    "would", "your", "desktop", "document", "documents", "file", "files",
    "notes", "relevant", "summarize", "summarise", "summary",
}


@dataclass(frozen=True)
class KnowledgeRecord:
    concept: str
    source: str
    evidence: str
    learned_on: str


def _query_terms(query: str) -> list[str]:
    return [
        term
        for term in dict.fromkeys(re.findall(r"[\w-]+", query.casefold()))
        if len(term) > 2 and term not in _STOP_WORDS
    ][:20]


def sync_knowledge_fts(db: sqlite3.Connection) -> None:
    ensure_fts_table(
        db,
        "learning_events_fts",
        "concept_key",
        ("concept", "source", "evidence"),
    )
    db.execute("DELETE FROM learning_events_fts")
    db.execute(
        """
        INSERT INTO learning_events_fts(concept_key, concept, source, evidence)
        SELECT concept_key, concept, source, evidence
        FROM learning_events
        WHERE validated = 1
        """
    )


def search_knowledge(
    query: str,
    db_path: Path | str = DB_PATH,
    limit: int = 5,
) -> list[KnowledgeRecord]:
    terms = _query_terms(query)
    fts_query = build_fts_query(terms)
    if not terms or not fts_query or limit <= 0:
        return []

    with connect(db_path) as db:
        table_exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'learning_events'"
        ).fetchone()
        if table_exists is None:
            return []

        sync_knowledge_fts(db)
        rows = db.execute(
            """
            SELECT le.concept, le.source, le.evidence, le.learned_on,
                   bm25(learning_events_fts, 4.0, 1.0, 2.0) AS rank
            FROM learning_events_fts
            JOIN learning_events le ON le.concept_key = learning_events_fts.concept_key
            WHERE learning_events_fts MATCH ? AND le.validated = 1
            ORDER BY rank ASC, le.learned_on DESC
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()

    return [
        KnowledgeRecord(
            row["concept"],
            row["source"],
            row["evidence"],
            row["learned_on"],
        )
        for row in rows
    ]
