import re
import sqlite3


def sanitize_fts_terms(terms: list[str]) -> list[str]:
    cleaned: list[str] = []
    for term in terms:
        tokens = re.findall(r"[A-Za-z0-9_]+", term.casefold())
        for token in tokens:
            if len(token) > 2 and token not in cleaned:
                cleaned.append(token)
    return cleaned[:20]


def build_fts_query(terms: list[str]) -> str:
    tokens = sanitize_fts_terms(terms)
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)


def ensure_fts_table(
    db: sqlite3.Connection,
    table_name: str,
    key_column: str,
    indexed_columns: tuple[str, ...],
) -> None:
    cols = ", ".join([f"{key_column} UNINDEXED", *indexed_columns])
    db.execute(
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS {table_name}
        USING fts5({cols}, tokenize='porter unicode61')
        """
    )
