"""SQLite storage for the Markdown concept vault."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime


_SCHEMA = """
CREATE TABLE IF NOT EXISTS concepts (
    concept_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    core_idea TEXT NOT NULL,
    body TEXT NOT NULL,
    body_hash TEXT NOT NULL,
    embedding_json TEXT NOT NULL DEFAULT '[]',
    topics_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS concepts_fts USING fts5(
    concept_id UNINDEXED, title, core_idea, body
);
CREATE TABLE IF NOT EXISTS sources (
    source_uid TEXT PRIMARY KEY,
    source_kind TEXT NOT NULL,
    source_version TEXT NOT NULL DEFAULT '1',
    license TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    journal_or_server TEXT NOT NULL DEFAULT '',
    authors_json TEXT NOT NULL DEFAULT '[]',
    published_at TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    decisions_json TEXT NOT NULL DEFAULT '[]',
    error_detail TEXT NOT NULL DEFAULT '',
    processed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS contributions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    concept_id TEXT NOT NULL,
    source_uid TEXT NOT NULL,
    claim_summary TEXT NOT NULL,
    evidence_quote TEXT NOT NULL,
    limits_text TEXT NOT NULL,
    citation TEXT NOT NULL,
    decision_value REAL NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(concept_id, source_uid, claim_summary)
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    sources_processed INTEGER NOT NULL DEFAULT 0,
    concepts_merged INTEGER NOT NULL DEFAULT 0,
    concepts_created INTEGER NOT NULL DEFAULT 0,
    skipped_redundant INTEGER NOT NULL DEFAULT 0,
    quarantined INTEGER NOT NULL DEFAULT 0,
    needs_review INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);
"""


def utc_now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def connect(db_path):
    conn = sqlite3.connect(db_path, isolation_level=None, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(_SCHEMA)
    except BaseException:
        conn.close()
        raise
    return conn


@contextmanager
def write_transaction(conn):
    """Serialize writes and compose with a transaction owned by the caller."""
    if conn.in_transaction:
        conn.execute("SAVEPOINT grounded_kg_write")
        try:
            yield
            conn.execute("RELEASE grounded_kg_write")
        except BaseException:
            conn.execute("ROLLBACK TO grounded_kg_write")
            conn.execute("RELEASE grounded_kg_write")
            raise
    else:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


def upsert_concept(
    conn, concept_id, *, title, core_idea, body, body_hash,
    embedding=(), topics=(), updated_at=None,
):
    with write_transaction(conn):
        conn.execute(
            """INSERT INTO concepts (
                   concept_id, title, core_idea, body, body_hash, embedding_json,
                   topics_json, updated_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (concept_id) DO UPDATE SET
                   title=excluded.title, core_idea=excluded.core_idea,
                   body=excluded.body, body_hash=excluded.body_hash,
                   embedding_json=excluded.embedding_json,
                   topics_json=excluded.topics_json, updated_at=excluded.updated_at""",
            (concept_id, title, core_idea, body, body_hash, json.dumps(list(embedding or ())),
             json.dumps(list(topics)), updated_at or utc_now()),
        )
        conn.execute("DELETE FROM concepts_fts WHERE concept_id = ?", (concept_id,))
        conn.execute(
            "INSERT INTO concepts_fts(concept_id, title, core_idea, body) VALUES (?, ?, ?, ?)",
            (concept_id, title, core_idea, body),
        )


def contribution_exists(conn, concept_id, source_uid, claim_summary):
    return conn.execute(
        """SELECT 1 FROM contributions
           WHERE concept_id = ? AND source_uid = ? AND claim_summary = ?""",
        (concept_id, source_uid, claim_summary),
    ).fetchone() is not None


def record_contribution(
    conn, concept_id, source_uid, claim_summary, evidence_quote, limits_text,
    citation, decision_value, created_at=None,
):
    cursor = conn.execute(
        """INSERT OR IGNORE INTO contributions (
               concept_id, source_uid, claim_summary, evidence_quote, limits_text,
               citation, decision_value, created_at
           ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (concept_id, source_uid, claim_summary, evidence_quote, limits_text,
         citation, decision_value, created_at or utc_now()),
    )
    return cursor.rowcount == 1


def load_processed_source_uids(conn):
    return {
        row["source_uid"]
        for row in conn.execute(
            "SELECT source_uid FROM sources WHERE status IN ('ok', 'skipped_empty', 'skipped_screen')"
        )
    }
