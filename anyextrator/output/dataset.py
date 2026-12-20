"""Structured intelligence dataset storage (SQLite).

Stores extraction results in a fully queryable relational schema:

- documents          one row per processed document
- extractions        one row per (document, page, field, value) match
- entities           one row per identified person/entity (attributes as JSON)
- entity_attributes  one row per (entity, field, value) for SQL querying
- field_summary      VIEW: distinct values per field with document counts
- extractions_fts    optional FTS5 full-text index over extracted values

The database is idempotent: re-processing a document replaces its rows.
Uses WAL mode and batched inserts for high-throughput processing.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT UNIQUE NOT NULL,
    file_type TEXT,
    status TEXT,
    elapsed_seconds REAL,
    processed_at TEXT,
    sha256 TEXT,
    size_bytes INTEGER,
    page_count INTEGER,
    error TEXT
);
CREATE TABLE IF NOT EXISTS extractions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER,
    field TEXT NOT NULL,
    value TEXT NOT NULL,
    UNIQUE (document_id, page, field, value)
);
CREATE INDEX IF NOT EXISTS idx_extractions_field ON extractions(field);
CREATE INDEX IF NOT EXISTS idx_extractions_value ON extractions(value);
CREATE INDEX IF NOT EXISTS idx_extractions_document ON extractions(document_id);
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    name TEXT,
    attributes TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name);
CREATE INDEX IF NOT EXISTS idx_entities_document ON entities(document_id);
CREATE TABLE IF NOT EXISTS entity_attributes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_id INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    field TEXT NOT NULL,
    value TEXT NOT NULL,
    UNIQUE (entity_id, field, value)
);
CREATE INDEX IF NOT EXISTS idx_entity_attributes_field ON entity_attributes(field);
CREATE INDEX IF NOT EXISTS idx_entity_attributes_value ON entity_attributes(value);
CREATE VIEW IF NOT EXISTS field_summary AS
    SELECT field, value, COUNT(DISTINCT document_id) AS document_count
    FROM extractions
    GROUP BY field, value
    ORDER BY field, document_count DESC;
"""

_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS extractions_fts USING fts5(
    value,
    field UNINDEXED,
    content='extractions',
    content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS extractions_ai AFTER INSERT ON extractions BEGIN
    INSERT INTO extractions_fts(rowid, value, field) VALUES (new.id, new.value, new.field);
END;
CREATE TRIGGER IF NOT EXISTS extractions_ad AFTER DELETE ON extractions BEGIN
    INSERT INTO extractions_fts(extractions_fts, rowid, value, field)
    VALUES ('delete', old.id, old.value, old.field);
END;
CREATE TRIGGER IF NOT EXISTS extractions_au AFTER UPDATE ON extractions BEGIN
    INSERT INTO extractions_fts(extractions_fts, rowid, value, field)
    VALUES ('delete', old.id, old.value, old.field);
    INSERT INTO extractions_fts(rowid, value, field) VALUES (new.id, new.value, new.field);
END;
"""

_DOCUMENT_COLUMNS = {
    "sha256": "TEXT",
    "size_bytes": "INTEGER",
    "page_count": "INTEGER",
    "error": "TEXT",
}


def _as_values(value: Any) -> list[str]:
    """Normalize an entity attribute value to a list of strings."""
    if isinstance(value, list):
        return [v for v in value if isinstance(v, str) and v]
    if isinstance(value, str) and value:
        return [value]
    return []


def _migrate(conn: sqlite3.Connection) -> None:
    """Add new columns to older databases without breaking existing data."""
    existing = {
        row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()
    }
    for column, column_type in _DOCUMENT_COLUMNS.items():
        if column not in existing:
            try:
                conn.execute(f"ALTER TABLE documents ADD COLUMN {column} {column_type}")
            except sqlite3.Error as exc:
                logger.debug("Could not add documents.%s: %s", column, exc)


def _setup_fts(conn: sqlite3.Connection) -> None:
    try:
        conn.executescript(_FTS_SCHEMA)
    except sqlite3.Error as exc:
        logger.debug("SQLite FTS5 unavailable; full-text index disabled: %s", exc)


def write_dataset(
    records: Iterable[dict[str, Any]],
    db_path: str | Path,
    *,
    batch_size: int = 500,
) -> bool:
    """Write processed document records (final-JSON shape) into a SQLite dataset."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()

    try:
        conn = sqlite3.connect(db_path)
    except sqlite3.Error as exc:
        logger.error("Failed to open dataset %s: %s", db_path, exc)
        return False

    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(_SCHEMA)
        _migrate(conn)
        _setup_fts(conn)
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )

        doc_count = 0
        extraction_count = 0
        entity_count = 0
        pending = 0

        for record in records:
            if not isinstance(record, dict):
                continue
            filename = record.get("filename", record.get("pdf_filename", ""))
            if not filename:
                continue

            existing = conn.execute(
                "SELECT id FROM documents WHERE filename = ?", (filename,)
            ).fetchone()
            if existing:
                # ON DELETE CASCADE removes extractions, entities and attributes.
                conn.execute("DELETE FROM documents WHERE id = ?", (existing[0],))

            cur = conn.execute(
                "INSERT INTO documents "
                "(filename, file_type, status, elapsed_seconds, processed_at, "
                "sha256, size_bytes, page_count, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    filename,
                    record.get("file_type", "unknown"),
                    record.get("status", "unknown"),
                    record.get("elapsed_seconds", 0.0),
                    now,
                    record.get("sha256"),
                    record.get("size_bytes"),
                    len(record.get("pages", []) or []),
                    record.get("error"),
                ),
            )
            doc_id = cur.lastrowid
            doc_count += 1

            extraction_rows: list[tuple[int, Any, str, str]] = []
            for page in record.get("pages", []) or []:
                page_num = page.get("page")
                for field, values in (page.get("extractions") or {}).items():
                    for value in values or []:
                        extraction_rows.append((doc_id, page_num, field, value))
            if extraction_rows:
                conn.executemany(
                    "INSERT OR IGNORE INTO extractions "
                    "(document_id, page, field, value) VALUES (?, ?, ?, ?)",
                    extraction_rows,
                )
                extraction_count += len(extraction_rows)

            for entity in record.get("entities") or []:
                name = entity.get("full_name")
                if isinstance(name, list):
                    name = name[0] if name else None
                cur = conn.execute(
                    "INSERT INTO entities (document_id, name, attributes) VALUES (?, ?, ?)",
                    (doc_id, name, json.dumps(entity, ensure_ascii=False)),
                )
                entity_id = cur.lastrowid
                entity_count += 1
                attr_rows: list[tuple[int, str, str]] = []
                for field, value in entity.items():
                    for item in _as_values(value):
                        attr_rows.append((entity_id, str(field), item))
                if attr_rows:
                    conn.executemany(
                        "INSERT OR IGNORE INTO entity_attributes "
                        "(entity_id, field, value) VALUES (?, ?, ?)",
                        attr_rows,
                    )

            pending += 1
            if batch_size > 0 and pending >= batch_size:
                conn.commit()
                pending = 0

        conn.commit()
        logger.info(
            "Dataset updated at %s (%s documents, %s extractions, %s entities)",
            db_path,
            doc_count,
            extraction_count,
            entity_count,
        )
        return True
    except (sqlite3.Error, OSError) as exc:
        try:
            conn.rollback()
        except sqlite3.Error:
            pass
        logger.error("Failed to write dataset to %s: %s", db_path, exc)
        return False
    finally:
        try:
            conn.close()
        except sqlite3.Error:
            pass


def dataset_stats(db_path: str | Path) -> dict[str, int]:
    """Return row counts for the dataset tables."""
    stats: dict[str, int] = {}
    try:
        with sqlite3.connect(db_path) as conn:
            for table in ("documents", "extractions", "entities", "entity_attributes"):
                stats[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    except sqlite3.Error as exc:
        logger.error("Could not read dataset %s: %s", db_path, exc)
    return stats
