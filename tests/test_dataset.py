"""Tests for the SQLite structured dataset store."""

import json
import sqlite3

from anyextrator.output.dataset import dataset_stats, write_dataset

RECORDS = [
    {
        "filename": "report.pdf",
        "file_type": "pdf",
        "status": "success",
        "elapsed_seconds": 1.5,
        "entities": [
            {
                "full_name": "Jane Doe",
                "email": ["jane@x.com", "jd@x.com"],
                "employer": "Acme Corp",
            }
        ],
        "pages": [
            {
                "page": 1,
                "extractions": {"email": ["jane@x.com", "jd@x.com"], "ssn": ["123-45-6789"]},
            }
        ],
    },
    {
        "filename": "archive.zip!notes.txt",
        "file_type": "text",
        "status": "success",
        "elapsed_seconds": 0.2,
        "pages": [{"page": 1, "extractions": {"email": ["carol@example.org"]}}],
    },
]


def _fetchall(db_path, sql):
    with sqlite3.connect(db_path) as conn:
        return conn.execute(sql).fetchall()


def test_write_dataset_creates_schema(tmp_path):
    db = tmp_path / "dataset.db"
    assert write_dataset(RECORDS, db)

    stats = dataset_stats(db)
    assert stats["documents"] == 2
    assert stats["entities"] == 1
    assert stats["extractions"] == 4  # 2 emails + 1 ssn + 1 email in second doc
    assert stats["entity_attributes"] == 4  # name, 2 emails, employer

    row = _fetchall(db, "SELECT name, attributes FROM entities")[0]
    assert row[0] == "Jane Doe"
    attrs = json.loads(row[1])
    assert attrs["employer"] == "Acme Corp"


def test_write_dataset_provenance(tmp_path):
    db = tmp_path / "dataset.db"
    write_dataset(RECORDS, db)
    rows = _fetchall(
        db,
        "SELECT d.filename, e.page, e.field, e.value "
        "FROM extractions e JOIN documents d ON d.id = e.document_id ORDER BY e.value",
    )
    assert ("report.pdf", 1, "ssn", "123-45-6789") in rows
    assert ("archive.zip!notes.txt", 1, "email", "carol@example.org") in rows


def test_write_dataset_idempotent_rerun(tmp_path):
    db = tmp_path / "dataset.db"
    write_dataset(RECORDS, db)
    write_dataset(RECORDS, db)  # re-run must replace, not duplicate
    stats = dataset_stats(db)
    assert stats["documents"] == 2
    assert stats["extractions"] == 4
    assert stats["entities"] == 1


def test_field_summary_view(tmp_path):
    db = tmp_path / "dataset.db"
    write_dataset(RECORDS, db)
    rows = dict(
        ((f, v), c) for f, v, c in _fetchall(db, "SELECT field, value, document_count FROM field_summary")
    )
    assert rows[("email", "jane@x.com")] == 1
    assert rows[("ssn", "123-45-6789")] == 1


def test_entity_attribute_query(tmp_path):
    db = tmp_path / "dataset.db"
    write_dataset(RECORDS, db)
    rows = _fetchall(
        db,
        "SELECT e.name, a.value FROM entity_attributes a "
        "JOIN entities e ON e.id = a.entity_id WHERE a.field = 'email' ORDER BY a.value",
    )
    assert rows == [("Jane Doe", "jane@x.com"), ("Jane Doe", "jd@x.com")]
