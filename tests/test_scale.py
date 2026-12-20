"""Tests for scale features: discovery filters, limits, streaming writers, dataset."""

from __future__ import annotations

import json
import sqlite3
import zipfile

import pytest

from anyextrator.config import Config
from anyextrator.core.archive import ArchiveLimits, DocumentDiscovery
from anyextrator.core.extractor import build_extractor_registry
from anyextrator.core.pipeline import ProcessingPipeline
from anyextrator.models import DocumentResult, PageResult
from anyextrator.output.csv_writer import write_csv, write_txt
from anyextrator.output.dataset import dataset_stats, write_dataset
from anyextrator.output.json_writer import (
    append_jsonl,
    finalize_json,
    finalize_jsonl,
    iter_jsonl,
    read_jsonl,
)
from anyextrator.output.session import clear_session_file, load_processed_files, save_processed_file
from anyextrator.providers.base import BaseOCRProvider


class DummyProvider(BaseOCRProvider):
    name = "dummy"

    def ocr_image(self, image_bytes, page_num, pdf_path):
        return ""


def test_discovery_include_exclude_filters(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    (tmp_path / "b.log").write_text("hello log")
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "c.txt").write_text("nested")

    with DocumentDiscovery(tmp_path, include_patterns=["*.txt"]) as discovery:
        names = {d.display_name for d in discovery}
    assert "a.txt" in names
    assert "nested/c.txt" in names
    assert "b.log" not in names

    with DocumentDiscovery(tmp_path, exclude_patterns=["nested/*"]) as discovery:
        names = {d.display_name for d in discovery}
    assert "nested/c.txt" not in names
    assert "a.txt" in names


def test_discovery_deduplicates_by_content(tmp_path):
    (tmp_path / "one.txt").write_text("same content")
    (tmp_path / "two.txt").write_text("same content")
    (tmp_path / "three.txt").write_text("different content")

    with DocumentDiscovery(tmp_path, deduplicate=True) as discovery:
        found = list(discovery)
    assert len(found) == 2
    assert all(doc.sha256 for doc in found)


def test_discovery_skips_oversized_files(tmp_path):
    (tmp_path / "small.txt").write_text("ok")
    (tmp_path / "big.txt").write_text("x" * 1000)
    with DocumentDiscovery(tmp_path, max_file_size_bytes=100) as discovery:
        names = {d.display_name for d in discovery}
    assert names == {"small.txt"}


def test_discovery_skips_vcs_directories(tmp_path):
    git = tmp_path / ".git"
    git.mkdir()
    (git / "config.txt").write_text("secret")
    (tmp_path / "real.txt").write_text("visible")
    with DocumentDiscovery(tmp_path) as discovery:
        names = {d.display_name for d in discovery}
    assert names == {"real.txt"}


def test_archive_member_limit(tmp_path):
    with zipfile.ZipFile(tmp_path / "many.zip", "w") as zf:
        for i in range(10):
            zf.writestr(f"f{i}.txt", f"content {i}")
    limits = ArchiveLimits(max_members=2)
    with DocumentDiscovery(tmp_path, limits=limits) as discovery:
        found = list(discovery)
    assert len(found) == 2


def test_nested_archive_depth_limit(tmp_path):
    inner = tmp_path / "inner.zip"
    with zipfile.ZipFile(inner, "w") as zf:
        zf.writestr("deep.txt", "deep@example.com")
    outer = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer, "w") as zf:
        zf.write(inner, "inner.zip")
    inner.unlink()

    with DocumentDiscovery(tmp_path, max_archive_depth=1) as discovery:
        found = list(discovery)
    assert found == []

    with DocumentDiscovery(tmp_path, max_archive_depth=2) as discovery:
        names = {d.display_name for d in discovery}
    assert "outer.zip!inner.zip!deep.txt" in names


def _make_result(filename, status="success", pages=None):
    result = DocumentResult(filename=filename, file_type="text", status=status)
    result.pages = pages if pages is not None else []
    return result


def test_streaming_writers_clean_and_emit(tmp_path):
    temp = tmp_path / "out.jsonl.tmp"
    good = _make_result(
        "good.txt",
        pages=[
            PageResult(
                page=1,
                status="success",
                extractions={"email": ["a@b.com"], "phone": ["5551234567"]},
            ),
            PageResult(page=2, status="success", extractions={"email": []}),
        ],
    )
    failed = _make_result("bad.txt", status="failed", pages=[PageResult(page=1, status="failed")])
    append_jsonl(good, temp)
    append_jsonl(failed, temp)

    out_json = tmp_path / "out.json"
    out_jsonl = tmp_path / "out.ndjson"
    assert finalize_json(temp, out_json)
    assert finalize_jsonl(temp, out_jsonl)

    data = json.loads(out_json.read_text())
    assert len(data) == 1
    assert data[0]["filename"] == "good.txt"
    assert len(data[0]["pages"]) == 1
    assert "ocr_text" not in data[0]["pages"][0]

    lines = [json.loads(line) for line in out_jsonl.read_text().splitlines() if line]
    assert len(lines) == 1

    raw_records = list(iter_jsonl(temp))
    assert len(raw_records) == 2
    assert len(read_jsonl(temp)) == 2

    csv_path = tmp_path / "out.csv"
    txt_path = tmp_path / "out.txt"
    assert write_csv(iter_jsonl(temp), csv_path, ["email", "phone"])
    csv_lines = csv_path.read_text().splitlines()
    assert len(csv_lines) == 3
    assert "a@b.com" in csv_lines[1]

    assert write_txt(iter_jsonl(temp), txt_path, ["email", "phone"])
    txt_values = txt_path.read_text().splitlines()
    assert "a@b.com" in txt_values
    assert "5551234567" in txt_values


def test_finalize_json_empty_temp(tmp_path):
    out = tmp_path / "empty.json"
    assert finalize_json(tmp_path / "missing.tmp", out)
    assert json.loads(out.read_text()) == []


def test_write_dataset_accepts_generator_and_batches(tmp_path):
    db = tmp_path / "dataset.db"
    records = (
        {
            "filename": f"doc{i}.txt",
            "file_type": "text",
            "status": "success",
            "elapsed_seconds": 0.1,
            "sha256": f"hash{i}",
            "size_bytes": 10,
            "pages": [{"page": 1, "extractions": {"email": [f"u{i}@example.com"]}}],
        }
        for i in range(5)
    )
    assert write_dataset(records, db, batch_size=2)
    stats = dataset_stats(db)
    assert stats["documents"] == 5
    assert stats["extractions"] == 5
    with sqlite3.connect(db) as conn:
        row = conn.execute("SELECT sha256, size_bytes, page_count FROM documents WHERE filename='doc0.txt'").fetchone()
    assert row == ("hash0", 10, 1)


def test_write_dataset_migrates_old_schema(tmp_path):
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:
        conn.executescript(
            """
            CREATE TABLE documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT UNIQUE NOT NULL,
                file_type TEXT,
                status TEXT,
                elapsed_seconds REAL,
                processed_at TEXT
            );
            """
        )
    records = [
        {
            "filename": "new.txt",
            "file_type": "text",
            "status": "success",
            "elapsed_seconds": 0.2,
            "sha256": "abc",
            "size_bytes": 3,
            "pages": [{"page": 1, "extractions": {"email": ["x@y.com"]}}],
        }
    ]
    assert write_dataset(records, db)
    with sqlite3.connect(db) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(documents)")}
        assert {"sha256", "size_bytes", "page_count", "error"} <= cols
        row = conn.execute("SELECT sha256 FROM documents WHERE filename='new.txt'").fetchone()
        assert row == ("abc",)


def test_dataset_fts_index(tmp_path):
    db = tmp_path / "fts.db"
    records = [
        {
            "filename": "a.txt",
            "file_type": "text",
            "status": "success",
            "pages": [{"page": 1, "extractions": {"email": ["jane@example.com"]}}],
        }
    ]
    assert write_dataset(records, db)
    try:
        with sqlite3.connect(db) as conn:
            rows = conn.execute(
                "SELECT value FROM extractions_fts WHERE extractions_fts MATCH 'jane'"
            ).fetchall()
    except sqlite3.OperationalError:
        pytest.skip("SQLite build lacks FTS5")
    assert ("jane@example.com",) in rows


def test_pipeline_truncates_unit_text(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("Email: a@b.com and more text")
    cfg = Config(strategy="regex", extractors=["email"], max_chars_per_unit=5)
    pipeline = ProcessingPipeline(DummyProvider(cfg), build_extractor_registry({}), cfg)
    result = pipeline.process_document(str(doc))
    assert result.status == "success"
    assert result.pages[0].extractions["email"] == []


def test_session_helpers(tmp_path):
    session = tmp_path / "session.log"
    save_processed_file(session, "a.txt")
    save_processed_file(session, "b.txt")
    assert load_processed_files(session) == {"a.txt", "b.txt"}
    clear_session_file(session)
    assert load_processed_files(session) == set()
