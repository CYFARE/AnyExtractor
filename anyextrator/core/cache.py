"""Content-addressed SQLite result cache for large-scale processing.

Successful document results are keyed by ``(content_sha256, config_fingerprint)``
so reruns over millions of documents (or identical files in different folders)
skip all extraction work.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CACHE_SCHEMA_VERSION = "1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS result_cache (
    content_sha256 TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (content_sha256, fingerprint)
);
CREATE INDEX IF NOT EXISTS idx_result_cache_created ON result_cache(created_at);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""

#: Config attributes that influence extracted output. Deliberately excludes
#: secrets, output paths, concurrency, logging and cache settings.
_FINGERPRINT_KEYS = (
    "provider",
    "model",
    "base_url",
    "azure_deployment",
    "strategy",
    "extractors",
    "custom_regex",
    "prompt",
    "ai_chunk_chars",
    "chunk_overlap",
    "max_chunks_per_document",
    "page_dpi",
    "use_embedded_text",
    "max_pages_per_document",
    "max_chars_per_unit",
    "llm_temperature",
    "llm_max_tokens",
    "vision_max_tokens",
    "ocr_language",
    "got_ocr_device",
    "got_ocr_dtype",
    "max_image_dimension",
    "provider_vision",
    "extractors",
)


def make_fingerprint(config: Any) -> str:
    """Return a stable hash of every config value that affects extraction."""
    payload: dict[str, Any] = {
        "schema": CACHE_SCHEMA_VERSION,
    }
    for key in _FINGERPRINT_KEYS:
        value = getattr(config, key, None)
        if isinstance(value, list):
            value = sorted(str(v) for v in value)
        elif isinstance(value, dict):
            value = {str(k): value[k] for k in sorted(value, key=str)}
        payload[key] = value
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ResultCache:
    """Thread-safe SQLite cache of successful document results."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "cache.db"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            self.db_path, timeout=30.0, check_same_thread=False
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.executescript(_SCHEMA)
        self._conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
            (CACHE_SCHEMA_VERSION,),
        )
        self._conn.commit()

    def get(self, content_sha256: str, fingerprint: str) -> dict[str, Any] | None:
        """Return the cached result dict, or None on a miss."""
        with self._lock:
            try:
                row = self._conn.execute(
                    "SELECT result_json FROM result_cache "
                    "WHERE content_sha256 = ? AND fingerprint = ?",
                    (content_sha256, fingerprint),
                ).fetchone()
            except sqlite3.Error as exc:
                logger.debug("Cache lookup failed: %s", exc)
                return None
        if not row:
            return None
        try:
            data = json.loads(row[0])
            return data if isinstance(data, dict) else None
        except (json.JSONDecodeError, TypeError):
            return None

    def put(self, content_sha256: str, fingerprint: str, result: dict[str, Any]) -> None:
        """Store a result dict (replaces any existing entry)."""
        now = datetime.now(timezone.utc).isoformat()
        try:
            payload = json.dumps(result, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            logger.debug("Could not serialize result for cache: %s", exc)
            return
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT OR REPLACE INTO result_cache "
                    "(content_sha256, fingerprint, result_json, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (content_sha256, fingerprint, payload, now),
                )
                self._conn.commit()
            except sqlite3.Error as exc:
                logger.debug("Cache write failed: %s", exc)

    def clear(self) -> int:
        """Remove all cached results; returns number of deleted rows."""
        with self._lock:
            try:
                count = self._conn.execute("SELECT COUNT(*) FROM result_cache").fetchone()[0]
                self._conn.execute("DELETE FROM result_cache")
                self._conn.commit()
                return int(count)
            except sqlite3.Error as exc:
                logger.debug("Cache clear failed: %s", exc)
                return 0

    def stats(self) -> dict[str, Any]:
        """Return cache statistics."""
        with self._lock:
            try:
                entries = self._conn.execute(
                    "SELECT COUNT(*) FROM result_cache"
                ).fetchone()[0]
                size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
                return {"entries": int(entries), "db_bytes": size_bytes, "path": str(self.db_path)}
            except (sqlite3.Error, OSError):
                return {"entries": 0, "db_bytes": 0, "path": str(self.db_path)}

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
