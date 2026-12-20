"""Content hashing helpers used for caching, deduplication and provenance."""

from __future__ import annotations

import hashlib
from pathlib import Path

#: Default streaming read size (1 MiB) — keeps memory bounded for huge files.
HASH_CHUNK_SIZE = 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of a byte string."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = HASH_CHUNK_SIZE) -> tuple[str, int]:
    """Stream a file and return ``(sha256_hex, size_bytes)``.

    Uses a bounded chunk buffer so multi-gigabyte files can be hashed without
    loading them into memory.
    """
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size
