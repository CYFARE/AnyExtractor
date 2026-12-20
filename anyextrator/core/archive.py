"""Archive discovery and safe decompression.

Expands archives (zip, tar, tar.gz/bz2/xz, gz/bz2/xz, and optionally 7z/rar)
into a temporary directory and recursively finds supported documents inside
them — including documents nested inside further archives.

Safety limits protect against zip bombs, path traversal (zip-slip), and
extraction of unbounded member counts or sizes.
"""

from __future__ import annotations

import bz2
import fnmatch
import gzip
import logging
import lzma
import os
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from anyextrator.core.documents import is_archive, is_supported_document
from anyextrator.utils.errors import ArchiveLimitError
from anyextrator.utils.hashing import sha256_file

logger = logging.getLogger(__name__)

MAX_ARCHIVE_DEPTH = 3
DEFAULT_MAX_ARCHIVE_MEMBERS = 10000
DEFAULT_MAX_ARCHIVE_MEMBER_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_ARCHIVE_TOTAL_BYTES = 2048 * 1024 * 1024
_COPY_CHUNK = 1024 * 1024


@dataclass
class ArchiveLimits:
    """Safety limits applied while extracting archive contents."""

    max_members: int = DEFAULT_MAX_ARCHIVE_MEMBERS
    max_member_bytes: int = DEFAULT_MAX_ARCHIVE_MEMBER_BYTES
    max_total_bytes: int = DEFAULT_MAX_ARCHIVE_TOTAL_BYTES


@dataclass
class DiscoveredFile:
    """A document ready for processing, possibly extracted from an archive."""

    path: str  # real path on disk (may live inside a temp extraction dir)
    display_name: str  # e.g. "records.zip!scans/form.pdf"
    size_bytes: int | None = None
    sha256: str | None = None


def _safe_target(base: Path, member_name: str) -> Path | None:
    """Resolve a member path inside base, rejecting path traversal (zip-slip)."""
    member_name = member_name.replace("\\", "/")
    if member_name.startswith("/") or member_name.startswith("~"):
        logger.warning("Skipping unsafe archive member path: %s", member_name)
        return None
    target = (base / member_name).resolve()
    try:
        target.relative_to(base.resolve())
    except ValueError:
        logger.warning("Skipping unsafe archive member path: %s", member_name)
        return None
    return target


def _copy_limited(src, dst, max_bytes: int, counter: list[int], total_limit: int) -> int:
    """Copy stream with per-member and archive-wide byte limits."""
    written = 0
    while True:
        chunk = src.read(_COPY_CHUNK)
        if not chunk:
            break
        written += len(chunk)
        counter[0] += len(chunk)
        if written > max_bytes:
            raise ArchiveLimitError(f"Archive member exceeds {max_bytes} bytes")
        if counter[0] > total_limit:
            raise ArchiveLimitError(f"Archive exceeds total extraction limit of {total_limit} bytes")
        dst.write(chunk)
    return written


def _extract_zip(archive_path: Path, dest: Path, limits: ArchiveLimits) -> list[Path]:
    extracted: list[Path] = []
    counter = [0]
    total_declared = 0
    with zipfile.ZipFile(archive_path) as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        if len(infos) > limits.max_members:
            logger.warning(
                "Archive %s has %s members; limiting to %s",
                archive_path.name,
                len(infos),
                limits.max_members,
            )
        for info in infos[: limits.max_members]:
            if info.file_size and info.file_size > limits.max_member_bytes:
                logger.warning("Skipping oversized archive member %s", info.filename)
                continue
            total_declared += info.file_size or 0
            if total_declared > limits.max_total_bytes:
                logger.warning("Stopping extraction of %s: total size limit", archive_path.name)
                break
            target = _safe_target(dest, info.filename)
            if target is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with zf.open(info) as src, open(target, "wb") as dst:
                    _copy_limited(src, dst, limits.max_member_bytes, counter, limits.max_total_bytes)
            except ArchiveLimitError as exc:
                logger.warning("Skipped %s from %s: %s", info.filename, archive_path.name, exc)
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            extracted.append(target)
    return extracted


def _extract_tar(archive_path: Path, dest: Path, limits: ArchiveLimits) -> list[Path]:
    extracted: list[Path] = []
    counter = [0]
    count = 0
    with tarfile.open(archive_path) as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            if count >= limits.max_members:
                logger.warning("Stopping extraction of %s: member limit", archive_path.name)
                break
            if member.size and member.size > limits.max_member_bytes:
                logger.warning("Skipping oversized archive member %s", member.name)
                continue
            if counter[0] + (member.size or 0) > limits.max_total_bytes:
                logger.warning("Stopping extraction of %s: total size limit", archive_path.name)
                break
            target = _safe_target(dest, member.name)
            if target is None:
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with src, open(target, "wb") as dst:
                    _copy_limited(src, dst, limits.max_member_bytes, counter, limits.max_total_bytes)
            except ArchiveLimitError as exc:
                logger.warning("Skipped %s from %s: %s", member.name, archive_path.name, exc)
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            extracted.append(target)
            count += 1
    return extracted


def _extract_single_stream(
    archive_path: Path, dest: Path, opener, suffix: str, limits: ArchiveLimits
) -> list[Path]:
    inner_name = archive_path.name[: -len(suffix)] or "decompressed"
    target = _safe_target(dest, inner_name)
    if target is None:
        return []
    target.parent.mkdir(parents=True, exist_ok=True)
    counter = [0]
    try:
        with opener(archive_path, "rb") as src, open(target, "wb") as dst:
            _copy_limited(
                src, dst, limits.max_member_bytes, counter, limits.max_total_bytes
            )
    except ArchiveLimitError as exc:
        logger.warning("Skipped compressed stream %s: %s", archive_path.name, exc)
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        return []
    return [target]


def _extract_gz(archive_path: Path, dest: Path, limits: ArchiveLimits) -> list[Path]:
    return _extract_single_stream(archive_path, dest, gzip.open, ".gz", limits)


def _extract_bz2(archive_path: Path, dest: Path, limits: ArchiveLimits) -> list[Path]:
    return _extract_single_stream(archive_path, dest, bz2.open, ".bz2", limits)


def _extract_xz(archive_path: Path, dest: Path, limits: ArchiveLimits) -> list[Path]:
    return _extract_single_stream(archive_path, dest, lzma.open, ".xz", limits)


def _extract_7z(archive_path: Path, dest: Path, limits: ArchiveLimits) -> list[Path]:
    try:
        import py7zr
    except ImportError:
        logger.warning("Skipping %s — install 'py7zr' for .7z support", archive_path)
        return []
    with py7zr.SevenZipFile(archive_path) as z:
        names = z.getnames()
        if len(names) > limits.max_members:
            logger.warning("Skipping %s: too many members", archive_path)
            return []
        for name in names:
            if _safe_target(dest, name) is None:
                logger.warning("Skipping %s — unsafe member path", archive_path)
                return []
        z.extractall(dest)
    return [p for p in dest.rglob("*") if p.is_file()]


def _extract_rar(archive_path: Path, dest: Path, limits: ArchiveLimits) -> list[Path]:
    try:
        import rarfile
    except ImportError:
        logger.warning("Skipping %s — install 'rarfile' for .rar support", archive_path)
        return []
    with rarfile.RarFile(archive_path) as rf:
        infos = rf.infolist()
        if len(infos) > limits.max_members:
            logger.warning("Skipping %s: too many members", archive_path)
            return []
        for info in infos:
            if _safe_target(dest, info.filename) is None:
                logger.warning("Skipping %s — unsafe member path", archive_path)
                return []
        rf.extractall(dest)
    return [p for p in dest.rglob("*") if p.is_file()]


def _extract_archive(
    archive_path: Path, dest: Path, limits: ArchiveLimits | None = None
) -> list[Path]:
    limits = limits or ArchiveLimits()
    name = archive_path.name.lower()
    try:
        if name.endswith(".zip"):
            return _extract_zip(archive_path, dest, limits)
        if name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")):
            return _extract_tar(archive_path, dest, limits)
        if name.endswith(".gz"):
            return _extract_gz(archive_path, dest, limits)
        if name.endswith(".bz2"):
            return _extract_bz2(archive_path, dest, limits)
        if name.endswith(".xz"):
            return _extract_xz(archive_path, dest, limits)
        if name.endswith(".7z"):
            return _extract_7z(archive_path, dest, limits)
        if name.endswith(".rar"):
            return _extract_rar(archive_path, dest, limits)
    except ArchiveLimitError as exc:
        logger.warning("Archive %s exceeded limits: %s", archive_path, exc)
    except Exception as exc:
        logger.error("Failed to extract archive %s: %s", archive_path, exc)
    return []


_DEFAULT_SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__",
    ".pytest_cache", ".ruff_cache", ".mypy_cache", ".anyextrator_cache",
}


def _matches_filters(display: str, include: list[str] | None, exclude: list[str] | None) -> bool:
    if include and not any(fnmatch.fnmatch(display, pattern) for pattern in include):
        return False
    if exclude and any(fnmatch.fnmatch(display, pattern) for pattern in exclude):
        return False
    return True


class DocumentDiscovery:
    """Streaming, bounded discovery of documents (including archive contents).

    Use as a context manager; the temporary extraction directory is cleaned
    up automatically on exit.
    """

    def __init__(
        self,
        input_folder: str | Path,
        *,
        recursive: bool = True,
        include_archives: bool = True,
        max_archive_depth: int = MAX_ARCHIVE_DEPTH,
        limits: ArchiveLimits | None = None,
        include_patterns: list[str] | None = None,
        exclude_patterns: list[str] | None = None,
        max_file_size_bytes: int | None = None,
        deduplicate: bool = False,
    ) -> None:
        self.input_folder = Path(input_folder)
        self.recursive = recursive
        self.include_archives = include_archives
        self.max_archive_depth = max_archive_depth
        self.limits = limits or ArchiveLimits()
        self.include_patterns = include_patterns
        self.exclude_patterns = exclude_patterns
        self.max_file_size_bytes = max_file_size_bytes
        self.deduplicate = deduplicate
        self._temp_dir: tempfile.TemporaryDirectory | None = None
        self._seen_paths: set[str] = set()
        self._seen_hashes: set[str] = set()
        self._archive_counter = 0

    @property
    def temp_dir(self) -> tempfile.TemporaryDirectory | None:
        return self._temp_dir

    def _ensure_temp_dir(self) -> Path:
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="anyextrator_")
        return Path(self._temp_dir.name)

    def close(self) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def __enter__(self) -> "DocumentDiscovery":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _make_discovered(self, path: Path, display: str) -> DiscoveredFile | None:
        try:
            size = path.stat().st_size
        except OSError:
            return None
        if self.max_file_size_bytes and size > self.max_file_size_bytes:
            logger.debug("Skipping oversized file %s (%s bytes)", display, size)
            return None
        digest: str | None = None
        if self.deduplicate:
            try:
                digest, _ = sha256_file(path)
            except OSError:
                return None
            if digest in self._seen_hashes:
                logger.debug("Skipping duplicate content: %s", display)
                return None
            self._seen_hashes.add(digest)
        return DiscoveredFile(path=str(path), display_name=display, size_bytes=size, sha256=digest)

    def _expand_archive(
        self, archive_path: Path, display: str, depth: int
    ) -> Iterator[DiscoveredFile]:
        if depth > self.max_archive_depth:
            logger.debug("Skipping archive beyond max depth: %s", display)
            return
        self._archive_counter += 1
        extract_root = self._ensure_temp_dir() / f"archive_{self._archive_counter}"
        extract_root.mkdir(parents=True, exist_ok=True)
        logger.info("Extracting archive %s", display)
        members = _extract_archive(archive_path, extract_root, self.limits)
        for member in members:
            try:
                rel = member.relative_to(extract_root).as_posix()
            except ValueError:
                continue
            member_display = f"{display}!{rel}"
            if not _matches_filters(member_display, self.include_patterns, self.exclude_patterns):
                continue
            if is_supported_document(member):
                discovered = self._make_discovered(member, member_display)
                if discovered:
                    yield discovered
            elif is_archive(member):
                yield from self._expand_archive(member, member_display, depth + 1)

    def _walk(self) -> Iterator[DiscoveredFile]:
        folder = self.input_folder
        if folder.is_file():
            display = folder.name
            if is_supported_document(folder) and _matches_filters(
                display, self.include_patterns, self.exclude_patterns
            ):
                discovered = self._make_discovered(folder, display)
                if discovered:
                    yield discovered
            elif self.include_archives and is_archive(folder):
                yield from self._expand_archive(folder, display, 1)
            return

        if not folder.is_dir():
            logger.error("Input folder not found: %s", folder)
            return

        root = folder.resolve()
        if self.recursive:
            walker = os.walk(root)
            for dirpath, dirnames, filenames in walker:
                dirnames[:] = sorted(d for d in dirnames if d not in _DEFAULT_SKIP_DIRS)
                for filename in sorted(filenames):
                    path = Path(dirpath) / filename
                    try:
                        display = path.relative_to(root).as_posix()
                    except ValueError:
                        display = path.name
                    yield from self._handle_path(path, display, depth=1)
        else:
            try:
                entries = sorted(folder.iterdir())
            except OSError as exc:
                logger.error("Could not read input folder %s: %s", folder, exc)
                return
            for path in entries:
                if path.is_file():
                    yield from self._handle_path(path, path.name, depth=1)

    def _handle_path(self, path: Path, display: str, depth: int) -> Iterator[DiscoveredFile]:
        if not path.is_file():
            return
        if not _matches_filters(display, self.include_patterns, self.exclude_patterns):
            return
        key = f"{path.resolve()}::{display}"
        if key in self._seen_paths:
            return
        self._seen_paths.add(key)
        if is_supported_document(path):
            discovered = self._make_discovered(path, display)
            if discovered:
                yield discovered
        elif self.include_archives and is_archive(path):
            yield from self._expand_archive(path, display, depth)

    def __iter__(self) -> Iterator[DiscoveredFile]:
        yield from self._walk()


def discover_documents(
    input_folder: str | Path,
    recursive: bool = True,
    include_archives: bool = True,
    max_archive_depth: int = MAX_ARCHIVE_DEPTH,
    *,
    include_patterns: list[str] | None = None,
    exclude_patterns: list[str] | None = None,
    max_file_size_bytes: int | None = None,
    deduplicate: bool = False,
    limits: ArchiveLimits | None = None,
) -> tuple[list[DiscoveredFile], tempfile.TemporaryDirectory | None]:
    """Find all supported documents under a folder, expanding archives.

    Returns ``(discovered_files, temp_dir_handle)``. Keep the temp_dir_handle
    alive until processing is finished; it owns extracted archive contents.
    """
    discovery = DocumentDiscovery(
        input_folder,
        recursive=recursive,
        include_archives=include_archives,
        max_archive_depth=max_archive_depth,
        limits=limits,
        include_patterns=include_patterns,
        exclude_patterns=exclude_patterns,
        max_file_size_bytes=max_file_size_bytes,
        deduplicate=deduplicate,
    )
    discovered = list(discovery)
    logger.info("Discovered %s document(s) in %s", len(discovered), input_folder)
    return discovered, discovery.temp_dir
