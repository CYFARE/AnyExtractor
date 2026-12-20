"""Universal document detection and loading.

Turns virtually any supported file into iterable :class:`DocumentUnit`
objects containing native text and/or a lazy image renderer for OCR.
"""

from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from anyextrator.core import readers
from anyextrator.utils.errors import DocumentLimitError, UnsupportedDocumentError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# File-type registry
# ---------------------------------------------------------------------------

TEXT_EXTENSIONS = {
    # Plain text & docs
    ".txt", ".text", ".md", ".markdown", ".rst", ".adoc", ".asciidoc", ".org",
    ".tex", ".latex", ".log", ".nfo", ".readme", ".me",
    # Structured data / config
    ".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".xml", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".conf", ".config", ".properties", ".env", ".htaccess",
    ".jsonc", ".json5",
    # Web / markup
    ".html", ".htm", ".xhtml", ".rtf", ".svg", ".css", ".scss", ".sass", ".less",
    ".vue", ".svelte", ".jsx", ".tsx",
    # Email / messaging / feeds
    ".ics", ".vcf", ".vcard", ".rss", ".atom",
    # Source code & scripts (documents can be code too)
    ".py", ".pyi", ".js", ".mjs", ".cjs", ".ts", ".java", ".kt", ".kts", ".scala",
    ".go", ".rs", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".cs", ".swift",
    ".m", ".mm", ".rb", ".php", ".pl", ".pm", ".lua", ".r", ".dart", ".sql",
    ".graphql", ".gql", ".proto", ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat",
    ".cmd", ".awk", ".sed", ".el", ".lisp", ".clj", ".ex", ".exs", ".erl", ".hrl",
    ".hs", ".ml", ".fs", ".vb", ".asm", ".s", ".diff", ".patch",
}

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".tif", ".tiff", ".bmp", ".webp",
    ".gif", ".ico", ".tga", ".ppm", ".pgm", ".pbm",
}
SUBTITLE_EXTENSIONS = {".srt", ".vtt", ".ass", ".ssa", ".sub"}
EMAIL_EXTENSIONS = {".eml"}
MBOX_EXTENSIONS = {".mbox"}
NOTEBOOK_EXTENSIONS = {".ipynb"}
LEGACY_OFFICE_EXTENSIONS = {".doc", ".xls", ".ppt"}

OFFICE_EXTENSIONS = {
    ".docx": "docx",
    ".xlsx": "xlsx",
    ".pptx": "pptx",
    ".odt": "odf",
    ".ods": "odf",
    ".odp": "odf",
    ".epub": "epub",
}
ARCHIVE_SUFFIXES = (
    ".tar.gz", ".tar.bz2", ".tar.xz", ".tar", ".tgz", ".tbz2", ".txz",
    ".zip", ".gz", ".bz2", ".xz",
)
OPTIONAL_ARCHIVE_SUFFIXES = (".7z", ".rar")

SUPPORTED_DOCUMENT_SUFFIXES = (
    tuple(TEXT_EXTENSIONS)
    + tuple(IMAGE_EXTENSIONS)
    + tuple(SUBTITLE_EXTENSIONS)
    + tuple(EMAIL_EXTENSIONS)
    + tuple(MBOX_EXTENSIONS)
    + tuple(NOTEBOOK_EXTENSIONS)
    + tuple(LEGACY_OFFICE_EXTENSIONS)
    + tuple(OFFICE_EXTENSIONS)
    + (".pdf",)
)


def _lower_name(path: str | Path) -> str:
    return Path(path).name.lower()


def is_archive(path: str | Path) -> bool:
    name = _lower_name(path)
    return name.endswith(ARCHIVE_SUFFIXES + OPTIONAL_ARCHIVE_SUFFIXES)


def _sniff_document_type(path: Path) -> str:
    """Detect a format from magic bytes when the extension is unknown."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(64)
    except OSError:
        return "unsupported"
    if not head:
        return "unsupported"

    if head.startswith(b"%PDF-"):
        return "pdf"
    if head.startswith(
        (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM",
         b"II*\x00", b"MM\x00*", b"\x00\x00\x01\x00")
    ) or (head.startswith(b"RIFF") and head[8:12] == b"WEBP"):
        return "image"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(path) as zf:
                names = set(zf.namelist())
                if "word/document.xml" in names:
                    return "docx"
                if "xl/workbook.xml" in names or any(
                    n.startswith("xl/worksheets/") for n in names
                ):
                    return "xlsx"
                if "ppt/presentation.xml" in names or any(
                    n.startswith("ppt/slides/") for n in names
                ):
                    return "pptx"
                if "mimetype" in names:
                    try:
                        mimetype = zf.read("mimetype").decode("ascii", errors="ignore")
                    except Exception:
                        mimetype = ""
                    if "epub" in mimetype:
                        return "epub"
                    if "opendocument" in mimetype:
                        return "odf"
                if any(n.lower().endswith((".xhtml", ".html")) for n in names):
                    return "epub"
        except Exception:
            pass
        return "archive"
    if head.startswith((b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00", b"7z\xbc\xaf\x27\x1c", b"Rar!")):
        return "archive"
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return "legacy_office"
    if readers.looks_like_text_bytes(head):
        return "text"
    return "unsupported"


def detect_document_type(path: str | Path) -> str:
    """Return a coarse document type.

    Values: ``pdf``, ``docx``, ``xlsx``, ``pptx``, ``odf``, ``epub``,
    ``image``, ``text``, ``subtitle``, ``email``, ``mbox``, ``notebook``,
    ``legacy_office``, ``archive`` or ``unsupported``.
    """
    name = _lower_name(path)
    if name.endswith(".pdf"):
        return "pdf"
    suffix = Path(name).suffix
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in TEXT_EXTENSIONS:
        return "text"
    if suffix in SUBTITLE_EXTENSIONS:
        return "subtitle"
    if suffix in EMAIL_EXTENSIONS:
        return "email"
    if suffix in MBOX_EXTENSIONS:
        return "mbox"
    if suffix in NOTEBOOK_EXTENSIONS:
        return "notebook"
    if suffix in LEGACY_OFFICE_EXTENSIONS:
        return "legacy_office"
    if suffix in OFFICE_EXTENSIONS:
        return OFFICE_EXTENSIONS[suffix]
    if is_archive(name):
        return "archive"

    candidate = Path(path)
    try:
        if candidate.is_file():
            return _sniff_document_type(candidate)
    except OSError:
        pass
    return "unsupported"


def is_supported_document(path: str | Path) -> bool:
    kind = detect_document_type(path)
    return kind not in ("unsupported", "archive")


# ---------------------------------------------------------------------------
# Document units
# ---------------------------------------------------------------------------


@dataclass
class DocumentUnit:
    """One processable unit of a document (page, sheet, slide, section or image)."""

    index: int  # 0-based
    label: str  # human-readable, e.g. "page 3", "slide 2", "body"
    text: str | None = None  # native text, if the format has any
    image_loader: Callable[[], bytes] | None = None  # lazy renderer for OCR

    def has_text(self) -> bool:
        return bool(self.text and self.text.strip())


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------


def _load_image_bytes(path: str | Path) -> bytes:
    """Return PNG bytes for any supported image file."""
    raw = Path(path).read_bytes()
    if _lower_name(path).endswith(".png"):
        return raw
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(raw))
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception as exc:
        logger.warning("Could not convert image %s to PNG (%s); passing raw bytes", path, exc)
        return raw


# ---------------------------------------------------------------------------
# DocumentReader
# ---------------------------------------------------------------------------


class DocumentReader:
    """Open any supported document and iterate its units.

    Usage:
        with DocumentReader(path, config) as reader:
            for unit in reader: ...
    """

    def __init__(self, path: str | Path, config=None) -> None:
        self.path = str(path)
        self.config = config
        self.doc_type = detect_document_type(path)
        self._doc = None  # fitz.Document for PDFs
        self._units: list[DocumentUnit] | None = None

    def _check_size_limit(self) -> None:
        limit_mb = getattr(self.config, "max_file_size_mb", 0) if self.config else 0
        if not limit_mb:
            return
        try:
            size = Path(self.path).stat().st_size
        except OSError:
            return
        if size > limit_mb * 1024 * 1024:
            raise DocumentLimitError(
                f"File exceeds max_file_size_mb ({limit_mb} MB): {self.path}"
            )

    def _wrap(self, units: list[tuple[str, str]]) -> list[DocumentUnit]:
        return [
            DocumentUnit(index=idx, label=label, text=text)
            for idx, (label, text) in enumerate(units)
        ]

    def __enter__(self) -> "DocumentReader":
        self._check_size_limit()
        doc_type = self.doc_type

        if doc_type == "pdf":
            try:
                import pymupdf as fitz
            except ImportError:
                import fitz  # type: ignore[no-redef]

            self._doc = fitz.open(self.path)
            return self

        if doc_type in ("docx", "xlsx", "pptx", "odf", "epub"):
            dispatch = {
                "docx": readers.docx_units,
                "xlsx": readers.xlsx_units,
                "pptx": readers.pptx_units,
                "odf": readers.odf_units,
                "epub": readers.epub_units,
            }
            try:
                with zipfile.ZipFile(self.path) as zf:
                    self._units = self._wrap(dispatch[doc_type](zf))
            except zipfile.BadZipFile as exc:
                raise ValueError(f"Corrupt {doc_type} container: {self.path}") from exc
            return self

        if doc_type in ("text", "subtitle", "email", "notebook", "legacy_office", "mbox"):
            self._units = self._load_non_zip(doc_type)
            return self

        if doc_type == "image":
            self._units = [
                DocumentUnit(
                    index=0,
                    label="image",
                    image_loader=lambda: _load_image_bytes(self.path),
                )
            ]
            return self

        raise UnsupportedDocumentError(f"Unsupported document type for {self.path}")

    def _load_non_zip(self, doc_type: str) -> list[DocumentUnit]:
        path = Path(self.path)
        raw = path.read_bytes()
        if doc_type == "email":
            return self._wrap(readers.eml_units(raw))
        if doc_type == "notebook":
            return self._wrap(readers.ipynb_units(raw))
        if doc_type == "legacy_office":
            return self._wrap(readers.legacy_office_units(raw))
        if doc_type == "mbox":
            max_units = getattr(self.config, "max_pages_per_document", 0) if self.config else 0
            return self._wrap(readers.mbox_units(path, max_units=max_units))

        suffix = path.suffix.lower()
        decoded = readers.decode_bytes(raw)
        if doc_type == "subtitle" or suffix in SUBTITLE_EXTENSIONS:
            text = readers.strip_subtitles(decoded)
        elif suffix in (".html", ".htm", ".xhtml"):
            text = readers.strip_html(decoded)
        elif suffix == ".rtf":
            text = readers.strip_rtf(decoded)
        else:
            text = readers.normalize_text(decoded)
        return [DocumentUnit(index=0, label="body", text=text)] if text else []

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._doc is not None:
            self._doc.close()
            self._doc = None

    def __len__(self) -> int:
        if self.doc_type == "pdf":
            if self._doc is None:
                return 0
            max_pages = getattr(self.config, "max_pages_per_document", 0) if self.config else 0
            total = len(self._doc)
            return min(total, max_pages) if max_pages else total
        return len(self._units or [])

    def __iter__(self) -> Iterator[DocumentUnit]:
        if self.doc_type == "pdf":
            if self._doc is None:
                raise RuntimeError("DocumentReader used outside context manager")
            from anyextrator.core.renderer import extract_embedded_text, render_page_to_bytes

            dpi = getattr(self.config, "page_dpi", 200)
            max_pages = getattr(self.config, "max_pages_per_document", 0) if self.config else 0
            total = len(self._doc)
            count = min(total, max_pages) if max_pages else total
            for i in range(count):
                page = self._doc.load_page(i)
                yield DocumentUnit(
                    index=i,
                    label=f"page {i + 1}",
                    text=extract_embedded_text(page),
                    image_loader=lambda p=page: render_page_to_bytes(p, dpi=dpi),
                )
            return

        if self._units is None:
            raise RuntimeError("DocumentReader used outside context manager")
        yield from self._units
