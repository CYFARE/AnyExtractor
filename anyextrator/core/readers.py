"""Format-specific document readers.

Each function returns a list of ``(label, text)`` tuples so the main
``DocumentReader`` can wrap them into :class:`DocumentUnit` objects without
circular imports. All readers are pure/offline and operate on local bytes.
"""

from __future__ import annotations

import codecs
import html
import json
import logging
import re
import zipfile
from email import policy
from email.message import Message
from email.parser import BytesParser
from pathlib import Path
from typing import Iterator
from xml.etree import ElementTree

logger = logging.getLogger(__name__)

TextUnit = tuple[str, str]

# ---------------------------------------------------------------------------
# Text decoding & normalization
# ---------------------------------------------------------------------------


def decode_bytes(raw: bytes) -> str:
    """Decode arbitrary text bytes using BOM/sniffing with graceful fallbacks."""
    if not raw:
        return ""

    if raw.startswith(codecs.BOM_UTF8):
        return raw.decode("utf-8-sig", errors="replace")
    if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return raw.decode("utf-32", errors="replace")
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", errors="replace")

    sample = raw[:8192]
    if b"\x00" in sample:
        even_nul = sample[0::2].count(0)
        odd_nul = sample[1::2].count(0)
        half = max(1, len(sample) // 8)
        if odd_nul > half and even_nul == 0:
            return raw.decode("utf-16-le", errors="replace")
        if even_nul > half and odd_nul == 0:
            return raw.decode("utf-16-be", errors="replace")

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass
    try:
        return raw.decode("cp1252")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def decode_with_charset(raw: bytes, charset: str | None) -> str:
    """Decode bytes with an explicitly supplied charset, falling back safely."""
    if charset:
        try:
            return raw.decode(charset, errors="replace")
        except (LookupError, UnicodeDecodeError):
            pass
    return decode_bytes(raw)


def looks_like_text_bytes(raw: bytes) -> bool:
    """Heuristic: could these bytes be a text document (any common encoding)?"""
    if not raw:
        return False
    sample = raw[:8192]
    if b"\x00" in sample:
        even_nul = sample[0::2].count(0)
        odd_nul = sample[1::2].count(0)
        half = max(1, len(sample) // 8)
        if odd_nul > half and even_nul == 0:
            try:
                text = sample.decode("utf-16-le", errors="ignore")
            except Exception:
                return False
        elif even_nul > half and odd_nul == 0:
            try:
                text = sample.decode("utf-16-be", errors="ignore")
            except Exception:
                return False
        else:
            return False
        printable = sum(1 for c in text if c.isprintable() or c in "\n\r\t")
        return bool(text) and printable / max(1, len(text)) > 0.85

    control = sum(1 for b in sample if b < 9 or (13 < b < 32))
    if control > len(sample) * 0.02:
        return False
    return True


def normalize_text(text: str) -> str:
    """Normalize line endings/whitespace without destroying structure."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\f", "\n").replace("\v", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# HTML / RTF / subtitles
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"<[^>]+>")
_RTF_CONTROL_RE = re.compile(r"\\[a-zA-Z]+-?\d* ?|\\'[0-9a-fA-F]{2}|[{}]")
_BLOCK_TAG_RE = re.compile(
    r"(?i)<\s*(?:br|/p|/div|/li|/tr|/h[1-6]|/section|/article|/table|/row)\s*/?>"
)


def strip_html(text: str) -> str:
    """Remove scripts/styles/tags from HTML and preserve block structure."""
    text = re.sub(r"(?is)<(script|style|noscript|template)\b.*?</\1\s*>", " ", text)
    text = re.sub(r"(?is)<!--.*?-->", " ", text)
    text = _BLOCK_TAG_RE.sub("\n", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return normalize_text(text)


def strip_rtf(text: str) -> str:
    """Best-effort RTF to plain-text conversion."""

    def _hex_repl(match: re.Match) -> str:
        try:
            return bytes([int(match.group(1), 16)]).decode("cp1252")
        except Exception:
            return ""

    text = re.sub(r"\\'([0-9a-fA-F]{2})", _hex_repl, text)
    text = re.sub(r"\\(?:par|line|sect)\b ?", "\n", text)
    text = _RTF_CONTROL_RE.sub(" ", text)
    return normalize_text(text)


def strip_subtitles(text: str) -> str:
    """Strip cue numbers/timestamps/style tags from SRT/VTT/ASS subtitles."""
    text = re.sub(r"(?im)^WEBVTT[^\n]*$", "", text)
    text = re.sub(r"(?m)^\s*\d+\s*$", "", text)
    text = re.sub(r"(?m)^\s*\d{1,2}:\d{2}:\d{2}[.,]\d{2,3}\s*-->.*$", "", text)
    text = re.sub(r"(?m)^(?:Dialogue|Format|Style|ScriptType|PlayResX|PlayResY):.*$", "", text)
    text = re.sub(r"\{[^}]*\}", "", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    return normalize_text(text)


# ---------------------------------------------------------------------------
# Office Open XML / ODF / EPUB
# ---------------------------------------------------------------------------

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_SS_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_TEXT_NS = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
_TABLE_NS = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"


def _iter_text_nodes(elem: ElementTree.Element) -> Iterator[str]:
    """Yield all character data under an element, in document order."""
    if elem.text:
        yield elem.text
    for child in elem:
        yield from _iter_text_nodes(child)
        if child.tail:
            yield child.tail


def docx_units(zf: zipfile.ZipFile) -> list[TextUnit]:
    """Extract paragraphs/body/headers/footers/footnotes from a DOCX container."""
    pattern = re.compile(
        r"word/(document|header\d*|footer\d*|footnotes|endnotes|comments)\.xml"
    )
    names = [n for n in zf.namelist() if pattern.fullmatch(n)]

    def sort_key(name: str) -> tuple[int, str]:
        return (0 if name == "word/document.xml" else 1, name)

    parts: list[str] = []
    for name in sorted(names, key=sort_key):
        try:
            root = ElementTree.fromstring(zf.read(name))
        except ElementTree.ParseError as exc:
            logger.debug("Skipping malformed DOCX part %s: %s", name, exc)
            continue
        for para in root.iter(f"{_W_NS}p"):
            line = "".join(t.text or "" for t in para.iter(f"{_W_NS}t"))
            if line.strip():
                parts.append(line)
    return [("body", "\n".join(parts))] if parts else []


def _cell_value(cell: ElementTree.Element, shared: list[str]) -> str:
    ctype = cell.get("t")
    if ctype == "s":
        v_node = cell.find(f"{_SS_NS}v")
        idx_text = (v_node.text or "") if v_node is not None else ""
        try:
            return shared[int(idx_text)]
        except (ValueError, IndexError):
            return idx_text
    if ctype == "inlineStr":
        is_node = cell.find(f"{_SS_NS}is")
        return "".join(_iter_text_nodes(is_node)) if is_node is not None else ""
    v_node = cell.find(f"{_SS_NS}v")
    if v_node is not None and v_node.text is not None:
        return v_node.text
    return "".join(_iter_text_nodes(cell))


def xlsx_units(zf: zipfile.ZipFile) -> list[TextUnit]:
    """Extract rows from every worksheet in an XLSX container."""
    shared: list[str] = []
    names = set(zf.namelist())
    if "xl/sharedStrings.xml" in names:
        try:
            root = ElementTree.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.iter(f"{_SS_NS}si"):
                shared.append("".join(_iter_text_nodes(si)))
        except ElementTree.ParseError as exc:
            logger.debug("Malformed sharedStrings.xml: %s", exc)

    sheet_titles: list[str] = []
    if "xl/workbook.xml" in names:
        try:
            wb = ElementTree.fromstring(zf.read("xl/workbook.xml"))
            for sheet in wb.iter(f"{_SS_NS}sheet"):
                title = sheet.get("name")
                if title:
                    sheet_titles.append(title)
        except ElementTree.ParseError:
            pass

    def sheet_key(name: str) -> int:
        match = re.search(r"(\d+)", name.rsplit("/", 1)[-1])
        return int(match.group(1)) if match else 0

    sheet_names = sorted(
        (n for n in zf.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
        key=sheet_key,
    )
    units: list[TextUnit] = []
    for idx, name in enumerate(sheet_names):
        try:
            root = ElementTree.fromstring(zf.read(name))
        except ElementTree.ParseError as exc:
            logger.debug("Skipping malformed worksheet %s: %s", name, exc)
            continue
        lines: list[str] = []
        for row in root.iter(f"{_SS_NS}row"):
            cells = [_cell_value(cell, shared) for cell in row.iter(f"{_SS_NS}c")]
            line = "\t".join(cells).strip()
            if line:
                lines.append(line)
        if lines:
            title = sheet_titles[idx] if idx < len(sheet_titles) else f"Sheet {idx + 1}"
            units.append((f"sheet {title}", "\n".join(lines)))
    return units


def pptx_units(zf: zipfile.ZipFile) -> list[TextUnit]:
    """Extract slide text and speaker notes from a PPTX container."""
    def num_key(name: str) -> int:
        match = re.search(r"(\d+)", name.rsplit("/", 1)[-1])
        return int(match.group(1)) if match else 0

    slide_names = sorted(
        (n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
        key=num_key,
    )
    notes_names = sorted(
        (n for n in zf.namelist() if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", n)),
        key=num_key,
    )
    units: list[TextUnit] = []
    for idx, name in enumerate(slide_names):
        try:
            root = ElementTree.fromstring(zf.read(name))
        except ElementTree.ParseError as exc:
            logger.debug("Skipping malformed slide %s: %s", name, exc)
            continue
        texts = [t.text or "" for t in root.iter(f"{_A_NS}t")]
        text = "\n".join(t for t in texts if t.strip())
        if text.strip():
            units.append((f"slide {idx + 1}", text))

    for idx, name in enumerate(notes_names):
        try:
            root = ElementTree.fromstring(zf.read(name))
        except ElementTree.ParseError:
            continue
        texts = [t.text or "" for t in root.iter(f"{_A_NS}t")]
        text = "\n".join(t for t in texts if t.strip())
        if text.strip():
            units.append((f"slide {idx + 1} notes", text))
    return units


def odf_units(zf: zipfile.ZipFile) -> list[TextUnit]:
    """Extract paragraphs/headings/cells from OpenDocument (ODT/ODS/ODP)."""
    if "content.xml" not in zf.namelist():
        return []
    try:
        root = ElementTree.fromstring(zf.read("content.xml"))
    except ElementTree.ParseError as exc:
        logger.debug("Malformed ODF content.xml: %s", exc)
        return []
    lines: list[str] = []
    seen_ids: set[int] = set()
    for tag in (f"{_TEXT_NS}h", f"{_TEXT_NS}p", f"{_TABLE_NS}table-cell"):
        for para in root.iter(tag):
            if id(para) in seen_ids:
                continue
            seen_ids.add(id(para))
            line = "".join(_iter_text_nodes(para)).strip()
            if line:
                lines.append(line)
    return [("content", "\n".join(lines))] if lines else []


def epub_units(zf: zipfile.ZipFile) -> list[TextUnit]:
    """Extract readable sections from EPUB (or any ZIP of HTML/XHTML)."""
    html_names = sorted(
        n for n in zf.namelist() if n.lower().endswith((".xhtml", ".html", ".htm"))
    )
    units: list[TextUnit] = []
    for idx, name in enumerate(html_names):
        try:
            text = strip_html(decode_bytes(zf.read(name)))
        except Exception as exc:
            logger.debug("Skipping EPUB part %s: %s", name, exc)
            continue
        if text:
            units.append((f"section {idx + 1}", text))
    return units


# ---------------------------------------------------------------------------
# Email (.eml) and mbox archives
# ---------------------------------------------------------------------------

_EMAIL_HEADERS = (
    "From",
    "To",
    "Cc",
    "Bcc",
    "Reply-To",
    "Subject",
    "Date",
    "Message-ID",
)


def _message_to_text(msg: Message, include_headers: bool = True) -> str:
    lines: list[str] = []
    if include_headers:
        for header in _EMAIL_HEADERS:
            try:
                values = msg.get_all(header, [])
            except Exception:
                values = []
            for value in values:
                lines.append(f"{header}: {value}")

    body_parts: list[str] = []
    for part in msg.walk():
        if part.is_multipart():
            continue
        disposition = part.get_content_disposition()
        if disposition == "attachment":
            filename = part.get_filename()
            if filename:
                lines.append(f"Attachment: {filename}")
            continue
        content_type = part.get_content_type()
        if not (content_type.startswith("text/") or content_type == "message/rfc822"):
            continue
        payload = part.get_payload(decode=True)
        if payload is None:
            raw_text = part.get_payload()
            text = raw_text if isinstance(raw_text, str) else ""
        else:
            text = decode_with_charset(payload, part.get_content_charset())
        if content_type == "text/html":
            text = strip_html(text)
        elif content_type.startswith("text/"):
            text = normalize_text(text)
        if text:
            body_parts.append(text)

    header_block = "\n".join(lines)
    body_block = "\n\n".join(body_parts)
    combined = header_block + ("\n\n" + body_block if body_block else "")
    return combined.strip()


def eml_units(raw: bytes) -> list[TextUnit]:
    """Parse a single RFC 822/EML message into one unit."""
    try:
        msg = BytesParser(policy=policy.default).parsebytes(raw)
    except Exception as exc:
        logger.debug("Could not parse EML message: %s", exc)
        return []
    text = _message_to_text(msg)
    return [("email", text)] if text else []


def mbox_units(path: str | Path, max_units: int = 0) -> list[TextUnit]:
    """Parse an mbox archive into one unit per message (bounded by max_units)."""
    import mailbox

    units: list[TextUnit] = []
    try:
        box = mailbox.mbox(str(path), create=False)
    except Exception as exc:
        logger.warning("Could not open mbox %s: %s", path, exc)
        return []
    try:
        for idx, message in enumerate(box):
            if max_units and len(units) >= max_units:
                break
            try:
                raw = message.as_bytes()
                parsed = BytesParser(policy=policy.default).parsebytes(raw)
                text = _message_to_text(parsed)
            except Exception as exc:
                logger.debug("Skipping mbox message %s: %s", idx + 1, exc)
                continue
            if text:
                units.append((f"message {idx + 1}", text))
    finally:
        try:
            box.close()
        except Exception:
            pass
    return units


# ---------------------------------------------------------------------------
# Jupyter notebooks
# ---------------------------------------------------------------------------


def ipynb_units(raw: bytes) -> list[TextUnit]:
    """Extract cell sources and text outputs from a Jupyter notebook."""
    try:
        data = json.loads(decode_bytes(raw))
    except (json.JSONDecodeError, ValueError) as exc:
        logger.debug("Malformed notebook JSON: %s", exc)
        text = normalize_text(decode_bytes(raw))
        return [("body", text)] if text else []
    cells = data.get("cells") if isinstance(data, dict) else None
    if not isinstance(cells, list):
        return []
    units: list[TextUnit] = []
    for idx, cell in enumerate(cells, start=1):
        if not isinstance(cell, dict):
            continue
        source = cell.get("source")
        if isinstance(source, list):
            source_text = "".join(str(s) for s in source)
        else:
            source_text = str(source or "")
        chunks = [source_text] if source_text.strip() else []
        for output in cell.get("outputs") or []:
            if not isinstance(output, dict):
                continue
            out_text = output.get("text")
            if isinstance(out_text, list):
                chunks.append("".join(str(t) for t in out_text))
            elif isinstance(out_text, str):
                chunks.append(out_text)
            data_block = output.get("data")
            if isinstance(data_block, dict):
                plain = data_block.get("text/plain")
                if isinstance(plain, list):
                    chunks.append("".join(str(t) for t in plain))
                elif isinstance(plain, str):
                    chunks.append(plain)
        combined = "\n".join(c for c in chunks if c.strip())
        if combined.strip():
            cell_type = str(cell.get("cell_type", "cell"))
            units.append((f"cell {idx} ({cell_type})", normalize_text(combined)))
    return units


# ---------------------------------------------------------------------------
# Legacy binary Office fallback (DOC/XLS/PPT)
# ---------------------------------------------------------------------------

_UTF16_RUN_RE = re.compile(rb"(?:[\x20-\x7e]\x00){4,}")
_ASCII_RUN_RE = re.compile(rb"[\x20-\x7e]{6,}")


def legacy_office_units(raw: bytes, max_strings: int = 20000) -> list[TextUnit]:
    """Best-effort printable-text recovery from legacy OLE Office binaries.

    This is a heuristic fallback used when no dedicated converter is available.
    For best fidelity convert legacy DOC/XLS/PPT files to modern formats first.
    """
    if not raw:
        return []
    strings: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        value = value.strip()
        if len(value) < 4 or value in seen or len(strings) >= max_strings:
            return
        alnum = sum(1 for c in value if c.isalnum())
        if alnum / max(1, len(value)) < 0.45:
            return
        seen.add(value)
        strings.append(value)

    for match in _UTF16_RUN_RE.finditer(raw):
        try:
            add(match.group(0).decode("utf-16-le", errors="ignore"))
        except Exception:
            pass
        if len(strings) >= max_strings:
            break
    if len(strings) < max_strings:
        for match in _ASCII_RUN_RE.finditer(raw):
            add(match.group(0).decode("ascii", errors="ignore"))
            if len(strings) >= max_strings:
                break

    if not strings:
        return []
    return [("body", "\n".join(strings))]
