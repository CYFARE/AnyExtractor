"""Tests for universal document loading."""

import zipfile

from anyextrator.config import Config
from anyextrator.core.documents import (
    DocumentReader,
    detect_document_type,
    is_archive,
    is_supported_document,
)

DOCX_XML = """<?xml version="1.0"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>John Doe lives at 1 Main St</w:t></w:r></w:p>
    <w:p><w:r><w:t>Email: john@example.com</w:t></w:r></w:p>
  </w:body>
</w:document>
"""

XLSX_SHARED = """<?xml version="1.0"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <si><t>alice@example.com</t></si>
  <si><t>Notes</t></si>
</sst>
"""

XLSX_SHEET = """<?xml version="1.0"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>
    <row r="2"><c r="A2"><v>42</v></c></row>
  </sheetData>
</worksheet>
"""


def test_detect_document_type():
    assert detect_document_type("a.pdf") == "pdf"
    assert detect_document_type("a.DOCX") == "docx"
    assert detect_document_type("a.xlsx") == "xlsx"
    assert detect_document_type("a.png") == "image"
    assert detect_document_type("a.txt") == "text"
    assert detect_document_type("a.zip") == "archive"
    assert detect_document_type("a.tar.gz") == "archive"
    assert detect_document_type("a.bin") == "unsupported"
    assert is_archive("a.tgz") and not is_archive("a.txt")
    assert is_supported_document("a.epub") and not is_supported_document("a.zip")


def test_read_plain_text(tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("hello jane@example.com")
    with DocumentReader(path, Config()) as reader:
        units = list(reader)
    assert len(units) == 1
    assert "jane@example.com" in units[0].text


def test_html_stripped(tmp_path):
    path = tmp_path / "page.html"
    path.write_text("<html><body><p>Mail bob@example.com</p><script>x()</script></body></html>")
    with DocumentReader(path, Config()) as reader:
        text = list(reader)[0].text
    assert "bob@example.com" in text
    assert "x()" not in text


def test_docx_extraction(tmp_path):
    path = tmp_path / "doc.docx"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", DOCX_XML)
    with DocumentReader(path, Config()) as reader:
        assert reader.doc_type == "docx"
        text = list(reader)[0].text
    assert "John Doe lives at 1 Main St" in text
    assert "john@example.com" in text


def test_xlsx_extraction(tmp_path):
    path = tmp_path / "book.xlsx"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", XLSX_SHARED)
        zf.writestr("xl/worksheets/sheet1.xml", XLSX_SHEET)
    with DocumentReader(path, Config()) as reader:
        units = list(reader)
    assert len(units) == 1
    assert "alice@example.com" in units[0].text
    assert "42" in units[0].text


def test_image_unit_has_loader(tmp_path):
    pytest_png = tmp_path / "img.png"
    # Minimal 1x1 PNG.
    pytest_png.write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000"
            "001f15c4890000000d49444154789c626001000000ffff030000060005"
            "57bfabd40000000049454e44ae426082"
        )
    )
    with DocumentReader(pytest_png, Config()) as reader:
        units = list(reader)
    assert len(units) == 1
    assert units[0].image_loader is not None
    assert units[0].image_loader().startswith(b"\x89PNG")
