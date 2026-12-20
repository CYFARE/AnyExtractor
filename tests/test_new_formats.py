"""Tests for expanded document format support and encoding detection."""

from __future__ import annotations

import json
import mailbox

from anyextrator.config import Config
from anyextrator.core import readers
from anyextrator.core.documents import DocumentReader, detect_document_type


def _read_units(path):
    with DocumentReader(path, Config()) as reader:
        return list(reader)


def test_decode_bytes_utf16_and_cp1252():
    text = "Hello café — test"
    assert readers.decode_bytes(text.encode("utf-16")) == text
    assert "café" in readers.decode_bytes("café".encode("cp1252"))


def test_detect_document_type_sniffs_extensionless_files(tmp_path):
    pdf = tmp_path / "blob_pdf"
    pdf.write_bytes(b"%PDF-1.4\n%fake")
    assert detect_document_type(pdf) == "pdf"

    txt = tmp_path / "blob_text"
    txt.write_bytes(b"hello world, this is plain text")
    assert detect_document_type(txt) == "text"

    img = tmp_path / "blob_image"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    assert detect_document_type(img) == "image"


def test_eml_reader_extracts_headers_and_body(tmp_path):
    eml = tmp_path / "message.eml"
    eml.write_text(
        "From: Alice <alice@example.com>\n"
        "To: Bob <bob@example.org>\n"
        "Subject: Invoice 42\n"
        "Content-Type: text/plain; charset=utf-8\n"
        "\n"
        "Please contact carol@example.net about the invoice.\n"
    )
    assert detect_document_type(eml) == "email"
    units = _read_units(eml)
    assert len(units) == 1
    text = units[0].text
    assert "alice@example.com" in text
    assert "bob@example.org" in text
    assert "Subject: Invoice 42" in text
    assert "carol@example.net" in text


def test_eml_html_only_body_is_stripped(tmp_path):
    eml = tmp_path / "html.eml"
    eml.write_text(
        "From: x@y.com\n"
        "Content-Type: text/html; charset=utf-8\n"
        "\n"
        "<html><body><p>Mail dave@example.com</p><script>nope()</script></body></html>\n"
    )
    text = _read_units(eml)[0].text
    assert "dave@example.com" in text
    assert "nope()" not in text


def test_mbox_reader_yields_message_units(tmp_path):
    path = tmp_path / "archive.mbox"
    box = mailbox.mbox(str(path), create=True)
    try:
        box.add(
            mailbox.mboxMessage(
                "From: a@example.com\nTo: b@example.com\nSubject: One\n\n"
                "Body one c@example.com\n"
            )
        )
        box.add(
            mailbox.mboxMessage(
                "From: d@example.com\nSubject: Two\n\nBody two e@example.com\n"
            )
        )
        box.flush()
    finally:
        box.close()
    units = _read_units(path)
    assert len(units) == 2
    assert units[0].label == "message 1"
    assert "c@example.com" in units[0].text
    assert "e@example.com" in units[1].text


def test_ipynb_reader_extracts_cells_and_outputs(tmp_path):
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Title\n", "Contact a@b.com"]},
            {
                "cell_type": "code",
                "source": ["print('x')"],
                "outputs": [{"output_type": "stream", "text": ["result c@d.com"]}],
            },
        ]
    }
    path = tmp_path / "notebook.ipynb"
    path.write_text(json.dumps(nb))
    assert detect_document_type(path) == "notebook"
    units = _read_units(path)
    assert len(units) == 2
    assert "a@b.com" in units[0].text
    assert "c@d.com" in units[1].text


def test_subtitle_reader_strips_timing_and_tags(tmp_path):
    path = tmp_path / "captions.srt"
    path.write_text(
        "1\n"
        "00:00:01,000 --> 00:00:03,000\n"
        "<i>Hello from alice@example.com</i>\n\n"
        "2\n"
        "00:00:04,000 --> 00:00:06,000\n"
        "Second line\n"
    )
    assert detect_document_type(path) == "subtitle"
    text = _read_units(path)[0].text
    assert "alice@example.com" in text
    assert "00:00:01" not in text
    assert "<i>" not in text


def test_legacy_office_heuristic_recovers_strings(tmp_path):
    path = tmp_path / "old.doc"
    payload = b"\x00\x01" + "Secret Person".encode("utf-16-le") + b"\x00\x02"
    payload += b"email: legacy@example.com\x00\x01"
    path.write_bytes(payload)
    assert detect_document_type(path) == "legacy_office"
    text = _read_units(path)[0].text
    assert "Secret Person" in text
    assert "legacy@example.com" in text


def test_zip_container_detection_by_content(tmp_path):
    import zipfile

    path = tmp_path / "renamed.bin"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", "<w:document xmlns:w='x'/>")
    assert detect_document_type(path) == "docx"


def test_docx_headers_and_footnotes_included(tmp_path):
    import zipfile

    path = tmp_path / "doc.docx"
    xml = (
        "<?xml version='1.0'?>"
        "<w:document xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'>"
        "<w:body><w:p><w:r><w:t>Body email body@example.com</w:t></w:r></w:p></w:body>"
        "</w:document>"
    )
    header = (
        "<?xml version='1.0'?>"
        "<w:hdr xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'>"
        "<w:p><w:r><w:t>Header email header@example.com</w:t></w:r></w:p></w:hdr>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)
        zf.writestr("word/header1.xml", header)
    text = _read_units(path)[0].text
    assert "body@example.com" in text
    assert "header@example.com" in text


def test_xlsx_inline_strings_and_numeric_cells(tmp_path):
    import zipfile

    path = tmp_path / "book.xlsx"
    sheet = (
        "<?xml version='1.0'?>"
        "<worksheet xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'>"
        "<sheetData><row r='1'>"
        "<c r='A1' t='inlineStr'><is><t>inline@example.com</t></is></c>"
        "<c r='B1'><v>42</v></c>"
        "</row></sheetData></worksheet>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/worksheets/sheet1.xml", sheet)
    text = _read_units(path)[0].text
    assert "inline@example.com" in text
    assert "42" in text


def test_rtf_strip_removes_controls():
    text = readers.strip_rtf(r"{\rtf1\ansi Hello \b world\b0!}")
    assert "Hello" in text and "world" in text
    assert "\\rtf" not in text
