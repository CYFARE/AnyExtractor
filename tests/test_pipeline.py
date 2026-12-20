"""Tests for the processing pipeline using a fake provider."""

from anyextrator.config import Config
from anyextrator.core.extractor import build_extractor_registry
from anyextrator.core.pipeline import ProcessingPipeline
from anyextrator.providers.base import BaseOCRProvider

OCR_TEXT = "Scanned: John Doe, john.doe@example.com, SSN 123-45-6789"


class FakeProvider(BaseOCRProvider):
    name = "fake"
    supports_text_extraction = True

    def ocr_image(self, image_bytes, page_num, pdf_path):
        return OCR_TEXT

    def extract_pii(self, text, fields):
        result = {f: [] for f in fields}
        if "John Doe" in text and "full_name" in result:
            result["full_name"] = ["John Doe"]
        if "jane@example.com" in text and "email" in result:
            result["email"] = ["jane@example.com"]
        return result


def make_pipeline(config: Config) -> ProcessingPipeline:
    return ProcessingPipeline(FakeProvider(config), build_extractor_registry({}), config)


def test_text_document_regex(tmp_path):
    doc = tmp_path / "data.txt"
    doc.write_text("Contact jane@example.com or call 555-123-4567")
    config = Config(strategy="regex", extractors=["email", "phone"])
    result = make_pipeline(config).process_document(str(doc))
    assert result.status == "success"
    assert result.file_type == "text"
    page = result.pages[0]
    assert page.extractions["email"] == ["jane@example.com"]
    assert "5551234567" in page.extractions["phone"]


def test_text_document_ai_strategy(tmp_path):
    doc = tmp_path / "data.txt"
    doc.write_text("John Doe can be reached at jane@example.com")
    config = Config(strategy="ai_regex", extractors=["full_name", "email"])
    result = make_pipeline(config).process_document(str(doc))
    page = result.pages[0]
    assert page.extractions["full_name"] == ["John Doe"]
    # regex finds the email; AI finds it too — merged without duplicates.
    assert page.extractions["email"] == ["jane@example.com"]
    # Entity records built at page level and merged at document level.
    assert page.entities
    assert result.entities
    names = [e.get("full_name") for e in result.entities]
    assert "John Doe" in names


def test_image_document_ocr(tmp_path):
    img = tmp_path / "scan.png"
    img.write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000"
            "001f15c4890000000d49444154789c626001000000ffff030000060005"
            "57bfabd40000000049454e44ae426082"
        )
    )
    config = Config(strategy="ocr_regex", extractors=["email", "ssn"])
    result = make_pipeline(config).process_document(str(img))
    page = result.pages[0]
    assert page.extractions["email"] == ["john.doe@example.com"]
    assert page.extractions["ssn"] == ["123-45-6789"]


def test_unsupported_document_fails_gracefully(tmp_path):
    doc = tmp_path / "blob.bin"
    doc.write_bytes(b"\x00\x01\x02")
    result = make_pipeline(Config()).process_document(str(doc))
    assert result.status == "failed"
    assert result.error


def test_document_with_failed_units_marked_failed(tmp_path):
    class BrokenProvider(FakeProvider):
        def ocr_image(self, image_bytes, page_num, pdf_path):
            raise RuntimeError("model not found")

    img = tmp_path / "scan.png"
    img.write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000"
            "001f15c4890000000d49444154789c626001000000ffff030000060005"
            "57bfabd40000000049454e44ae426082"
        )
    )
    config = Config(strategy="ocr_regex", extractors=["email"])
    pipeline = ProcessingPipeline(BrokenProvider(config), build_extractor_registry({}), config)
    result = pipeline.process_document(str(img))
    assert result.status == "failed"  # retried on next run instead of session-skipped


def test_model_matches():
    from anyextrator.cli import _model_matches

    installed = ["qwen3:8b", "llama3.2-vision:latest"]
    assert _model_matches("qwen3:8b", installed)
    assert _model_matches("llama3.2-vision", installed)
    assert _model_matches("llama3.2-vision:latest", installed)
    assert not _model_matches("qwen3:32b", installed)
