"""Tests for the content-addressed result cache and pipeline integration."""

from __future__ import annotations

from anyextrator.config import Config
from anyextrator.core.cache import ResultCache, make_fingerprint
from anyextrator.core.extractor import build_extractor_registry
from anyextrator.core.pipeline import ProcessingPipeline
from anyextrator.providers.base import BaseOCRProvider


def test_cache_round_trip_and_stats(tmp_path):
    cache = ResultCache(tmp_path / "cache")
    try:
        assert cache.get("hash1", "fp1") is None
        cache.put("hash1", "fp1", {"status": "success", "pages": []})
        assert cache.get("hash1", "fp1") == {"status": "success", "pages": []}
        assert cache.get("hash1", "fp2") is None
        stats = cache.stats()
        assert stats["entries"] == 1
        assert cache.clear() == 1
        assert cache.stats()["entries"] == 0
    finally:
        cache.close()


def test_fingerprint_ignores_secrets_and_output_paths():
    a = Config(
        provider="openai",
        api_key="secret-a",
        output_file="a.json",
        cache_dir="cache-a",
        strategy="regex",
        extractors=["email"],
    )
    b = Config(
        provider="openai",
        api_key="secret-b",
        output_file="b.json",
        cache_dir="cache-b",
        strategy="regex",
        extractors=["email"],
    )
    assert make_fingerprint(a) == make_fingerprint(b)

    c = Config(
        provider="openai",
        api_key="secret-a",
        strategy="regex",
        extractors=["email", "phone"],
    )
    assert make_fingerprint(a) != make_fingerprint(c)


class CountingProvider(BaseOCRProvider):
    name = "counting"
    supports_text_extraction = False

    def __init__(self, config):
        super().__init__(config)
        self.calls = 0

    def ocr_image(self, image_bytes, page_num, pdf_path):
        self.calls += 1
        return "unused"


def test_pipeline_uses_cache_on_second_run(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("Contact jane@example.com or 555-123-4567")
    cache_dir = tmp_path / "cache"
    config = Config(
        strategy="regex",
        extractors=["email", "phone"],
        cache_enabled=True,
        cache_dir=str(cache_dir),
    )
    provider = CountingProvider(config)
    pipeline = ProcessingPipeline(provider, build_extractor_registry({}), config)
    try:
        first = pipeline.process_document(str(doc))
        assert first.status == "success"
        assert not first.cached
        assert first.pages[0].extractions["email"] == ["jane@example.com"]

        second = pipeline.process_document(str(doc), display_name="renamed.txt")
        assert second.status == "success"
        assert second.cached
        assert second.filename == "renamed.txt"
        assert second.pages[0].extractions["email"] == ["jane@example.com"]
    finally:
        pipeline.close()
    assert provider.calls == 0


def test_pipeline_cache_miss_after_strategy_change(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text("Contact jane@example.com")
    cache_dir = tmp_path / "cache"
    config = Config(
        strategy="regex",
        extractors=["email"],
        cache_enabled=True,
        cache_dir=str(cache_dir),
    )
    pipeline = ProcessingPipeline(CountingProvider(config), build_extractor_registry({}), config)
    try:
        pipeline.process_document(str(doc))
    finally:
        pipeline.close()

    config2 = Config(
        strategy="regex",
        extractors=["phone"],
        cache_enabled=True,
        cache_dir=str(cache_dir),
    )
    pipeline2 = ProcessingPipeline(CountingProvider(config2), build_extractor_registry({}), config2)
    try:
        result = pipeline2.process_document(str(doc))
        assert not result.cached
        assert result.pages[0].extractions["phone"] == []
    finally:
        pipeline2.close()
