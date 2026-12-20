"""Main document processing pipeline."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from anyextrator.core.cache import ResultCache, make_fingerprint
from anyextrator.core.documents import DocumentReader, DocumentUnit, detect_document_type
from anyextrator.core.extractor import ExtractorRegistry, expand_extractors
from anyextrator.core.renderer import maybe_optimize_image
from anyextrator.models import DocumentResult, PageResult
from anyextrator.providers.base import (
    BaseOCRProvider,
    flatten_entities,
    merge_entities,
)
from anyextrator.utils.hashing import sha256_file

logger = logging.getLogger(__name__)


def chunk_text(text: str, max_chars: int, overlap: int = 200) -> list[str]:
    """Split text into chunks of at most max_chars, preferring paragraph breaks."""
    if len(text) <= max_chars:
        return [text]
    overlap = max(0, min(overlap, max_chars // 2))
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            break_at = text.rfind("\n", start + max_chars // 2, end)
            if break_at > start:
                end = break_at + 1
        chunks.append(text[start:end])
        start = max(end - overlap, start + 1) if end < len(text) else end
    return chunks


def merge_extractions(
    base: dict[str, list[str]], extra: dict[str, list[str]]
) -> dict[str, list[str]]:
    """Merge two extraction maps, deduplicating values while preserving order."""
    merged = {k: list(v) for k, v in base.items()}
    for key, values in extra.items():
        bucket = merged.setdefault(key, [])
        seen = set(bucket)
        for value in values:
            if value not in seen:
                seen.add(value)
                bucket.append(value)
    return merged


class ProcessingPipeline:
    """Orchestrates text extraction → OCR → regex/AI extraction for one document."""

    def __init__(
        self,
        provider: BaseOCRProvider | None,
        extractor_registry: ExtractorRegistry,
        config: Any,
    ) -> None:
        self.provider = provider
        self.extractors = extractor_registry
        self.config = config
        self._warned_no_ai = False
        self._warn_lock = threading.Lock()
        self._cache: ResultCache | None = None
        self._fingerprint: str | None = None
        if getattr(config, "cache_enabled", False):
            try:
                self._cache = ResultCache(config.cache_dir)
                self._fingerprint = make_fingerprint(config)
            except Exception as exc:
                logger.warning("Result cache disabled: %s", exc)
                self._cache = None

    # ------------------------------------------------------------------
    # Strategy / helpers
    # ------------------------------------------------------------------

    @property
    def resolved_strategy(self) -> str:
        """Resolve the effective strategy (``auto`` adapts to provider capability)."""
        strategy = getattr(self.config, "strategy", "ocr_regex")
        if strategy != "auto":
            return strategy
        if getattr(self.provider, "supports_text_extraction", False):
            return "ai_regex"
        if getattr(self.provider, "supports_vision", True):
            return "hybrid"
        return "regex"

    def _regex_extract(self, text: str) -> dict[str, list[str]]:
        return self.extractors.extract_many(self.config.extractors, text)

    @property
    def _ai_fields(self) -> list[str]:
        return expand_extractors(list(self.config.extractors))

    def _limit_text(self, text: str | None) -> str:
        value = text or ""
        max_chars = int(getattr(self.config, "max_chars_per_unit", 0) or 0)
        if max_chars and len(value) > max_chars:
            return value[:max_chars]
        return value

    def _warn_no_ai_once(self) -> None:
        with self._warn_lock:
            if self._warned_no_ai:
                return
            self._warned_no_ai = True
        name = getattr(self.provider, "name", "none")
        logger.warning(
            "Provider '%s' does not support AI text extraction; falling back to regex only",
            name,
        )

    def _ai_extract_entities(self, text: str) -> list[dict]:
        """Extract person-centric entity records from text, with chunking."""
        if not getattr(self.provider, "supports_text_extraction", False):
            self._warn_no_ai_once()
            return []
        chunk_size = int(getattr(self.config, "ai_chunk_chars", 6000) or 6000)
        overlap = int(getattr(self.config, "chunk_overlap", 200) or 0)
        chunks = chunk_text(text, chunk_size, overlap)
        max_chunks = int(getattr(self.config, "max_chunks_per_document", 0) or 0)
        if max_chunks and len(chunks) > max_chunks:
            logger.warning(
                "Document produced %s AI chunks; limiting to %s", len(chunks), max_chunks
            )
            chunks = chunks[:max_chunks]
        per_chunk = []
        for chunk in chunks:
            per_chunk.append(self.provider.extract_entities(chunk, self._ai_fields))
        return merge_entities(per_chunk)

    @staticmethod
    def _has_any_match(extractions: dict[str, list[str]]) -> bool:
        return any(matches for matches in extractions.values())

    def _extract_from_text(self, text: str) -> tuple[dict[str, list[str]], list[dict]]:
        """Run the configured strategy on text. Returns (flat extractions, entities)."""
        strategy = self.resolved_strategy
        if strategy in ("ai", "ai_regex"):
            if not getattr(self.provider, "supports_text_extraction", False):
                self._warn_no_ai_once()
                return self._regex_extract(text), []
            entities = self._ai_extract_entities(text)
            if strategy == "ai":
                return flatten_entities(entities), entities
            flat = merge_extractions(self._regex_extract(text), flatten_entities(entities))
            return flat, entities
        return self._regex_extract(text), []

    def _ocr_unit(self, unit: DocumentUnit, filename: str) -> str:
        """Render a unit to an image and OCR it."""
        if unit.image_loader is None or self.provider is None:
            return ""
        image_bytes = unit.image_loader()
        max_dim = int(getattr(self.config, "max_image_dimension", 4096) or 0)
        if max_dim:
            image_bytes = maybe_optimize_image(image_bytes, max_dim)
        return self.provider.ocr_image(image_bytes, unit.index, filename)

    # ------------------------------------------------------------------
    # Per-unit processing
    # ------------------------------------------------------------------

    def _process_unit(self, unit: DocumentUnit, filename: str) -> PageResult:
        strategy = self.resolved_strategy
        page_result = PageResult(page=unit.index + 1)

        # Strategy "regex": native text only, never OCR.
        if strategy == "regex":
            if not unit.has_text():
                page_result.status = "skipped"
                return page_result
            text = self._limit_text(unit.text)
            page_result.ocr_text = text
            page_result.extractions = self._regex_extract(text)
            page_result.used_embedded_text = True
            page_result.status = "success"
            return page_result

        # Strategy "hybrid": native text first, OCR fallback when nothing matched.
        if strategy == "hybrid" and unit.has_text() and getattr(
            self.config, "use_embedded_text", True
        ):
            text = self._limit_text(unit.text)
            extractions = self._regex_extract(text)
            provider_has_vision = getattr(self.provider, "supports_vision", True)
            if (
                self._has_any_match(extractions)
                or unit.image_loader is None
                or not provider_has_vision
            ):
                page_result.ocr_text = text
                page_result.extractions = extractions
                page_result.used_embedded_text = True
                page_result.status = "success"
                return page_result

        # AI strategies: need text — native if present, else OCR the image first.
        if strategy in ("ai", "ai_regex"):
            raw_text = unit.text if unit.has_text() else self._ocr_unit(unit, filename)
            text = self._limit_text(raw_text)
            page_result.ocr_text = text
            if not text.strip():
                page_result.status = "skipped"
                return page_result
            page_result.used_embedded_text = unit.has_text()
            extractions, entities = self._extract_from_text(text)
            page_result.extractions = extractions
            page_result.entities = entities
            page_result.status = "success"
            return page_result

        # ocr_regex / vlm_regex: OCR when possible, else fall back to native text.
        if unit.image_loader is not None:
            ocr_text = self._limit_text(self._ocr_unit(unit, filename))
            page_result.ocr_text = ocr_text
            page_result.extractions = self._regex_extract(ocr_text)
        elif unit.has_text():
            text = self._limit_text(unit.text)
            page_result.ocr_text = text
            page_result.extractions = self._regex_extract(text)
            page_result.used_embedded_text = True
        else:
            page_result.status = "skipped"
            return page_result
        page_result.status = "success"
        return page_result

    # ------------------------------------------------------------------
    # Document entry point
    # ------------------------------------------------------------------

    def process_document(self, path: str, display_name: str | None = None) -> DocumentResult:
        filename = display_name or path.replace("\\", "/").split("/")[-1]
        doc_start = time.time()
        result = DocumentResult(filename=filename, file_type=detect_document_type(path))

        content_hash: str | None = None
        size_bytes: int | None = None
        if self._cache is not None:
            try:
                content_hash, size_bytes = sha256_file(path)
            except OSError as exc:
                logger.debug("Could not hash %s for cache: %s", filename, exc)
            if content_hash:
                cached = self._cache.get(content_hash, self._fingerprint or "")
                if cached is not None:
                    try:
                        cached_result = DocumentResult.from_dict(cached)
                        cached_result.filename = filename
                        cached_result.file_type = result.file_type
                        cached_result.sha256 = content_hash
                        cached_result.size_bytes = size_bytes
                        cached_result.cached = True
                        cached_result.elapsed_seconds = time.time() - doc_start
                        return cached_result
                    except Exception as exc:
                        logger.debug("Ignoring invalid cache entry for %s: %s", filename, exc)

        result.sha256 = content_hash
        result.size_bytes = size_bytes

        try:
            with DocumentReader(path, self.config) as reader:
                logger.info(
                    "Processing %s (%s units, type=%s)",
                    filename,
                    len(reader),
                    reader.doc_type,
                )
                for unit in reader:
                    unit_start = time.time()
                    try:
                        page_result = self._process_unit(unit, filename)
                    except Exception as exc:
                        logger.error("Error on %s of %s: %s", unit.label, filename, exc)
                        page_result = PageResult(
                            page=unit.index + 1, status="failed", error=str(exc)
                        )
                    page_result.elapsed_seconds = time.time() - unit_start
                    result.pages.append(page_result)
            result.status = "success"
            failed_units = sum(1 for p in result.pages if p.status == "failed")
            if failed_units:
                succeeded = sum(1 for p in result.pages if p.status == "success")
                result.status = "partial" if succeeded else "failed"
            result.entities = merge_entities([p.entities for p in result.pages if p.entities])
        except Exception as exc:
            logger.error("Failed to process %s: %s", filename, exc)
            result.status = "failed"
            result.error = str(exc)

        result.elapsed_seconds = time.time() - doc_start

        if (
            self._cache is not None
            and content_hash
            and result.status == "success"
        ):
            try:
                self._cache.put(
                    content_hash,
                    self._fingerprint or "",
                    result.to_dict(include_ocr_text=True),
                )
            except Exception as exc:
                logger.debug("Could not cache result for %s: %s", filename, exc)

        return result

    # Backward-compatible alias.
    def process_pdf(self, pdf_path: str) -> DocumentResult:
        return self.process_document(pdf_path)

    def close(self) -> None:
        if self._cache is not None:
            self._cache.close()
            self._cache = None
