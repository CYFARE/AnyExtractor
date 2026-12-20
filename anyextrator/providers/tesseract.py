"""Offline Tesseract OCR provider (no LLM required)."""

from __future__ import annotations

import logging
import shutil
import subprocess
from typing import Any

from anyextrator.providers.base import BaseOCRProvider
from anyextrator.utils.errors import (
    ProviderConfigurationError,
    ProviderResponseError,
    ProviderUnavailableError,
)

logger = logging.getLogger(__name__)


class TesseractProvider(BaseOCRProvider):
    """OCR provider that shells out to the local ``tesseract`` binary.

    Ideal for fully-offline scanned-document pipelines without an LLM.
    Install Tesseract via your OS package manager (e.g. ``apt install tesseract-ocr``).
    """

    name = "tesseract"
    supports_text_extraction = False
    supports_vision = True
    is_thread_safe = True

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._lang = str(getattr(config, "ocr_language", "eng") or "eng")
        self._timeout = float(getattr(config, "request_timeout_seconds", 300.0))

    def health_check(self) -> bool:
        if shutil.which("tesseract") is None:
            logger.error(
                "Tesseract binary not found on PATH. Install it (e.g. 'apt install "
                "tesseract-ocr') or choose another local provider."
            )
            return False
        return True

    def probe(self) -> bool:
        return self.health_check()

    def ocr_image(self, image_bytes: bytes, page_num: int, pdf_path: str) -> str:
        binary = shutil.which("tesseract")
        if binary is None:
            raise ProviderConfigurationError(
                "Tesseract OCR requires the 'tesseract' executable on PATH."
            )
        filename = str(pdf_path).replace("\\", "/").rsplit("/", 1)[-1]
        try:
            result = subprocess.run(
                [binary, "stdin", "stdout", "-l", self._lang],
                input=image_bytes,
                capture_output=True,
                timeout=self._timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ProviderUnavailableError(
                f"Tesseract timed out on page {page_num + 1} of {filename}"
            ) from exc
        except OSError as exc:
            raise ProviderUnavailableError(f"Could not run tesseract: {exc}") from exc
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            raise ProviderResponseError(
                f"Tesseract failed on page {page_num + 1} of {filename}: {stderr[:300]}"
            )
        text = result.stdout.decode("utf-8", errors="replace")
        logger.info("Tesseract OK page %s of %s", page_num + 1, filename)
        return text
