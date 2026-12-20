"""Provider registry/factory."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from anyextrator.providers.catalog import normalize_provider

if TYPE_CHECKING:
    from anyextrator.config import Config
    from anyextrator.providers.base import BaseOCRProvider

logger = logging.getLogger(__name__)

_PROVIDER_CLASSES: dict[str, type["BaseOCRProvider"]] = {}


def _lazy_register() -> None:
    """Register providers lazily to avoid heavy imports at startup."""
    if _PROVIDER_CLASSES:
        return

    from anyextrator.providers.anthropic import AnthropicProvider
    from anyextrator.providers.gemini import GeminiProvider
    from anyextrator.providers.got_ocr20 import GotOcr20Provider
    from anyextrator.providers.llama_cpp import LlamaCppProvider
    from anyextrator.providers.ollama import OllamaProvider
    from anyextrator.providers.openai_compat import OPENAI_COMPAT_PROVIDERS
    from anyextrator.providers.tesseract import TesseractProvider

    _PROVIDER_CLASSES.update(OPENAI_COMPAT_PROVIDERS)
    _PROVIDER_CLASSES["ollama"] = OllamaProvider
    _PROVIDER_CLASSES["llama_cpp"] = LlamaCppProvider
    _PROVIDER_CLASSES["anthropic"] = AnthropicProvider
    _PROVIDER_CLASSES["gemini"] = GeminiProvider
    _PROVIDER_CLASSES["tesseract"] = TesseractProvider
    _PROVIDER_CLASSES["got_ocr20_native"] = GotOcr20Provider


def get_provider(config: "Config") -> "BaseOCRProvider":
    """Instantiate the configured provider."""
    _lazy_register()
    provider_name = normalize_provider(config.provider)
    cls = _PROVIDER_CLASSES.get(provider_name)
    if cls is None:
        available = ", ".join(sorted(_PROVIDER_CLASSES)) or "none"
        raise ValueError(
            f"Unknown provider '{config.provider}'. Available: {available}."
        )
    return cls(config)


def list_available_providers() -> list[str]:
    _lazy_register()
    return sorted(_PROVIDER_CLASSES.keys())
