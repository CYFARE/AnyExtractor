"""Typed exception hierarchy for AnyExtrator.

All errors raised intentionally by the package inherit from
:class:`AnyExtratorError`, making it easy for embedders and enterprise
integrations to distinguish expected failures from programming errors.
"""

from __future__ import annotations


class AnyExtratorError(Exception):
    """Base class for all AnyExtrator errors."""


class ConfigurationError(AnyExtratorError):
    """Invalid or incomplete configuration."""


class ProviderError(AnyExtratorError):
    """Base class for AI/OCR provider failures."""


class ProviderConfigurationError(ProviderError):
    """Provider is misconfigured (missing API key, endpoint, ...)."""


class ProviderUnavailableError(ProviderError):
    """Provider cannot be reached or is temporarily unavailable."""


class ProviderResponseError(ProviderError):
    """Provider returned an unexpected or unparseable response."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class HTTPStatusError(ProviderResponseError):
    """Provider returned a non-2xx HTTP status."""


class ProviderCapabilityError(ProviderError):
    """Provider does not support the requested capability (e.g. vision)."""


class DocumentError(AnyExtratorError):
    """Base class for document processing failures."""


class UnsupportedDocumentError(DocumentError):
    """The document format is not supported by any registered reader."""


class DocumentLimitError(DocumentError):
    """A document exceeded a configured safety or resource limit."""


class ArchiveLimitError(DocumentError):
    """An archive exceeded a configured extraction safety limit."""


class CacheError(AnyExtratorError):
    """Result cache failure."""
