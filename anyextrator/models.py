"""Shared data models for AnyExtrator results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PageResult:
    """Result for a single document unit (page, sheet, slide, section, or image)."""

    page: int
    status: str = "pending"  # pending, success, failed, skipped
    ocr_text: str | None = None
    extractions: dict[str, list[str]] = field(default_factory=dict)
    entities: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    elapsed_seconds: float = 0.0
    used_embedded_text: bool = False

    def to_dict(self, include_ocr_text: bool = True) -> dict[str, Any]:
        """Serialize to a dict for final output."""
        result: dict[str, Any] = {
            "page": self.page,
            "status": self.status,
            "extractions": self.extractions,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "used_embedded_text": self.used_embedded_text,
        }
        if include_ocr_text:
            result["ocr_text"] = self.ocr_text
        if self.entities:
            result["entities"] = self.entities
        if self.error:
            result["error"] = self.error
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PageResult":
        """Rebuild a PageResult from a serialized dict (e.g. cache entry)."""
        return cls(
            page=int(data.get("page", 1)),
            status=str(data.get("status", "pending")),
            ocr_text=data.get("ocr_text"),
            extractions={
                str(k): [str(v) for v in (values or [])]
                for k, values in (data.get("extractions") or {}).items()
            },
            entities=list(data.get("entities") or []),
            error=data.get("error"),
            elapsed_seconds=float(data.get("elapsed_seconds", 0.0) or 0.0),
            used_embedded_text=bool(data.get("used_embedded_text", False)),
        )


@dataclass
class DocumentResult:
    """Result for a single document file (PDF, DOCX, image, archive member, ...)."""

    filename: str
    file_type: str = "unknown"
    status: str = "pending"  # pending, success, partial, failed
    pages: list[PageResult] = field(default_factory=list)
    entities: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    elapsed_seconds: float = 0.0
    sha256: str | None = None
    size_bytes: int | None = None
    cached: bool = False

    def to_dict(self, include_ocr_text: bool = True) -> dict[str, Any]:
        """Serialize to a dict for final output."""
        return {
            "filename": self.filename,
            "file_type": self.file_type,
            "status": self.status,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            **({"sha256": self.sha256} if self.sha256 else {}),
            **({"size_bytes": self.size_bytes} if self.size_bytes is not None else {}),
            "pages": [p.to_dict(include_ocr_text=include_ocr_text) for p in self.pages],
            **({"entities": self.entities} if self.entities else {}),
            **({"error": self.error} if self.error else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentResult":
        """Rebuild a DocumentResult from a serialized dict (e.g. cache entry)."""
        return cls(
            filename=str(data.get("filename", "")),
            file_type=str(data.get("file_type", "unknown")),
            status=str(data.get("status", "pending")),
            pages=[PageResult.from_dict(p) for p in (data.get("pages") or [])],
            entities=list(data.get("entities") or []),
            error=data.get("error"),
            elapsed_seconds=float(data.get("elapsed_seconds", 0.0) or 0.0),
            sha256=data.get("sha256"),
            size_bytes=data.get("size_bytes"),
        )


# Backward-compatible alias for external consumers of the old name.
PdfResult = DocumentResult
