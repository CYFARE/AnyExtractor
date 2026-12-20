"""Abstract OCR/LLM provider interface and shared prompt handling."""

from __future__ import annotations

import json
import logging
import os
import re
from abc import ABC, abstractmethod
from typing import Any

from anyextrator.core.extractor import AI_FIELD_DESCRIPTIONS
from anyextrator.providers.catalog import get_provider_spec
from anyextrator.utils.errors import ProviderConfigurationError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def build_pii_prompt(fields: list[str], text: str) -> str:
    """Build a PII-extraction prompt for a text chunk."""
    field_lines = []
    for field in fields:
        description = AI_FIELD_DESCRIPTIONS.get(field, field.replace("_", " "))
        field_lines.append(f'- "{field}": {description}')
    fields_block = "\n".join(field_lines)
    return (
        "You are a precise PII (personally identifiable information) extraction engine.\n"
        "Extract every occurrence of the following fields from the document text below.\n\n"
        f"FIELDS:\n{fields_block}\n\n"
        "RULES:\n"
        "- Output ONLY a single JSON object mapping each field name to a list of strings.\n"
        "- Include every field from the list, even if its list is empty.\n"
        "- Do not invent values; only extract what literally appears in the text.\n"
        "- Do not output explanations, markdown fences, or anything besides the JSON object.\n\n"
        f"DOCUMENT TEXT:\n{text}"
    )


def build_entity_prompt(fields: list[str], text: str) -> str:
    """Build a prompt that extracts person-centric entity records from text."""
    field_lines = []
    for field in fields:
        description = AI_FIELD_DESCRIPTIONS.get(field, field.replace("_", " "))
        field_lines.append(f'- "{field}": {description}')
    fields_block = "\n".join(field_lines)
    return (
        "You are a world-class intelligence analyst building a structured PII dataset.\n"
        "Identify EVERY person mentioned in the document text below and build one record "
        "per person with as many of these attributes as you can find:\n\n"
        f"ATTRIBUTES:\n{fields_block}\n\n"
        "RULES:\n"
        '- Output ONLY one JSON object: {"entities": [ {<attribute>: <value>, ...}, ... ]}.\n'
        "- One object per distinct person; merge everything you know about the same person.\n"
        '- Each value is a string, or a list of strings when a person has several (e.g. two emails).\n'
        '- Always include "full_name" when a name is known.\n'
        "- Only extract what literally appears in or is directly implied by the text. Never guess.\n"
        '- If no persons are found, output {"entities": []}.\n'
        "- No explanations, no markdown fences, no text outside the JSON object.\n\n"
        f"DOCUMENT TEXT:\n{text}"
    )


# ---------------------------------------------------------------------------
# JSON extraction from noisy model output
# ---------------------------------------------------------------------------


def _balanced_json_candidates(content: str) -> list[str]:
    """Return balanced JSON object/array substrings, outermost first."""
    candidates: list[tuple[int, int]] = []
    length = len(content)
    for start, first in enumerate(content):
        if first not in "{[":
            continue
        stack: list[str] = []
        in_string = False
        escaped = False
        for pos in range(start, length):
            char = content[pos]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char in "{[":
                stack.append(char)
            elif char in "}]":
                if not stack:
                    break
                opening = stack.pop()
                if (opening == "{" and char != "}") or (opening == "[" and char != "]"):
                    break
                if not stack:
                    candidates.append((start, pos + 1))
                    break
    # Outermost/longest first for equal start positions.
    candidates.sort(key=lambda pair: (pair[0], -(pair[1] - pair[0])))
    return [content[s:e] for s, e in candidates]


def _try_load_json(candidate: str) -> Any | None:
    for attempt in (
        candidate,
        re.sub(r",(\s*[}\]])", r"\1", candidate),
    ):
        try:
            return json.loads(attempt)
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
    return None


def _load_first_json(content: str) -> Any | None:
    """Parse the first valid JSON value embedded in a model response."""
    for candidate in _balanced_json_candidates(content):
        data = _try_load_json(candidate)
        if data is not None:
            return data
    return None


def _extract_json_block(content: str) -> str | None:
    """Return the first balanced JSON object/array in a model response."""
    candidates = _balanced_json_candidates(content)
    return candidates[0] if candidates else None


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def parse_pii_response(content: str, fields: list[str]) -> dict[str, list[str]]:
    """Parse a model's PII response into {field: [values]}, tolerating noise."""
    result: dict[str, list[str]] = {f: [] for f in fields}
    if not content:
        return result

    data = _load_first_json(content)
    if data is None:
        logger.warning("AI PII response contained no parseable JSON object")
        return result
    if not isinstance(data, dict):
        return result

    for field in fields:
        values = data.get(field, [])
        if isinstance(values, str):
            values = [values]
        if not isinstance(values, list):
            continue
        cleaned: list[str] = []
        for value in values:
            if isinstance(value, str):
                text = value.strip()
                if text and text not in cleaned:
                    cleaned.append(text)
        result[field] = cleaned
    return result


def parse_entity_response(content: str, fields: list[str]) -> list[dict[str, Any]]:
    """Parse an entity-extraction response into a list of attribute dicts."""
    if not content:
        return []
    data = _load_first_json(content)
    if data is None:
        logger.warning("AI entity response contained no parseable JSON")
        return []

    if isinstance(data, dict):
        data = data.get("entities", [])
    if not isinstance(data, list):
        return []

    field_set = set(fields) | {"full_name", "name"}
    entities: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        entity: dict[str, Any] = {}
        for key, value in item.items():
            key = str(key).strip().lower().replace(" ", "_").replace("-", "_")
            if key == "name":
                key = "full_name"
            if key not in field_set:
                continue
            if isinstance(value, (str, int, float)):
                text = str(value).strip()
                if text:
                    entity[key] = text
            elif isinstance(value, list):
                cleaned = [
                    str(v).strip()
                    for v in value
                    if isinstance(v, (str, int, float)) and str(v).strip()
                ]
                if cleaned:
                    entity[key] = cleaned
        if entity:
            entities.append(entity)
    return entities


# ---------------------------------------------------------------------------
# Entity merging helpers
# ---------------------------------------------------------------------------


def _entity_key(entity: dict[str, Any]) -> str:
    name = entity.get("full_name")
    if isinstance(name, str) and name:
        return "name:" + re.sub(r"\s+", " ", name.lower()).strip()
    return "anon:" + json.dumps(entity, sort_keys=True, default=str)


def merge_entities(entity_lists: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Merge entity records about the same person (by normalized full_name)."""
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for entities in entity_lists:
        for entity in entities:
            key = _entity_key(entity)
            if key not in merged:
                merged[key] = dict(entity)
                order.append(key)
                continue
            target = merged[key]
            for field, value in entity.items():
                if field not in target:
                    target[field] = value
                    continue
                existing = target[field]
                existing_list = existing if isinstance(existing, list) else [existing]
                new_list = value if isinstance(value, list) else [value]
                for item in new_list:
                    if item not in existing_list:
                        existing_list.append(item)
                target[field] = existing_list[0] if len(existing_list) == 1 else existing_list
    return [merged[k] for k in order]


def flatten_entities(entities: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Flatten entity records into a flat field -> [values] extraction map."""
    flat: dict[str, list[str]] = {}
    for entity in entities:
        for field, value in entity.items():
            bucket = flat.setdefault(field, [])
            values = value if isinstance(value, list) else [value]
            for item in values:
                if isinstance(item, str) and item and item not in bucket:
                    bucket.append(item)
    return flat


# ---------------------------------------------------------------------------
# Provider auth / URL / retry helpers
# ---------------------------------------------------------------------------


def resolve_api_key(config: Any, provider_name: str) -> str | None:
    """Resolve an API key from config or provider-specific environment vars."""
    explicit = getattr(config, "api_key", None)
    if explicit:
        return str(explicit).strip()
    spec = get_provider_spec(provider_name)
    for env_name in (*spec.env_key, "ANYEXTRATOR_API_KEY"):
        value = os.environ.get(env_name)
        if value and value.strip():
            return value.strip()
    return None


def require_api_key(config: Any, provider_name: str) -> str:
    """Return the API key or raise a helpful configuration error."""
    key = resolve_api_key(config, provider_name)
    if key:
        return key
    spec = get_provider_spec(provider_name)
    env_hint = " or ".join(spec.env_key) if spec.env_key else "ANYEXTRATOR_API_KEY"
    raise ProviderConfigurationError(
        f"Provider '{provider_name}' requires an API key. "
        f"Set {env_hint} (or ANYEXTRATOR_API_KEY)."
    )


def resolve_base_url(
    config: Any,
    provider_name: str,
    *,
    fallback_url: str | None = None,
) -> str:
    """Resolve a provider base URL: config.base_url > fallback > catalog default."""
    url = getattr(config, "base_url", None) or fallback_url
    if not url:
        spec = get_provider_spec(provider_name)
        url = spec.default_base_url
    if not url:
        raise ProviderConfigurationError(
            f"Provider '{provider_name}' requires a base_url to be configured."
        )
    return str(url).rstrip("/")


def request_options(config: Any, *, retries: int | None = None, timeout: float | None = None) -> dict[str, Any]:
    """Build common http.request_json keyword arguments from config."""
    return {
        "retries": getattr(config, "retries", 2) if retries is None else retries,
        "retry_delay": getattr(config, "retry_delay_seconds", 3.0),
        "backoff_factor": getattr(config, "retry_backoff_factor", 2.0),
        "timeout": getattr(config, "request_timeout_seconds", 300.0) if timeout is None else timeout,
    }


# ---------------------------------------------------------------------------
# Base provider
# ---------------------------------------------------------------------------


class BaseOCRProvider(ABC):
    """All OCR/vision/LLM backends implement this interface."""

    name: str = "base"

    # Subclasses that are not thread-safe should override this.
    is_thread_safe: bool = True

    # Whether the provider can extract PII directly from text (LLM backends).
    supports_text_extraction: bool = False

    # Whether the provider can process images / scanned pages.
    supports_vision: bool = True

    def __init__(self, config: Any) -> None:
        self.config = config

    @abstractmethod
    def ocr_image(self, image_bytes: bytes, page_num: int, pdf_path: str) -> str:
        """Return raw transcribed text for the given image."""
        ...

    def extract_pii(self, text: str, fields: list[str]) -> dict[str, list[str]]:
        """Extract PII fields from plain text. Only on LLM-capable providers."""
        raise NotImplementedError(
            f"Provider '{self.name}' does not support AI text extraction"
        )

    def extract_entities(self, text: str, fields: list[str]) -> list[dict[str, Any]]:
        """Extract person-centric entity records from text. Default: wrap flat PII."""
        flat = self.extract_pii(text, fields)
        if not any(flat.values()):
            return []
        return [
            {
                field: (values[0] if len(values) == 1 else list(values))
                for field, values in flat.items()
                if values
            }
        ]

    def health_check(self) -> bool:
        """Return True if the backend is reachable and ready."""
        return True

    def probe(self) -> bool:
        """Verify the configured model actually loads/responds (1-token test call)."""
        return True

    def list_models(self) -> list[str] | None:
        """Return a list of available models, if the backend supports listing."""
        return None

    def close(self) -> None:
        """Release resources."""
        pass

    def __enter__(self) -> "BaseOCRProvider":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
