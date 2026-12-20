"""Google Gemini provider (Generative Language API)."""

from __future__ import annotations

import base64
import logging
from typing import Any

from anyextrator.providers.base import (
    BaseOCRProvider,
    build_entity_prompt,
    build_pii_prompt,
    parse_entity_response,
    parse_pii_response,
    request_options,
    require_api_key,
    resolve_base_url,
)
from anyextrator.providers.catalog import get_provider_spec
from anyextrator.utils import http as http_util
from anyextrator.utils.errors import (
    ProviderCapabilityError,
    ProviderResponseError,
)
from anyextrator.utils.media import sniff_image_mime

logger = logging.getLogger(__name__)


def _basename(path: str) -> str:
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


class GeminiProvider(BaseOCRProvider):
    """Google Gemini generateContent provider with vision support."""

    name = "gemini"
    supports_text_extraction = True
    supports_vision = True
    is_thread_safe = True

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        spec = get_provider_spec(self.name)
        self.base_url = resolve_base_url(config, self.name)
        self._api_key = require_api_key(config, self.name)
        self.model = str(getattr(config, "model", None) or spec.default_model)
        if self.model.startswith("models/"):
            self.model = self.model[len("models/"):]
        self._prompt = str(
            getattr(
                config,
                "prompt",
                "Transcribe all text visible in this image. Output only the raw text.",
            )
        )
        self._temperature = float(getattr(config, "llm_temperature", 0.0))
        self._max_tokens = int(getattr(config, "llm_max_tokens", 4096))
        self._vision_max_tokens = int(getattr(config, "vision_max_tokens", 8192))
        self._extra_headers = {
            str(k): str(v)
            for k, v in (getattr(config, "extra_headers", None) or {}).items()
        }
        override = getattr(config, "provider_vision", None)
        if override is not None:
            self.supports_vision = bool(override)

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        headers.update(self._extra_headers)
        return headers

    def _generate(self, parts: list[dict[str, Any]], max_tokens: int) -> str:
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": self._temperature,
                "maxOutputTokens": int(max_tokens),
            },
        }
        data = http_util.request_json(
            "POST",
            f"{self.base_url}/models/{self.model}:generateContent",
            json_body=payload,
            headers=self._headers(),
            **request_options(self.config),
        )
        if not isinstance(data, dict):
            raise ProviderResponseError("Gemini returned an unexpected payload")
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            feedback = data.get("promptFeedback") or {}
            raise ProviderResponseError(
                f"Gemini response contained no candidates: {str(feedback)[:200]}"
            )
        first = candidates[0] if isinstance(candidates[0], dict) else {}
        content = first.get("content") or {}
        parts_out = content.get("parts") if isinstance(content, dict) else None
        texts: list[str] = []
        if isinstance(parts_out, list):
            for part in parts_out:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
        if not texts:
            raise ProviderResponseError("Gemini response contained no text content")
        return "".join(texts)

    def ocr_image(self, image_bytes: bytes, page_num: int, pdf_path: str) -> str:
        if not self.supports_vision:
            raise ProviderCapabilityError(
                "Gemini provider is configured as text-only "
                "(set provider_vision=true or use a vision-capable model)."
            )
        parts = [
            {
                "inlineData": {
                    "mimeType": sniff_image_mime(image_bytes),
                    "data": base64.b64encode(image_bytes).decode("ascii"),
                }
            },
            {"text": self._prompt},
        ]
        text = self._generate(parts, self._vision_max_tokens)
        logger.info("Gemini OK page %s of %s", page_num + 1, _basename(pdf_path))
        return text

    def extract_pii(self, text: str, fields: list[str]) -> dict[str, list[str]]:
        content = self._generate(
            [{"text": build_pii_prompt(fields, text)}], self._max_tokens
        )
        return parse_pii_response(content, fields)

    def extract_entities(self, text: str, fields: list[str]) -> list[dict[str, Any]]:
        content = self._generate(
            [{"text": build_entity_prompt(fields, text)}], self._max_tokens
        )
        return parse_entity_response(content, fields)

    def health_check(self) -> bool:
        try:
            http_util.request_json(
                "GET",
                f"{self.base_url}/models?pageSize=1",
                headers=self._headers(),
                **request_options(self.config, retries=0, timeout=10.0),
            )
            return True
        except Exception as exc:
            logger.error("Gemini health check failed: %s", exc)
            return False

    def probe(self) -> bool:
        try:
            payload = {
                "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
                "generationConfig": {"maxOutputTokens": 1},
            }
            http_util.request_json(
                "POST",
                f"{self.base_url}/models/{self.model}:generateContent",
                json_body=payload,
                headers=self._headers(),
                **request_options(self.config, retries=0, timeout=120.0),
            )
            return True
        except Exception as exc:
            logger.error("Gemini model '%s' failed to load: %s", self.model, exc)
            return False

    def list_models(self) -> list[str] | None:
        try:
            data = http_util.request_json(
                "GET",
                f"{self.base_url}/models?pageSize=1000",
                headers=self._headers(),
                **request_options(self.config, retries=0, timeout=15.0),
            )
            items = data.get("models", []) if isinstance(data, dict) else []
            names: list[str] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name", ""))
                if name.startswith("models/"):
                    name = name[len("models/"):]
                methods = item.get("supportedGenerationMethods")
                if isinstance(methods, list) and methods and "generateContent" not in methods:
                    continue
                if name:
                    names.append(name)
            return names
        except Exception as exc:
            logger.warning("Could not list Gemini models: %s", exc)
            return None
