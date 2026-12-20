"""Anthropic Claude provider (Messages API)."""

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


class AnthropicProvider(BaseOCRProvider):
    """Claude Messages API provider with vision and text extraction."""

    name = "anthropic"
    supports_text_extraction = True
    supports_vision = True
    is_thread_safe = True

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        spec = get_provider_spec(self.name)
        self.base_url = resolve_base_url(config, self.name)
        self._api_key = require_api_key(config, self.name)
        self.model = str(getattr(config, "model", None) or spec.default_model)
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
        self._api_version = str(getattr(config, "api_version", None) or "2023-06-01")
        self._extra_headers = {
            str(k): str(v)
            for k, v in (getattr(config, "extra_headers", None) or {}).items()
        }
        override = getattr(config, "provider_vision", None)
        if override is not None:
            self.supports_vision = bool(override)

    def _api_root(self) -> str:
        return self.base_url if self.base_url.endswith("/v1") else f"{self.base_url}/v1"

    def _headers(self) -> dict[str, str]:
        headers = {
            "content-type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": self._api_version,
        }
        headers.update(self._extra_headers)
        return headers

    def _chat(self, blocks: list[dict[str, Any]], max_tokens: int) -> str:
        payload = {
            "model": self.model,
            "max_tokens": int(max_tokens),
            "temperature": self._temperature,
            "messages": [{"role": "user", "content": blocks}],
        }
        data = http_util.request_json(
            "POST",
            f"{self._api_root()}/messages",
            json_body=payload,
            headers=self._headers(),
            **request_options(self.config),
        )
        if not isinstance(data, dict):
            raise ProviderResponseError("Anthropic returned an unexpected payload")
        content = data.get("content")
        if isinstance(content, list):
            texts = [
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            if texts:
                return "".join(str(t) for t in texts)
        raise ProviderResponseError("Anthropic response contained no text content")

    def ocr_image(self, image_bytes: bytes, page_num: int, pdf_path: str) -> str:
        if not self.supports_vision:
            raise ProviderCapabilityError(
                "Anthropic provider is configured as text-only "
                "(set provider_vision=true or use a vision-capable model)."
            )
        blocks = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": sniff_image_mime(image_bytes),
                    "data": base64.b64encode(image_bytes).decode("ascii"),
                },
            },
            {"type": "text", "text": self._prompt},
        ]
        text = self._chat(blocks, self._vision_max_tokens)
        logger.info("Anthropic OK page %s of %s", page_num + 1, _basename(pdf_path))
        return text

    def extract_pii(self, text: str, fields: list[str]) -> dict[str, list[str]]:
        content = self._chat(
            [{"type": "text", "text": build_pii_prompt(fields, text)}], self._max_tokens
        )
        return parse_pii_response(content, fields)

    def extract_entities(self, text: str, fields: list[str]) -> list[dict[str, Any]]:
        content = self._chat(
            [{"type": "text", "text": build_entity_prompt(fields, text)}], self._max_tokens
        )
        return parse_entity_response(content, fields)

    def health_check(self) -> bool:
        try:
            http_util.request_json(
                "GET",
                f"{self._api_root()}/models",
                headers=self._headers(),
                **request_options(self.config, retries=0, timeout=10.0),
            )
            return True
        except Exception as exc:
            logger.error("Anthropic health check failed: %s", exc)
            return False

    def probe(self) -> bool:
        try:
            payload = {
                "model": self.model,
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "ping"}],
            }
            http_util.request_json(
                "POST",
                f"{self._api_root()}/messages",
                json_body=payload,
                headers=self._headers(),
                **request_options(self.config, retries=0, timeout=120.0),
            )
            return True
        except Exception as exc:
            logger.error("Anthropic model '%s' failed to load: %s", self.model, exc)
            return False

    def list_models(self) -> list[str] | None:
        try:
            data = http_util.request_json(
                "GET",
                f"{self._api_root()}/models?limit=1000",
                headers=self._headers(),
                **request_options(self.config, retries=0, timeout=15.0),
            )
            items = data.get("data", []) if isinstance(data, dict) else []
            return [str(item.get("id")) for item in items if isinstance(item, dict) and item.get("id")]
        except Exception as exc:
            logger.warning("Could not list Anthropic models: %s", exc)
            return None
