"""Ollama native HTTP OCR/LLM provider."""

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
    resolve_base_url,
)
from anyextrator.providers.catalog import get_provider_spec
from anyextrator.utils import http as http_util
from anyextrator.utils.errors import (
    HTTPStatusError,
    ProviderCapabilityError,
    ProviderConfigurationError,
    ProviderResponseError,
)

logger = logging.getLogger(__name__)


def _basename(path: str) -> str:
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


class OllamaProvider(BaseOCRProvider):
    """OCR/LLM provider that talks to a local Ollama server over HTTP.

    Uses plain HTTP (no extra SDK dependency), making it thread-safe and
    compatible with every Ollama release exposing /api/chat and /api/tags.
    """

    name = "ollama"
    supports_text_extraction = True
    supports_vision = True
    is_thread_safe = True

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        spec = get_provider_spec(self.name)
        self.base_url = resolve_base_url(
            config, self.name, fallback_url=getattr(config, "ollama_url", None)
        )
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
        self._extra_headers = {
            str(k): str(v)
            for k, v in (getattr(config, "extra_headers", None) or {}).items()
        }
        override = getattr(config, "provider_vision", None)
        if override is not None:
            self.supports_vision = bool(override)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        headers.update(self._extra_headers)
        return headers

    def _chat(
        self,
        prompt: str,
        images: list[bytes] | None = None,
        max_tokens: int | None = None,
        *,
        retries: int | None = None,
        timeout: float | None = None,
    ) -> str:
        message: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            message["images"] = [base64.b64encode(img).decode("ascii") for img in images]
        options: dict[str, Any] = {"temperature": self._temperature}
        if max_tokens:
            options["num_predict"] = int(max_tokens)
        payload = {
            "model": self.model,
            "messages": [message],
            "stream": False,
            "options": options,
        }
        try:
            data = http_util.request_json(
                "POST",
                f"{self.base_url}/api/chat",
                json_body=payload,
                headers=self._headers(),
                **request_options(self.config, retries=retries, timeout=timeout),
            )
        except HTTPStatusError as exc:
            if exc.status_code == 404 or "not found" in str(exc).lower():
                raise ProviderConfigurationError(
                    f"Ollama model '{self.model}' not found. "
                    f"Pull it with: ollama pull {self.model}"
                ) from exc
            raise
        if not isinstance(data, dict):
            raise ProviderResponseError("Ollama returned an unexpected payload")
        message_data = data.get("message")
        if isinstance(message_data, dict) and message_data.get("content") is not None:
            return str(message_data["content"])
        if data.get("response") is not None:
            return str(data["response"])
        raise ProviderResponseError("Ollama response contained no message content")

    def ocr_image(self, image_bytes: bytes, page_num: int, pdf_path: str) -> str:
        if not self.supports_vision:
            raise ProviderCapabilityError(
                "Ollama provider is configured as text-only "
                "(set provider_vision=true or use a vision-capable model)."
            )
        text = self._chat(
            self._prompt, images=[image_bytes], max_tokens=self._vision_max_tokens
        )
        logger.info("Ollama OK page %s of %s", page_num + 1, _basename(pdf_path))
        return text

    def extract_pii(self, text: str, fields: list[str]) -> dict[str, list[str]]:
        content = self._chat(build_pii_prompt(fields, text), max_tokens=self._max_tokens)
        return parse_pii_response(content, fields)

    def extract_entities(self, text: str, fields: list[str]) -> list[dict[str, Any]]:
        content = self._chat(build_entity_prompt(fields, text), max_tokens=self._max_tokens)
        return parse_entity_response(content, fields)

    def health_check(self) -> bool:
        try:
            http_util.request_json(
                "GET",
                f"{self.base_url}/api/tags",
                headers=self._headers(),
                **request_options(self.config, retries=0, timeout=10.0),
            )
            return True
        except Exception as exc:
            logger.error("Ollama health check failed at %s: %s", self.base_url, exc)
            return False

    def probe(self) -> bool:
        try:
            self._chat("ping", max_tokens=1, retries=0, timeout=120.0)
            return True
        except ProviderConfigurationError as exc:
            logger.error("%s", exc)
            return False
        except Exception as exc:
            logger.error("Ollama model '%s' failed to load: %s", self.model, exc)
            return False

    def list_models(self) -> list[str] | None:
        try:
            data = http_util.request_json(
                "GET",
                f"{self.base_url}/api/tags",
                headers=self._headers(),
                **request_options(self.config, retries=0, timeout=15.0),
            )
            models = data.get("models", []) if isinstance(data, dict) else []
            names: list[str] = []
            for item in models:
                if isinstance(item, dict):
                    name = item.get("name") or item.get("model")
                    if name:
                        names.append(str(name))
            return names
        except Exception as exc:
            logger.warning("Could not list Ollama models: %s", exc)
            return None
