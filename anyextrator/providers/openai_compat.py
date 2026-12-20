"""OpenAI-compatible provider used by local servers and cloud platforms."""

from __future__ import annotations

import base64
import logging
import os
from typing import Any
from urllib.parse import quote

from anyextrator.providers.base import (
    BaseOCRProvider,
    build_entity_prompt,
    build_pii_prompt,
    parse_entity_response,
    parse_pii_response,
    request_options,
    require_api_key,
    resolve_api_key,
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
from anyextrator.utils.media import sniff_image_mime

logger = logging.getLogger(__name__)


def image_data_uri(image_bytes: bytes) -> str:
    """Build a base64 data URI with the correct MIME type for an image."""
    mime = sniff_image_mime(image_bytes)
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _basename(path: str) -> str:
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


class OpenAICompatibleProvider(BaseOCRProvider):
    """Generic ``/v1/chat/completions`` provider with vision support."""

    name = "openai_compatible"
    supports_text_extraction = True
    supports_vision = True
    is_thread_safe = True

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        spec = get_provider_spec(self.name)
        self.base_url = self._resolve_base_url(config)
        self._api_key = resolve_api_key(config, self.name)
        if spec.requires_api_key and not self._api_key:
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
        self._extra_headers = {
            str(k): str(v)
            for k, v in (getattr(config, "extra_headers", None) or {}).items()
        }
        override = getattr(config, "provider_vision", None)
        if override is not None:
            self.supports_vision = bool(override)

    # ------------------------------------------------------------------
    # URL / header construction
    # ------------------------------------------------------------------

    def _resolve_base_url(self, config: Any) -> str:
        return resolve_base_url(config, self.name)

    def _chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _models_url(self) -> str:
        return f"{self.base_url}/models"

    def _auth_headers(self) -> dict[str, str]:
        if self._api_key:
            return {"Authorization": f"Bearer {self._api_key}"}
        return {}

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        headers.update(self._auth_headers())
        headers.update(self._extra_headers)
        return headers

    # ------------------------------------------------------------------
    # Chat completion
    # ------------------------------------------------------------------

    def _chat(self, messages: list[dict[str, Any]], max_tokens: int) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": int(max_tokens),
        }
        data = http_util.request_json(
            "POST",
            self._chat_url(),
            json_body=payload,
            headers=self._headers(),
            **request_options(self.config),
        )
        if not isinstance(data, dict):
            raise ProviderResponseError(f"{self.name}: unexpected response payload")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            detail = str(data)[:300]
            raise ProviderResponseError(f"{self.name}: response contained no choices: {detail}")
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first.get("message"), dict) else {}
        content = message.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif isinstance(part, str):
                    parts.append(part)
            content = "".join(parts)
        if content is None:
            raise ProviderResponseError(f"{self.name}: response contained no message content")
        return str(content)

    # ------------------------------------------------------------------
    # BaseOCRProvider API
    # ------------------------------------------------------------------

    def ocr_image(self, image_bytes: bytes, page_num: int, pdf_path: str) -> str:
        if not self.supports_vision:
            raise ProviderCapabilityError(
                f"Provider '{self.name}' is configured as text-only "
                "(set provider_vision=true or use a vision-capable model)."
            )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_uri(image_bytes)}},
                    {"type": "text", "text": self._prompt},
                ],
            }
        ]
        text = self._chat(messages, self._vision_max_tokens)
        logger.info("%s OK page %s of %s", self.name, page_num + 1, _basename(pdf_path))
        return text

    def extract_pii(self, text: str, fields: list[str]) -> dict[str, list[str]]:
        content = self._chat(
            [{"role": "user", "content": build_pii_prompt(fields, text)}],
            self._max_tokens,
        )
        return parse_pii_response(content, fields)

    def extract_entities(self, text: str, fields: list[str]) -> list[dict[str, Any]]:
        content = self._chat(
            [{"role": "user", "content": build_entity_prompt(fields, text)}],
            self._max_tokens,
        )
        return parse_entity_response(content, fields)

    # ------------------------------------------------------------------
    # Health / models
    # ------------------------------------------------------------------

    def health_check(self) -> bool:
        try:
            http_util.request_json(
                "GET",
                self._models_url(),
                headers=self._headers(),
                **request_options(self.config, retries=0, timeout=10.0),
            )
            return True
        except HTTPStatusError as exc:
            if exc.status_code in (404, 405):
                # Server reachable but does not expose model listing.
                return True
            logger.error("%s health check failed: %s", self.name, exc)
            return False
        except Exception as exc:
            logger.error("%s health check failed: %s", self.name, exc)
            return False

    def probe(self) -> bool:
        try:
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": "ping"}],
                "temperature": 0.0,
                "max_tokens": 1,
            }
            http_util.request_json(
                "POST",
                self._chat_url(),
                json_body=payload,
                headers=self._headers(),
                **request_options(self.config, retries=0, timeout=120.0),
            )
            return True
        except Exception as exc:
            logger.error("%s model '%s' failed to load: %s", self.name, self.model, exc)
            return False

    def list_models(self) -> list[str] | None:
        try:
            data = http_util.request_json(
                "GET",
                self._models_url(),
                headers=self._headers(),
                **request_options(self.config, retries=0, timeout=15.0),
            )
            items = data.get("data") if isinstance(data, dict) else data
            if not isinstance(items, list):
                return []
            models: list[str] = []
            for item in items:
                if isinstance(item, dict):
                    name = item.get("id") or item.get("name") or item.get("model")
                    if name:
                        models.append(str(name))
                elif isinstance(item, str):
                    models.append(item)
            return models
        except Exception as exc:
            logger.warning("Could not list %s models: %s", self.name, exc)
            return None


# ---------------------------------------------------------------------------
# Local OpenAI-compatible servers
# ---------------------------------------------------------------------------


class LMStudioProvider(OpenAICompatibleProvider):
    name = "lmstudio"


class VllmProvider(OpenAICompatibleProvider):
    name = "vllm"


class LocalAIProvider(OpenAICompatibleProvider):
    name = "localai"


# ---------------------------------------------------------------------------
# Cloud OpenAI-compatible platforms
# ---------------------------------------------------------------------------


class OpenAIProvider(OpenAICompatibleProvider):
    name = "openai"


class MistralProvider(OpenAICompatibleProvider):
    name = "mistral"


class GroqProvider(OpenAICompatibleProvider):
    name = "groq"


class DeepSeekProvider(OpenAICompatibleProvider):
    name = "deepseek"


class OpenRouterProvider(OpenAICompatibleProvider):
    name = "openrouter"


class TogetherProvider(OpenAICompatibleProvider):
    name = "together"


class XaiProvider(OpenAICompatibleProvider):
    name = "xai"


# ---------------------------------------------------------------------------
# Azure OpenAI (deployment-based URLs + api-key header)
# ---------------------------------------------------------------------------


class AzureOpenAIProvider(OpenAICompatibleProvider):
    name = "azure_openai"

    @staticmethod
    def _endpoint_from(config: Any) -> str | None:
        return (
            getattr(config, "azure_endpoint", None)
            or getattr(config, "base_url", None)
            or os.environ.get("AZURE_OPENAI_ENDPOINT")
        )

    def _resolve_base_url(self, config: Any) -> str:
        endpoint = self._endpoint_from(config)
        if not endpoint:
            raise ProviderConfigurationError(
                "Azure OpenAI requires azure_endpoint (or ANYEXTRATOR_AZURE_ENDPOINT "
                "or base_url)."
            )
        return str(endpoint).rstrip("/")

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._deployment = str(
            getattr(config, "azure_deployment", None)
            or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
            or self.model
        )
        self._api_version = str(
            getattr(config, "api_version", None)
            or os.environ.get("AZURE_OPENAI_API_VERSION")
            or "2024-10-21"
        )

    def _auth_headers(self) -> dict[str, str]:
        return {"api-key": self._api_key} if self._api_key else {}

    def _chat_url(self) -> str:
        return (
            f"{self.base_url}/openai/deployments/{quote(self._deployment, safe='')}"
            f"/chat/completions?api-version={quote(self._api_version, safe='')}"
        )

    def _models_url(self) -> str:
        return f"{self.base_url}/openai/models?api-version={quote(self._api_version, safe='')}"


OPENAI_COMPAT_PROVIDERS: dict[str, type[OpenAICompatibleProvider]] = {
    "openai_compatible": OpenAICompatibleProvider,
    "lmstudio": LMStudioProvider,
    "vllm": VllmProvider,
    "localai": LocalAIProvider,
    "openai": OpenAIProvider,
    "azure_openai": AzureOpenAIProvider,
    "mistral": MistralProvider,
    "groq": GroqProvider,
    "deepseek": DeepSeekProvider,
    "openrouter": OpenRouterProvider,
    "together": TogetherProvider,
    "xai": XaiProvider,
}
