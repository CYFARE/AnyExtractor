"""llama.cpp server provider (OpenAI-compatible + /health endpoint)."""

from __future__ import annotations

import logging
from typing import Any

from anyextrator.providers.base import request_options
from anyextrator.providers.openai_compat import OpenAICompatibleProvider
from anyextrator.utils import http as http_util
from anyextrator.utils.errors import HTTPStatusError

logger = logging.getLogger(__name__)


class LlamaCppProvider(OpenAICompatibleProvider):
    """Talk to a llama.cpp ``llama-server`` instance."""

    name = "llama_cpp"

    def _resolve_base_url(self, config: Any) -> str:
        raw = (
            getattr(config, "base_url", None)
            or getattr(config, "llama_cpp_url", None)
            or "http://127.0.0.1:8080"
        )
        url = str(raw).rstrip("/")
        self._root_url = url
        if url.endswith("/v1/chat/completions"):
            return url[: -len("/chat/completions")]
        if url.endswith("/v1"):
            return url
        return f"{url}/v1"

    def health_check(self) -> bool:
        root = self.base_url[: -len("/v1")] if self.base_url.endswith("/v1") else self.base_url
        try:
            http_util.request_json(
                "GET",
                f"{root}/health",
                headers=self._headers(),
                **request_options(self.config, retries=0, timeout=10.0),
            )
            return True
        except HTTPStatusError as exc:
            if exc.status_code in (404, 405):
                return super().health_check()
            logger.error("llama.cpp health check failed: %s", exc)
            return False
        except Exception as exc:
            logger.error("llama.cpp health check failed at %s: %s", root, exc)
            return False
