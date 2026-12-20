"""HTTP client utilities with retries, backoff, and secret-safe diagnostics.

Every LLM/OCR provider uses these helpers so retry semantics, timeouts and
error handling stay consistent across local and cloud platforms.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests

from anyextrator.utils.errors import (
    HTTPStatusError,
    ProviderResponseError,
    ProviderUnavailableError,
)

logger = logging.getLogger(__name__)

_THREAD_LOCAL = threading.local()

#: HTTP status codes that are generally safe to retry with backoff.
RETRYABLE_STATUSES: tuple[int, ...] = (408, 409, 425, 429, 500, 502, 503, 504)

_USER_AGENT = "AnyExtrator/1.0.0"


def _configured_user_agent() -> str:
    try:
        from anyextrator import __version__

        return f"AnyExtrator/{__version__}"
    except Exception:  # pragma: no cover - defensive
        return _USER_AGENT


def get_session() -> requests.Session:
    """Return a per-thread ``requests.Session`` (sessions are not thread-safe)."""
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": _configured_user_agent()})
        _THREAD_LOCAL.session = session
    return session


def reset_session() -> None:
    """Close and discard the current thread's HTTP session."""
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is not None:
        try:
            session.close()
        finally:
            _THREAD_LOCAL.session = None


def sanitize_url(url: str) -> str:
    """Remove query strings and userinfo so secrets never reach logs/errors."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        return urlunsplit((parts.scheme, host, parts.path, "", ""))
    except Exception:
        return "<invalid-url>"


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    try:
        seconds = float(value)
        return max(0.0, min(seconds, 120.0))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
        delta = when.timestamp() - time.time()
        return max(0.0, min(delta, 120.0))
    except Exception:
        return None


def _error_snippet(response: requests.Response, limit: int = 400) -> str:
    try:
        text = response.text or ""
    except Exception:
        text = ""
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit] + "…"
    return text


def request_json(
    method: str,
    url: str,
    *,
    json_body: Any = None,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    timeout: float = 120.0,
    retries: int = 2,
    retry_delay: float = 1.0,
    backoff_factor: float = 2.0,
    retry_statuses: tuple[int, ...] = RETRYABLE_STATUSES,
    session: requests.Session | None = None,
) -> Any:
    """Issue an HTTP request and return decoded JSON.

    Retries transient failures (timeouts, connection errors, 429/5xx) with
    exponential backoff and jitter. Error messages contain the sanitized URL
    only, never query parameters or headers.
    """
    client = session or get_session()
    safe_url = sanitize_url(url)
    attempts = max(0, int(retries)) + 1
    last_error: Exception | None = None

    for attempt in range(attempts):
        try:
            response = client.request(
                method.upper(),
                url,
                json=json_body,
                headers=headers,
                params=params,
                timeout=timeout,
            )
        except requests.Timeout:
            last_error = ProviderUnavailableError(
                f"Request to {safe_url} timed out after {timeout:g}s"
            )
            logger.warning("%s (attempt %s/%s)", last_error, attempt + 1, attempts)
        except requests.RequestException as exc:
            last_error = ProviderUnavailableError(
                f"Could not reach {safe_url}: {type(exc).__name__}"
            )
            logger.warning("%s (attempt %s/%s)", last_error, attempt + 1, attempts)
        else:
            status = response.status_code
            if 200 <= status < 300:
                if status == 204 or not response.content:
                    return None
                try:
                    return response.json()
                except ValueError as exc:
                    raise ProviderResponseError(
                        f"{safe_url} returned invalid JSON: {_error_snippet(response)}"
                    ) from exc

            snippet = _error_snippet(response)
            message = f"{safe_url} returned HTTP {status}"
            if snippet:
                message += f": {snippet}"

            if status in retry_statuses and attempt < attempts - 1:
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                if retry_after is not None:
                    delay = retry_after
                else:
                    base = max(0.0, retry_delay) * (backoff_factor ** attempt)
                    delay = base + random.uniform(0.0, min(1.0, base * 0.25))
                logger.warning(
                    "%s (attempt %s/%s) — retrying in %.1fs",
                    message,
                    attempt + 1,
                    attempts,
                    delay,
                )
                if delay:
                    time.sleep(delay)
                last_error = HTTPStatusError(message, status_code=status)
                continue

            raise HTTPStatusError(message, status_code=status)

        if attempt < attempts - 1:
            base = max(0.0, retry_delay) * (backoff_factor ** attempt)
            delay = base + random.uniform(0.0, min(1.0, base * 0.25))
            if delay:
                time.sleep(delay)

    if isinstance(last_error, ProviderUnavailableError):
        raise last_error
    raise ProviderUnavailableError(f"Request to {safe_url} failed") from last_error
