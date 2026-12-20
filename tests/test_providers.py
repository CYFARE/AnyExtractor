"""Tests for provider catalog, configuration and API adapters (offline)."""

from __future__ import annotations

import base64

import pytest

from anyextrator.config import Config
from anyextrator.providers.anthropic import AnthropicProvider
from anyextrator.providers.base import request_options
from anyextrator.providers.catalog import (
    PROVIDER_SPECS,
    get_provider_spec,
    normalize_provider,
)
from anyextrator.providers.gemini import GeminiProvider
from anyextrator.providers.llama_cpp import LlamaCppProvider
from anyextrator.providers.ollama import OllamaProvider
from anyextrator.providers.openai_compat import AzureOpenAIProvider, OpenAIProvider
from anyextrator.providers.registry import get_provider, list_available_providers
from anyextrator.utils.errors import ProviderCapabilityError, ProviderConfigurationError


def _clear_keys(monkeypatch):
    for name in (
        "OPENAI_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANYEXTRATOR_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_catalog_normalizes_aliases():
    assert normalize_provider("claude") == "anthropic"
    assert normalize_provider("llama-cpp") == "llama_cpp"
    assert normalize_provider("google") == "gemini"
    assert normalize_provider("azure") == "azure_openai"
    assert get_provider_spec("lm-studio").name == "lmstudio"


def test_config_accepts_all_catalog_providers():
    for name in PROVIDER_SPECS:
        cfg = Config(provider=name)
        assert cfg.provider == name
        assert cfg.model == PROVIDER_SPECS[name].default_model


def test_registry_lists_all_providers():
    available = list_available_providers()
    assert "ollama" in available
    assert "llama_cpp" in available
    assert "openai" in available
    assert "anthropic" in available
    assert "gemini" in available
    assert "tesseract" in available


def test_cloud_provider_requires_api_key(monkeypatch):
    _clear_keys(monkeypatch)
    with pytest.raises(ProviderConfigurationError):
        get_provider(Config(provider="openai"))


def test_openai_provider_headers_and_url():
    cfg = Config(provider="openai", api_key="sk-test", model="gpt-test")
    provider = OpenAIProvider(cfg)
    assert provider.base_url == "https://api.openai.com/v1"
    assert provider._chat_url().endswith("/chat/completions")
    headers = provider._headers()
    assert headers["Authorization"] == "Bearer sk-test"
    assert provider.model == "gpt-test"


def test_azure_provider_url_and_headers():
    cfg = Config(
        provider="azure_openai",
        api_key="az-key",
        azure_endpoint="https://example.openai.azure.com",
        azure_deployment="my-dep",
        api_version="2024-06-01",
    )
    provider = AzureOpenAIProvider(cfg)
    url = provider._chat_url()
    assert "/openai/deployments/my-dep/chat/completions" in url
    assert "api-version=2024-06-01" in url
    assert provider._headers()["api-key"] == "az-key"


def test_azure_requires_endpoint(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k")
    with pytest.raises(ProviderConfigurationError):
        AzureOpenAIProvider(Config(provider="azure_openai"))


def test_gemini_provider_headers():
    cfg = Config(provider="gemini", api_key="gem-key")
    provider = GeminiProvider(cfg)
    assert provider._headers()["x-goog-api-key"] == "gem-key"
    assert provider.base_url.endswith("/v1beta")


def test_llama_cpp_base_url_normalization():
    cfg = Config(provider="llama_cpp", llama_cpp_url="http://127.0.0.1:9000")
    provider = LlamaCppProvider(cfg)
    assert provider.base_url == "http://127.0.0.1:9000/v1"
    assert provider._chat_url() == "http://127.0.0.1:9000/v1/chat/completions"


def test_ollama_chat_payload(monkeypatch):
    calls = {}

    def fake_request_json(method, url, **kwargs):
        calls.update({"method": method, "url": url, "kwargs": kwargs})
        return {"message": {"content": "extracted text"}}

    monkeypatch.setattr("anyextrator.utils.http.request_json", fake_request_json)
    cfg = Config(provider="ollama", model="qwen3:8b")
    provider = OllamaProvider(cfg)
    text = provider.ocr_image(b"\x89PNG\r\n\x1a\nfake", 0, "doc.pdf")
    assert text == "extracted text"
    assert calls["url"].endswith("/api/chat")
    body = calls["kwargs"]["json_body"]
    assert body["model"] == "qwen3:8b"
    assert body["stream"] is False
    images = body["messages"][0]["images"]
    assert images == [base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()]


def test_openai_compat_chat_payload_and_vision(monkeypatch):
    calls = []

    def fake_request_json(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return {"choices": [{"message": {"content": "hello"}}]}

    monkeypatch.setattr("anyextrator.utils.http.request_json", fake_request_json)
    cfg = Config(provider="openai_compatible", base_url="http://localhost:9999/v1")
    provider = get_provider(cfg)
    out = provider.ocr_image(b"\x89PNG\r\n\x1a\nimage", 0, "scan.png")
    assert out == "hello"
    method, url, kwargs = calls[-1]
    assert method == "POST"
    assert url == "http://localhost:9999/v1/chat/completions"
    content = kwargs["json_body"]["messages"][0]["content"]
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_anthropic_response_and_payload(monkeypatch):
    calls = []

    def fake_request_json(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return {"content": [{"type": "text", "text": "claude output"}]}

    monkeypatch.setattr("anyextrator.utils.http.request_json", fake_request_json)
    provider = AnthropicProvider(Config(provider="anthropic", api_key="a-key"))
    text = provider.extract_pii("hello text", ["email"])
    assert text == {"email": []}
    method, url, kwargs = calls[-1]
    assert url.endswith("/v1/messages")
    assert kwargs["headers"]["x-api-key"] == "a-key"
    assert kwargs["json_body"]["model"] == provider.model


def test_gemini_response_and_payload(monkeypatch):
    calls = []

    def fake_request_json(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return {"candidates": [{"content": {"parts": [{"text": "gemini output"}]}}]}

    monkeypatch.setattr("anyextrator.utils.http.request_json", fake_request_json)
    provider = GeminiProvider(Config(provider="gemini", api_key="g-key", model="gemini-test"))
    result = provider.extract_pii("text", ["email"])
    assert result == {"email": []}
    method, url, kwargs = calls[-1]
    assert url.endswith("/models/gemini-test:generateContent")
    assert kwargs["json_body"]["contents"][0]["parts"][0]["text"]


def test_openai_text_only_override_blocks_vision():
    cfg = Config(provider="openai", api_key="k", provider_vision=False)
    provider = OpenAIProvider(cfg)
    with pytest.raises(ProviderCapabilityError):
        provider.ocr_image(b"img", 0, "x.png")


def test_request_options_reads_config():
    cfg = Config(retries=5, retry_delay_seconds=1.5, retry_backoff_factor=3.0, request_timeout_seconds=42.0)
    opts = request_options(cfg)
    assert opts == {"retries": 5, "retry_delay": 1.5, "backoff_factor": 3.0, "timeout": 42.0}
