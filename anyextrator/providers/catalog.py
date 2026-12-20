"""Catalog of supported OCR/LLM providers and their capabilities.

This module is intentionally dependency-free so configuration validation,
CLI help and documentation can inspect providers without importing heavy
provider SDKs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderSpec:
    """Static description of an OCR/LLM backend."""

    name: str
    label: str
    kind: str  # local_llm | local_ocr | cloud_llm | generic
    local: bool
    default_model: str
    default_base_url: str | None = None
    env_key: tuple[str, ...] = ()
    requires_api_key: bool = False
    vision: bool = True
    text_extraction: bool = True
    notes: str = ""


PROVIDER_SPECS: dict[str, ProviderSpec] = {
    # ------------------------------------------------------------------
    # Local AI / OCR platforms
    # ------------------------------------------------------------------
    "ollama": ProviderSpec(
        name="ollama",
        label="Ollama",
        kind="local_llm",
        local=True,
        default_model="llama3.2-vision",
        default_base_url="http://127.0.0.1:11434",
        notes="Native Ollama chat API; supports vision models and text extraction.",
    ),
    "llama_cpp": ProviderSpec(
        name="llama_cpp",
        label="llama.cpp server",
        kind="local_llm",
        local=True,
        default_model="ggml-org/GLM-OCR-GGUF",
        default_base_url="http://127.0.0.1:8080",
        notes="llama-server OpenAI-compatible API (/v1/chat/completions).",
    ),
    "lmstudio": ProviderSpec(
        name="lmstudio",
        label="LM Studio",
        kind="local_llm",
        local=True,
        default_model="local-model",
        default_base_url="http://127.0.0.1:1234/v1",
        notes="LM Studio local OpenAI-compatible server.",
    ),
    "vllm": ProviderSpec(
        name="vllm",
        label="vLLM",
        kind="local_llm",
        local=True,
        default_model="default",
        default_base_url="http://127.0.0.1:8000/v1",
        notes="High-throughput vLLM OpenAI-compatible server.",
    ),
    "localai": ProviderSpec(
        name="localai",
        label="LocalAI",
        kind="local_llm",
        local=True,
        default_model="gpt-4",
        default_base_url="http://127.0.0.1:8080/v1",
        notes="LocalAI OpenAI-compatible API.",
    ),
    "openai_compatible": ProviderSpec(
        name="openai_compatible",
        label="Generic OpenAI-compatible API",
        kind="generic",
        local=False,
        default_model="default",
        default_base_url=None,
        requires_api_key=False,
        notes="Any server exposing /v1/chat/completions; set base_url.",
    ),
    "tesseract": ProviderSpec(
        name="tesseract",
        label="Tesseract OCR",
        kind="local_ocr",
        local=True,
        default_model="tesseract",
        default_base_url=None,
        requires_api_key=False,
        vision=True,
        text_extraction=False,
        notes="Offline OCR via pytesseract or the tesseract CLI (no LLM needed).",
    ),
    "got_ocr20_native": ProviderSpec(
        name="got_ocr20_native",
        label="GOT-OCR 2.0 (native)",
        kind="local_ocr",
        local=True,
        default_model="stepfun-ai/GOT-OCR2_0",
        default_base_url=None,
        requires_api_key=False,
        vision=True,
        text_extraction=False,
        notes="Optional local Hugging Face inference (requirements-got.txt).",
    ),
    # ------------------------------------------------------------------
    # Cloud LLM platforms
    # ------------------------------------------------------------------
    "openai": ProviderSpec(
        name="openai",
        label="OpenAI",
        kind="cloud_llm",
        local=False,
        default_model="gpt-4o-mini",
        default_base_url="https://api.openai.com/v1",
        env_key=("OPENAI_API_KEY",),
        requires_api_key=True,
        notes="OpenAI Chat Completions API.",
    ),
    "azure_openai": ProviderSpec(
        name="azure_openai",
        label="Azure OpenAI",
        kind="cloud_llm",
        local=False,
        default_model="gpt-4o-mini",
        default_base_url=None,
        env_key=("AZURE_OPENAI_API_KEY", "OPENAI_API_KEY"),
        requires_api_key=True,
        notes="Requires azure_endpoint; azure_deployment defaults to the model.",
    ),
    "anthropic": ProviderSpec(
        name="anthropic",
        label="Anthropic Claude",
        kind="cloud_llm",
        local=False,
        default_model="claude-3-5-sonnet-latest",
        default_base_url="https://api.anthropic.com",
        env_key=("ANTHROPIC_API_KEY",),
        requires_api_key=True,
        notes="Anthropic Messages API.",
    ),
    "gemini": ProviderSpec(
        name="gemini",
        label="Google Gemini",
        kind="cloud_llm",
        local=False,
        default_model="gemini-2.5-flash",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        env_key=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        requires_api_key=True,
        notes="Google Generative Language API.",
    ),
    "mistral": ProviderSpec(
        name="mistral",
        label="Mistral AI",
        kind="cloud_llm",
        local=False,
        default_model="mistral-small-latest",
        default_base_url="https://api.mistral.ai/v1",
        env_key=("MISTRAL_API_KEY",),
        requires_api_key=True,
        notes="Mistral OpenAI-compatible API.",
    ),
    "groq": ProviderSpec(
        name="groq",
        label="Groq",
        kind="cloud_llm",
        local=False,
        default_model="llama-3.3-70b-versatile",
        default_base_url="https://api.groq.com/openai/v1",
        env_key=("GROQ_API_KEY",),
        requires_api_key=True,
        notes="Groq OpenAI-compatible inference.",
    ),
    "deepseek": ProviderSpec(
        name="deepseek",
        label="DeepSeek",
        kind="cloud_llm",
        local=False,
        default_model="deepseek-chat",
        default_base_url="https://api.deepseek.com/v1",
        env_key=("DEEPSEEK_API_KEY",),
        requires_api_key=True,
        notes="DeepSeek OpenAI-compatible API.",
    ),
    "openrouter": ProviderSpec(
        name="openrouter",
        label="OpenRouter",
        kind="cloud_llm",
        local=False,
        default_model="openai/gpt-4o-mini",
        default_base_url="https://openrouter.ai/api/v1",
        env_key=("OPENROUTER_API_KEY",),
        requires_api_key=True,
        notes="OpenRouter multi-model gateway (OpenAI-compatible).",
    ),
    "together": ProviderSpec(
        name="together",
        label="Together AI",
        kind="cloud_llm",
        local=False,
        default_model="meta-llama/Llama-3.3-70B-Instruct-Turbo",
        default_base_url="https://api.together.xyz/v1",
        env_key=("TOGETHER_API_KEY",),
        requires_api_key=True,
        notes="Together AI OpenAI-compatible inference.",
    ),
    "xai": ProviderSpec(
        name="xai",
        label="xAI Grok",
        kind="cloud_llm",
        local=False,
        default_model="grok-2-latest",
        default_base_url="https://api.x.ai/v1",
        env_key=("XAI_API_KEY",),
        requires_api_key=True,
        notes="xAI OpenAI-compatible API.",
    ),
}

#: Common spelling aliases accepted in config and CLI.
PROVIDER_ALIASES: dict[str, str] = {
    "llama-cpp": "llama_cpp",
    "llamacpp": "llama_cpp",
    "llama.cpp": "llama_cpp",
    "lm-studio": "lmstudio",
    "lm_studio": "lmstudio",
    "local-ai": "localai",
    "openai-compatible": "openai_compatible",
    "openai_api": "openai_compatible",
    "custom": "openai_compatible",
    "azure": "azure_openai",
    "claude": "anthropic",
    "google": "gemini",
    "google_gemini": "gemini",
    "x.ai": "xai",
    "grok": "xai",
    "tesseract_ocr": "tesseract",
    "got_ocr": "got_ocr20_native",
    "got_ocr2": "got_ocr20_native",
}


def normalize_provider(name: str) -> str:
    """Normalize a provider name/alias to its canonical catalog key."""
    cleaned = str(name or "").strip().lower()
    return PROVIDER_ALIASES.get(cleaned, cleaned)


def get_provider_spec(name: str) -> ProviderSpec:
    """Return the spec for a provider name/alias; raises KeyError if unknown."""
    key = normalize_provider(name)
    try:
        return PROVIDER_SPECS[key]
    except KeyError as exc:
        available = ", ".join(sorted(PROVIDER_SPECS))
        raise KeyError(f"Unknown provider '{name}'. Available: {available}") from exc


def default_model_for(name: str) -> str:
    """Return the default model name for a provider."""
    return get_provider_spec(name).default_model


def list_provider_names() -> list[str]:
    """Return canonical provider names in documentation order."""
    return list(PROVIDER_SPECS)


def is_known_provider(name: str) -> bool:
    return normalize_provider(name) in PROVIDER_SPECS
