"""Configuration management for AnyExtrator."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, get_origin

from pydantic import BaseModel, Field, field_validator, model_validator

from anyextrator.providers.catalog import (
    PROVIDER_SPECS,
    default_model_for,
    normalize_provider,
)

DEFAULT_CONFIG_FILE = "config.json"

VALID_STRATEGIES = {"auto", "ocr_regex", "hybrid", "vlm_regex", "regex", "ai", "ai_regex"}
VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


class Config(BaseModel):
    """Validated AnyExtrator configuration.

    Every field can be overridden with an ``ANYEXTRATOR_<FIELD>`` environment
    variable (legacy ``DOCXTRACT_<FIELD>`` names are still honoured).
    """

    # ------------------------------------------------------------------
    # Provider / model selection
    # ------------------------------------------------------------------
    provider: str = Field(
        default="ollama",
        description=(
            "OCR/LLM backend: ollama, llama_cpp, lmstudio, vllm, localai, "
            "openai_compatible, tesseract, got_ocr20_native, openai, "
            "azure_openai, anthropic, gemini, mistral, groq, deepseek, "
            "openrouter, together, xai"
        ),
    )
    model: str | None = Field(default=None, description="Model name, deployment, or HF repo id")
    base_url: str | None = Field(
        default=None,
        description="Override the provider API base URL (required for openai_compatible)",
    )
    api_key: str | None = Field(
        default=None,
        repr=False,
        description=(
            "API key for cloud providers. Prefer provider-specific environment "
            "variables (OPENAI_API_KEY, ANTHROPIC_API_KEY, ...)."
        ),
    )
    azure_endpoint: str | None = Field(
        default=None, description="Azure OpenAI endpoint (https://<resource>.openai.azure.com)"
    )
    azure_deployment: str | None = Field(
        default=None, description="Azure OpenAI deployment name (defaults to model)"
    )
    api_version: str | None = Field(
        default=None, description="API version override (e.g. Azure OpenAI api-version)"
    )
    extra_headers: dict[str, str] = Field(
        default_factory=dict, description="Additional HTTP headers for custom providers"
    )
    provider_vision: bool | None = Field(
        default=None,
        description="Override detected vision capability (useful for custom endpoints)",
    )
    request_timeout_seconds: float = Field(
        default=300.0, gt=0, description="HTTP timeout for provider requests"
    )
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=4096, ge=1, description="Max tokens for text LLM calls")
    vision_max_tokens: int = Field(
        default=8192, ge=1, description="Max tokens for vision/OCR LLM calls"
    )

    # ------------------------------------------------------------------
    # Extraction behaviour
    # ------------------------------------------------------------------
    strategy: str = Field(
        default="ocr_regex",
        description=(
            "Extraction strategy: auto, ocr_regex (OCR + regex), hybrid (native text "
            "first, OCR fallback), regex (native text only), ai (LLM PII extraction), "
            "ai_regex (LLM + regex)"
        ),
    )
    extractors: list[str] = Field(
        default_factory=lambda: ["email", "phone"], description="List of extractors to run"
    )
    custom_regex: dict[str, str] = Field(
        default_factory=dict, description="Name -> regex string map"
    )
    prompt: str = Field(
        default="Transcribe all text visible in this image. Output only the raw text, no explanations.",
        description="Prompt sent to the vision/OCR model along with the image",
    )
    vlm_prompt: str | None = Field(
        default=None, description="Deprecated alias for prompt; copied to prompt if set"
    )

    # ------------------------------------------------------------------
    # Provider endpoints
    # ------------------------------------------------------------------
    ollama_url: str = Field(default="http://127.0.0.1:11434", description="Ollama API base URL")
    llama_cpp_url: str = Field(
        default="http://127.0.0.1:8080", description="llama.cpp server base URL"
    )

    # ------------------------------------------------------------------
    # Input / discovery / scale limits
    # ------------------------------------------------------------------
    input_folder: str = Field(
        default="./documents", description="Folder (or single file) containing input documents"
    )
    recursive: bool = Field(
        default=True, description="Search the input folder recursively for documents"
    )
    include_archives: bool = Field(
        default=True, description="Decompress archives (zip/tar/gz/7z/rar) and process contents"
    )
    include_patterns: list[str] = Field(
        default_factory=list, description="Only process paths matching these glob patterns"
    )
    exclude_patterns: list[str] = Field(
        default_factory=list, description="Skip paths matching these glob patterns"
    )
    deduplicate_content: bool = Field(
        default=False, description="Skip files whose SHA-256 was already seen in this run"
    )
    max_file_size_mb: float = Field(
        default=512.0, gt=0, description="Skip files larger than this size"
    )
    max_pages_per_document: int = Field(
        default=0, ge=0, description="Maximum units/pages per document (0 = unlimited)"
    )
    max_chars_per_unit: int = Field(
        default=0, ge=0, description="Truncate extracted text per unit to this length (0 = unlimited)"
    )
    max_archive_depth: int = Field(default=3, ge=0, le=20, description="Maximum archive nesting")
    max_archive_members: int = Field(
        default=10000, ge=1, description="Maximum members extracted from one archive"
    )
    max_archive_bytes_mb: float = Field(
        default=2048.0, gt=0, description="Maximum total uncompressed bytes per archive"
    )
    max_image_dimension: int = Field(
        default=4096, ge=512, description="Downscale images larger than this before OCR"
    )

    # ------------------------------------------------------------------
    # Outputs / resume / cache
    # ------------------------------------------------------------------
    output_file: str = Field(
        default="output/extracted_data.json", description="Final JSON output path"
    )
    output_jsonl: str | None = Field(
        default=None, description="Optional cleaned NDJSON output path (streaming friendly)"
    )
    output_csv: str | None = Field(default=None, description="Optional flat CSV output path")
    output_txt: str | None = Field(
        default=None, description="Optional deduplicated text list output path"
    )
    output_db: str | None = Field(
        default=None,
        description="Optional SQLite dataset path (structured intelligence database)",
    )
    session_file: str = Field(default="anyextrator_session.log", description="Resume session log")
    temp_suffix: str = Field(default=".jsonl.tmp", description="Suffix for incremental temp file")
    cache_enabled: bool = Field(
        default=False, description="Cache successful document results by content hash"
    )
    cache_dir: str = Field(default=".anyextrator_cache", description="Directory for result cache")
    keep_temp: bool = Field(default=False, description="Keep the incremental JSONL temp file")

    # ------------------------------------------------------------------
    # OCR / rendering / AI chunking / retries / logging
    # ------------------------------------------------------------------
    page_dpi: int = Field(default=200, ge=72, le=600, description="DPI for page rendering")
    use_embedded_text: bool = Field(
        default=True, description="Try embedded text before OCR in hybrid mode"
    )
    include_ocr_text: bool = Field(default=False, description="Include raw OCR text in final JSON")
    max_workers: int = Field(default=2, ge=1, description="Max concurrent documents")
    max_in_flight: int = Field(
        default=0,
        ge=0,
        description="Max in-flight document jobs (0 = max_workers * 4)",
    )
    ai_chunk_chars: int = Field(
        default=6000, ge=500, description="Max characters per chunk sent to the AI extractor"
    )
    chunk_overlap: int = Field(default=200, ge=0, description="Overlap between AI chunks")
    max_chunks_per_document: int = Field(
        default=0, ge=0, description="Cap AI chunks per document (0 = unlimited)"
    )
    got_ocr_device: str = Field(
        default="auto", description="Device for native GOT-OCR 2.0: auto, cuda, cpu"
    )
    got_ocr_dtype: str = Field(
        default="auto", description="Torch dtype for native GOT-OCR 2.0: auto, fp16, bf16, fp32"
    )
    ocr_language: str = Field(default="eng", description="Tesseract OCR language(s), e.g. eng+deu")
    retries: int = Field(default=2, ge=0, description="Retries per page on transient failure")
    retry_delay_seconds: float = Field(default=3.0, ge=0)
    retry_backoff_factor: float = Field(default=2.0, ge=1)
    log_level: str = Field(default="INFO", description="Logging level")
    log_file: str | None = Field(default=None, description="Optional log file path")

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------
    @field_validator("strategy")
    @classmethod
    def _valid_strategy(cls, v: str) -> str:
        v = str(v).strip().lower()
        if v not in VALID_STRATEGIES:
            raise ValueError(f"strategy must be one of {sorted(VALID_STRATEGIES)}")
        return v

    @field_validator("provider")
    @classmethod
    def _valid_provider(cls, v: str) -> str:
        normalized = normalize_provider(v)
        if normalized not in PROVIDER_SPECS:
            raise ValueError(
                f"provider must be one of {sorted(PROVIDER_SPECS)} (got '{v}')"
            )
        return normalized

    @field_validator("log_level")
    @classmethod
    def _valid_log_level(cls, v: str) -> str:
        level = str(v).strip().upper()
        if level not in VALID_LOG_LEVELS:
            raise ValueError(f"log_level must be one of {sorted(VALID_LOG_LEVELS)}")
        return level

    @model_validator(mode="after")
    def _set_defaults(self) -> "Config":
        if not self.model:
            self.model = default_model_for(self.provider)
        if self.vlm_prompt:
            self.prompt = self.vlm_prompt
        if self.ai_chunk_chars <= 0:
            raise ValueError("ai_chunk_chars must be positive")
        if self.chunk_overlap >= self.ai_chunk_chars:
            raise ValueError("chunk_overlap must be smaller than ai_chunk_chars")
        from anyextrator.core.extractor import expand_extractors

        self.extractors = expand_extractors(self.extractors)
        return self

    def temp_output_file(self) -> str:
        """Return the temp JSONL file path based on the final output file."""
        return self.output_file + self.temp_suffix


# ----------------------------------------------------------------------
# Environment variable loading
# ----------------------------------------------------------------------


def _parse_env_value(field_name: str, annotation: Any, raw: str) -> Any:
    """Coerce an environment variable string to the field's expected type."""
    if annotation is bool:
        lowered = raw.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"Invalid boolean for {field_name}: {raw!r}")

    if annotation is int:
        return int(raw)

    if annotation is float:
        return float(raw)

    origin = get_origin(annotation)
    if origin is list:
        stripped = raw.strip()
        if stripped.startswith("["):
            return json.loads(stripped)
        return [item.strip() for item in stripped.split(",") if item.strip()]

    if origin is dict:
        return json.loads(raw)

    return raw


def _apply_env_overrides(data: dict[str, Any]) -> None:
    """Apply ANYEXTRATOR_* (and legacy DOCXTRACT_*) overrides to config data."""
    for field_name, field_info in Config.model_fields.items():
        env_name = f"ANYEXTRATOR_{field_name.upper()}"
        legacy_name = f"DOCXTRACT_{field_name.upper()}"
        raw = os.environ.get(env_name)
        if raw is None:
            raw = os.environ.get(legacy_name)
        if raw is None:
            continue
        try:
            data[field_name] = _parse_env_value(field_name, field_info.annotation, raw)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid value for {env_name}: {exc}") from exc


def load_config(path: str | Path | None = None) -> Config:
    """Load configuration from JSON file, env vars, and defaults.

    Precedence: explicit environment variables > config file > defaults.
    """
    env_path = (
        os.environ.get("ANYEXTRATOR_CONFIG")
        or os.environ.get("DOCXTRACT_CONFIG")
        or DEFAULT_CONFIG_FILE
    )
    config_path = Path(path or env_path)
    data: dict[str, Any] = {}
    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in configuration file {config_path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"Configuration file {config_path} must contain a JSON object")
        data = loaded

    _apply_env_overrides(data)
    return Config.model_validate(data)
