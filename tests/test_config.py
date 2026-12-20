"""Tests for configuration loading and validation."""

import pydantic
import pytest

from anyextrator.config import Config


def test_default_config():
    cfg = Config()
    assert cfg.provider == "ollama"
    assert cfg.strategy == "ocr_regex"
    assert cfg.extractors == ["email", "phone"]
    assert cfg.recursive is True
    assert cfg.include_archives is True
    assert cfg.ai_chunk_chars == 6000


def test_model_default_per_provider():
    cfg = Config(provider="got_ocr20_native")
    assert cfg.model == "stepfun-ai/GOT-OCR2_0"

    cfg = Config(provider="llama_cpp")
    assert cfg.model == "ggml-org/GLM-OCR-GGUF"


def test_all_strategies_accepted():
    for strategy in ("ocr_regex", "hybrid", "vlm_regex", "regex", "ai", "ai_regex"):
        assert Config(strategy=strategy).strategy == strategy


def test_extractors_all_expands():
    from anyextrator.core.extractor import ALL_PII_FIELDS

    cfg = Config(extractors=["all"])
    assert cfg.extractors == ALL_PII_FIELDS
    assert len(cfg.extractors) > 30


def test_invalid_strategy_rejected():
    with pytest.raises(pydantic.ValidationError):
        Config(strategy="magic")


def test_invalid_provider_rejected():
    with pytest.raises(pydantic.ValidationError):
        Config(provider="not_a_real_provider")


def test_vlm_prompt_backward_compat():
    cfg = Config(vlm_prompt="Old prompt")
    assert cfg.prompt == "Old prompt"


def test_env_overrides_and_legacy_fallback(tmp_path, monkeypatch):
    from anyextrator.config import load_config

    monkeypatch.setenv("ANYEXTRATOR_PROVIDER", "llama-cpp")
    monkeypatch.setenv("ANYEXTRATOR_MAX_WORKERS", "7")
    monkeypatch.setenv("ANYEXTRATOR_EXTRACTORS", "email,phone")
    monkeypatch.setenv("ANYEXTRATOR_CACHE_ENABLED", "true")
    monkeypatch.setenv("ANYEXTRATOR_INCLUDE_PATTERNS", '["*.pdf"]')
    monkeypatch.setenv("DOCXTRACT_STRATEGY", "regex")
    cfg = load_config(tmp_path / "missing.json")
    assert cfg.provider == "llama_cpp"
    assert cfg.model == "ggml-org/GLM-OCR-GGUF"
    assert cfg.max_workers == 7
    assert cfg.extractors == ["email", "phone"]
    assert cfg.cache_enabled is True
    assert cfg.include_patterns == ["*.pdf"]
    assert cfg.strategy == "regex"


def test_env_override_invalid_bool_rejected(tmp_path, monkeypatch):
    from anyextrator.config import load_config

    monkeypatch.setenv("ANYEXTRATOR_CACHE_ENABLED", "not-a-bool")
    with pytest.raises(ValueError):
        load_config(tmp_path / "missing.json")
