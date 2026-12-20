"""Tests for additional deterministic extractors."""

from __future__ import annotations

from anyextrator.core.extractor import ExtractorRegistry


def test_uuid_extraction():
    registry = ExtractorRegistry()
    text = "device 123e4567-e89b-12d3-a456-426614174000 and bad 1234"
    assert registry.extract("uuid", text) == ["123e4567-e89b-12d3-a456-426614174000"]


def test_crypto_wallet_extraction():
    registry = ExtractorRegistry()
    eth = "0x52908400098527886E0F7030069857D2E4169EE7"
    btc = "bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq"
    results = registry.extract("crypto_wallet", f"{eth} {btc}")
    assert eth in results
    assert btc in results


def test_extract_many_includes_new_extractors():
    registry = ExtractorRegistry()
    results = registry.extract_many(
        ["uuid", "crypto_wallet", "email"],
        "id 123e4567-e89b-12d3-a456-426614174000 a@b.com",
    )
    assert results["uuid"]
    assert results["email"] == ["a@b.com"]
    assert results["crypto_wallet"] == []


def test_parse_pii_response_trailing_commas():
    from anyextrator.providers.base import parse_pii_response

    content = '{"email": ["a@b.com",], "phone": [],}'
    assert parse_pii_response(content, ["email", "phone"]) == {
        "email": ["a@b.com"],
        "phone": [],
    }
