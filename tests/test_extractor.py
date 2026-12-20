"""Tests for deterministic regex extractors."""

import pytest

from anyextrator.core.extractor import ExtractorRegistry, build_extractor_registry


def test_email_extraction():
    text = "Contact alice@example.com or bob.smith+tag@company.co.uk."
    registry = ExtractorRegistry()
    emails = registry.extract("email", text)
    assert emails == ["alice@example.com", "bob.smith+tag@company.co.uk"]


def test_email_deduplication():
    text = "Repeat repeat@example.com and repeat@example.com"
    registry = ExtractorRegistry()
    assert registry.extract("email", text) == ["repeat@example.com"]


def test_phone_extraction():
    text = "Call 555-123-4567 or (555) 987 6543."
    registry = ExtractorRegistry()
    phones = registry.extract("phone", text)
    assert "5551234567" in phones
    assert "5559876543" in phones


def test_international_phone_extraction():
    registry = ExtractorRegistry()
    phones = registry.extract("phone", "Reach me at +44 7911 123456 anytime")
    assert "+447911123456" in phones


def test_url_extraction():
    text = "Visit https://example.com/path?x=1 or http://test.org."
    registry = ExtractorRegistry()
    urls = registry.extract("url", text)
    assert "https://example.com/path?x=1" in urls
    assert "http://test.org" in urls


def test_ssn_extraction():
    registry = ExtractorRegistry()
    assert registry.extract("ssn", "SSN: 123-45-6789") == ["123-45-6789"]
    # Invalid areas/groups rejected.
    assert registry.extract("ssn", "SSN: 000-45-6789") == []
    assert registry.extract("ssn", "SSN: 123-00-6789") == []


def test_credit_card_luhn_validated():
    registry = ExtractorRegistry()
    # 4111 1111 1111 1111 passes Luhn.
    assert registry.extract("credit_card", "Card: 4111 1111 1111 1111") == ["4111111111111111"]
    # Fails Luhn.
    assert registry.extract("credit_card", "Card: 4111 1111 1111 1112") == []


def test_ipv4_extraction():
    registry = ExtractorRegistry()
    ips = registry.extract("ipv4", "Hosts 192.168.1.1 and 10.0.0.255, bad 999.1.1.1")
    assert "192.168.1.1" in ips
    assert "10.0.0.255" in ips
    assert "999.1.1.1" not in ips


def test_iban_mod97_validated():
    registry = ExtractorRegistry()
    ibans = registry.extract("iban", "IBAN GB29 NWBK 6016 1331 9268 19")
    assert "GB29NWBK60161331926819" in ibans
    # Corrupted check digits fail mod-97.
    assert registry.extract("iban", "IBAN GB99 NWBK 6016 1331 9268 19") == []


def test_date_extraction():
    registry = ExtractorRegistry()
    dates = registry.extract("date", "DOB 03/14/1990, signed 2024-01-05, born January 2, 1985")
    assert "03/14/1990" in dates
    assert "2024-01-05" in dates
    assert "January 2, 1985" in dates


def test_zip_code_extraction():
    registry = ExtractorRegistry()
    zips = registry.extract("zip_code", "Seattle, WA 98101-1234")
    assert "98101-1234" in zips


def test_custom_regex():
    registry = build_extractor_registry({"case": r"Case\s+#\d+"})
    matches = registry.extract("case", "Case #123 and Case #456")
    assert matches == ["Case #123", "Case #456"]


def test_unknown_extractor_raises():
    registry = ExtractorRegistry()
    with pytest.raises(ValueError):
        registry.extract("does_not_exist", "text")


def test_extract_many_tolerates_ai_only_fields():
    registry = ExtractorRegistry()
    results = registry.extract_many(["email", "full_name"], "Mail me at a@b.com")
    assert results["email"] == ["a@b.com"]
    assert results["full_name"] == []
