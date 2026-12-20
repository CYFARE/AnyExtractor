"""Deterministic regex PII extractors and the canonical PII field schema."""

from __future__ import annotations

import logging
import re
from typing import Callable

logger = logging.getLogger(__name__)

# RFC-ish email regex. Avoids trailing punctuation and allows common characters.
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+'\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

# Phone regex: international E.164-ish, US formats, and common grouped formats.
PHONE_REGEX = re.compile(
    r"(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{2,4}\)[-.\s]?)?\d{3,4}[-.\s]?\d{3,4}(?:[-.\s]?\d{1,4})?"
)

# URL regex: simple http/https/ftp capture.
URL_REGEX = re.compile(
    r"https?://(?:[-\w.])+(?:[:\d]+)?(?:/(?:[\w/_.~%-]*)?(?:\?(?:[\w&=%.\-]*))?)?"
)

# US Social Security Number: 3-2-4 digits with separators.
SSN_REGEX = re.compile(r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b")

# Credit/debit card numbers: 13-19 digits, optionally grouped by spaces/dashes.
CREDIT_CARD_REGEX = re.compile(r"(?<![\d-])(?:\d[ -]*){13,19}(?![\d-])")

# IPv4 address.
IPV4_REGEX = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

# IPv6 address (common full and compressed forms).
IPV6_REGEX = re.compile(r"\b(?:[0-9A-Fa-f]{1,4}:){2,7}[0-9A-Fa-f]{0,4}\b")

# MAC address: colon or hyphen separated.
MAC_ADDRESS_REGEX = re.compile(
    r"\b[0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5}\b|\b[0-9A-Fa-f]{2}(?:-[0-9A-Fa-f]{2}){5}\b"
)

# IBAN: 2-letter country, 2 check digits, up to 30 alphanumerics.
IBAN_REGEX = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){1,7}(?:[ ]?[A-Z0-9]{1,3})?\b")

# Dates in the most common numeric / textual formats (candidate DOBs etc.).
DATE_REGEX = re.compile(
    r"\b(?:\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}[/.-]\d{1,2}[/.-]\d{1,2}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|"
    r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4})\b",
    re.IGNORECASE,
)

# US ZIP / ZIP+4.
ZIP_CODE_REGEX = re.compile(r"\b\d{5}(?:-\d{4})?\b")

# US passport (9 digits) — generic, best used with AI confirmation.
PASSPORT_REGEX = re.compile(r"\b[A-Z0-9]{6,9}\b(?=.*(?:passport))", re.IGNORECASE)

# Standard UUIDs (device IDs, record identifiers, ...).
UUID_REGEX = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-"
    r"[0-9a-fA-F]{12}\b"
)

# Cryptocurrency wallet addresses: Bitcoin (bech32 / legacy) and Ethereum.
CRYPTO_WALLET_REGEX = re.compile(
    r"\b(?:bc1[a-z0-9]{25,59}|[13][a-km-zA-HJ-NP-Z1-9]{25,34}|0x[a-fA-F0-9]{40})\b"
)


def _clean_email(match: str) -> str | None:
    """Strip common trailing punctuation from emails."""
    email = match.rstrip(".,;:!?'")
    if ".." in email or email.count("@") != 1:
        return None
    local, domain = email.rsplit("@", 1)
    if not local or not domain:
        return None
    if "." not in domain:
        return None
    tld = domain.rsplit(".", 1)[-1]
    if len(tld) < 2:
        return None
    return email.lower()


def _clean_phone(match: str) -> str | None:
    digits = re.sub(r"\D", "", match)
    if len(digits) == 10:
        return digits
    if len(digits) == 11 and digits.startswith("1"):
        return digits[1:]
    if 8 <= len(digits) <= 15 and match.strip().startswith("+"):
        return "+" + digits
    return None


def _clean_url(match: str) -> str | None:
    url = match.rstrip(".,;:!?'")
    if len(url) < 4:
        return None
    return url


def _clean_ssn(match: str) -> str | None:
    digits = re.sub(r"\D", "", match)
    if len(digits) != 9:
        return None
    area, group, serial = digits[:3], digits[3:5], digits[5:]
    if area in ("000", "666") or area.startswith("9"):
        return None
    if group == "00" or serial == "0000":
        return None
    return f"{area}-{group}-{serial}"


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _clean_credit_card(match: str) -> str | None:
    digits = re.sub(r"\D", "", match)
    if not 13 <= len(digits) <= 19:
        return None
    if len(set(digits)) == 1:
        return None
    if not _luhn_ok(digits):
        return None
    return digits


def _clean_ipv4(match: str) -> str | None:
    parts = match.split(".")
    if len(parts) != 4:
        return None
    try:
        if any(not 0 <= int(p) <= 255 for p in parts):
            return None
    except ValueError:
        return None
    return match


def _clean_ipv6(match: str) -> str | None:
    if match.count(":") < 2:
        return None
    if not re.fullmatch(r"[0-9A-Fa-f:]+", match):
        return None
    return match.lower()


def _clean_iban(match: str) -> str | None:
    iban = re.sub(r"\s", "", match).upper()
    if not 15 <= len(iban) <= 34:
        return None
    rearranged = iban[4:] + iban[:4]
    try:
        numeric = "".join(str(int(c, 36)) for c in rearranged)
    except ValueError:
        return None
    remainder = 0
    for ch in numeric:
        remainder = (remainder * 10 + int(ch)) % 97
    if remainder != 1:
        return None
    return iban


class ExtractorRegistry:
    """Registry of named deterministic extractors."""

    def __init__(self) -> None:
        self._extractors: dict[str, Callable[[str], list[str]]] = {
            "email": self.extract_emails,
            "phone": self.extract_phones,
            "url": self.extract_urls,
            "ssn": self.extract_ssns,
            "credit_card": self.extract_credit_cards,
            "ipv4": self.extract_ipv4,
            "ipv6": self.extract_ipv6,
            "mac_address": self.extract_mac_addresses,
            "iban": self.extract_ibans,
            "date": self.extract_dates,
            "zip_code": self.extract_zip_codes,
            "uuid": self.extract_uuids,
            "crypto_wallet": self.extract_crypto_wallets,
        }
        # Aliases so AI field names also work with the pure-regex strategy.
        self._extractors["ip_address"] = self.extract_ipv4
        self._extractors["date_of_birth"] = self.extract_dates
        self._custom: dict[str, re.Pattern] = {}

    def available_extractors(self) -> list[str]:
        """Return all registered extractor names (built-in + custom, no aliases)."""
        return sorted({*self._extractors, *self._custom} - {"ip_address", "date_of_birth"})

    def register_custom(self, name: str, pattern: str) -> None:
        """Register a custom named regex extractor."""
        try:
            self._custom[name] = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid regex for extractor '{name}': {exc}") from exc

    def extract(self, name: str, text: str) -> list[str]:
        """Run extractor by name and return deduplicated matches in order."""
        if name in self._custom:
            return self._run_regex(self._custom[name], text, lambda m: m.group(0))
        if name in self._extractors:
            return self._extractors[name](text)
        raise ValueError(f"Unknown extractor '{name}'")

    def extract_many(self, names: list[str], text: str) -> dict[str, list[str]]:
        """Run multiple extractors and return a mapping name -> matches."""
        results: dict[str, list[str]] = {}
        for name in names:
            try:
                results[name] = self.extract(name, text)
            except ValueError:
                # Unknown to regex registry (e.g. AI-only fields like full_name).
                results[name] = []
        return results

    @staticmethod
    def _run_regex(
        pattern: re.Pattern,
        text: str,
        cleaner: Callable[[re.Match], str | None],
    ) -> list[str]:
        seen: set[str] = set()
        results: list[str] = []
        for match in pattern.finditer(text):
            cleaned = cleaner(match)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                results.append(cleaned)
        return results

    @classmethod
    def extract_emails(cls, text: str) -> list[str]:
        return cls._run_regex(EMAIL_REGEX, text, lambda m: _clean_email(m.group(0)))

    @classmethod
    def extract_phones(cls, text: str) -> list[str]:
        return cls._run_regex(PHONE_REGEX, text, lambda m: _clean_phone(m.group(0)))

    @classmethod
    def extract_urls(cls, text: str) -> list[str]:
        return cls._run_regex(URL_REGEX, text, lambda m: _clean_url(m.group(0)))

    @classmethod
    def extract_ssns(cls, text: str) -> list[str]:
        return cls._run_regex(SSN_REGEX, text, lambda m: _clean_ssn(m.group(0)))

    @classmethod
    def extract_credit_cards(cls, text: str) -> list[str]:
        return cls._run_regex(CREDIT_CARD_REGEX, text, lambda m: _clean_credit_card(m.group(0)))

    @classmethod
    def extract_ipv4(cls, text: str) -> list[str]:
        return cls._run_regex(IPV4_REGEX, text, lambda m: _clean_ipv4(m.group(0)))

    @classmethod
    def extract_ipv6(cls, text: str) -> list[str]:
        return cls._run_regex(IPV6_REGEX, text, lambda m: _clean_ipv6(m.group(0)))

    @classmethod
    def extract_mac_addresses(cls, text: str) -> list[str]:
        return cls._run_regex(MAC_ADDRESS_REGEX, text, lambda m: m.group(0).lower())

    @classmethod
    def extract_ibans(cls, text: str) -> list[str]:
        return cls._run_regex(IBAN_REGEX, text, lambda m: _clean_iban(m.group(0)))

    @classmethod
    def extract_dates(cls, text: str) -> list[str]:
        return cls._run_regex(DATE_REGEX, text, lambda m: m.group(0).strip())

    @classmethod
    def extract_zip_codes(cls, text: str) -> list[str]:
        return cls._run_regex(ZIP_CODE_REGEX, text, lambda m: m.group(0))

    @classmethod
    def extract_uuids(cls, text: str) -> list[str]:
        return cls._run_regex(UUID_REGEX, text, lambda m: m.group(0).lower())

    @classmethod
    def extract_crypto_wallets(cls, text: str) -> list[str]:
        return cls._run_regex(CRYPTO_WALLET_REGEX, text, lambda m: m.group(0))


#: Built-in regex extractor names (for CLI help / validation).
BUILTIN_EXTRACTORS = sorted(ExtractorRegistry().available_extractors())

#: Fields that require an AI model (no reliable regex exists).
AI_ONLY_FIELDS = [
    "full_name", "address", "organization", "nationality", "government_id",
]

#: Human descriptions used when prompting AI models for PII extraction.
#: Grouped by intelligence category — the canonical AnyExtrator PII schema.
AI_FIELD_DESCRIPTIONS = {
    # --- Identity ---
    "full_name": "Full person names (first + last), exactly as written",
    "first_name": "Given / first names",
    "last_name": "Family / last names / surnames",
    "middle_name": "Middle names or initials",
    "alias": "Aliases, nicknames, maiden names, also-known-as (AKA) names",
    "gender": "Gender or sex as stated",
    "date_of_birth": "Dates of birth (normalize to YYYY-MM-DD when possible)",
    "place_of_birth": "Places of birth (city, region, country)",
    "age": "Ages in years",
    "nationality": "Nationalities or citizenships",
    "ethnicity": "Ethnicity or race, only if explicitly stated",
    "marital_status": "Marital status (single, married, divorced, ...)",
    # --- Contact ---
    "email": "Email addresses (including obfuscated forms like 'name [at] x.com')",
    "phone": "Phone / mobile / landline / fax numbers including country code when present",
    "address": "Full physical postal / street addresses",
    "city": "Cities of residence or mentioned locations",
    "state": "States, provinces, or regions",
    "country": "Countries",
    "postal_code": "Postal / ZIP codes",
    # --- Digital footprint ---
    "username": "Usernames, handles, login names, screen names",
    "social_media": "Social media profiles/handles (Twitter/X, Instagram, LinkedIn, Facebook, ...)",
    "url": "URLs, personal websites, blogs",
    "ip_address": "IP addresses (v4 or v6)",
    "mac_address": "MAC addresses",
    "device_id": "Device identifiers (IMEI, serial numbers)",
    "crypto_wallet": "Cryptocurrency wallet addresses (BTC, ETH, ...)",
    # --- Government / legal identifiers ---
    "ssn": "US Social Security Numbers",
    "passport": "Passport numbers with issuing country if stated",
    "drivers_license": "Driver's license numbers and issuing state/country",
    "government_id": "Government-issued ID numbers (national ID, voter ID, tax ID)",
    "tax_id": "Tax identification numbers (TIN, EIN, VAT numbers)",
    "case_number": "Court / legal / police case or file numbers",
    # --- Financial ---
    "credit_card": "Credit / debit card numbers",
    "iban": "IBAN bank account numbers",
    "bank_account": "Bank account and routing/sort-code numbers",
    "salary": "Salary, wages, income amounts",
    # --- Professional ---
    "employer": "Current or past employers",
    "job_title": "Job titles, roles, occupations",
    "organization": "Company / organization names the person is affiliated with",
    "education": "Schools, universities, degrees, certifications",
    "professional_license": "Professional licenses or membership numbers (bar, medical board, ...)",
    # --- Personal life ---
    "family_member": "Family members and relationships (spouse, children, parents, siblings)",
    "emergency_contact": "Emergency contact names and details",
    "medical_record": "Medical record numbers, patient IDs, health insurance IDs",
    "medical_condition": "Medical conditions, diagnoses, medications (highly sensitive)",
    "vehicle_plate": "Vehicle license plate numbers",
    "vehicle_id": "Vehicle identification numbers (VIN)",
}

#: Every AI-extractable field, in canonical schema order.
ALL_PII_FIELDS: list[str] = list(AI_FIELD_DESCRIPTIONS)


def expand_extractors(names: list[str]) -> list[str]:
    """Expand the special 'all' selector to every known PII field."""
    if any(n.strip().lower() == "all" for n in names):
        return list(ALL_PII_FIELDS)
    return names


def build_extractor_registry(custom_regex: dict[str, str]) -> ExtractorRegistry:
    """Build an extractor registry with built-ins plus custom patterns."""
    registry = ExtractorRegistry()
    for name, pattern in (custom_regex or {}).items():
        registry.register_custom(name, pattern)
    return registry
