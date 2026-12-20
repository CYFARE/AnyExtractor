"""Tests for AI PII prompt/response handling and text chunking."""

from anyextrator.core.extractor import ALL_PII_FIELDS, expand_extractors
from anyextrator.core.pipeline import chunk_text, merge_extractions
from anyextrator.providers.base import (
    build_entity_prompt,
    build_pii_prompt,
    flatten_entities,
    merge_entities,
    parse_entity_response,
    parse_pii_response,
)


def test_build_pii_prompt_lists_fields():
    prompt = build_pii_prompt(["full_name", "email"], "some text")
    assert '"full_name"' in prompt
    assert '"email"' in prompt
    assert "some text" in prompt


def test_parse_pii_response_clean_json():
    content = '{"full_name": ["Jane Doe"], "email": ["jane@example.com"]}'
    result = parse_pii_response(content, ["full_name", "email"])
    assert result == {"full_name": ["Jane Doe"], "email": ["jane@example.com"]}


def test_parse_pii_response_with_noise():
    content = 'Sure! Here you go:\n```json\n{"email": ["a@b.com"]}\n```\nHope that helps.'
    result = parse_pii_response(content, ["email", "phone"])
    assert result["email"] == ["a@b.com"]
    assert result["phone"] == []


def test_parse_pii_response_scalar_and_dedup():
    content = '{"email": "a@b.com", "full_name": ["Jane Doe", "Jane Doe", 42]}'
    result = parse_pii_response(content, ["email", "full_name"])
    assert result["email"] == ["a@b.com"]
    assert result["full_name"] == ["Jane Doe"]


def test_parse_pii_response_garbage():
    assert parse_pii_response("no json here", ["email"]) == {"email": []}
    assert parse_pii_response("", ["email"]) == {"email": []}


def test_chunk_text_short():
    assert chunk_text("short text", 6000) == ["short text"]


def test_chunk_text_splits_and_covers():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(500))
    chunks = chunk_text(text, max_chars=2000, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 2000 for c in chunks)
    # No content lost: ordered overlap coverage.
    assert chunks[0][:20] == text[:20]
    assert chunks[-1].rstrip().endswith(text.rstrip()[-10:])


def test_merge_extractions_dedups():
    base = {"email": ["a@b.com"], "phone": []}
    extra = {"email": ["a@b.com", "c@d.com"], "full_name": ["Jane Doe"]}
    merged = merge_extractions(base, extra)
    assert merged["email"] == ["a@b.com", "c@d.com"]
    assert merged["full_name"] == ["Jane Doe"]
    assert merged["phone"] == []


def test_expand_extractors_all():
    expanded = expand_extractors(["all"])
    assert expanded == ALL_PII_FIELDS
    assert "full_name" in expanded and "crypto_wallet" in expanded
    assert expand_extractors(["email"]) == ["email"]


def test_build_entity_prompt_lists_fields():
    prompt = build_entity_prompt(["full_name", "employer"], "doc text here")
    assert '"full_name"' in prompt
    assert '"employer"' in prompt
    assert '{"entities":' in prompt
    assert "doc text here" in prompt


def test_parse_entity_response_clean():
    content = (
        '{"entities": ['
        '{"full_name": "Jane Doe", "email": ["jane@x.com", "jd@x.com"], "age": "34"},'
        '{"full_name": "John Smith", "employer": "Acme"}'
        "]}"
    )
    entities = parse_entity_response(content, ["full_name", "email", "age", "employer"])
    assert len(entities) == 2
    assert entities[0]["full_name"] == "Jane Doe"
    assert entities[0]["email"] == ["jane@x.com", "jd@x.com"]
    assert entities[1]["employer"] == "Acme"


def test_parse_entity_response_bare_list_and_noise():
    content = 'Here are the people:\n```json\n[{"name": "Bob", "ssn": "123-45-6789"}]\n```'
    entities = parse_entity_response(content, ["full_name", "ssn"])
    assert entities == [{"full_name": "Bob", "ssn": "123-45-6789"}]


def test_parse_entity_response_filters_unknown_fields():
    content = '{"entities": [{"full_name": "Bob", "hobby": "skiing", "phone": ""}]}'
    entities = parse_entity_response(content, ["full_name", "phone"])
    assert entities == [{"full_name": "Bob"}]


def test_parse_entity_response_garbage():
    assert parse_entity_response("nothing here", ["email"]) == []
    assert parse_entity_response("", ["email"]) == []


def test_merge_entities_same_person():
    a = [{"full_name": "Jane Doe", "email": "jane@x.com"}]
    b = [{"full_name": "jane  doe", "email": ["jd@x.com"], "employer": "Acme"}]
    merged = merge_entities([a, b])
    assert len(merged) == 1
    jane = merged[0]
    assert set(jane["email"]) == {"jane@x.com", "jd@x.com"}
    assert jane["employer"] == "Acme"


def test_merge_entities_distinct_persons():
    merged = merge_entities([[{"full_name": "A B"}], [{"full_name": "C D"}]])
    assert len(merged) == 2


def test_flatten_entities():
    entities = [
        {"full_name": "Jane Doe", "email": ["jane@x.com", "jd@x.com"]},
        {"full_name": "John Smith", "email": "jane@x.com"},
    ]
    flat = flatten_entities(entities)
    assert flat["full_name"] == ["Jane Doe", "John Smith"]
    assert flat["email"] == ["jane@x.com", "jd@x.com"]
