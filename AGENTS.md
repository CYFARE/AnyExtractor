# AGENTS.md — AnyExtrator

**AnyExtrator** (_Extract From Any Document Type_) is a universal, privacy-first
document intelligence and PII extraction platform. This file guides coding
agents working in this repository.

- **Version:** 1.0.0 (`anyextrator/__init__.py` is canonical; `pyproject.toml` mirrors it)
- **Python:** >= 3.10
- **License:** GPL-2.0-only
- **Package / CLI:** `anyextrator` / `anyextrator`

## Repository Layout

```text
anyextrator/
  __init__.py          version, title, tagline
  __main__.py          python -m anyextrator
  cli.py               argparse CLI, process orchestration, doctor, listing commands
  config.py            Pydantic Config, env override parsing, load_config
  models.py            PageResult / DocumentResult dataclasses (+ from_dict)
  core/
    documents.py       type detection, magic-byte sniffing, DocumentReader
    readers.py         format decoders, encoding detection, HTML/RTF/subtitle strippers
    archive.py         DocumentDiscovery (streaming), safe extraction, ArchiveLimits
    extractor.py       regex ExtractorRegistry, PII schema (AI_FIELD_DESCRIPTIONS)
    pipeline.py        ProcessingPipeline, chunking, strategy resolution, cache
    cache.py           ResultCache (SQLite WAL), make_fingerprint
    renderer.py        PyMuPDF page rendering, image optimization
    hardware.py        GPU/VRAM detection + Ollama model catalog
  providers/
    base.py            BaseOCRProvider, prompts, robust JSON parsing, entity merge,
                       auth/URL/retry helpers
    catalog.py         ProviderSpec registry, aliases, env keys, default models (no heavy imports)
    registry.py        lazy provider factory
    ollama.py          native Ollama HTTP (/api/chat, /api/tags)
    llama_cpp.py       llama.cpp OpenAI-compatible server + /health
    openai_compat.py   generic + LM Studio/vLLM/LocalAI + cloud OpenAI-compatible + Azure
    anthropic.py       Anthropic Messages API
    gemini.py          Google Generative Language API
    tesseract.py       local Tesseract CLI OCR
    got_ocr20.py       optional native GOT-OCR 2.0
  output/
    json_writer.py     append_jsonl, streaming finalize_json/finalize_jsonl, cleaning
    csv_writer.py      streaming CSV/TXT writers
    dataset.py         SQLite dataset (WAL, batch inserts, FTS5, migrations)
    session.py         resume session log
  utils/
    errors.py          typed exception hierarchy
    http.py            retrying HTTP JSON client, secret-safe URLs, thread-local sessions
    hashing.py         streaming sha256_file / sha256_bytes
    media.py           image MIME sniffing
    logging_config.py  rich/JSON/file logging setup
tests/                 pytest suite (must remain fully offline)
anyextrator.py         source-checkout launcher
config.json            sample runtime configuration
```

## Commands

```bash
# Setup
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"

# Tests & lint (required before finishing any change)
python -m pytest tests/ -q
ruff check anyextrator tests

# CLI smoke checks
python -m anyextrator --version
python -m anyextrator list-providers
python -m anyextrator list-extractors
python -m anyextrator doctor
```

## Engineering Conventions

- **Typing:** use `from __future__ import annotations` and modern type hints.
- **Config:** all new settings belong in `Config` (`anyextrator/config.py`) with
  defaults, validation, and `ANYEXTRATOR_<FIELD>` env support (handled generically).
  Keep backward-compatible defaults where existing tests depend on them.
- **Providers:** implement over plain HTTP with `requests` via
  `anyextrator.utils.http.request_json`. Do not add provider SDK dependencies.
  Never log API keys, query strings, or document text. Error messages must use
  `sanitize_url`.
- **Errors:** raise types from `anyextrator.utils.errors` (e.g.
  `ProviderConfigurationError`, `ProviderCapabilityError`, `HTTPStatusError`,
  `DocumentLimitError`, `ArchiveLimitError`). Pipeline/CLI handle them gracefully.
- **JSON output:** use `anyextrator.models` dataclasses and serializers. Keep
  `to_dict`/`from_dict` symmetrical.
- **Streaming:** avoid loading entire corpora or files into memory in discovery,
  output writers and dataset ingestion. Prefer generators/iterators.
- **SQLite:** WAL mode, batched `executemany`, idempotent document replacement.
  Keep the existing `documents`, `extractions`, `entities`, `entity_attributes`
  tables and `field_summary` view compatible; use `_migrate` for new columns.
- **Archive safety:** all member paths must go through `_safe_target`; enforce
  member/size/depth limits; never follow symlinks.
- **Docstrings/comments:** explain non-obvious intent and constraints only.
- **Formatting:** ruff config in `pyproject.toml` (line length 100, select E/F/W/I).

## How to Extend

### Add a document format
1. Add the extension to the appropriate set in `core/documents.py`
   (`TEXT_EXTENSIONS`, `IMAGE_EXTENSIONS`, etc.) or a new category.
2. Implement a decoder in `core/readers.py` returning `list[tuple[label, text]]`.
3. Dispatch it in `DocumentReader.__enter__` / `_load_non_zip` and update
   `detect_document_type` + `_sniff_document_type` if magic bytes apply.
4. Add a test in `tests/test_new_formats.py` using `tmp_path`.

### Add an LLM/OCR provider
1. Add a `ProviderSpec` entry (plus aliases if useful) in `providers/catalog.py`
   with default model, base URL, env key, and capabilities.
2. Implement a class in `providers/` (subclass `BaseOCRProvider` or
   `OpenAICompatibleProvider`) using `request_json`, `require_api_key`,
   `resolve_base_url`, `request_options`.
3. Register it in `providers/registry.py` (or `OPENAI_COMPAT_PROVIDERS`).
4. Add offline tests in `tests/test_providers.py` monkeypatching
   `anyextrator.utils.http.request_json`.
5. Document it in README provider table and SECURITY.md if cloud-hosted.

### Add a regex extractor
1. Define a compiled pattern + cleaner in `core/extractor.py` and register it in
   `ExtractorRegistry.__init__`.
2. Add tests in `tests/test_extractor.py` / `test_extractor_extended.py`.
3. `BUILTIN_EXTRACTORS` and CLI listing update automatically.

### Add a CLI flag
1. Add argument in `build_arg_parser()` (`anyextrator/cli.py`).
2. Map it in `apply_cli_overrides()` if it backs a config field.
3. Add the config field + validation if new.
4. Add a CLI test in `tests/test_cli.py`.

## Testing Rules

- The test suite must run **fully offline** — never call real network/provider
  endpoints. Monkeypatch `anyextrator.utils.http.request_json`.
- Use `tmp_path`; never write into the repository during tests.
- Cover: happy path, edge cases, invalid input, and limits/safety.
- Keep existing tests passing unless the contract intentionally changed (document
  it in CHANGELOG.md).

## Security Rules

- Never commit secrets, API keys, or real PII. Prefer env vars over `api_key` in
  config.
- Never log document contents, OCR text, or credentials. Logging uses sanitized
  URLs only.
- Preserve archive path-traversal protection and resource limits; do not add code
  paths that extract untrusted archives without `_safe_target` and limits.
- Treat LLM output as untrusted data: parse defensively, never execute or
  interpolate it into shell/eval.
- When adding cloud providers, note data-egress implications in SECURITY.md.

## Definition of Done

- [ ] `python -m pytest tests/ -q` passes.
- [ ] `ruff check anyextrator tests` passes.
- [ ] New config fields documented in `config.json` sample and README.
- [ ] `CHANGELOG.md` updated for user-visible changes.
- [ ] Version remains `1.0.0` unless a release is explicitly requested.
- [ ] No secrets, PII, or generated artifacts added to the repo.
