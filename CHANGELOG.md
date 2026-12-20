# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-20

First stable release of **AnyExtrator** (_Extract From Any Document Type_).
This release renames the project from DOCXTRACT/PDXTRACT, marks the project at
version 1.0.0, and delivers an enterprise-ready architecture for very large
document corpora and multi-platform AI/OCR backends.

### Added

- **Project rename and branding:** package and CLI renamed to `anyextrator`
  (AnyExtrator), version set to `1.0.0`, root launcher `anyextrator.py`,
  tagline "Extract From Any Document Type".
- **Expanded document support:**
  - Email `.eml` and `.mbox` archives (headers, bodies, attachment names).
  - Jupyter notebooks `.ipynb` (cell sources and text outputs).
  - Subtitles `.srt`, `.vtt`, `.ass`, `.ssa`, `.sub` with timing/format stripping.
  - Legacy Office `.doc`, `.xls`, `.ppt` best-effort printable text recovery.
  - Broader image formats (WebP, ICO, TGA, PPM/PGM/PBM, JFIF).
  - Broader text/source/config extensions (50+ source languages, feeds, data).
  - DOCX headers/footers/footnotes/endnotes/comments, PPTX speaker notes,
    XLSX inline strings and sheet titles.
  - Extensionless file detection via magic bytes/content sniffing; ZIP container
    classification (docx/xlsx/pptx/epub/odf).
  - Robust encoding detection: UTF-8, UTF-16 LE/BE, UTF-32, CP1252, Latin-1.
- **Multi-platform AI/OCR providers:**
  - Local: Ollama (native HTTP), llama.cpp, LM Studio, vLLM, LocalAI,
    Tesseract OCR, GOT-OCR 2.0, generic OpenAI-compatible endpoints.
  - Cloud: OpenAI, Azure OpenAI, Anthropic Claude, Google Gemini, Mistral,
    Groq, DeepSeek, OpenRouter, Together AI, xAI Grok.
  - Provider catalog with aliases, default models, capability metadata, env keys,
    and a new `list-providers` CLI command.
  - Shared HTTP client with retries, exponential backoff, jitter, `Retry-After`
    handling, timeouts, thread-local sessions, and secret-safe URLs.
- **Enterprise/scale features:**
  - Streaming `DocumentDiscovery` with bounded in-flight scheduling
    (`max_in_flight`) and glob include/exclude filters.
  - Content-addressed SQLite **result cache** keyed by file SHA-256 and config
    fingerprint (`cache_enabled`, `cache_dir`).
  - Content deduplication (`deduplicate_content`) by SHA-256.
  - Streaming JSON and JSONL writers; streaming CSV/TXT writers;
    new `--output-jsonl`.
  - SQLite dataset improvements: WAL mode, batched `executemany` inserts,
    document `sha256`/`size_bytes`/`page_count`/`error` columns with automatic
    migration, and optional FTS5 `extractions_fts` full-text index.
  - Per-run controls: `--dry-run`, `--limit`, `--no-resume` session reset.
  - Safety limits: `max_file_size_mb`, `max_pages_per_document`,
    `max_chars_per_unit`, `max_archive_depth`, `max_archive_members`,
    `max_archive_bytes_mb`, `max_image_dimension`, `max_chunks_per_document`.
  - Archive extraction guards: zip-slip/path validation, member/byte/depth
    limits, `.gz`/`.bz2`/`.xz` single-stream support, safer 7z/rar pre-checks.
- **New CLI commands and flags:** `doctor`, `list-providers`, `--version`,
  `--custom-regex NAME=PATTERN`, provider/base-url/azure flags, cache/dedupe
  toggles, logging flags (`--log-level`, `--log-file`, `--verbose`, `--quiet`).
- **Extraction:** new deterministic `uuid` and `crypto_wallet` extractors;
  adaptive `auto` strategy; more robust LLM JSON extraction with balanced
  scanning and trailing-comma repair.
- **Documentation & governance:** rewritten README, new `AGENTS.md`,
  `CHANGELOG.md`, `SECURITY.md`, and GitHub Actions CI workflow.
- **Tests:** expanded suite covering providers (offline monkeypatched),
  cache/fingerprints, new formats, discovery filters/limits, streaming writers,
  dataset migration/FTS, new extractors, and CLI flows.

### Changed

- Configuration expanded with new provider, cache, scale, logging, and safety
  fields; every field supports `ANYEXTRATOR_<FIELD>` environment overrides
  (legacy `DOCXTRACT_*` names remain supported).
- Ollama provider now uses plain HTTP (`requests`) instead of the `ollama` SDK;
  the `ollama` Python dependency was removed from base requirements.
- `hybrid` strategy no longer attempts OCR with text-only providers; AI
  strategies without a text-capable provider now correctly fall back to regex.
- CLI provider switch without `--model` selects the new provider's default model.
- `--no-resume` now clears the session log; finalize is skipped when there are
  no new results (previously could overwrite output with an empty array).
- JSON output includes `used_embedded_text` on pages that used native text.
- `requirements.txt` and `pyproject.toml` updated (package name `anyextrator`,
  version `1.0.0`, production/stable classifier, package discovery).
- Sample `config.json` updated with new defaults and `anyextrator_session.log`.

### Removed

- Legacy `docxtract` Python package directory and `xtract.py` launcher
  (replaced by `anyextrator` / `anyextrator.py`). `PdfResult` and
  `process_pdf` compatibility aliases remain for library consumers.
- Direct dependency on the `ollama` Python package.

### Fixed

- Fixed AI-only strategy fallback so providers without text extraction still
  run deterministic regex instead of returning empty results.
- Fixed nested archive discovery to recurse to arbitrary configured depth
  (previously only handled one extra level).
- Fixed output overwrite when resuming with all documents already processed.
- Fixed `--include-ocr-text` default overriding a `true` config value.
- Hardened archive extraction against traversal, symlink members, oversized
  members, and excessive member counts/total sizes.

### Security

- Added `SECURITY.md` documenting the threat model, secret handling, local-first
  defaults, cloud data-egress considerations, untrusted-input limits, and
  private vulnerability disclosure process.
- Provider error messages sanitize URLs so query-string secrets never appear in
  logs; API keys are excluded from config repr and cache fingerprints.
- Result cache/dataset/session files contain extracted PII — documented guidance
  to protect or encrypt them and restrict filesystem permissions.

## Pre-1.0 History

Earlier versions of this project were released as PDXTRACT / DOCXTRACT (up to
3.0.0) with core PDF/Office/archive extraction, regex PII extractors, SQLite
dataset output, and Ollama/llama.cpp/GOT-OCR integrations. Version 1.0.0 marks
the renamed AnyExtrator project baseline.
