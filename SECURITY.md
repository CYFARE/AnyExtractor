# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| 1.0.x | ✅ Yes |
| < 1.0 | ❌ No |

## Reporting a Vulnerability

Please **do not** open a public issue for security vulnerabilities.

Report privately using GitHub's **Security Advisories** feature
("Report a vulnerability") for this repository. Include:

- affected version and component (reader, archive extraction, provider, CLI, output),
- a minimal reproduction (sample file, config, command),
- impact assessment (e.g. path traversal, denial of service, secret exposure),
- any suggested remediation.

We aim to acknowledge reports within 5 business days and will coordinate a fix
and disclosure timeline with the reporter. Please avoid accessing, modifying, or
exfiltrating data that is not yours while testing.

## Security Model & Design

AnyExtrator processes untrusted documents and contains sensitive PII in its
outputs. The project is designed with the following safeguards.

### Local-first defaults, no telemetry

- Default provider is a local endpoint (`ollama`); the `regex` strategy requires
  no network or AI backend at all.
- AnyExtrator contains **no telemetry, analytics, or phone-home behaviour**.
- Network calls happen only to the provider you explicitly configure, and only
  when a non-`regex` strategy is used.

### Cloud providers and data egress

Selecting a cloud provider (`openai`, `azure_openai`, `anthropic`, `gemini`,
`mistral`, `groq`, `deepseek`, `openrouter`, `together`, `xai`, or a remote
`openai_compatible`/`base_url`) sends document text to that third party; when
OCR is required, page images are sent as well. You are responsible for:

- verifying the provider's data-retention and residency terms,
- redacting or avoiding highly sensitive documents where required,
- using TLS endpoints for remote base URLs (defaults use HTTPS),
- scoping API keys to the minimum required permissions.

### Secret handling

- Prefer provider-specific environment variables (`OPENAI_API_KEY`,
  `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `AZURE_OPENAI_API_KEY`, ...) or the
  generic `ANYEXTRATOR_API_KEY`; avoid committing keys to `config.json`.
- `Config.api_key` is excluded from object reprs, and cache fingerprints
  deliberately exclude credentials and output paths.
- HTTP error messages and retry logs use sanitized URLs (query strings and
  userinfo removed) so secrets in query parameters never reach logs.
- No document text or OCR output is written to logs; raw OCR text is only
  emitted when `include_ocr_text` / `--include-ocr-text` is explicitly enabled.

### Untrusted document and archive handling

- **Archive extraction:** member paths are resolved and confined to the
  extraction directory (zip-slip/traversal and absolute/`~` paths rejected),
  symlink members are skipped (tar symlinks are not extracted), and limits
  apply to archive depth, member count, per-member bytes, and total
  uncompressed bytes (zip-bomb protection). Optional `.7z`/`.rar` backends
  validate member names before extraction.
- **File size limits:** `max_file_size_mb` skips oversized input files;
  `max_pages_per_document`, `max_chars_per_unit`, and
  `max_chunks_per_document` bound per-document work.
- **Parsing:** document containment (ZIP/OOXML/ODF/EPUB) is read-only; HTML
  `<script>`/`<style>` content is removed before text extraction; XML uses
  Python's standard `ElementTree` without external entity resolution. Legacy
  `.doc`/`.xls`/`.ppt` recovery is a heuristic string extractor and should be
  treated as lower-fidelity than modern formats.
- **LLM output is untrusted input:** model responses are parsed defensively as
  data (balanced JSON extraction + repair) and never executed, evaluated, or
  interpolated into shell commands. Prompt-injection text inside a document can
  only influence extraction output fields, not AnyExtrator's control flow.
- **Resource bounds:** discovery prunes common cache/VCS directories, writers
  stream records, and concurrency is bounded by `max_workers` / `max_in_flight`.

### Sensitive output artifacts

AnyExtractor writes extracted PII to local files. Treat all of these as
sensitive data and protect them with appropriate filesystem permissions,
encryption at rest, and retention policies:

- final outputs (`--output-file`, `--output-jsonl`, `--output-csv`, `--output-txt`)
- SQLite dataset (`--output-db`), including the optional FTS index
- incremental temp file (`*.jsonl.tmp`) and resume session log
- result cache database (`cache_dir`, default `.anyextrator_cache`)
- optional log file (`--log-file`)

### Recommended deployment hardening

- Run as a low-privilege user with access limited to the input/output folders.
- Keep local LLM servers (Ollama, llama.cpp, LM Studio, vLLM, LocalAI) bound to
  loopback (`127.0.0.1`) and unexposed to untrusted networks.
- Use separate input and output directories; scan inputs with malware detection
  if processing untrusted uploads.
- Validate `--include`/`--exclude` patterns and input folders to avoid scanning
  unintended paths (common VCS/cache directories are skipped automatically).
- Use `--dry-run` and `--limit` before large or untrusted batch runs.
- Rotate provider API keys regularly; never pass keys on the command line
  (process lists are visible to other local users) — use environment variables.

## Dependency & Supply Chain

- Core dependencies: PyMuPDF, Pillow, requests, pydantic, rich.
- Optional extras: `py7zr`/`rarfile` for 7z/rar, `requirements-got.txt` for
  native GOT-OCR 2.0 model inference, and the OS-provided Tesseract binary.
- No provider SDKs are required; all provider traffic uses `requests` over HTTP.
- Keep dependencies up to date and review optional heavy ML extras before
  installing in production environments.

## Disclosure Policy

We follow coordinated disclosure. Once a fix is released, we publish a
`SECURITY`/`Fixed` entry in [CHANGELOG.md](CHANGELOG.md) with credit to the
reporter unless anonymity is requested.
