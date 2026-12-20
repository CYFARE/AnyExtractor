<p align="center">
  <img src="assets/AnyExtrator.png" alt="AnyExtrator — Extract From Any Document Type" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-1.0.0-2563eb?style=for-the-badge" alt="Version 1.0.0">
  <img src="https://img.shields.io/badge/license-GPL--2.0--only-16a34a?style=for-the-badge" alt="License GPL-2.0-only">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab?style=for-the-badge" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/privacy-local--first-7c3aed?style=for-the-badge" alt="Privacy-first">
</p>

**AnyExtrator** is a universal, privacy-first document intelligence and **PII extraction** platform. It reads virtually any document format, safely expands nested archives, extracts structured information with **deterministic regex** and **local or cloud AI models**, and produces queryable datasets — all designed for enterprise-scale workloads.

- **Extract From Any Document Type** — PDFs, Office, OpenDocument, e-books, email, notebooks, subtitles, images, source code, data files, and more.
- **Privacy-first** — works fully offline with local OCR and local LLM platforms; cloud providers are strictly opt-in.
- **Scale-ready** — streaming discovery, bounded concurrency, content-hash caching, deduplication, resume support, streaming writers, and SQLite WAL/FTS5 storage.
- **Multi-platform AI** — Ollama, llama.cpp, LM Studio, vLLM, LocalAI, Tesseract, GOT-OCR, plus OpenAI, Azure OpenAI, Anthropic, Gemini, Mistral, Groq, DeepSeek, OpenRouter, Together, and xAI.

---

## Features

### Universal document support

| Category | Formats | Notes |
|---|---|---|
| PDF | `.pdf` | Embedded text + rendered OCR for scanned pages |
| Office | `.docx`, `.xlsx`, `.pptx` | Headers, footers, footnotes, notes, shared/inline strings, tables |
| OpenDocument | `.odt`, `.ods`, `.odp` | Paragraphs, headings, table cells |
| E-books | `.epub` | HTML/XHTML sections |
| Email | `.eml`, `.mbox` | Headers, bodies, attachment names; one unit per message |
| Notebooks | `.ipynb` | Cell sources and text outputs |
| Subtitles | `.srt`, `.vtt`, `.ass`, `.ssa`, `.sub` | Timing/format tags stripped |
| Web / markup | `.html`, `.htm`, `.xhtml`, `.rtf`, `.md`, `.rst`, `.tex` | Scripts/styles removed |
| Data / config | `.csv`, `.tsv`, `.json`, `.jsonl`, `.xml`, `.yaml`, `.toml`, `.ini`, logs, `.jsonc` | Encoding auto-detected |
| Source code | 50+ languages | Python, JS/TS, Java, Go, Rust, C/C++, C#, Ruby, PHP, SQL, ... |
| Images | PNG, JPEG, TIFF, BMP, WebP, GIF, ICO, TGA, PPM/PGM/PBM | OCR via local vision models or Tesseract |
| Legacy Office | `.doc`, `.xls`, `.ppt` | Best-effort printable text recovery (OLE fallback) |
| Archives | `.zip`, `.tar`, `.tar.gz/.tgz`, `.tar.bz2`, `.tar.xz`, `.gz`, `.bz2`, `.xz` | Optional `.7z`, `.rar`; nested archives supported |
| Extensionless files | Any supported format | Detected by magic bytes and content sniffing |

All text formats use robust encoding detection (UTF-8, UTF-16 LE/BE, UTF-32, CP1252, Latin-1).

### Multi-platform AI & OCR

| Platform | Type | Vision | Text AI | API key |
|---|---|---|---|---|
| `ollama` | Local LLM | yes | yes | not needed |
| `llama_cpp` | Local LLM (llama.cpp server) | yes | yes | not needed |
| `lmstudio` | Local LLM | yes | yes | not needed |
| `vllm` | Local LLM | yes | yes | not needed |
| `localai` | Local LLM | yes | yes | not needed |
| `openai_compatible` | Generic OpenAI-compatible API | yes | yes | optional |
| `tesseract` | Local OCR (Tesseract binary) | yes | no | not needed |
| `got_ocr20_native` | Local OCR (GOT-OCR 2.0) | yes | no | not needed |
| `openai` | Cloud LLM | yes | yes | `OPENAI_API_KEY` |
| `azure_openai` | Cloud LLM | yes | yes | `AZURE_OPENAI_API_KEY` |
| `anthropic` | Cloud LLM | yes | yes | `ANTHROPIC_API_KEY` |
| `gemini` | Cloud LLM | yes | yes | `GEMINI_API_KEY` / `GOOGLE_API_KEY` |
| `mistral` | Cloud LLM | yes | yes | `MISTRAL_API_KEY` |
| `groq` | Cloud LLM | yes | yes | `GROQ_API_KEY` |
| `deepseek` | Cloud LLM | yes | yes | `DEEPSEEK_API_KEY` |
| `openrouter` | Cloud LLM gateway | yes | yes | `OPENROUTER_API_KEY` |
| `together` | Cloud LLM | yes | yes | `TOGETHER_API_KEY` |
| `xai` | Cloud LLM | yes | yes | `XAI_API_KEY` |

Aliases such as `llama-cpp`, `lm-studio`, `claude`, `google`, `azure`, and `custom` are accepted everywhere. All HTTP-based LLM/OCR providers are implemented over plain HTTP with `requests` — no provider SDK dependencies (Tesseract and GOT-OCR run locally via the CLI or native libraries). Every call supports retries with exponential backoff, `Retry-After` handling, timeouts, and secret-safe error messages.

### Deterministic PII extractors

Built-in validated regex extractors:

`email`, `phone` (US + international), `url`, `ssn` (SSA rules), `credit_card` (Luhn), `iban` (mod-97), `ipv4`, `ipv6`, `mac_address`, `date`, `zip_code`, `uuid`, `crypto_wallet` (BTC/ETH)

Plus unlimited **custom regex** extractors via `custom_regex` in config or `--custom-regex NAME=PATTERN`.

### AI-powered entity intelligence

**45+ PII attributes** across identity, contact, digital footprint, government IDs, financial, professional, and personal-life categories. The LLM builds **person-centric entity records** (one structured record per person) which are merged and deduplicated across chunks, pages, and documents. Use `--extractors all` for the full schema.

### Enterprise-scale engineering

- **Streaming discovery** with bounded in-flight jobs (`max_in_flight`) — no need to materialize million-document lists in memory.
- **Content-hash result cache** (SQLite, WAL) keyed by `(sha256, config_fingerprint)` — reruns and duplicate files skip all work.
- **Content deduplication** (`--dedupe`) skips identical files by SHA-256.
- **Streaming JSON, JSONL, CSV, TXT writers** keep memory bounded per record.
- **SQLite dataset** with WAL, batched inserts, indexes, `field_summary` view, and optional FTS5 full-text search.
- **Safe archive extraction** — zip-slip protection, path validation, member/byte/depth limits, zip-bomb guards.
- **Resume support** — session log + incremental JSONL, with `--limit` and `--dry-run` for controlled batches.
- **Provider diagnostics** — `anyextrator doctor`, `anyextrator list-providers`, `anyextrator list-models`.

---

## Installation

```bash
git clone <your-repo-url> AnyExtrator
cd AnyExtrator
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# or, as an installed package with the `anyextrator` command:
python -m pip install -e .
```

Optional extras:

```bash
python -m pip install -e ".[archives]"   # .7z and .rar support (py7zr, rarfile)
python -m pip install -r requirements-got.txt   # native GOT-OCR 2.0
# Tesseract OCR: install your OS package, e.g. apt install tesseract-ocr
```

Verify your environment:

```bash
anyextrator doctor
# or: python -m anyextrator doctor
# or from a source checkout: python anyextrator.py doctor
```

---

## Quick Start

Drop documents into `./documents` (or pass `--input-folder`) and run:

```bash
# Deterministic regex + native text, no AI needed
anyextrator --strategy regex

# Hybrid: native text first, OCR fallback when nothing matched
anyextrator --provider tesseract --strategy hybrid

# Local AI with Ollama (OCR + person-centric AI entities + regex merge)
ollama serve
ollama pull qwen3:8b
anyextrator --provider ollama --model qwen3:8b --strategy ai_regex --extractors all

# Local AI with llama.cpp server
llama-server -m model.gguf --port 8080
anyextrator --provider llama_cpp --model local-model --strategy ai_regex

# Local LM Studio / vLLM / LocalAI
anyextrator --provider lmstudio --model local-model --strategy ai_regex
anyextrator --provider vllm --model default --strategy ai_regex

# Cloud platform (text extraction only sends text; scanned pages need vision)
OPENAI_API_KEY=sk-... anyextrator --provider openai --model gpt-4o-mini --strategy ai_regex
ANTHROPIC_API_KEY=... anyextrator --provider anthropic --strategy ai_regex
GEMINI_API_KEY=... anyextrator --provider gemini --strategy ai_regex
```

> **Privacy note:** local platforms keep documents on your machine. Selecting a cloud provider sends document text (and page images when OCR is needed) to that provider. See [SECURITY.md](SECURITY.md).

### Building the structured dataset

```bash
anyextrator --provider ollama --model qwen3:8b --strategy ai_regex \
  --extractors all --output-db output/dataset.db
```

---

## CLI Reference

```text
anyextrator [process] [flags]   # process documents (default command)
anyextrator doctor              # environment, dependency, provider diagnostics
anyextrator list-providers      # supported providers + capabilities
anyextrator list-models         # list models on the configured backend
anyextrator suggest-model       # GPU/VRAM detection + model recommendation
anyextrator list-extractors     # regex extractors + AI PII schema
anyextrator --version           # print version
```

### Key `process` flags

| Flag | Description |
|---|---|
| `--strategy` | `auto`, `ocr_regex`, `hybrid`, `regex`, `ai`, `ai_regex` |
| `--extractors` | Comma-separated fields, e.g. `full_name,email,ssn`, or `all` |
| `--provider` / `--model` | Backend + model override |
| `--base-url` | Provider API base URL override |
| `--custom-regex NAME=PATTERN` | Register custom regex extractor (repeatable) |
| `--input-folder` | Document folder or single file (default `./documents`) |
| `--include` / `--exclude` | Glob filters (repeatable) |
| `--no-recursive` | Don't descend into subfolders |
| `--no-archives` | Don't expand archives |
| `--output-file` | Final JSON output path |
| `--output-jsonl` | Cleaned newline-delimited JSON output |
| `--output-csv` / `--output-txt` | Flat CSV / deduplicated values |
| `--output-db` | SQLite intelligence dataset path |
| `--cache` / `--no-cache` | Enable/disable content-hash result cache |
| `--dedupe` / `--no-dedupe` | Skip duplicate files by SHA-256 |
| `--max-pages`, `--max-chars-per-unit` | Per-document processing bounds |
| `--max-file-size-mb` | Skip files above this size |
| `--max-archive-depth`, `--max-archive-members`, `--max-archive-bytes-mb` | Archive safety limits |
| `--max-workers`, `--max-in-flight` | Concurrency controls |
| `--max-chunks-per-document`, `--max-image-dimension`, `--ocr-language` | AI chunk and OCR tuning |
| `--limit N` | Process at most N documents this run |
| `--dry-run` | List what would be processed |
| `--no-resume` | Ignore session log and reprocess all files |
| `--keep-temp` | Keep the incremental JSONL temp file |
| `--include-ocr-text` | Include raw OCR text in final JSON |
| `--log-level`, `--log-file`, `--verbose`, `--quiet` | Logging controls |

All flags have `config.json` equivalents and `ANYEXTRATOR_*` environment-variable equivalents.

---

## Strategies

| Strategy | Behaviour |
|---|---|
| `regex` | Native text + deterministic regex only. No provider required. |
| `hybrid` | Native text + regex first; OCR fallback only when nothing matched. |
| `ocr_regex` | OCR renderable units (PDF pages, images); fall back to native text. |
| `ai` | Local/cloud LLM builds person-centric entity records from text. |
| `ai_regex` | LLM entities **plus** deterministic regex, merged and deduplicated. |
| `auto` | Adaptive: `ai_regex` for text-capable LLMs, `hybrid` for vision-only OCR, `regex` otherwise. |
| `vlm_regex` | Legacy alias of `ocr_regex`. |

---

## Configuration

`config.json` holds all settings. Environment variables override the file, and CLI flags override both.

```json
{
  "provider": "ollama",
  "model": null,
  "strategy": "ai_regex",
  "extractors": ["all"],
  "ollama_url": "http://127.0.0.1:11434",
  "llama_cpp_url": "http://127.0.0.1:8080",
  "cache_enabled": true,
  "cache_dir": ".anyextrator_cache",
  "deduplicate_content": true,
  "max_workers": 4,
  "max_file_size_mb": 512.0,
  "max_archive_depth": 3,
  "max_archive_members": 10000,
  "session_file": "anyextrator_session.log",
  "output_file": "output/extracted_data.json",
  "output_db": "output/dataset.db"
}
```

### Environment variables

Every config field supports `ANYEXTRATOR_<FIELD>` (legacy `DOCXTRACT_<FIELD>` names are also accepted):

```bash
ANYEXTRATOR_CONFIG=config.json
ANYEXTRATOR_PROVIDER=openai
ANYEXTRATOR_MODEL=gpt-4o-mini
ANYEXTRATOR_STRATEGY=ai_regex
ANYEXTRATOR_EXTRACTORS=email,phone,ssn
ANYEXTRATOR_MAX_WORKERS=8
ANYEXTRATOR_CACHE_ENABLED=true
ANYEXTRATOR_INCLUDE_PATTERNS='["*.pdf","*.docx"]'
```

Provider API keys are read from standard environment variables:

| Provider | Environment variable(s) |
|---|---|
| OpenAI | `OPENAI_API_KEY` |
| Azure OpenAI | `AZURE_OPENAI_API_KEY` (fallback `OPENAI_API_KEY`), `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION` |
| Anthropic | `ANTHROPIC_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` or `GOOGLE_API_KEY` |
| Mistral | `MISTRAL_API_KEY` |
| Groq | `GROQ_API_KEY` |
| DeepSeek | `DEEPSEEK_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| Together | `TOGETHER_API_KEY` |
| xAI | `XAI_API_KEY` |
| Generic | `ANYEXTRATOR_API_KEY` |

`api_key` can also be set in config, but environment variables are strongly recommended so secrets never end up in files or logs.

### Azure OpenAI example

```bash
export AZURE_OPENAI_API_KEY=...
export AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com
anyextrator --provider azure_openai --azure-deployment my-deployment --strategy ai_regex
```

### OpenAI-compatible endpoints

```bash
anyextrator --provider openai_compatible \
  --base-url http://localhost:8000/v1 --model my-model --strategy ai_regex
```

Use `provider_vision=false` when the custom endpoint is text-only.

---

## Output Formats

### JSON (`--output-file`)

```json
[
  {
    "filename": "archive.zip!nested/notes.md",
    "file_type": "text",
    "entities": [
      {
        "full_name": "Carol Smith",
        "email": ["carol@example.org"],
        "phone": ["+447911123456"],
        "employer": "Acme Corp"
      }
    ],
    "pages": [
      {
        "page": 1,
        "extractions": {
          "email": ["carol@example.org"],
          "phone": ["+447911123456"]
        },
        "used_embedded_text": true
      }
    ]
  }
]
```

Archive members are named `archive.zip!inner/path.pdf`. CSV output is flat (`filename,page,type,value`); TXT is a deduplicated value list; `--output-jsonl` produces cleaned newline-delimited JSON for streaming pipelines.

### SQLite intelligence dataset (`--output-db`)

| Table / View | Contents |
|---|---|
| `documents` | One row per document (`filename`, `file_type`, `status`, `sha256`, `size_bytes`, `page_count`, `error`, timestamps) |
| `extractions` | One row per `(document, page, field, value)` with provenance |
| `entities` | Person-centric entity records (`name`, JSON `attributes`) |
| `entity_attributes` | Flattened `(entity, field, value)` rows for SQL joins |
| `field_summary` | View: distinct values per field with document counts |
| `extractions_fts` | Optional FTS5 full-text index over extracted values |

The database is idempotent — reprocessing a document replaces its rows — and uses WAL mode with batched inserts for throughput. Older schemas are migrated automatically.

```sql
-- All emails and how many documents each appears in
SELECT * FROM field_summary WHERE field = 'email';

-- Full-text search over extracted values
SELECT value, field FROM extractions_fts WHERE extractions_fts MATCH 'acme';

-- Full profile of every identified person
SELECT name, attributes FROM entities;

-- Everyone who appears in the same document as a specific email
SELECT DISTINCT e2.name FROM entities e1
JOIN entity_attributes a1 ON a1.entity_id = e1.id AND a1.value = 'jane@x.com'
JOIN documents d ON d.id = e1.document_id
JOIN entities e2 ON e2.document_id = d.id;
```

---

## Performance at Scale

AnyExtractor is built for very large corpora:

- **Streaming discovery** (`DocumentDiscovery`) yields documents one by one while expanding archives, so million-file runs don't require building a full list up front.
- **Bounded in-flight scheduling** keeps only `max_in_flight` jobs queued (default `max_workers * 4`), providing backpressure with a `ThreadPoolExecutor`.
- **Content-hash caching** stores successful results in SQLite keyed by file SHA-256 + extraction fingerprint (provider, model, strategy, extractors, prompt, chunking, limits). Reruns and duplicate content finish near-instantly.
- **Content deduplication** (`--dedupe`) skips identical files during discovery.
- **Streaming writers** process JSONL → JSON/CSV/TXT line-by-line, keeping memory proportional to one document.
- **SQLite WAL + batched inserts + indexes + optional FTS5** for fast dataset ingestion and search.
- **Resume + batching** via session log, `--limit`, `--dry-run`, and incremental JSONL.
- **Per-item safety limits** (`max_file_size_mb`, `max_pages_per_document`, `max_chars_per_unit`, archive member/byte/depth limits) bound worst-case work.
- **Lazy imports and thread-local HTTP sessions** keep startup light and provider calls thread-safe.

---

## Architecture

```mermaid
flowchart LR
    A[Input folder or file] --> B[DocumentDiscovery streaming walk and safe archive expansion]
    B --> C[DocumentReader magic-byte detection and format readers]
    C --> D[DocumentUnit native text and lazy image renderer]
    D --> E[ProcessingPipeline regex, OCR and LLM strategies]
    E --> F[Provider layer local and cloud HTTP adapters]
    E --> G[SQLite result cache]
    E --> H[Incremental JSONL]
    H --> I[Streaming writers JSON JSONL CSV TXT]
    H --> J[SQLite dataset WAL and FTS5]
```

Package layout:

```text
anyextrator/
├── cli.py                  # CLI subcommands and orchestration
├── config.py               # Pydantic config + env overrides
├── models.py               # PageResult / DocumentResult
├── core/
│   ├── documents.py        # detection, DocumentReader, unit loading
│   ├── readers.py          # format decoders + encoding detection
│   ├── archive.py          # safe streaming discovery + archive limits
│   ├── extractor.py        # regex registry + PII schema
│   ├── pipeline.py         # strategies, chunking, cache integration
│   ├── cache.py            # content-addressed result cache
│   ├── renderer.py         # PDF rendering + image optimization
│   └── hardware.py         # GPU/VRAM detection + model suggestions
├── providers/
│   ├── base.py             # provider interface, prompts, JSON repair
│   ├── catalog.py          # provider specs, env keys, defaults
│   ├── registry.py         # factory
│   ├── ollama.py           # native Ollama HTTP
│   ├── llama_cpp.py        # llama.cpp server
│   ├── openai_compat.py    # OpenAI-compatible + Azure + LM Studio/vLLM/LocalAI/cloud
│   ├── anthropic.py        # Anthropic Messages API
│   ├── gemini.py           # Google Gemini API
│   ├── tesseract.py        # local Tesseract CLI
│   └── got_ocr20.py        # native GOT-OCR 2.0
├── output/                 # streaming JSON/JSONL/CSV/TXT + SQLite dataset + session
└── utils/                  # HTTP client, errors, hashing, media, logging
```

---

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/ -q
ruff check anyextrator tests
```

See [AGENTS.md](AGENTS.md) for repository conventions and extension guides, [CHANGELOG.md](CHANGELOG.md) for release history, and [SECURITY.md](SECURITY.md) for the security model and vulnerability disclosure policy.

## License

GPL-2.0-only. See [LICENSE](LICENSE).
