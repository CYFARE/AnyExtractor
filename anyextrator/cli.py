"""Command-line interface for AnyExtrator."""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import shutil
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Iterator

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from anyextrator import __tagline__, __title__, __version__
from anyextrator.config import DEFAULT_CONFIG_FILE, Config, load_config
from anyextrator.core.archive import ArchiveLimits, DocumentDiscovery
from anyextrator.core.extractor import (
    AI_FIELD_DESCRIPTIONS,
    BUILTIN_EXTRACTORS,
    build_extractor_registry,
)
from anyextrator.core.hardware import detect_gpus, suggest_models, usable_vram_gb
from anyextrator.core.pipeline import ProcessingPipeline
from anyextrator.models import DocumentResult
from anyextrator.output.csv_writer import write_csv, write_txt
from anyextrator.output.dataset import dataset_stats, write_dataset
from anyextrator.output.json_writer import (
    append_jsonl,
    finalize_json,
    finalize_jsonl,
    iter_jsonl,
    remove_temp_file,
)
from anyextrator.output.session import (
    clear_session_file,
    load_processed_files,
    save_processed_file,
)
from anyextrator.providers.base import BaseOCRProvider
from anyextrator.providers.catalog import (
    PROVIDER_SPECS,
    get_provider_spec,
    list_provider_names,
)
from anyextrator.providers.registry import get_provider, list_available_providers
from anyextrator.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)
console = Console()


# ----------------------------------------------------------------------
# Argument parser
# ----------------------------------------------------------------------


def _add_config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help=f"Path to configuration file (default {DEFAULT_CONFIG_FILE})",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anyextrator",
        description=(
            f"{__title__} v{__version__} — {__tagline__}. Universal, privacy-first "
            "document intelligence and PII extraction powered by deterministic regex, "
            "local OCR, and local or cloud LLM platforms."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{__title__} {__version__} — {__tagline__}",
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_FILE,
        help="Path to config.json",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # ------------------------------------------------------------------
    # process
    # ------------------------------------------------------------------
    process_parser = subparsers.add_parser("process", help="Process documents (default)")
    _add_config_arg(process_parser)
    process_parser.add_argument("--provider", help="OCR/LLM backend")
    process_parser.add_argument("--model", help="Model name, deployment, or HF repo id")
    process_parser.add_argument("--base-url", dest="base_url", help="Provider API base URL")
    process_parser.add_argument("--api-version", dest="api_version", help="API version override")
    process_parser.add_argument("--azure-endpoint", dest="azure_endpoint", help="Azure OpenAI endpoint")
    process_parser.add_argument(
        "--azure-deployment", dest="azure_deployment", help="Azure OpenAI deployment name"
    )
    process_parser.add_argument(
        "--strategy",
        help="Extraction strategy: auto, ocr_regex, hybrid, regex, ai, ai_regex",
    )
    process_parser.add_argument("--extractors", help="Comma-separated extractor names")
    process_parser.add_argument(
        "--custom-regex",
        dest="custom_regex",
        action="append",
        default=None,
        metavar="NAME=PATTERN",
        help="Register a custom regex extractor (repeatable)",
    )
    process_parser.add_argument("--ollama-url", dest="ollama_url", help="Ollama API URL")
    process_parser.add_argument(
        "--llama-cpp-url", dest="llama_cpp_url", help="llama.cpp server URL"
    )
    process_parser.add_argument(
        "--input-folder", dest="input_folder", help="Input document folder or file"
    )
    process_parser.add_argument(
        "--include",
        dest="include_patterns",
        action="append",
        default=None,
        metavar="GLOB",
        help="Only process paths matching this glob (repeatable)",
    )
    process_parser.add_argument(
        "--exclude",
        dest="exclude_patterns",
        action="append",
        default=None,
        metavar="GLOB",
        help="Skip paths matching this glob (repeatable)",
    )
    process_parser.add_argument("--output-file", dest="output_file", help="Final JSON output path")
    process_parser.add_argument(
        "--output-jsonl", dest="output_jsonl", help="Optional cleaned JSONL output path"
    )
    process_parser.add_argument("--output-csv", dest="output_csv", help="Optional CSV output path")
    process_parser.add_argument("--output-txt", dest="output_txt", help="Optional TXT output path")
    process_parser.add_argument(
        "--output-db",
        dest="output_db",
        help="Optional SQLite dataset path (structured intelligence database)",
    )
    process_parser.add_argument(
        "--session-file", dest="session_file", help="Resume session log path"
    )
    process_parser.add_argument("--max-workers", dest="max_workers", type=int, help="Concurrency")
    process_parser.add_argument(
        "--max-in-flight",
        dest="max_in_flight",
        type=int,
        help="Max in-flight document jobs (0 = max_workers * 4)",
    )
    process_parser.add_argument("--page-dpi", dest="page_dpi", type=int, help="Rendering DPI")
    process_parser.add_argument(
        "--ai-chunk-chars",
        dest="ai_chunk_chars",
        type=int,
        help="Max characters per chunk sent to the AI extractor",
    )
    process_parser.add_argument(
        "--chunk-overlap", dest="chunk_overlap", type=int, help="Overlap between AI chunks"
    )
    process_parser.add_argument(
        "--max-chunks-per-document",
        dest="max_chunks_per_document",
        type=int,
        help="Cap AI chunks per document (0 = unlimited)",
    )
    process_parser.add_argument(
        "--max-image-dimension",
        dest="max_image_dimension",
        type=int,
        help="Downscale images larger than this before OCR",
    )
    process_parser.add_argument(
        "--ocr-language", dest="ocr_language", help="Tesseract OCR language(s), e.g. eng+deu"
    )
    process_parser.add_argument(
        "--max-pages",
        dest="max_pages_per_document",
        type=int,
        help="Maximum pages/units per document (0 = unlimited)",
    )
    process_parser.add_argument(
        "--max-chars-per-unit",
        dest="max_chars_per_unit",
        type=int,
        help="Truncate extracted text per unit (0 = unlimited)",
    )
    process_parser.add_argument(
        "--max-file-size-mb", dest="max_file_size_mb", type=float, help="Skip files larger than this"
    )
    process_parser.add_argument(
        "--max-archive-depth", dest="max_archive_depth", type=int, help="Archive nesting limit"
    )
    process_parser.add_argument(
        "--max-archive-members", dest="max_archive_members", type=int, help="Archive member limit"
    )
    process_parser.add_argument(
        "--max-archive-bytes-mb",
        dest="max_archive_bytes_mb",
        type=float,
        help="Archive total uncompressed size limit",
    )
    process_parser.add_argument(
        "--request-timeout",
        dest="request_timeout_seconds",
        type=float,
        help="Provider HTTP timeout in seconds",
    )
    process_parser.add_argument("--retries", type=int, help="Provider retry count")
    process_parser.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        default=None,
        help="Do not search subfolders for documents",
    )
    process_parser.add_argument(
        "--no-archives",
        dest="include_archives",
        action="store_false",
        default=None,
        help="Do not decompress archives found in the input folder",
    )
    process_parser.add_argument(
        "--use-embedded-text",
        dest="use_embedded_text",
        action="store_true",
        default=None,
        help="Try embedded text before OCR in hybrid mode",
    )
    process_parser.add_argument(
        "--include-ocr-text",
        dest="include_ocr_text",
        action="store_true",
        default=None,
        help="Include raw OCR text in final JSON",
    )
    process_parser.add_argument(
        "--cache",
        dest="cache_enabled",
        action="store_true",
        default=None,
        help="Enable content-hash result cache",
    )
    process_parser.add_argument(
        "--no-cache",
        dest="cache_enabled",
        action="store_false",
        default=None,
        help="Disable content-hash result cache",
    )
    process_parser.add_argument("--cache-dir", dest="cache_dir", help="Result cache directory")
    process_parser.add_argument(
        "--dedupe",
        dest="deduplicate_content",
        action="store_true",
        default=None,
        help="Skip duplicate files by content hash",
    )
    process_parser.add_argument(
        "--no-dedupe",
        dest="deduplicate_content",
        action="store_false",
        default=None,
        help="Do not deduplicate files by content hash",
    )
    process_parser.add_argument("--log-level", dest="log_level", help="DEBUG/INFO/WARNING/ERROR")
    process_parser.add_argument("--log-file", dest="log_file", help="Write logs to this file")
    process_parser.add_argument(
        "--verbose", action="store_true", default=False, help="Enable debug logging"
    )
    process_parser.add_argument(
        "--quiet", action="store_true", default=False, help="Only log warnings and errors"
    )
    process_parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        default=True,
        help="Ignore session log and reprocess all files",
    )
    process_parser.add_argument(
        "--keep-temp",
        dest="keep_temp",
        action="store_true",
        default=None,
        help="Keep the incremental JSONL temp file after finalizing",
    )
    process_parser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=False,
        help="List discovered documents without processing",
    )
    process_parser.add_argument(
        "--limit", type=int, default=None, help="Process at most N documents (for large batches)"
    )

    # ------------------------------------------------------------------
    # list-models
    # ------------------------------------------------------------------
    list_parser = subparsers.add_parser("list-models", help="List models for configured provider")
    _add_config_arg(list_parser)
    list_parser.add_argument("--provider", help="Provider to query")
    list_parser.add_argument("--ollama-url", dest="ollama_url", help="Ollama API URL")
    list_parser.add_argument("--llama-cpp-url", dest="llama_cpp_url", help="llama.cpp server URL")
    list_parser.add_argument("--base-url", dest="base_url", help="Provider API base URL")

    # ------------------------------------------------------------------
    # list-providers
    # ------------------------------------------------------------------
    providers_parser = subparsers.add_parser(
        "list-providers", help="List supported OCR/LLM providers and capabilities"
    )
    _add_config_arg(providers_parser)

    # ------------------------------------------------------------------
    # suggest-model
    # ------------------------------------------------------------------
    suggest_parser = subparsers.add_parser(
        "suggest-model",
        help="Detect GPU VRAM and suggest the best Ollama models for extraction",
    )
    _add_config_arg(suggest_parser)
    suggest_parser.add_argument("--ollama-url", dest="ollama_url", help="Ollama API URL")

    # ------------------------------------------------------------------
    # list-extractors
    # ------------------------------------------------------------------
    extractors_parser = subparsers.add_parser(
        "list-extractors", help="List all built-in regex extractors and AI-only fields"
    )
    _add_config_arg(extractors_parser)

    # ------------------------------------------------------------------
    # doctor
    # ------------------------------------------------------------------
    doctor_parser = subparsers.add_parser(
        "doctor", help="Run environment, dependency and provider diagnostics"
    )
    _add_config_arg(doctor_parser)
    doctor_parser.add_argument("--provider", help="Override provider to test")
    doctor_parser.add_argument(
        "--no-probe", dest="no_probe", action="store_true", help="Skip live model probe"
    )

    return parser


# ----------------------------------------------------------------------
# CLI overrides
# ----------------------------------------------------------------------


def apply_cli_overrides(config: Config, args: argparse.Namespace) -> Config:
    """Override config values with CLI arguments."""
    data = config.model_dump()
    overrides = {
        "provider": getattr(args, "provider", None),
        "model": getattr(args, "model", None),
        "base_url": getattr(args, "base_url", None),
        "api_version": getattr(args, "api_version", None),
        "azure_endpoint": getattr(args, "azure_endpoint", None),
        "azure_deployment": getattr(args, "azure_deployment", None),
        "strategy": getattr(args, "strategy", None),
        "ollama_url": getattr(args, "ollama_url", None),
        "llama_cpp_url": getattr(args, "llama_cpp_url", None),
        "input_folder": getattr(args, "input_folder", None),
        "include_patterns": getattr(args, "include_patterns", None),
        "exclude_patterns": getattr(args, "exclude_patterns", None),
        "output_file": getattr(args, "output_file", None),
        "output_jsonl": getattr(args, "output_jsonl", None),
        "output_csv": getattr(args, "output_csv", None),
        "output_txt": getattr(args, "output_txt", None),
        "output_db": getattr(args, "output_db", None),
        "session_file": getattr(args, "session_file", None),
        "max_workers": getattr(args, "max_workers", None),
        "max_in_flight": getattr(args, "max_in_flight", None),
        "page_dpi": getattr(args, "page_dpi", None),
        "ai_chunk_chars": getattr(args, "ai_chunk_chars", None),
        "chunk_overlap": getattr(args, "chunk_overlap", None),
        "max_chunks_per_document": getattr(args, "max_chunks_per_document", None),
        "max_image_dimension": getattr(args, "max_image_dimension", None),
        "ocr_language": getattr(args, "ocr_language", None),
        "max_pages_per_document": getattr(args, "max_pages_per_document", None),
        "max_chars_per_unit": getattr(args, "max_chars_per_unit", None),
        "max_file_size_mb": getattr(args, "max_file_size_mb", None),
        "max_archive_depth": getattr(args, "max_archive_depth", None),
        "max_archive_members": getattr(args, "max_archive_members", None),
        "max_archive_bytes_mb": getattr(args, "max_archive_bytes_mb", None),
        "request_timeout_seconds": getattr(args, "request_timeout_seconds", None),
        "retries": getattr(args, "retries", None),
        "recursive": getattr(args, "recursive", None),
        "include_archives": getattr(args, "include_archives", None),
        "use_embedded_text": getattr(args, "use_embedded_text", None),
        "include_ocr_text": getattr(args, "include_ocr_text", None),
        "cache_enabled": getattr(args, "cache_enabled", None),
        "cache_dir": getattr(args, "cache_dir", None),
        "deduplicate_content": getattr(args, "deduplicate_content", None),
        "keep_temp": getattr(args, "keep_temp", None),
        "log_file": getattr(args, "log_file", None),
    }
    for key, value in overrides.items():
        if value is not None:
            data[key] = value

    if overrides.get("provider") and overrides.get("model") is None:
        # Switching providers on the CLI should pick the new provider's default model.
        data["model"] = None

    extractors = getattr(args, "extractors", None)
    if extractors:
        data["extractors"] = [e.strip() for e in extractors.split(",") if e.strip()]

    custom_regex_args = getattr(args, "custom_regex", None)
    if custom_regex_args:
        merged = dict(data.get("custom_regex") or {})
        for item in custom_regex_args:
            if "=" not in item:
                raise ValueError(f"--custom-regex expects NAME=PATTERN, got {item!r}")
            name, pattern = item.split("=", 1)
            name = name.strip()
            if not name or not pattern.strip():
                raise ValueError(f"--custom-regex expects NAME=PATTERN, got {item!r}")
            merged[name] = pattern
        data["custom_regex"] = merged

    log_level = getattr(args, "log_level", None)
    if log_level:
        data["log_level"] = log_level
    elif getattr(args, "verbose", False):
        data["log_level"] = "DEBUG"
    elif getattr(args, "quiet", False):
        data["log_level"] = "WARNING"

    return Config.model_validate(data)


# ----------------------------------------------------------------------
# Model preflight
# ----------------------------------------------------------------------


def _model_matches(configured: str, installed: list[str]) -> bool:
    """Check if a configured model name matches an installed one (tag-tolerant)."""
    configured = configured.strip().lower()
    for name in installed:
        name = name.strip().lower()
        base = name.removesuffix(":latest")
        if configured in (name, base) or configured.startswith(base + ":"):
            return True
    return False


def _print_model_help(config: Config) -> None:
    spec = get_provider_spec(config.provider)
    if spec.env_key:
        console.print(f"  • Set API key: [cyan]{spec.env_key[0]}=...[/cyan]")
    if config.provider == "ollama":
        console.print(f"  • Pull it: [cyan]ollama pull {config.model}[/cyan]")
    console.print("  • Pick a model for your hardware: [cyan]anyextrator suggest-model[/cyan]")
    console.print("  • Then run with: [cyan]--model <name>[/cyan]")


def _preflight_model(provider: BaseOCRProvider, config: Config) -> bool:
    """Verify the configured model exists on the backend before processing."""
    installed = provider.list_models()
    if installed is None:
        return True  # Backend cannot list models; let runtime errors surface.
    if not installed:
        console.print(f"[red]Provider '{config.provider}' has no models installed.[/red]")
        _print_model_help(config)
        return False
    if config.model and not _model_matches(config.model, installed):
        console.print(
            f"[red]Model '{config.model}' is not installed on {config.provider}.[/red]"
        )
        console.print(f"[bold]Installed models:[/bold] {', '.join(installed)}")
        _print_model_help(config)
        return False
    console.print(f"[dim]Probing model '{config.model}'...[/dim]")
    if not provider.probe():
        console.print(f"[red]Model '{config.model}' is installed but failed to load.[/red]")
        console.print("  • Your backend/model version may be incompatible or too old.")
        console.print(
            "  • Pick a different model: [cyan]anyextrator suggest-model[/cyan]"
        )
        console.print(f"[bold]Installed models:[/bold] {', '.join(installed)}")
        return False
    return True


# ----------------------------------------------------------------------
# process
# ----------------------------------------------------------------------


def process_single_document(
    doc: Any,
    pipeline: ProcessingPipeline,
) -> DocumentResult:
    return pipeline.process_document(doc.path, display_name=doc.display_name)


def _finalize(config: Config, keep_temp: bool) -> None:
    temp_file = config.temp_output_file()
    if not Path(temp_file).exists():
        logger.info("No incremental results to finalize")
        return
    success = finalize_json(
        temp_file,
        config.output_file,
        include_ocr_text=config.include_ocr_text,
    )
    if not success:
        return

    if config.output_jsonl:
        finalize_jsonl(
            temp_file,
            config.output_jsonl,
            include_ocr_text=config.include_ocr_text,
        )

    if config.output_csv:
        write_csv(
            iter_jsonl(temp_file),
            config.output_csv,
            config.extractors,
        )

    if config.output_txt:
        write_txt(
            iter_jsonl(temp_file),
            config.output_txt,
            config.extractors,
        )

    if config.output_db:
        if write_dataset(iter_jsonl(temp_file), config.output_db):
            stats = dataset_stats(config.output_db)
            console.print(
                "[bold]Dataset updated:[/bold] "
                + ", ".join(f"{k}={v}" for k, v in stats.items())
            )

    if not keep_temp:
        remove_temp_file(temp_file)


def _effective_log_level(args: argparse.Namespace, config: Config) -> str:
    level = getattr(args, "log_level", None)
    if level:
        return str(level).upper()
    if getattr(args, "verbose", False):
        return "DEBUG"
    if getattr(args, "quiet", False):
        return "WARNING"
    return config.log_level


def cmd_process(args: argparse.Namespace) -> int:
    try:
        config = load_config(getattr(args, "config", None))
        config = apply_cli_overrides(config, args)
    except Exception as exc:
        console.print(f"[red]Invalid configuration:[/red] {exc}")
        logger.error("Invalid configuration: %s", exc)
        return 1

    setup_logging(
        level=_effective_log_level(args, config),
        use_rich=True,
        log_file=config.log_file,
    )

    logger.info(
        "%s v%s — provider=%s model=%s strategy=%s",
        __title__,
        __version__,
        config.provider,
        config.model,
        config.strategy,
    )
    logger.info("Extractors: %s", ", ".join(config.extractors))

    limits = ArchiveLimits(
        max_members=config.max_archive_members,
        max_member_bytes=int(config.max_archive_bytes_mb * 1024 * 1024),
        max_total_bytes=int(config.max_archive_bytes_mb * 1024 * 1024),
    )
    discovery = DocumentDiscovery(
        config.input_folder,
        recursive=config.recursive,
        include_archives=config.include_archives,
        max_archive_depth=config.max_archive_depth,
        limits=limits,
        include_patterns=config.include_patterns or None,
        exclude_patterns=config.exclude_patterns or None,
        max_file_size_bytes=int(config.max_file_size_mb * 1024 * 1024),
        deduplicate=config.deduplicate_content,
    )

    try:
        iterator = iter(discovery)

        processed = (
            load_processed_files(config.session_file) if args.resume else set()
        )
        if not args.resume:
            remove_temp_file(config.temp_output_file())
            clear_session_file(config.session_file)

        # --------------------------------------------------------------
        # Dry run
        # --------------------------------------------------------------
        if getattr(args, "dry_run", False):
            limit = getattr(args, "limit", None)
            seen = 0
            printed = 0
            skipped = 0
            for doc in iterator:
                if doc.display_name in processed:
                    skipped += 1
                    continue
                if limit is not None and seen >= limit:
                    break
                seen += 1
                if printed < 500:
                    console.print(f"  • {doc.display_name}")
                    printed += 1
                elif printed == 500:
                    console.print("[dim]  … more documents (output truncated)[/dim]")
                    printed += 1
            if seen == 0:
                console.print("[yellow]No new supported documents found.[/yellow]")
            else:
                console.print(
                    f"[green]Dry run:[/green] {seen} document(s) would be processed"
                    + (f" ({skipped} already processed)" if skipped else "")
                )
            return 0

        # --------------------------------------------------------------
        # Peek first pending document so empty runs don't touch providers
        # --------------------------------------------------------------
        skipped = 0
        first_doc = None
        for doc in iterator:
            if doc.display_name in processed:
                skipped += 1
                continue
            first_doc = doc
            break
        if first_doc is None:
            if skipped:
                console.print(
                    f"[green]All {skipped} document(s) already processed.[/green]"
                )
            else:
                console.print("[yellow]No supported documents found.[/yellow]")
            return 0

        # --------------------------------------------------------------
        # Provider setup
        # --------------------------------------------------------------
        provider: BaseOCRProvider | None = None
        if config.strategy != "regex":
            try:
                provider = get_provider(config)
            except Exception as exc:
                console.print(f"[red]Could not initialize provider '{config.provider}':[/red] {exc}")
                logger.error("Could not initialize provider '%s': %s", config.provider, exc)
                return 1
            if not provider.health_check():
                console.print(f"[red]Provider '{config.provider}' health check failed.[/red]")
                logger.error("Provider '%s' health check failed", config.provider)
                provider.close()
                return 1
            if not _preflight_model(provider, config):
                provider.close()
                return 1

        max_workers = config.max_workers
        if provider is not None and not provider.is_thread_safe and max_workers > 1:
            logger.warning(
                "Provider '%s' is not thread-safe; forcing max_workers=1", config.provider
            )
            max_workers = 1
        max_in_flight = config.max_in_flight or max_workers * 4
        max_in_flight = max(max_workers, max_in_flight)

        extractor_registry = build_extractor_registry(config.custom_regex)
        pipeline = ProcessingPipeline(provider, extractor_registry, config)
        temp_file = config.temp_output_file()
        limit = getattr(args, "limit", None)
        if limit is not None and limit < 0:
            limit = 0

        def pending_docs() -> Iterator[Any]:
            yield first_doc
            nonlocal skipped
            for doc in iterator:
                if doc.display_name in processed:
                    skipped += 1
                    continue
                yield doc

        source = pending_docs()
        processed_count = 0
        success_count = 0
        cached_count = 0
        failed_docs: list[str] = []
        engine = config.provider if provider is not None else "regex-only"
        executor = ThreadPoolExecutor(max_workers=max_workers)
        pending: dict[Any, Any] = {}

        def submit_more() -> None:
            while len(pending) < max_in_flight:
                if limit is not None and processed_count + len(pending) >= limit:
                    break
                try:
                    doc = next(source)
                except StopIteration:
                    break
                except Exception as exc:
                    logger.error("Discovery failed: %s", exc)
                    break
                future = executor.submit(
                    pipeline.process_document, doc.path, doc.display_name
                )
                pending[future] = doc

        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                task = progress.add_task(f"Processing with {engine}...", total=None)
                submit_more()
                while pending:
                    done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                    for future in done:
                        doc = pending.pop(future)
                        processed_count += 1
                        try:
                            result = future.result()
                            append_jsonl(result, temp_file)
                            if result.status == "success":
                                success_count += 1
                                save_processed_file(config.session_file, doc.display_name)
                            else:
                                failed_docs.append(doc.display_name)
                                logger.warning(
                                    "Document failed: %s — %s",
                                    doc.display_name,
                                    result.error,
                                )
                            if getattr(result, "cached", False):
                                cached_count += 1
                        except Exception as exc:
                            failed_docs.append(doc.display_name)
                            logger.error("Document crashed: %s — %s", doc.display_name, exc)
                        description = (
                            f"Processed {processed_count} document(s) with {engine} "
                            f"({success_count} ok"
                            + (f", {cached_count} cached" if cached_count else "")
                            + (f", {len(failed_docs)} failed" if failed_docs else "")
                            + ")"
                        )
                        progress.update(task, description=description)
                    submit_more()
        finally:
            executor.shutdown(wait=True)
            if provider is not None:
                provider.close()
            pipeline.close()

        if processed_count == 0:
            console.print("[yellow]No documents processed.[/yellow]")
            return 0

        if failed_docs:
            console.print(
                f"[yellow]{len(failed_docs)} document(s) failed/will be retried next run.[/yellow]"
            )
        console.print(
            f"[green]Processed {processed_count} document(s):[/green] "
            f"{success_count} succeeded"
            + (f", {cached_count} from cache" if cached_count else "")
            + (f", {len(failed_docs)} failed" if failed_docs else "")
        )

        _finalize(config, config.keep_temp)
        return 0
    finally:
        discovery.close()


# ----------------------------------------------------------------------
# list-models
# ----------------------------------------------------------------------


def cmd_list_models(args: argparse.Namespace) -> int:
    try:
        config = load_config(getattr(args, "config", None))
    except Exception as exc:
        console.print(f"[red]Invalid configuration:[/red] {exc}")
        return 1

    updates: dict[str, Any] = {}
    if getattr(args, "provider", None):
        updates["provider"] = args.provider
    if getattr(args, "ollama_url", None):
        updates["ollama_url"] = args.ollama_url
    if getattr(args, "llama_cpp_url", None):
        updates["llama_cpp_url"] = args.llama_cpp_url
    if getattr(args, "base_url", None):
        updates["base_url"] = args.base_url
    if updates:
        try:
            config = Config.model_validate({**config.model_dump(), **updates})
        except Exception as exc:
            console.print(f"[red]Invalid provider configuration:[/red] {exc}")
            return 1

    available = list_available_providers()
    console.print(f"[bold]Available providers:[/bold] {', '.join(available)}")

    try:
        provider = get_provider(config)
    except Exception as exc:
        console.print(f"[red]Could not initialize provider '{config.provider}':[/red] {exc}")
        return 1

    try:
        if not provider.health_check():
            console.print(f"[red]Provider '{config.provider}' is not reachable.[/red]")
            return 1
        models = provider.list_models()
    finally:
        provider.close()

    if models is None:
        console.print(
            f"[yellow]Provider '{config.provider}' does not support model listing.[/yellow]"
        )
    elif not models:
        console.print(f"[yellow]No models found for provider '{config.provider}'.[/yellow]")
    else:
        console.print(f"[bold]Models for {config.provider}:[/bold]")
        for model in models:
            console.print(f"  • {model}")
    return 0


# ----------------------------------------------------------------------
# list-providers
# ----------------------------------------------------------------------


def cmd_list_providers() -> int:
    table = Table(title=f"{__title__} — Supported Providers")
    table.add_column("Provider", style="bold")
    table.add_column("Type")
    table.add_column("Vision")
    table.add_column("Text AI")
    table.add_column("API Key")
    table.add_column("Default model")
    for name in list_provider_names():
        spec = PROVIDER_SPECS[name]
        table.add_row(
            name,
            "generic" if spec.kind == "generic" else ("local" if spec.local else "cloud"),
            "yes" if spec.vision else "no",
            "yes" if spec.text_extraction else "no",
            "required" if spec.requires_api_key else "not needed",
            spec.default_model,
        )
    console.print(table)
    console.print(
        "\n[dim]Local platforms: ollama, llama.cpp, LM Studio, vLLM, LocalAI, Tesseract OCR, "
        "GOT-OCR 2.0. Cloud platforms use env keys (OPENAI_API_KEY, ANTHROPIC_API_KEY, "
        "GEMINI_API_KEY, ...).[/dim]"
    )
    return 0


# ----------------------------------------------------------------------
# suggest-model
# ----------------------------------------------------------------------


def cmd_suggest_model(args: argparse.Namespace) -> int:
    gpus = detect_gpus()
    if gpus:
        console.print("[bold]Detected GPUs:[/bold]")
        for gpu in gpus:
            free = f", {gpu.vram_free_gb} GB free" if gpu.vram_free_gb is not None else ""
            console.print(
                f"  • {gpu.name} — {gpu.vram_total_gb} GB VRAM{free} [dim]({gpu.source})[/dim]"
            )
        console.print(f"[bold]Usable VRAM budget:[/bold] {usable_vram_gb(gpus):.1f} GB")
    else:
        console.print(
            "[yellow]No GPU detected — suggesting CPU-friendly models only.[/yellow]"
        )

    installed: list[str] = []
    try:
        config = Config.model_validate(
            {
                "provider": "ollama",
                "ollama_url": getattr(args, "ollama_url", None) or "http://127.0.0.1:11434",
            }
        )
        provider = get_provider(config)
        try:
            if provider.health_check():
                installed = provider.list_models() or []
        finally:
            provider.close()
    except Exception as exc:
        logger.debug("Could not query installed Ollama models: %s", exc)

    if installed:
        console.print(f"[bold]Installed Ollama models:[/bold] {', '.join(installed)}")

    suggestions = suggest_models(installed_models=installed, gpus=gpus)
    text_model = suggestions["text"]
    vision_model = suggestions["vision"]

    console.print()
    if text_model:
        console.print(
            "[bold green]Recommended for PII text extraction (ai/ai_regex):[/bold green]"
        )
        console.print(f"  • {text_model.name} — ~{text_model.vram_gb} GB VRAM. {text_model.note}")
        if text_model.name not in installed:
            console.print(f"    Install with: [cyan]ollama pull {text_model.name}[/cyan]")
    if vision_model:
        console.print("[bold green]Recommended for OCR of scanned docs/images:[/bold green]")
        console.print(
            f"  • {vision_model.name} — ~{vision_model.vram_gb} GB VRAM. {vision_model.note}"
        )
        if vision_model.name not in installed:
            console.print(f"    Install with: [cyan]ollama pull {vision_model.name}[/cyan]")

    console.print(
        "\n[dim]Ollama: anyextrator --provider ollama --model <name> --strategy ai_regex[/dim]"
    )
    console.print(
        "[dim]llama.cpp: llama-server -m model.gguf --port 8080, then "
        "anyextrator --provider llama_cpp --strategy ai_regex[/dim]"
    )
    return 0


# ----------------------------------------------------------------------
# list-extractors
# ----------------------------------------------------------------------


def cmd_list_extractors() -> int:
    console.print("[bold]Built-in deterministic regex extractors:[/bold]")
    for name in BUILTIN_EXTRACTORS:
        console.print(f"  • {name}")
    console.print("\n[bold]AI-extractable PII fields (strategy ai/ai_regex):[/bold]")
    for name, description in AI_FIELD_DESCRIPTIONS.items():
        console.print(f"  • {name} — {description}")
    console.print(
        "\n[dim]Custom extractors can be added via custom_regex in config.json "
        "or --custom-regex NAME=PATTERN.[/dim]"
    )
    return 0


# ----------------------------------------------------------------------
# doctor
# ----------------------------------------------------------------------


def cmd_doctor(args: argparse.Namespace) -> int:
    checks: list[tuple[str, str, str]] = []

    def add(status: str, name: str, detail: str) -> None:
        checks.append((status, name, detail))

    # Python version
    if sys.version_info >= (3, 10):
        add("OK", "Python", f"{sys.version.split()[0]}")
    else:
        add("FAIL", "Python", f"{sys.version.split()[0]} (requires >= 3.10)")

    # Required packages
    for label, module_name in (
        ("pydantic", "pydantic"),
        ("rich", "rich"),
        ("requests", "requests"),
        ("PyMuPDF", "pymupdf"),
        ("Pillow", "PIL"),
    ):
        try:
            importlib.import_module(module_name)
            add("OK", f"Dependency: {label}", "installed")
        except Exception:
            if module_name == "pymupdf":
                try:
                    importlib.import_module("fitz")
                    add("OK", f"Dependency: {label}", "installed (legacy module name)")
                    continue
                except Exception:
                    pass
            add("FAIL", f"Dependency: {label}", "missing")

    # Optional packages / tools
    for label, module_name in (
        ("py7zr (.7z archives)", "py7zr"),
        ("rarfile (.rar archives)", "rarfile"),
    ):
        try:
            importlib.import_module(module_name)
            add("OK", f"Optional: {label}", "installed")
        except Exception:
            add("WARN", f"Optional: {label}", "not installed (feature disabled)")

    if shutil.which("tesseract"):
        add("OK", "Optional: Tesseract OCR", "tesseract binary found")
    else:
        add(
            "WARN",
            "Optional: Tesseract OCR",
            "tesseract binary not found (use Ollama/llama.cpp vision or install tesseract-ocr)",
        )

    # Config
    config: Config | None = None
    try:
        config = load_config(getattr(args, "config", None))
        if getattr(args, "provider", None):
            config = Config.model_validate(
                {**config.model_dump(), "provider": args.provider, "model": None}
            )
        add("OK", "Configuration", "valid")
    except Exception as exc:
        add("FAIL", "Configuration", str(exc))

    # GPU summary
    try:
        gpus = detect_gpus()
        if gpus:
            detail = ", ".join(
                f"{gpu.name} ({gpu.vram_total_gb} GB)" for gpu in gpus
            )
            add("OK", "GPU", detail)
        else:
            add("WARN", "GPU", "none detected (CPU inference only)")
    except Exception as exc:
        add("WARN", "GPU", f"detection failed: {exc}")

    if config is not None:
        input_path = Path(config.input_folder)
        if input_path.exists():
            add("OK", "Input path", str(input_path))
        else:
            add("WARN", "Input path", f"{input_path} does not exist yet")

        # Output directory writability
        try:
            out_parent = Path(config.output_file).parent
            out_parent.mkdir(parents=True, exist_ok=True)
            writable = os.access(out_parent, os.W_OK)
            add(
                "OK" if writable else "FAIL",
                "Output directory",
                f"{out_parent} {'writable' if writable else 'not writable'}",
            )
        except Exception as exc:
            add("FAIL", "Output directory", str(exc))

        # Provider checks
        if config.strategy == "regex":
            add("OK", "Provider", "strategy=regex (no provider required)")
        else:
            try:
                provider = get_provider(config)
            except Exception as exc:
                add("FAIL", "Provider", f"{config.provider}: {exc}")
            else:
                try:
                    if provider.health_check():
                        add("OK", "Provider health", f"{config.provider} reachable")
                        models = provider.list_models()
                        if models is not None:
                            if config.model and not _model_matches(config.model, models):
                                add(
                                    "FAIL",
                                    "Model availability",
                                    f"'{config.model}' not found; available: "
                                    f"{', '.join(models[:10]) or 'none'}",
                                )
                            else:
                                add("OK", "Model availability", str(config.model))
                        if not getattr(args, "no_probe", False) and provider.probe():
                            add("OK", "Model probe", f"{config.model} responded")
                        elif not getattr(args, "no_probe", False):
                            add("FAIL", "Model probe", f"{config.model} failed to respond")
                    else:
                        add(
                            "FAIL",
                            "Provider health",
                            f"{config.provider} unreachable or misconfigured",
                        )
                finally:
                    provider.close()

    table = Table(title=f"{__title__} {__version__} — Doctor")
    table.add_column("Status")
    table.add_column("Check")
    table.add_column("Detail")
    styles = {"OK": "green", "WARN": "yellow", "FAIL": "red"}
    failures = 0
    for status, name, detail in checks:
        if status == "FAIL":
            failures += 1
        style = styles.get(status, "white")
        table.add_row(f"[{style}]{status}[/{style}]", name, detail)
    console.print(table)
    if failures:
        console.print(f"[red]Doctor found {failures} failure(s).[/red]")
        return 1
    console.print("[green]Doctor checks passed.[/green]")
    return 0


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    if argv is None:
        argv = sys.argv[1:]

    known_commands = (
        "process",
        "list-models",
        "list-providers",
        "suggest-model",
        "list-extractors",
        "doctor",
    )
    argv = list(argv)
    if not argv:
        argv = ["process"]
    elif any(token in known_commands for token in argv):
        pass
    elif argv[0] in ("-h", "--help", "--version"):
        pass
    else:
        argv.insert(0, "process")

    args = parser.parse_args(argv)

    setup_logging(level=logging.INFO, use_rich=True)

    if args.command is None or args.command == "process":
        return cmd_process(args)
    if args.command == "list-models":
        return cmd_list_models(args)
    if args.command == "list-providers":
        return cmd_list_providers()
    if args.command == "suggest-model":
        return cmd_suggest_model(args)
    if args.command == "list-extractors":
        return cmd_list_extractors()
    if args.command == "doctor":
        return cmd_doctor(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
