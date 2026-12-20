"""Streaming JSON/JSONL output writers."""

from __future__ import annotations

import json
import logging
import os
import textwrap
import threading
from pathlib import Path
from typing import Any, Iterator

from anyextrator.models import DocumentResult

logger = logging.getLogger(__name__)

_WRITE_LOCK = threading.Lock()


def append_jsonl(result: DocumentResult, temp_file: str | Path) -> bool:
    """Append a single document result to the incremental JSONL file."""
    path = Path(temp_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        line = json.dumps(result.to_dict(include_ocr_text=True), ensure_ascii=False)
        with _WRITE_LOCK, open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return True
    except OSError as exc:
        logger.error("Failed to append result to %s: %s", path, exc)
        return False


def iter_jsonl(temp_file: str | Path) -> Iterator[dict[str, Any]]:
    """Stream valid records from a JSONL file (skips malformed lines)."""
    path = Path(temp_file)
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping invalid JSONL line in %s: %s", path, exc)
                continue
            if isinstance(record, dict):
                yield record


def read_jsonl(temp_file: str | Path) -> list[dict[str, Any]]:
    """Read all valid records from a JSONL file."""
    return list(iter_jsonl(temp_file))


def clean_record(
    record: dict[str, Any], include_ocr_text: bool = False
) -> dict[str, Any] | None:
    """Normalize one raw document record into the public JSON output shape."""
    if record.get("status") == "failed":
        return None
    cleaned_pages: list[dict[str, Any]] = []
    for page in record.get("pages", []) or []:
        if page.get("status") != "success":
            continue
        extractions = page.get("extractions", {}) or {}
        if not any(extractions.values()):
            continue
        entry: dict[str, Any] = {
            "page": page.get("page"),
            "extractions": extractions,
        }
        if include_ocr_text and page.get("ocr_text"):
            entry["ocr_text"] = page["ocr_text"]
        if page.get("used_embedded_text"):
            entry["used_embedded_text"] = page.get("used_embedded_text", False)
        cleaned_pages.append(entry)
    if not cleaned_pages:
        return None
    cleaned: dict[str, Any] = {
        "filename": record.get("filename", record.get("pdf_filename", "")),
        "file_type": record.get("file_type", "unknown"),
    }
    if record.get("entities"):
        cleaned["entities"] = record["entities"]
    cleaned["pages"] = cleaned_pages
    return cleaned


def iter_cleaned_records(
    temp_file: str | Path, include_ocr_text: bool = False
) -> Iterator[dict[str, Any]]:
    """Stream normalized public records from the incremental JSONL file."""
    for record in iter_jsonl(temp_file):
        cleaned = clean_record(record, include_ocr_text=include_ocr_text)
        if cleaned is not None:
            yield cleaned


def finalize_json(
    temp_file: str | Path,
    output_file: str | Path,
    include_ocr_text: bool = False,
) -> bool:
    """Stream cleaned records from temp JSONL into a final JSON array."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    try:
        with open(output_path, "w", encoding="utf-8") as out:
            out.write("[")
            for record in iter_cleaned_records(temp_file, include_ocr_text=include_ocr_text):
                if count:
                    out.write(",\n")
                else:
                    out.write("\n")
                rendered = json.dumps(record, indent=2, ensure_ascii=False)
                out.write(textwrap.indent(rendered, "  "))
                count += 1
            if count:
                out.write("\n")
            out.write("]\n")
        logger.info(
            "Wrote final JSON to %s (%s documents with matches)", output_path, count
        )
        return True
    except OSError as exc:
        logger.error("Failed to write final JSON to %s: %s", output_path, exc)
        return False


def finalize_jsonl(
    temp_file: str | Path,
    output_file: str | Path,
    include_ocr_text: bool = False,
) -> bool:
    """Write cleaned records as newline-delimited JSON (streaming)."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    try:
        with open(output_path, "w", encoding="utf-8") as out:
            for record in iter_cleaned_records(temp_file, include_ocr_text=include_ocr_text):
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
        logger.info("Wrote cleaned JSONL to %s (%s documents)", output_path, count)
        return True
    except OSError as exc:
        logger.error("Failed to write JSONL to %s: %s", output_path, exc)
        return False


def remove_temp_file(temp_file: str | Path) -> None:
    path = Path(temp_file)
    if path.exists():
        try:
            os.remove(path)
            logger.info("Removed temp file %s", path)
        except OSError as exc:
            logger.warning("Could not remove temp file %s: %s", path, exc)
