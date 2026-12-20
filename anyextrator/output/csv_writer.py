"""Streaming CSV and flat text output writers."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)


def write_csv(
    records: Iterable[dict[str, Any]],
    output_file: str | Path,
    extractor_names: list[str],
) -> bool:
    """Write a flat CSV of all extraction matches, streaming record by record."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    try:
        with open(output_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["filename", "page", "type", "value"]
            )
            writer.writeheader()
            for record in records:
                filename = record.get("filename", record.get("pdf_filename", ""))
                for page in record.get("pages", []) or []:
                    page_num = str(page.get("page", ""))
                    extractions = page.get("extractions", {}) or {}
                    for extractor in extractor_names:
                        for value in extractions.get(extractor, []) or []:
                            writer.writerow(
                                {
                                    "filename": filename,
                                    "page": page_num,
                                    "type": extractor,
                                    "value": value,
                                }
                            )
                            row_count += 1
        logger.info("Wrote CSV to %s (%s rows)", output_path, row_count)
        return True
    except OSError as exc:
        logger.error("Failed to write CSV to %s: %s", output_path, exc)
        return False


def write_txt(
    records: Iterable[dict[str, Any]],
    output_file: str | Path,
    extractor_names: list[str],
) -> bool:
    """Write a deduplicated flat list of extraction values (streaming)."""
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    values: list[str] = []
    for record in records:
        for page in record.get("pages", []) or []:
            extractions = page.get("extractions", {}) or {}
            for extractor in extractor_names:
                for value in extractions.get(extractor, []) or []:
                    key = f"{extractor}:{value}"
                    if key not in seen:
                        seen.add(key)
                        values.append(value)
    try:
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(values))
            if values:
                handle.write("\n")
        logger.info("Wrote TXT to %s (%s unique values)", output_path, len(values))
        return True
    except OSError as exc:
        logger.error("Failed to write TXT to %s: %s", output_path, exc)
        return False
