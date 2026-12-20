"""Resume session management."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()


def load_processed_files(session_file: str | Path) -> set[str]:
    """Load the set of previously successfully processed document names."""
    processed: set[str] = set()
    path = Path(session_file)
    if not path.exists():
        logger.info("No session file found at %s; starting fresh.", path)
        return processed
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                name = line.strip()
                if name:
                    processed.add(name)
        logger.info("Loaded %s processed files from %s", len(processed), path)
    except OSError as exc:
        logger.error("Could not read session file %s: %s", path, exc)
    return processed


def save_processed_file(session_file: str | Path, filename: str) -> None:
    """Append a successfully processed filename to the session log."""
    try:
        path = Path(session_file)
        if path.parent and str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, open(path, "a", encoding="utf-8") as handle:
            handle.write(filename + "\n")
    except OSError as exc:
        logger.error("Failed to write %s to session file %s: %s", filename, session_file, exc)


def clear_session_file(session_file: str | Path) -> None:
    """Reset the resume session log (used by --no-resume fresh runs)."""
    path = Path(session_file)
    if path.exists():
        try:
            path.write_text("", encoding="utf-8")
            logger.info("Cleared session file %s", path)
        except OSError as exc:
            logger.warning("Could not clear session file %s: %s", path, exc)


def is_processed(session_file: str | Path, filename: str) -> bool:
    return filename in load_processed_files(session_file)
