"""Tests for the AnyExtrator CLI."""

from __future__ import annotations

import json

import pytest

from anyextrator.cli import apply_cli_overrides, build_arg_parser, main
from anyextrator.config import Config


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "AnyExtrator 1.0.0" in out
    assert "Extract From Any Document Type" in out


def test_cli_list_providers(capsys):
    assert main(["list-providers"]) == 0
    out = capsys.readouterr().out
    for name in ("ollama", "llama_cpp", "openai", "anthropic", "gemini", "tesseract"):
        assert name in out


def test_cli_list_extractors(capsys):
    assert main(["list-extractors"]) == 0
    out = capsys.readouterr().out
    assert "email" in out
    assert "crypto_wallet" in out
    assert "full_name" in out


def test_cli_process_regex_end_to_end(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text("Contact alice@example.com or 555-123-4567")
    output = tmp_path / "out.json"
    session = tmp_path / "session.log"
    missing_config = tmp_path / "no-config.json"

    code = main(
        [
            "process",
            "--config",
            str(missing_config),
            "--strategy",
            "regex",
            "--input-folder",
            str(docs),
            "--output-file",
            str(output),
            "--session-file",
            str(session),
            "--extractors",
            "email",
            "--no-resume",
            "--quiet",
        ]
    )
    assert code == 0
    data = json.loads(output.read_text())
    assert len(data) == 1
    assert data[0]["filename"] == "note.txt"
    assert data[0]["pages"][0]["extractions"]["email"] == ["alice@example.com"]
    assert "note.txt" in session.read_text()


def test_cli_dry_run_does_not_write_output(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("hello")
    output = tmp_path / "out.json"
    code = main(
        [
            "process",
            "--config",
            str(tmp_path / "no-config.json"),
            "--strategy",
            "regex",
            "--input-folder",
            str(docs),
            "--output-file",
            str(output),
            "--session-file",
            str(tmp_path / "session.log"),
            "--dry-run",
            "--quiet",
        ]
    )
    assert code == 0
    assert not output.exists()


def test_cli_custom_regex_override():
    parser = build_arg_parser()
    args = parser.parse_args(["process", "--custom-regex", r"case=Case\s+#\d+"])
    cfg = apply_cli_overrides(Config(), args)
    assert cfg.custom_regex == {"case": r"Case\s+#\d+"}


def test_cli_invalid_custom_regex_rejected():
    parser = build_arg_parser()
    args = parser.parse_args(["process", "--custom-regex", "broken"])
    with pytest.raises(ValueError):
        apply_cli_overrides(Config(), args)


def test_cli_provider_override_normalizes_alias():
    parser = build_arg_parser()
    args = parser.parse_args(["process", "--provider", "llama-cpp", "--strategy", "regex"])
    cfg = apply_cli_overrides(Config(), args)
    assert cfg.provider == "llama_cpp"
    assert cfg.model == "ggml-org/GLM-OCR-GGUF"
