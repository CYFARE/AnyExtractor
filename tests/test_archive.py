"""Tests for archive decompression and recursive discovery."""

import tarfile
import zipfile

from anyextrator.core.archive import discover_documents


def test_discovers_plain_documents(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.csv").write_text("x,y")
    (tmp_path / "ignore.bin").write_bytes(b"\x00")

    found, temp_dir = discover_documents(tmp_path)
    try:
        names = {d.display_name for d in found}
        assert "a.txt" in names
        assert "sub/b.csv" in names
        assert not any("ignore.bin" in n for n in names)
    finally:
        if temp_dir:
            temp_dir.cleanup()


def test_non_recursive_skips_subfolders(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.txt").write_text("world")

    found, temp_dir = discover_documents(tmp_path, recursive=False)
    try:
        assert {d.display_name for d in found} == {"a.txt"}
    finally:
        if temp_dir:
            temp_dir.cleanup()


def test_zip_archive_expanded(tmp_path):
    with zipfile.ZipFile(tmp_path / "data.zip", "w") as zf:
        zf.writestr("inner/emails.txt", "a@b.com")
        zf.writestr("inner/notes.md", "# hi")

    found, temp_dir = discover_documents(tmp_path)
    try:
        names = {d.display_name for d in found}
        assert "data.zip!inner/emails.txt" in names
        assert "data.zip!inner/notes.md" in names
        # Extracted files must exist on disk.
        for d in found:
            assert (d.path)
            with open(d.path) as f:
                assert f.read()
    finally:
        if temp_dir:
            temp_dir.cleanup()


def test_nested_archive_expanded(tmp_path):
    inner_zip = tmp_path / "inner.zip"
    with zipfile.ZipFile(inner_zip, "w") as zf:
        zf.writestr("secret.txt", "hidden@example.com")
    with zipfile.ZipFile(tmp_path / "outer.zip", "w") as zf:
        zf.write(inner_zip, "inner.zip")

    found, temp_dir = discover_documents(tmp_path)
    try:
        names = {d.display_name for d in found}
        assert "outer.zip!inner.zip!secret.txt" in names
    finally:
        if temp_dir:
            temp_dir.cleanup()


def test_tar_archive_expanded(tmp_path):
    txt = tmp_path / "doc.txt"
    txt.write_text("tar content")
    with tarfile.open(tmp_path / "bundle.tar.gz", "w:gz") as tf:
        tf.add(txt, arcname="doc.txt")

    found, temp_dir = discover_documents(tmp_path)
    try:
        names = {d.display_name for d in found}
        assert "doc.txt" in names
        assert "bundle.tar.gz!doc.txt" in names
    finally:
        if temp_dir:
            temp_dir.cleanup()


def test_zip_slip_rejected(tmp_path):
    with zipfile.ZipFile(tmp_path / "evil.zip", "w") as zf:
        zf.writestr("../../evil.txt", "nope")

    found, temp_dir = discover_documents(tmp_path)
    try:
        assert found == []
        assert not (tmp_path.parent / "evil.txt").exists()
    finally:
        if temp_dir:
            temp_dir.cleanup()


def test_archives_disabled(tmp_path):
    with zipfile.ZipFile(tmp_path / "data.zip", "w") as zf:
        zf.writestr("inner.txt", "x")

    found, temp_dir = discover_documents(tmp_path, include_archives=False)
    try:
        assert found == []
        assert temp_dir is None
    finally:
        if temp_dir:
            temp_dir.cleanup()
