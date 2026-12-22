"""The import can be taken out of Libyx as an EPUB.

A PDF import is the expensive half of getting a book in: the conversion, then
Detect chapters, then whatever the reader corrected in Proof & Fix. All of it
lives in `source.epub` inside Libyx's own folder, reachable only through Libyx
and only while the book stays in the library. A reader who wanted to translate
next month, on another machine, or with something else, had to keep the PDF and
do the whole import again.

Pinned here:
  * it is a COPY, byte for byte — `source.epub` shares an inode with
    `{stem}.epub` in a conversion folder, and handing out one end of that link
    would make the reader's file change under them on the next correction;
  * a missing source says so instead of writing an empty file;
  * the button is offered only for a book Libyx converted, and the Rust command
    refuses a folder that is not Libyx's.
"""

from __future__ import annotations

import importlib.util
import re
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sidecar():
    spec = importlib.util.spec_from_file_location("sc_export", REPO / "cli/sidecar.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _book(root: Path) -> Path:
    """A minimal but real EPUB, so the copy is of something openable."""
    src = root / "source.epub"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml", "<container/>")
        z.writestr("EPUB/book.xhtml", "<html><body><p>text</p></body></html>")
    return src


def test_the_exported_file_is_the_working_book_byte_for_byte(sidecar, tmp_path):
    src = _book(tmp_path)
    out = tmp_path / "out" / "Book.epub"

    res = sidecar._export_source_impl(str(tmp_path), str(out))

    assert res["ok"] is True, res
    assert out.read_bytes() == src.read_bytes()
    assert res["bytes"] == out.stat().st_size


def test_it_is_a_copy_and_not_a_link(sidecar, tmp_path):
    """A conversion folder holds the book under two names hard-linked to one
    inode. Exporting one end of that link would make the reader's saved file
    change the next time they corrected a paragraph here."""
    src = _book(tmp_path)
    out = tmp_path / "out.epub"
    sidecar._export_source_impl(str(tmp_path), str(out))

    assert out.stat().st_ino != src.stat().st_ino, "the export shares an inode"
    src.write_bytes(b"the book was edited afterwards")
    assert out.read_bytes() != src.read_bytes(), "the export followed the edit"


def test_a_missing_source_says_so(sidecar, tmp_path):
    out = tmp_path / "out.epub"
    res = sidecar._export_source_impl(str(tmp_path), str(out))

    assert res["ok"] is False
    assert "could not be found" in res["error"]
    assert not out.exists(), "an empty file was left behind"


def test_the_destination_directory_is_created(sidecar, tmp_path):
    _book(tmp_path)
    out = tmp_path / "a" / "b" / "c.epub"
    assert sidecar._export_source_impl(str(tmp_path), str(out))["ok"] is True
    assert out.is_file()


# ── the surfaces that fail silently ─────────────────────────────────────────

def test_the_rust_command_is_gated_and_registered():
    """`is_editable_root` is what stops an arbitrary path being handed to a
    command that writes wherever it is told, and an unregistered command is a
    button that throws on click."""
    rs = (REPO / "src-tauri/src/lib.rs").read_text(encoding="utf-8")
    body = rs.split("async fn export_source(", 1)[1].split("\n}\n", 1)[0]
    assert "is_editable_root" in body, "export_source accepts any folder"
    assert re.search(r"^\s+export_source,$", rs, re.M), \
        "export_source is not in the invoke_handler"


def test_the_sidecar_subcommand_exists():
    sc = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    assert '"export-source",' in sc
    assert 'if args.command == "export-source":' in sc, "the subcommand is never dispatched"


def test_the_button_is_hidden_for_a_book_libyx_did_not_convert():
    """A reader who imported their own EPUB already has one. Offering to hand
    it back is noise, and `proofRoot` is the thing that tells them apart."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    assert "proofExportBtn.hidden = !proofRoot" in ts


def test_every_new_string_is_in_the_catalogue():
    import json
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    for key in ("proof.exportSource", "proof.exportSource.title",
                "proof.exportSource.busy", "proof.exportSource.done",
                "proof.exportSource.failed"):
        assert key in en, f"{key} missing from en.json"
