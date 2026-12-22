"""A recorded exception must not carry the shelf it was raised on.

`scripts/diag/toc_fingerprint.py` records the exception a book raises as a
fingerprint field, and several of those quote a path. `errstr` exists to make
that string stable and safe, and its docstring says it removes "a developer's
library path — and, in the filename, a book title" (D-610).

It substituted the corpus ROOT and stopped, so what stayed in the artefact was
`<corpus>/<category folder>/<author>-<title>.epub` — the shelf's structure and
the book's own name, which is the part that identifies anything. Three books of
the reference library record such an error, so no green run ever showed it.

This is the fifth time this class has been found. Pinned here rather than
argued in a docstring again.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def errstr(tmp_path_factory):
    """Import the probe against a throwaway corpus root.

    The module reads `LIBYX_CORPUS` at import time (`corpus.roots()` exits
    without it), so the test names its own shelf instead of depending on the
    developer's.
    """
    shelf = tmp_path_factory.mktemp("shelf") / "Books"
    shelf.mkdir()
    os.environ["LIBYX_CORPUS"] = str(shelf)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diag"))
    mod = importlib.import_module("toc_fingerprint")
    importlib.reload(mod)
    return mod.errstr, str(shelf)


def test_the_whole_path_goes_not_just_the_root(errstr) -> None:
    fn, shelf = errstr
    exc = OSError(
        f"Failed to open EPUB '{shelf}/Non-fiction/2. Medium (35-75k words)/"
        "An Author-A Title.epub': KeyError: \"no item named 'META-INF/x.xml'\"")
    got = fn(exc, 300)
    assert "<corpus>/<book>" in got
    for leaked in (shelf, "Non-fiction", "2. Medium", "An Author", "A Title"):
        assert leaked not in got, f"{leaked!r} survived into the artefact"


def test_the_diagnosis_survives(errstr) -> None:
    """Redaction that took the error with it would be a different bug: the
    exception is recorded *because* a book that cannot be processed is
    fingerprinted by what it raises."""
    fn, shelf = errstr
    got = fn(OSError(f"Failed to open EPUB '{shelf}/A/B.epub': KeyError: \"no rootfile\""), 300)
    assert "OSError" in got and "no rootfile" in got


def test_a_temporary_path_is_still_normalised(errstr) -> None:
    """The other half of the function, unchanged: a `mkdtemp` path differs
    between two runs of one tree, which is a determinism problem rather than a
    privacy one."""
    fn, _ = errstr
    got = fn(OSError("Failed to open EPUB '/private/var/folders/9m/x/T/tmpab12/out.epub': boom"), 300)
    assert "<tmp>/out.epub" in got and "tmpab12" not in got


def test_a_message_with_no_path_is_left_alone(errstr) -> None:
    fn, _ = errstr
    assert fn(ValueError("No translatable chapters found in doc_items"), 300) == (
        "ValueError: No translatable chapters found in doc_items")


# ── the third redaction: a path INSIDE the book (D-646) ─────────────────────


def test_an_internal_item_path_is_redacted(errstr) -> None:
    """A book's own file names can carry the book's content.

    The offence measured in the corpus artefact was an image named for two
    people, a city and a date range. It is not an absolute path and not a
    `.epub` name, so neither this function's corpus substitution nor `leaks()`
    ever saw it.
    """
    fn, _ = errstr
    got = fn(KeyError(
        "There is no item named "
        "'OEBPS/images/12_-_Stephanie_and_John_in_San_Francisco_(c._1979).jpg' "
        "in the archive"), 300)
    for leaked in ("Stephanie", "John", "San_Francisco", "1979", "OEBPS"):
        assert leaked not in got, f"{leaked!r} survived into the artefact"


def test_the_extension_and_a_stable_id_survive(errstr) -> None:
    """Wholesale redaction that took the diagnosis with it would be the wrong
    trade: a missing `.js` and a missing `.ncx` are different failures, and two
    errors about the same item must still read as the same item — the field is
    compared between two runs."""
    fn, _ = errstr
    one = fn(KeyError("There is no item named 'js/kobo.js' in the archive"), 300)
    two = fn(KeyError("no item named 'js/kobo.js' anywhere"), 300)
    assert ".js" in one and "kobo" not in one
    assert one.split("<item:")[1][:4] == two.split("<item:")[1][:4]
    assert fn(KeyError("named 'toc.ncx'"), 300).endswith(".ncx'\"")


def test_a_book_file_name_is_not_an_item(errstr) -> None:
    """`.epub` stays out of the item vocabulary on purpose: a book file name is
    the shelf's business and is redacted as a corpus path, not as an item."""
    fn, shelf = errstr
    got = fn(OSError(f"Failed to open EPUB '{shelf}/A/An Author-A Title.epub'"), 300)
    assert "<corpus>/<book>" in got and "<item:" not in got


def test_ordinary_prose_in_an_error_is_left_alone(errstr) -> None:
    fn, _ = errstr
    got = fn(ValueError("No translatable chapters found in doc_items"), 300)
    assert got == "ValueError: No translatable chapters found in doc_items"
