"""Tests for app.path_redact.redact_paths.

The module has no production caller — `src-tauri/src/lib.rs::redact_paths` is the
copy the bug-report command runs. So the last test in this file matters more than
all the others: it compares the two implementations' regex literals, because they
had already drifted (Windows drive letter) with both suites green.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.path_redact import _PATTERNS, redact_paths


def test_macos_path() -> None:
    assert redact_paths("/Users/alice/Documents/book.epub") == "/Users/<USER>/Documents/book.epub"


def test_linux_path() -> None:
    assert redact_paths("/home/alice/Downloads/x") == "/home/<USER>/Downloads/x"


def test_windows_backslash() -> None:
    assert redact_paths(r"C:\Users\bob\Desktop\file.txt") == r"C:\Users\<USER>\Desktop\file.txt"


def test_windows_forward_slash() -> None:
    assert redact_paths("C:/Users/bob/Desktop/file.txt") == "C:/Users/<USER>/Desktop/file.txt"


def test_windows_case_insensitive() -> None:
    assert redact_paths(r"c:\users\eve\Documents\x") == r"c:\users\<USER>\Documents\x"


def test_nested_macos_path() -> None:
    src = "/Users/alice/Library/Application Support/Libyx/sidecar.log"
    expected = "/Users/<USER>/Library/Application Support/Libyx/sidecar.log"
    assert redact_paths(src) == expected


def test_no_paths_unchanged() -> None:
    assert redact_paths("Hello world, no paths here") == "Hello world, no paths here"


def test_multiple_users_in_one_string() -> None:
    src = "open '/Users/alice/foo.epub' or '/Users/bob/bar.epub'"
    expected = "open '/Users/<USER>/foo.epub' or '/Users/<USER>/bar.epub'"
    assert redact_paths(src) == expected


def test_path_inside_traceback_line() -> None:
    src = '  File "/Users/alice/Library/Application Support/Libyx/cli/sidecar.py", line 42'
    expected = '  File "/Users/<USER>/Library/Application Support/Libyx/cli/sidecar.py", line 42'
    assert redact_paths(src) == expected


def test_bare_prefix_without_trailing_slash_unchanged() -> None:
    # Per spec: trailing separator required. "/Users/alice" alone stays as-is.
    assert redact_paths("/Users/alice") == "/Users/alice"


def test_username_with_dot_and_dash() -> None:
    src = "/Users/john.doe-2/Documents/x"
    expected = "/Users/<USER>/Documents/x"
    assert redact_paths(src) == expected


def test_empty_string() -> None:
    assert redact_paths("") == ""


# ── the username is not always a run of non-whitespace ─────────────────────


@pytest.mark.parametrize("src,expected", [
    # "First Last" is the default Windows profile-folder name for an account
    # named that way, and it used to pass through the bug report verbatim.
    (r"C:\Users\John Smith\Downloads\book.epub",
     r"C:\Users\<USER>\Downloads\book.epub"),
    ("C:/Users/John Smith/Downloads/book.epub",
     "C:/Users/<USER>/Downloads/book.epub"),
    ("/Users/John Smith/Downloads/book.epub",
     "/Users/<USER>/Downloads/book.epub"),
    ("/home/john smith/books/x.epub", "/home/<USER>/books/x.epub"),
    # any number of single spaces
    (r"C:\Users\Ada King Lovelace\x.epub", r"C:\Users\<USER>\x.epub"),
    # a path followed by prose on the same line still ends at the separator
    ("wrote /Users/John Smith/x.epub in 3s", "wrote /Users/<USER>/x.epub in 3s"),
])
def test_username_with_spaces(src: str, expected: str) -> None:
    assert redact_paths(src) == expected


@pytest.mark.parametrize("src", [
    # A segment may not *start* with a space — that is what keeps prose out.
    "see /Users/ and other dirs/foo",
    "the /Users/ dir and /tmp/x",
    # A doubled space is deliberately out of scope (docstring): allowing runs of
    # whitespace is where over-redaction starts.
    "/Users/a  b/x",
])
def test_spaces_do_not_turn_prose_into_a_path(src: str) -> None:
    assert redact_paths(src) == src


# ── any drive letter, not just C: ──────────────────────────────────────────


@pytest.mark.parametrize("src,expected", [
    (r"D:\Users\alice\Desktop\book.epub", r"D:\Users\<USER>\Desktop\book.epub"),
    ("E:/Users/bob/Downloads/test.epub", "E:/Users/<USER>/Downloads/test.epub"),
    (r"z:\users\eve\x", r"z:\users\<USER>\x"),
    (r"\\?\C:\Users\alice\x.epub", r"\\?\C:\Users\<USER>\x.epub"),
])
def test_non_c_drive(src: str, expected: str) -> None:
    """A profile redirected to a second drive is ordinary on a small-SSD box.

    lib.rs had this since it was widened to `[A-Za-z]:`; this module stayed on a
    hardcoded `C:` and nothing compared them. See the mirror test below.
    """
    assert redact_paths(src) == expected


# ── the mirror ─────────────────────────────────────────────────────────────


def _rust_literals() -> list[str]:
    """The four `Regex::new(r"…")` literals inside lib.rs's `redact_paths`."""
    src = (Path(__file__).resolve().parents[1]
           / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
    start = src.index("fn redact_paths(text: &str) -> String {")
    end = src.index("\nfn ", start + 1)
    body = src[start:end]
    lits = re.findall(r'Regex::new\(r"(.*?)"\)', body)
    assert len(lits) == 4, f"expected 4 regex literals in redact_paths, found {len(lits)}"
    return lits


def test_the_rust_mirror_uses_the_same_patterns() -> None:
    """lib.rs::redact_paths is the copy that runs; this module is the spelling.

    They drifted before: the Windows patterns were widened to any drive letter in
    Rust (with a test) while Python stayed pinned to `C:`, and both suites were
    green the whole time. Compare the literals so a future one-sided edit is a
    red test rather than a silent privacy regression. `(?i)` on the Rust side maps
    to re.IGNORECASE on ours; nothing else may differ.
    """
    for rust, py in zip(_rust_literals(), _PATTERNS):
        want_ignorecase = rust.startswith("(?i)")
        rust_body = rust[4:] if want_ignorecase else rust
        assert rust_body == py.pattern, (
            f"redact_paths mirror drift:\n  lib.rs : {rust_body}\n  python : {py.pattern}"
        )
        has_ignorecase = bool(py.flags & re.IGNORECASE)
        assert has_ignorecase == want_ignorecase, (
            f"{py.pattern}: lib.rs case-insensitive={want_ignorecase}, "
            f"python re.IGNORECASE={has_ignorecase}"
        )


def test_both_mirrors_allow_a_spaced_segment() -> None:
    """A behavioural restatement of the pattern comparison above.

    Kept separate because the literal diff would also pass if BOTH sides
    regressed to `[^/\\s]+` together, and this is the property that actually
    protects the bug report.
    """
    for lit in _rust_literals():
        assert "(?: " in lit, f"lib.rs pattern lost its spaced-segment clause: {lit}"
    for pat in _PATTERNS:
        assert "(?: " in pat.pattern, f"python pattern lost its spaced-segment clause: {pat.pattern}"
