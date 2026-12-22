"""`zip_delta` must survive a `zip` field that is not a list of entries.

The comparator produces the numbers the whole TOC batch is judged on, and it
crashed on the one pair that mattered: three books whose `written` block went
from a single error string to real bytes. `walk` hands the field down as
`'<absent>'` when one side has no `zip` at all, and the old comprehension
indexed `e[1]` on every element — over a string that is a one-character slice,
so it raised `IndexError: string index out of range` naming nothing.

Fixed in `f0466e7d`; unpinned until here. A comparator without a test is a
measuring instrument nobody has measured.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def zip_delta():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diag"))
    return importlib.import_module("toc_fingerprint_diff").zip_delta


ENTRIES = [["mimetype", "aaaaaaaaaaaaaaaa", 0],
           ["OEBPS/toc.ncx", "bbbbbbbbbbbbbbbb", 8]]


def test_absent_on_one_side_does_not_raise(zip_delta) -> None:
    """The exact shape `walk` produces when a book's block is an error dict."""
    out = zip_delta("<absent>", ENTRIES)
    assert out and isinstance(out, list)
    assert "a list of entries" in out[0]
    assert "<absent>" in out[0]


def test_the_crash_is_the_regression(zip_delta) -> None:
    """A one-character string is what took the old comprehension down.

    `'<absent>'` iterates to single characters, so `e[0]` succeeded and `e[1]`
    raised. Any string on either side must now be described, never indexed.
    """
    for side in ("x", "", "ValueError: no such file"):
        assert zip_delta(side, ENTRIES)
        assert zip_delta(ENTRIES, side)


def test_a_dict_side_is_described_too(zip_delta) -> None:
    assert zip_delta({"error": "EpubParseError"}, ENTRIES)


def test_two_lists_still_name_the_entries(zip_delta) -> None:
    """The fix must not have cost the comparator its actual job."""
    changed = [ENTRIES[0], ["OEBPS/toc.ncx", "cccccccccccccccc", 8]]
    assert zip_delta(ENTRIES, changed) == ["~OEBPS/toc.ncx"]
    assert zip_delta(ENTRIES, ENTRIES[:1]) == ["-OEBPS/toc.ncx"]
    assert zip_delta(ENTRIES[:1], ENTRIES) == ["+OEBPS/toc.ncx"]


def test_a_malformed_entry_is_skipped_not_raised(zip_delta) -> None:
    assert zip_delta([[], ENTRIES[0], "junk"], ENTRIES[:1]) == []


# ── `--expect` reaches the read-side sweep too (D-646) ──────────────────────


def _run(tmp_path, before, after, expect=None):
    import json
    import subprocess
    import sys as _sys

    repo = Path(__file__).resolve().parents[1]
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(before), encoding="utf-8")
    b.write_text(json.dumps(after), encoding="utf-8")
    cmd = [_sys.executable, str(repo / "scripts/diag/toc_fingerprint_diff.py"),
           str(a), str(b)]
    if expect is not None:
        e = tmp_path / "expect.txt"
        e.write_text("\n".join(expect) + "\n", encoding="utf-8")
        cmd += ["--expect", str(e)]
    # The script prints "—" and "…". On Windows a piped child writes the locale
    # code page, the UTF-8 decode fails in communicate()'s reader thread, and
    # stdout comes back None — an assertion reading "None" with no output.
    import os
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env)
    return proc.returncode, proc.stdout


def _pair(sweep_error):
    base = {"_meta": {"git": "x"}, "_prompts": {},
            "_all": {"A.epub": {"error": "before"}},
            "A.epub": {"read": 1}}
    after = {"_meta": {"git": "y"}, "_prompts": {},
             "_all": {"A.epub": {"error": sweep_error}},
             "A.epub": {"read": 2}}
    return base, after


def test_a_predicted_sweep_change_is_not_a_failure(tmp_path):
    """It used to be, unconditionally.

    A change that touches the read side moves `_all` for the same books it
    moves in the deep sample. The prediction named them and the verdict still
    said "NOT as predicted", because any `_all` movement failed on its own
    line. An instrument that cannot express a prediction it was handed teaches
    you to ignore its verdict.
    """
    before, after = _pair("after")
    code, out = _run(tmp_path, before, after, expect=["A.epub"])
    assert code == 0, out
    assert "as predicted" in out and "NOT as predicted" not in out


def test_an_unpredicted_sweep_change_still_stops(tmp_path):
    before, after = _pair("after")
    code, out = _run(tmp_path, before, after, expect=["B.epub"])
    assert code == 1, out
    assert "NOT as predicted" in out


def test_without_a_prediction_any_sweep_change_stops(tmp_path):
    before, after = _pair("after")
    code, out = _run(tmp_path, before, after)
    assert code == 1, out
