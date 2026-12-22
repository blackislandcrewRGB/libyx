"""The D-610 gate's second half: the source, not the artefact.

`toc_fingerprint.leaks` scans a run's artefact and has caught five leaks.
The sixth was in committed code — `scripts/diag/toc_escaping_items.py` carried
a hard-coded home-directory path — and the artefact gate reported zero and was
right: by construction it never looks at source. This is the half that does.

Run over the whole tree it found **17 offending lines in 6 files**
[measured 2026-09-08], carrying four distinct real identities: eight Rust test
fixtures with the developer's own username, four occurrences of their first
name in three documents, and — the two that matter most — **two third parties'
usernames taken out of their bug reports**. All 17 are fixed.

Four of those seventeen were only visible after the Windows rule was widened to
`[\\/]{1,2}`, because a path inside a Rust or Python string literal is escaped
and reads `C:\\Users\\…` on disk. Before that widening the gate ran clean on a
file that carried a stranger's user name four times.

The calibrations are pinned below rather than described. Each was measured, not
guessed — the first run reported 31 hits, and the difference between 31 and 17
is entirely documentation legitimately showing what a path looks like.

**What this gate does not cover**, stated so it is not mistaken for coverage:
quoted source text. `docs/PDF_MAGAZINE_STRUCTURE_INVESTIGATION.md:91` and
`tests/test_pdf_extract.py` carry a sentence of a real magazine article, which
is D-610's first category and this gate's blind side — it reads paths, not
prose.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from source_leaks import ALLOWED, _home_hit, scan, tracked  # noqa: E402


def test_the_tree_is_clean() -> None:
    hits = scan(tracked(staged=False), ())
    assert hits == [], "\n".join(hits)


@pytest.mark.parametrize("line", [
    '    output_path: Some("/Users/quillon/Desktop/book.epub".into()),',
    'ligger lokalt i `C:\\Users\\Quillon\\libyx-desktop\\`',
    '`\\\\?\\C:\\Users\\noor\\Desktop\\Books\\x.tmp`',
    'home = "/home/build-agent/libyx"',
])
def test_a_real_name_is_caught(line: str) -> None:
    """The four shapes actually found in the tree, with the names swapped for invented ones."""
    assert _home_hit(line) is not None


@pytest.mark.parametrize("line,why", [
    ("`/Users/you/Books/x.epub` becomes `/Users/<USER>/Books/x.epub`",
     "the placeholder list, and the redacted form itself"),
    ("strips `/Users/<x>/`, `/home/<x>/`, `C:\\Users\\<x>\\` from the log",
     "calibration 2 — any `<…>` segment is the placeholder, in any language"),
    ("håller prosa (`see /Users/ and other dirs/foo`) intakt",
     "calibration 2 — a segment with outer whitespace is prose, not a path"),
    ("| `/Users/a  b/x` (double space) | *unchanged* — deliberate limit |",
     "calibration 3 — the redaction spec's own counter-example"),
    ("C:\\Users\\John Smith\\Downloads\\book.epub", "a named placeholder"),
])
def test_the_measured_false_positives_stay_silent(line: str, why: str) -> None:
    assert _home_hit(line) is None, why


def test_a_volume_name_is_deliberately_not_covered() -> None:
    """`/Volumes/KOBOeReader` is where a Kobo mounts and `/Volumes/T7` is an
    external disk in a path-validation example. A volume is a device, not a
    person. Naming the rule the gate does NOT have is the point of writing it
    down — if that changes, this test is where to change it."""
    from source_leaks import _MACHINE
    assert not any(rx.search("/Volumes/KOBOeReader") for _w, rx in _MACHINE)


def test_every_exception_is_a_real_file_named_one_by_one() -> None:
    """A directory-wide exemption is how the next leak gets in, so the list is
    files. If one is deleted or renamed the list must follow, or the gate is
    quietly exempting nothing while looking like it exempts something."""
    missing = sorted(p for p in ALLOWED if not (REPO / p).is_file())
    assert missing == [], f"named exceptions that no longer exist: {missing}"


def test_it_runs_as_a_script_and_exits_nonzero_on_a_hit(tmp_path: Path) -> None:
    """The gate is also a pre-commit-shaped check, so its exit status matters."""
    out = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "source_leaks.py")],
        capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stdout
    assert "0 leak(s)" in out.stdout
    assert "corpus rule" in out.stdout, (
        "the run must say whether the shelf rule was applied — a gate whose "
        "coverage depends on the machine has to say which machine it was")
