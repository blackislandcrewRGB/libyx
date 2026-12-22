"""The fingerprint artefact must not carry the machine it was measured on.

D-610's fourth rule — no paths or names out of a single machine — has been
broken five times in this area, and every instance was found by a person
reading an artefact, never by a test. A diff cannot find one: two runs that
leak identically diff clean, which is exactly the state a leak lives in.

`leaks()` is the standing check, so it gets the test the five instances never
had. The shelf tokens are injected rather than read from `LIBYX_CORPUS`, so the
assertions are about the rule and not about whoever runs them.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def fp(tmp_path_factory):
    shelf = tmp_path_factory.mktemp("shelf") / "Books"
    shelf.mkdir()
    os.environ.setdefault("LIBYX_CORPUS", str(shelf))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diag"))
    return importlib.import_module("toc_fingerprint")


SHELF = ("Skönlitteratur", "2. Mellan (35-75k ord)")


def test_a_clean_artefact_reports_nothing(fp) -> None:
    clean = {
        "_meta": {"corpus": 1003, "git": "0" * 40,
                  "files": ["Some Author - Some Title.epub"],
                  "unreadable": ["Another.epub"]},
        "Some Author - Some Title.epub": {
            "prune": {"href": "OEBPS/Text/chapter_007.xhtml"},
            "written": {"zip": [["OEBPS/toc.ncx", "abc", 8]], "has_ncx": True},
            "reread": {"error": "EpubParseError: <corpus>/<book>"},
        },
        "_all": {"Another.epub": {"n": 0, "depth": 0}},
    }
    assert fp.leaks(clean, SHELF) == []


def test_the_fifth_instance_would_have_failed_here(fp) -> None:
    """`errstr` substituted the root and left the shelf standing behind it."""
    leaked = {"B.epub": {"reread": {
        "error": "EpubParseError: <corpus>/Skönlitteratur/2. Mellan (35-75k "
                 "ord)/Some Author - Some Title.epub"}}}
    found = fp.leaks(leaked, SHELF)
    assert len(found) == 1
    assert "the shelf" in found[0]
    assert "B.epub.reread.error" in found[0]


def test_an_absolute_path_is_caught_without_knowing_the_shelf(fp) -> None:
    for text in ("/Users/someone/Books/x.xhtml",
                 "FileNotFoundError: /var/folders/ab/cd/T/tmpq1w2/preview.epub",
                 "~/Books/thing"):
        assert fp.leaks({"B.epub": {"written": {"error": text}}}, SHELF)


def test_an_epub_name_in_a_value_is_caught(fp) -> None:
    """Nothing inside a book names another book: an `.epub` in a value is the
    shelf, whatever path-shaped text surrounds it."""
    assert fp.leaks({"B.epub": {"prune": {"href": "Some Author - Title.epub"}}},
                    SHELF)


def test_the_index_fields_are_not_leaks(fp) -> None:
    """The artefact is keyed by book by construction. If the index counted, the
    check would fire on every run and be turned off within a day."""
    assert fp.leaks({"_meta": {"files": ["A - B.epub"],
                               "unreadable": ["C.epub"],
                               "outputs_without_ncx": ["D.epub"],
                               "sample": {"included_missing": ["E.epub"]}}},
                    SHELF) == []


def test_dict_keys_are_never_checked(fp) -> None:
    assert fp.leaks({"Some Author - Title.epub": {"written": {"has_ncx": True}}},
                    SHELF) == []


# ── the two calibrations, measured on the D-629 pair ────────────────────────
#
# A guard that fires on every clean run gets switched off within a day, so
# both of these are pinned rather than left to the next person to rediscover.


def test_a_category_name_inside_a_chapter_title_is_not_the_shelf(fp) -> None:
    """A bare substring test reported 41 offences on the D-629 pair and all 41
    were one folder named `Meditation` matching chapter titles. The token has
    to be delimited the way a path delimits it."""
    titles = {"B.epub": {"read_true": {"entries": [
        ["L", "c1.xhtml", "The River Meditation"],
        ["L", "c2.xhtml", "Eight Meditation: Watching Ourselves Practice"]]}}}
    assert fp.leaks(titles, ("Meditation", "Skönlitteratur")) == []
    # …and the same word as a folder someone walked into still is.
    assert fp.leaks({"B.epub": {"written": {"error": "no such file: "
                                            "<corpus>/Meditation/x.xhtml"}}},
                    ("Meditation",))


def test_the_harness_own_output_names_are_not_the_shelf(fp) -> None:
    """`<tmp>/preview.epub` is a constant of this probe inside a directory
    `errstr` already redacted. Six of the corpus's error strings are exactly
    that, and none of them says anything about a machine."""
    for own in ("preview.epub", "out.epub", "harvest-delivered.epub",
                "pdf-magazine.epub", "fixture.pdf"):
        assert fp.leaks({"B.epub": {"reread": {"error":
            f"EpubParseError: Failed to open EPUB '<tmp>/{own}': KeyError"}}},
            SHELF) == [], own
    # A book file that is NOT ours still reports, even in a redacted path.
    assert fp.leaks({"B.epub": {"reread": {"error":
        "EpubParseError: Failed to open EPUB '<tmp>/Some Author - Title.epub'"}}},
        SHELF)


def test_a_windows_path_is_caught(fp) -> None:
    """Windows is Fas 2 and CI already builds for it, so an artefact can be
    produced on a machine none of the POSIX rules can see."""
    for text in (r"FileNotFoundError: C:\Users\someone\Books\x.epub",
                 r"\Users\someone\Books", "%USERPROFILE%\\Books"):
        assert fp.leaks({"B.epub": {"written": {"error": text}}}, SHELF), text


def test_what_the_gate_does_not_look_for(fp) -> None:
    """The exclusions, asserted so "0 leaks" cannot be read as "0 of everything".

    Each of these IS a D-610 concern and each passes this gate. They are listed
    in D-632; this is the executable half of that list, so a later reader who
    trusts the zero can see exactly what the zero covers.
    """
    # A book's own chapter titles are in the artefact by design — the whole
    # projection is titles — and no rule can tell one from a made-up string.
    assert fp.leaks({"B.epub": {"read_true": {"entries": [
        ["L", "c1.xhtml", "A real chapter of a real book"]]}}}, SHELF) == []
    # A key is never checked, so a leak that lived in one would pass.
    assert fp.leaks({"/Users/someone/Books/x.epub": {"written": {}}}, SHELF) == []
    # Numbers are never checked, and a corpus size is library statistics.
    assert fp.leaks({"_meta": {"corpus": 1003}}, SHELF) == []
    # Nothing is decoded first.
    assert fp.leaks({"B.epub": {"written": {
        "error": "L1VzZXJzL3NvbWVvbmUvQm9va3M="}}}, SHELF) == []


# ── retention (S4) ──────────────────────────────────────────────────────────


def test_prune_keeps_the_newest_of_each_label(fp, tmp_path) -> None:
    """Per LABEL, not in total. Keeping the newest N overall would happily keep
    six `before`s and no `after`, and what a later session needs back is a
    comparable pair."""
    import os

    made = []
    for i, (label, stamp) in enumerate([
        ("before", 1), ("before", 2), ("before", 3), ("before", 4), ("before", 5),
        ("after", 1), ("after", 2),
        ("control", 1),
    ]):
        path = tmp_path / f"{'%012x' % i}_{label}.json"
        path.write_text("{}")
        os.utime(path, (stamp, stamp))
        made.append(path)

    removed = fp.prune(tmp_path, keep=3)
    left = sorted(p.name for p in tmp_path.glob("*.json"))
    assert len(removed) == 2, removed          # the two oldest `before`s
    assert sum(1 for n in left if n.endswith("_before.json")) == 3
    assert sum(1 for n in left if n.endswith("_after.json")) == 2
    assert sum(1 for n in left if n.endswith("_control.json")) == 1


def test_prune_is_never_called_on_write(fp) -> None:
    """The failure this directory exists to prevent is an artefact vanishing
    between the run that made it and the question that needed it. A cleanup on
    write is exactly how that happens again — a `--label after` run would
    delete the `after` of the pair being compared.

    **Parsed, not grepped.** This asserted the literal `if args.prune:` and
    broke the moment a second flag was added (`--prune-only`), which is a
    change that does not weaken the invariant at all. A test that pins the
    spelling of a condition rather than the condition fails on correct work,
    and a test that fails on correct work gets deleted.
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(fp.main).lstrip())
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call)
             and getattr(node.func, "id", None) == "prune"]
    assert calls, "nothing calls prune() — the flag has stopped working"

    guarded = []
    for branch in ast.walk(tree):
        if not isinstance(branch, ast.If):
            continue
        flags = {node.attr for node in ast.walk(branch.test)
                 if isinstance(node, ast.Attribute)
                 and getattr(node.value, "id", None) == "args"}
        if not flags or not flags <= {"prune", "prune_only"}:
            continue
        guarded += [node for node in ast.walk(branch) if node in calls]
    assert len(guarded) == len(calls), (
        "prune() is reachable without an explicit --prune flag; the whole "
        "point is that deleting a proof is a decision a person makes")


def test_prune_also_bounds_the_directory_as_a_whole(fp, tmp_path) -> None:
    """The per-label clause alone is worth nothing under real usage.

    Measured the day it was written: session 368 left 11 artefacts under 11
    distinct labels, so a cap of three per label removed exactly zero files and
    the directory sat at 335 MB. A rule a person defeats by naming runs
    descriptively — which is what `--label` exists to encourage — is not a
    retention policy.
    """
    import os

    for i in range(20):
        path = tmp_path / f"{'%012x' % i}_label{i}.json"
        path.write_text("{}")
        os.utime(path, (i, i))
    removed = fp.prune(tmp_path, keep=3, keep_total=12)
    assert len(removed) == 8, removed
    left = sorted(p.name for p in tmp_path.glob("*.json"))
    assert len(left) == 12
    # oldest-first: labels 0..7 go, 8..19 stay
    assert all(int(n.split("_label")[1].split(".")[0]) >= 8 for n in left)


# ── retention: the cap has to bind on something (D-640) ─────────────────────

def test_retention_is_silent_at_or_under_the_cap(fp, tmp_path) -> None:
    for i in range(fp.KEEP_TOTAL):
        (tmp_path / f"{i}.json").write_text("{}")
    assert fp.retention_pressure(tmp_path) == ""


def test_retention_says_so_when_the_directory_is_over(fp, tmp_path) -> None:
    """`--prune` is never automatic and must stay that way — losing an artefact
    between the run that made it and the question that needed it once cost a
    full-corpus re-run. Measured, though: the directory went 14 → 12 when the
    flag was passed and back to 14 three runs later, because the cap only binds
    in the moment someone types it. So the run tells the person."""
    for i in range(fp.KEEP_TOTAL + 1):
        (tmp_path / f"{i}.json").write_text("{}")
    line = fp.retention_pressure(tmp_path)
    assert "over the cap" in line and "--prune" in line
    assert f"{fp.KEEP_TOTAL + 1} artefacts" in line
    assert "Nothing is deleted automatically" in line


def test_retention_counts_only_artefacts(fp, tmp_path) -> None:
    for i in range(fp.KEEP_TOTAL + 5):
        (tmp_path / f"{i}.txt").write_text("not an artefact")
    assert fp.retention_pressure(tmp_path) == ""
