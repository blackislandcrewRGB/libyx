"""A resumed run proposes a file name that belongs to its own book (D-703).

Ron's report: two books translated at once, both cancelled, both resumed from
the Library with a new model, both finished — and one file on disk, with both
Library cards revealing it. `docs/OUTPUT_PATH_COLLISION_INVESTIGATION.md` traced
it to the destination being the one value in the chain not derived from the
book, and to the Save dialog's default changing basis between the two runs:

    fresh run    <picked file name> (Language).epub   next to the source file
    resumed run  <book title>       (Language).epub   in Downloads

Two books distinct as files can share a title, and Downloads is the same folder
for both — so Resume could propose one destination for two books, with nothing
downstream to notice. This file pins the half that removes the surprise (the
proposal now carries the author, and is legal as a file name); the half that
makes it safe regardless is `tests/test_output_path_claim.py`.

`proposedSaveName` and `safeFileBase` are executed, not read: a second copy of
a sanitising regex in a test is a second rule, and this repo has shipped that
defect before (D-240).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_TS = _ROOT / "src" / "main.ts"
_EN = _ROOT / "src" / "i18n" / "locales" / "en.json"


def _fn(name: str) -> str:
    src = _TS.read_text(encoding="utf-8")
    start = src.index(f"function {name}(")
    return src[start:src.index("\n}\n", start)] + "\n}\n"


def _harness(cases: list[dict]) -> list[str]:
    """Run the app's own two functions over `cases` in node.

    The signatures are re-declared untyped (node does not read TypeScript); the
    BODIES are untouched, which is the point.
    """
    proposed = _fn("proposedSaveName").replace(
        "function proposedSaveName(displayName: string, reuseEpubId: string | undefined,\n"
        "                          targetLabel: string): string {",
        "function proposedSaveName(displayName, reuseEpubId, targetLabel) {")
    safe = _fn("safeFileBase").replace(
        "function safeFileBase(s: string): string {",
        "function safeFileBase(s) {")
    script = (
        "let pendingReuseSave = null;\n"
        + proposed + safe
        + "const cases = " + json.dumps(cases) + ";\n"
        + "const out = cases.map(c => {\n"
        + "  pendingReuseSave = c.save ?? null;\n"
        + "  return proposedSaveName(c.display, c.reuse ?? undefined, c.lang);\n"
        + "});\n"
        + "console.log(JSON.stringify(out));\n"
    )
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True,
                         encoding="utf-8", timeout=30, check=True)
    return json.loads(out.stdout.strip())


needs_node = pytest.mark.skipif(
    not shutil.which("node"), reason="node not on PATH")


@needs_node
def test_two_books_with_one_title_no_longer_propose_one_file():
    """The measured case: one shelf, three cards, one title (D-703 §3.3)."""
    got = _harness([
        {"display": "Hatchet", "reuse": "aaa",
         "save": {"epubId": "aaa", "name": "Ned Calder - Hatchet"}, "lang": "Swedish"},
        {"display": "Hatchet", "reuse": "bbb",
         "save": {"epubId": "bbb", "name": "Evan Marsh - Hatchet"}, "lang": "Swedish"},
    ])
    assert got == ["Ned Calder - Hatchet (Swedish).epub", "Evan Marsh - Hatchet (Swedish).epub"]
    assert got[0] != got[1]


@needs_node
def test_a_stale_proposal_is_never_used_for_another_book():
    """The pair carries its epub_id so a leftover cannot cross over.

    This is the defect class the investigation found next door (§4.2): the
    retry path binds its book out of module globals that two concurrent runs
    share. A save name is the same kind of value, so it is stored with the book
    it was composed for and ignored for any other.
    """
    got = _harness([
        # the proposal belongs to book aaa; the run is book bbb
        {"display": "Crossbow", "reuse": "bbb",
         "save": {"epubId": "aaa", "name": "Ned Calder - Hatchet"}, "lang": "Swedish"},
        # …and with no proposal at all, the screen's own name still works
        {"display": "Crossbow", "reuse": "bbb", "save": None, "lang": "Swedish"},
    ])
    assert got == ["Crossbow (Swedish).epub", "Crossbow (Swedish).epub"]


@needs_node
def test_a_fresh_run_keeps_the_picked_file_s_name():
    """No reuse id → the picked file names the output, `.epub` not doubled."""
    got = _harness([
        {"display": "Hatchet - Ned Calder.epub", "reuse": None, "save": None,
         "lang": "Swedish"},
    ])
    assert got == ["Hatchet - Ned Calder (Swedish).epub"]


@needs_node
def test_a_title_with_a_colon_cannot_name_a_windows_file():
    """A real book on the measured shelf carries one.

    "The Book: On the Rule Against Asking Who You Are" reached the dialog
    verbatim on the reuse path, and `<>:"/\\|?*` is not legal in a Windows
    filename — so the proposal was not merely ugly, it was unopenable.
    """
    got = _harness([
        {"display": "x", "reuse": "aaa", "lang": "Swedish",
         "save": {"epubId": "aaa",
                  "name": 'Avery W. Stone - The Book: On the "Rule"/Asking'}},
    ])
    assert got == ["Avery W. Stone - The Book On the RuleAsking (Swedish).epub"]
    assert not set(got[0]) & set('<>:"/\\|?*')


@needs_node
def test_an_empty_name_still_names_something():
    """A title that sanitises away must not produce " (Swedish).epub"."""
    got = _harness([
        {"display": "...", "reuse": "aaa", "lang": "Swedish",
         "save": {"epubId": "aaa", "name": '::://'}},
    ])
    assert got == ["output (Swedish).epub"]


def test_the_refusal_string_is_translatable_and_names_the_file():
    """The guard's message reaches the user through the i18n catalog.

    `_refuse_if_output_claimed` sends `error.outputPathClaimed` with a
    `filename` param; `resolveError` renders the key and falls back to the
    English text only when the key is missing.
    """
    en = json.loads(_EN.read_text(encoding="utf-8"))
    msg = en["error.outputPathClaimed"]
    assert "{{filename}}" in msg
    sidecar = (_ROOT / "cli" / "sidecar.py").read_text(encoding="utf-8")
    assert '"error.outputPathClaimed", filename=name' in sidecar
