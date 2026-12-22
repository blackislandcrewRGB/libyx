"""The footnote-marker guard on the TRANSLATE path.

`_lost_link_text` has guarded polish since 60e55cd. It was never mounted on
translate, and the library shows what that cost: 349 blocks in 7 delivered
books lost a note marker, 6 of the 8 affected books on Mistral
(docs/STRUCTURE_FIDELITY_INVESTIGATION.md §4.1).

Where it is mounted matters as much as that it is. On translate a rejected
block is routed to phase-2 rescue for another attempt — cheap. On the rescue
FALLBACK a rejection means the paragraph ships in English, which is a worse
outcome for the reader than one missing note number, so the guard is
deliberately absent there. These tests pin both halves of that decision.

No LLM calls.
"""
from __future__ import annotations

import ast
from pathlib import Path

from lxml import etree

from app.batch_marker import extract_chapter_markers, reinsert_translations

_REPO = Path(__file__).resolve().parents[1]

NOTE = '<a href="../Text/Notes.xhtml#introe12" id="introen12">12</a>'
NOTE_EMPTY = '<a href="../Text/Notes.xhtml#introe12" id="introen12"></a>'

_CHAPTER = (
    '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
    '<p>There was a short silence. "Good heavens," Vale said. "Thanks, Tim."{note}'
    " Councils took action.</p>"
    "<p>A second paragraph with no marker at all.</p>"
    "</body></html>"
)


def _chapter(note: str = NOTE):
    """(elements, root) as the batch path itself produces them."""
    elements, _marked, root = extract_chapter_markers(
        _CHAPTER.format(note=note).encode("utf-8")
    )
    return elements, root


# ── batch path: reinsert_translations routes the block to rescue ─────────────

def test_batch_reinsert_routes_a_dropped_marker_to_rescue():
    """The real shape from We Trusted the Children: the Swedish comes back
    fluent and complete, minus the note number."""
    elements, root = _chapter()
    translated = {
        0: ('Det blev tyst en stund. "Kors", sa Vale. "Tack, Tim." '
            "Nämnderna vidtog åtgärder."),
        1: "Ett andra stycke helt utan markör.",
    }
    _copy, _new, missing = reinsert_translations(root, elements, translated)
    assert missing == [0]


def test_batch_reinsert_catches_the_emptied_marker_too():
    """The anchor survives, the number does not — invisible to every
    structural check."""
    elements, root = _chapter()
    translated = {
        0: f'Det blev en kort paus.{NOTE_EMPTY} Nämnderna vidtog åtgärder.',
        1: "Ett andra stycke helt utan markör.",
    }
    _copy, _new, missing = reinsert_translations(root, elements, translated)
    assert missing == [0]


def test_batch_reinsert_accepts_a_retypeset_marker():
    """Moving the marker or wrapping it in <sup> is not a loss — the
    destination is what may not change. This must not cost a rescue call."""
    elements, root = _chapter()
    translated = {
        0: (f'Det blev tyst en stund. "Kors", sa Vale.<sup>{NOTE}</sup> '
            "Nämnderna vidtog åtgärder."),
        1: "Ett andra stycke helt utan markör.",
    }
    _copy, _new, missing = reinsert_translations(root, elements, translated)
    assert missing == []


def test_batch_reinsert_leaves_marker_free_blocks_alone():
    """A book without footnotes must not pay anything for this guard."""
    elements, root = _chapter(note="")
    translated = {0: "Helt omskrivet stycke.", 1: "Och ett till."}
    _copy, _new, missing = reinsert_translations(root, elements, translated)
    assert missing == []


# ── where the guard is, and is not ──────────────────────────────────────────

def _direct_calls(func: ast.AST) -> set[str]:
    """Names called in `func`'s own body, NOT in functions nested inside it.

    `translate_chapter` defines `_rescue_block` inline, so a plain ast.walk
    cannot tell the main pass from the fallback — which is the entire
    distinction these tests exist to pin.
    """
    out: set[str] = set()
    stack = list(ast.iter_child_nodes(func))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue  # nested function: its own scope
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            out.add(node.func.id)
        stack.extend(ast.iter_child_nodes(node))
    return out


def _find_func(rel: str, name: str) -> ast.AST:
    tree = ast.parse((_REPO / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == name):
            return node
    raise AssertionError(f"{name} not found in {rel}")


def test_guard_is_mounted_on_the_realtime_main_pass():
    assert "_lost_link_text" in _direct_calls(
        _find_func("app/translator.py", "translate_chapter")
    ), ("the translate main pass must reject a block that dropped a note "
        "marker so phase-2 rescue retries it")


def test_guard_is_mounted_on_the_batch_reinsert():
    # Per-block work moved into `_apply_block_translation` so one block that
    # raises is routed to rescue instead of failing the book (D-723). The
    # guard must still run on every block reinsert applies.
    assert "_apply_block_translation" in _direct_calls(
        _find_func("app/batch_marker.py", "reinsert_translations")
    )
    assert "_lost_link_text" in _direct_calls(
        _find_func("app/batch_marker.py", "_apply_block_translation")
    )


def test_guard_is_absent_from_the_rescue_fallbacks():
    """Rejecting here would ship the paragraph in English. Deliberate."""
    for rel, name in (
        ("app/translator.py", "_rescue_block"),
        ("app/jobs.py", "_resurrect_marked_blocks"),
    ):
        try:
            func = _find_func(rel, name)
        except AssertionError:
            continue
        assert "_lost_link_text" not in _direct_calls(func), (
            f"{rel}:{name} — a rejection in the last-resort path ships the "
            "paragraph untranslated, which is worse than a missing marker"
        )
