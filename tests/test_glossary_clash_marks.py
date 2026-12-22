"""One word, two translations — the editor marks it.

Three glossary sections state a target form: terms, name renderings and
recurring phrases, and all three reach the translate prompt
(`app/translator.py::_format_glossary`). A key rendered one way as a term and
another as a phrase sends the model both instructions. Measured over the 86
glossaries in the reference library: 13 such pairs in 6 books, every one a real
contradiction, and written by the extraction rather than by a reader
(docs/GLOSSARY_CONFLICT_AND_COVERAGE_INVESTIGATION.md §2).

What is NOT built is the broader check a user proposed — "this term is also
mentioned somewhere else" — which fires on 9.8 % of entries in 88 % of books,
almost always on a term occurring inside a phrase's example sentence. That is
the same false-positive shape that retired `glossary_violation` from the critic
(D-139).

The check lives in the editor, in TypeScript, because the conflict a reader most
needs to see is the one they have just typed — a backend check could only answer
for what was last saved. These tests pin the rule and the DOM contract it reads;
the live behaviour was verified in the browser harness (`translate-review`,
whose glossary fixture carries two clashes): 2 marked pairs, and editing one
term's rendering to match dropped the count to 1 and unmarked both rows.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _ts() -> str:
    return (REPO / "src/main.ts").read_text(encoding="utf-8")


def _fn_body(src: str, signature: str) -> str:
    assert signature in src, f"{signature} is gone"
    return src.split(signature, 1)[1].split("\n}", 1)[0]


def test_the_three_sections_that_state_a_form_are_the_three_checked():
    """A section that states no target form cannot contradict one that does —
    and one that does and is left out is a conflict nobody sees."""
    block = _ts().split("const CLASH_SECTIONS", 1)[1].split("];", 1)[0]
    for selector in ('tr[data-ge-term-row]', '[data-ge-nr-card]',
                     'tr[data-ge-idiom-row]'):
        assert selector in block, f"{selector} is not checked: {block}"
    for field in ('data-ge-term="suggested_translation"',
                  'data-ge-nr="target_rendering"',
                  'data-ge-idiom="suggested_translation"'):
        assert field in block, f"{field} is not read: {block}"


def test_the_selectors_are_the_ones_the_editor_actually_writes():
    """The rule reads the DOM, so a renamed attribute would silently stop it
    finding anything — no error, no marks, just a check that never fires."""
    src = _ts()
    block = src.split("const CLASH_SECTIONS", 1)[1].split("];", 1)[0]
    for attr in re.findall(r'data-ge-(?:term|nr|idiom)="([a-z_]+)"', block):
        assert f'setAttribute("data-ge-term", "{attr}")' in src \
            or f'setAttribute("data-ge-nr", key)' in src \
            or f'setAttribute("data-ge-idiom", key)' in src \
            or f'"{attr}"' in src, attr
    assert 'tr.setAttribute("data-ge-term-row", "1")' in src
    assert 'tr.setAttribute("data-ge-idiom-row", "1")' in src
    assert 'card.setAttribute("data-ge-nr-card", "1")' in src


def test_two_sections_and_two_forms_are_both_required():
    """Either condition alone is something else. One section repeating a key is
    a duplicate — already marked by `duplicateKeys` — and two sections agreeing
    is not a conflict at all."""
    body = _fn_body(_ts(), "function refreshGlossaryClashes(): void {")
    assert "labels.size < 2 || forms.size < 2" in body, body


def test_an_entry_with_no_target_form_never_clashes():
    """A term that carries only a description states nothing for another
    section to disagree with — and 34.7 % of rendered terms have no form."""
    body = _fn_body(_ts(), "function refreshGlossaryClashes(): void {")
    assert "if (key && form) rows.push" in body, body


def test_the_marks_are_recomputed_while_editing():
    """The user's actual request: warn when someone CHANGES an entry. A check
    that ran only at render would answer for the glossary as loaded."""
    src = _ts()
    assert "refreshGlossaryClashes();" in src
    listener = src.split('glossaryEditBody.addEventListener("input"', 1)[1] \
                  .split("});", 1)[0]
    for attr in ("data-ge-term", "data-ge-nr", "data-ge-idiom"):
        assert attr in listener, listener
    assert "geClashTimer" in listener, "no debounce — this runs on every keypress"


def test_the_copy_says_what_the_reader_has_to_decide():
    en = json.loads((REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    for key in ("glossaryEdit.clash.note_one", "glossaryEdit.clash.note_other",
                "glossaryEdit.clash.title"):
        assert key in en, key
    assert "{{count}}" in en["glossaryEdit.clash.note_other"]
    for placeholder in ("{{section}}", "{{form}}"):
        assert placeholder in en["glossaryEdit.clash.title"]
    # It has to name the consequence: both forms are sent, which is why an
    # unresolved clash matters at all.
    assert "sent both" in en["glossaryEdit.clash.title"]


def test_the_mark_has_a_style_of_its_own():
    """`.ge-clash` reuses the duplicate mark's shape but not its colour: nothing
    is broken here, the model is simply told two things."""
    css = (REPO / "src/styles.css").read_text(encoding="utf-8")
    assert ".ge-clash" in css and "var(--warning)" in css.split(".ge-clash", 1)[1][:400]
