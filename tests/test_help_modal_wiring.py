"""The section help modals are wired by hand-mirrored element ids — gate them.

`registerHelpModal` in src/main.ts looks its three elements up by id in
index.html. Nothing but care keeps the two files in step, and the failure mode
is the quiet one this codebase has shipped twice: a control that is present,
looks right, and does nothing when clicked (D-235's permanently-dead series
checkbox, D-249's unreachable name-policy control). A renamed dialog id here
means the "?" button silently stops opening its help.

It cannot be caught downstream either. The Vite preview aborts the
DOMContentLoaded handler before the wiring runs (no Tauri), so *no* listener is
attached there — verified, and the reason D-235 warns that anything "verified"
in the browser preview is layout only.

Also asserts the i18n keys the modals reference exist in en.json, because a
missing key does not fall back to the inline English — `translateDOM` writes the
raw key string into the DOM (src/i18n/index.ts::applySpec).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX_HTML = ROOT / "index.html"
MAIN_TS = ROOT / "src" / "main.ts"
EN_JSON = ROOT / "src" / "i18n" / "locales" / "en.json"

# (open button, dialog, close button) — the argument order of registerHelpModal.
_EXPECTED = [
    ("glossary-info-btn", "glossary-help-modal", "glossary-help-modal-close"),
    ("voice-style-info-btn", "voice-help-modal", "voice-help-modal-close"),
    ("names-info-btn", "names-help-modal", "names-help-modal-close"),
    # Not section controls like the three above — action buttons in the Start row
    # and the two Speed headers, in both tabs — but wired identically, and the
    # id-mirroring risk this file exists for is the same one.
    ("build-glossary-info-btn", "build-glossary-help-modal",
     "build-glossary-help-modal-close"),
    ("preview-info-btn", "preview-help-modal", "preview-help-modal-close"),
    # The "?" inside the Start-row cost chip: what the "about" in "about $0.78"
    # means, and where the real figure turns up. Shown by renderStartHint only
    # on the branch that quotes a dollar figure.
    ("estimate-info-btn", "estimate-help-modal", "estimate-help-modal-close"),
    # One door per Speed header, per tab. There were two — a bare "?" for what
    # Batch IS beside a labeled "How reliable?" pill for how it FAILS, with
    # nothing on either saying which held what. The reliability prose is now a
    # section inside the About Batch dialog; both `batch-reliability-*` triples
    # are retired, and test_top_row_ux.py pins that the content survived the
    # merge (deleting a door must not delete what was behind it).
    ("speed-info-btn", "speed-help-modal", "speed-help-modal-close"),
    ("polish-speed-info-btn", "polish-speed-help-modal",
     "polish-speed-help-modal-close"),
]


def _html_ids() -> set[str]:
    return set(re.findall(r'id="([^"]+)"', INDEX_HTML.read_text(encoding="utf-8")))


def _wired_triples() -> list[tuple[str, str, str]]:
    """Every registerHelpModal(...) call site, as its three element ids.

    Anchored on the `document.getElementById` that opens each call so the
    function *declaration* (whose parameter list carries no ids) is skipped
    without having to balance parentheses.
    """
    src = MAIN_TS.read_text(encoding="utf-8")
    triples = []
    for m in re.finditer(r"registerHelpModal\(\s*document\.getElementById", src):
        ids = re.findall(r'getElementById\("([^"]+)"\)', src[m.start():m.start() + 400])
        assert len(ids) >= 3, f"registerHelpModal call site parsed as {ids}"
        triples.append(tuple(ids[:3]))
    return triples


def test_help_modal_ids_exist_in_markup() -> None:
    ids = _html_ids()
    missing = [i for triple in _wired_triples() for i in triple if i not in ids]
    assert not missing, (
        "src/main.ts::registerHelpModal references ids that index.html does not "
        f"define: {missing}. The '?' button would open nothing."
    )


def test_every_help_modal_is_wired() -> None:
    assert set(_wired_triples()) == set(_EXPECTED), (
        "Each help modal must be wired through registerHelpModal, and a new one "
        "must be listed in _EXPECTED. Found: " + repr(sorted(_wired_triples()))
    )


def _dialog_markup(dialog_id: str) -> str:
    """The markup of one <dialog>, from its id to its closing tag."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    start = html.find(f'<dialog id="{dialog_id}"')
    assert start != -1, f"<dialog id={dialog_id!r}> is not in index.html"
    end = html.find("</dialog>", start)
    assert end != -1, f"{dialog_id}: unterminated <dialog>"
    return html[start:end]


def test_help_modal_i18n_keys_are_in_the_catalog() -> None:
    """Keys are read out of each WIRED dialog, not matched by key shape.

    Two shapes have already been tried here and both narrowed silently. A
    hand-written list of three `prose.*Help.` prefixes stopped covering the
    fourth modal the day one was added; matching the shape instead stopped
    covering the five converted from inline popovers, because those keep the
    `prose.pop.*` namespace they ship under in all 41 catalogues. Deriving from
    _EXPECTED cannot drift from what is actually on screen — a new modal is
    covered the moment it is wired, whatever its keys are called.
    """
    catalog = json.loads(EN_JSON.read_text(encoding="utf-8"))
    missing: list[str] = []
    for _, dialog_id, _ in _EXPECTED:
        body = _dialog_markup(dialog_id)
        keys = set()
        for spec in re.findall(r'data-i18n(?:-html)?="([^"]+)"', body):
            for seg in spec.split(";"):
                seg = seg.strip()
                attr = re.match(r"^\[([^\]]+)\](.+)$", seg)
                keys.add(attr.group(2) if attr else seg)
        assert keys, f"{dialog_id} carries no data-i18n at all — did its body move?"
        missing += [f"{dialog_id}:{k}" for k in sorted(keys) if k not in catalog]
    assert not missing, (
        f"{len(missing)} help-modal key(s) missing from en.json — these render as "
        f"the raw key text, not English: {missing[:8]}"
    )


def test_every_help_modal_is_titled_by_its_heading() -> None:
    """`aria-labelledby` has to point at an id that exists inside the dialog, or
    a screen reader announces the box with no name. Cheap to get wrong when five
    dialogs are generated at once from one template."""
    for _, dialog_id, _ in _EXPECTED:
        body = _dialog_markup(dialog_id)      # starts at the <dialog ...> tag
        m = re.match(r'<dialog[^>]*aria-labelledby="([^"]+)"', body)
        assert m, f"{dialog_id} has no aria-labelledby"
        assert f'id="{m.group(1)}"' in body, \
            f"{dialog_id}: aria-labelledby points at {m.group(1)!r}, which is " \
            f"not an id inside the dialog"


def test_replaced_popovers_are_gone() -> None:
    """The inline popovers these modals replaced must not linger.

    Two copies of the same help, one of them unreachable, is how the text drifts.
    """
    ids = _html_ids()
    stale = [i for i in ("glossary-info-popover", "voice-style-info-popover",
                         "names-info-popover", "build-glossary-info-popover",
                         "preview-info-popover", "speed-info-popover",
                         "batch-reliability-popover", "polish-speed-info-popover",
                         "polish-batch-reliability-popover") if i in ids]
    assert not stale, f"inline popover(s) still in index.html: {stale}"


def test_dialogs_are_anchored_to_the_viewport_not_the_document() -> None:
    """Reported as "every help icon sends me to the top of the app".

    This engine's UA stylesheet leaves an open modal at `position: absolute`,
    whose containing block is the document. showModal() focuses the dialog's
    first control, the browser scrolls that control into view, and a dialog laid
    out at the document's top means "into view" is scroll 0. MEASURED at
    1280x500 scrolled to the bottom: 31 of 31 dialogs jumped before the rule and
    0 after, with geometry byte-identical at scroll 0 — the fix moves nothing,
    it only stops the page moving.

    Pinned in the BASE `dialog` rule rather than on `.help-modal`: the bug was
    never about help, every dialog in the app had it, and a later modal added
    without this class would silently inherit the jump again.
    """
    css = (ROOT / "src" / "styles.css").read_text(encoding="utf-8")
    base = css.split("\ndialog {", 1)
    assert len(base) == 2, "the base `dialog` rule is gone — re-check this test"
    body = base[1].split("}", 1)[0]
    assert re.search(r"^\s*position:\s*fixed;", body, re.M), (
        "the base dialog rule no longer pins position: fixed — opening any "
        "modal while scrolled down will jump the page to the top again"
    )


def test_no_dialog_is_opened_non_modally() -> None:
    """The rule above is safe for every `dialog`, not just `dialog[open]`,
    because a closed dialog is display:none and nothing opens one in the flow.
    A `.show()` would put a position:fixed dialog over the page instead of in
    it, so it has to fail here rather than look odd in the app."""
    src = MAIN_TS.read_text(encoding="utf-8")
    assert not re.search(r"\.show\(\)", src), \
        "something now opens a dialog non-modally; see the position:fixed note " \
        "in the base `dialog` rule before allowing it"


def test_no_converted_trigger_still_advertises_an_expanding_panel() -> None:
    """`aria-expanded` on a button that now opens a dialog tells a screen-reader
    user the content unfolds in place, and never updates because nothing writes
    it any more. The visual conversion and the announced one have to land
    together."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    wrong = []
    for btn_id, _, _ in _EXPECTED:
        m = re.search(rf'<button[^>]*id="{btn_id}"[^>]*>', html)
        assert m, f"{btn_id} is not in index.html"
        tag = m.group(0)
        if "aria-expanded" in tag or 'aria-haspopup="dialog"' not in tag:
            wrong.append(btn_id)
    assert not wrong, (
        "trigger(s) still announced as an expanding panel rather than a dialog: "
        f"{wrong}"
    )
