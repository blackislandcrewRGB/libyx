"""The picker moved into a modal, and the modal grew an illustration.

Session 223. The three boxes used to sit in the glossary panel; they now live
inside `#collect-modal`, behind a button whose label is the selection. Two
things about that move are worth pinning:

1. **The boxes were MOVED, not copied.** Every existing wire — the stored
   preference, the lock when Auto-glossary is off, the price above Start,
   `buildCollectFieldsPayload` — still reads the same three elements. A second
   set of inputs in the panel would be a second answer to "what did the user
   pick", which is the defect class this repo has shipped four times (D-287,
   D-294, D-304, D-305).
2. **The illustration must not be able to disagree with the run.** The routing
   that decides what lights up reads `collectFieldsFromForm()` — the function
   that builds the payload — rather than the checkboxes directly. D-305 shipped
   six surfaces answering "is this sent?" from a raw count while the prompt said
   otherwise; a picture is a seventh surface, and it gets the same rule.

The one claim of substance the picture makes is §2.1 of
`docs/EXTRACTION_FIELD_SELECTION_INVESTIGATION.md`: a sense-bearing proper noun
(`The Black Swan`, `The Patience`) survives a terms-only run, because the term
pass asks for it directly. If the picture ever stops showing that, the picture
is lying about the feature's headline saving.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TS = _ROOT / "src" / "main.ts"
_HTML = _ROOT / "index.html"
_EN = _ROOT / "src" / "i18n" / "locales" / "en.json"

_BOXES = ("collect-names", "collect-terms", "collect-idioms")


def _ts() -> str:
    return _TS.read_text(encoding="utf-8")


def _html() -> str:
    return _HTML.read_text(encoding="utf-8")


def _modal_markup() -> str:
    html = _html()
    start = html.index('<dialog id="collect-modal"')
    return html[start:html.index("</dialog>", start)]


def _fn(src: str, name: str) -> str:
    """The body of a top-level function, up to the closing brace in column 0."""
    start = src.index(f"function {name}(")
    return src[start:src.index("\n}", start)]


# ── The move ─────────────────────────────────────────────────────────────────

def test_the_three_boxes_live_inside_the_modal():
    html = _html()
    modal = _modal_markup()
    for box in _BOXES:
        needle = f'id="{box}"'
        assert html.count(needle) == 1, (
            f"{box} appears {html.count(needle)} times — the boxes were MOVED "
            "into the modal, and a second copy is a second answer to what the "
            "user picked"
        )
        assert needle in modal, f"{box} is not inside #collect-modal"


def test_the_panel_shows_a_button_and_the_button_carries_the_readout():
    """Hiding the controls must not hide the state: the button label is the
    only place the selection is visible without opening the modal."""
    html = _html()
    assert 'id="collect-open-btn"' in html
    assert 'id="collect-open-summary"' in html
    assert 'id="collect-open-btn"' not in _modal_markup(), \
        "the door cannot live inside the room"

    fn = _fn(_ts(), "refreshCollectFields")
    assert "collectOpenSummary" in fn, "nothing writes the button's readout"
    # The readout is derived from the same owner as the payload. A summary built
    # from a fresh read of `.checked` is how a label and a run drift apart.
    summary = fn[fn.index("collectOpenSummary"):]
    summary = summary[:summary.index("collectFieldsWarning")]
    for box in ("collectNamesBox", "collectTermsBox", "collectIdiomsBox"):
        assert box not in summary, (
            f"the button's readout reads {box} directly instead of the "
            "selection `collectFieldsFromForm()` returns"
        )


def test_the_button_is_locked_with_the_boxes():
    fn = _fn(_ts(), "refreshCollectFields")
    assert "collectOpenBtn.disabled = !on" in fn, (
        "Auto-glossary off leaves the door open on a picker whose boxes are "
        "disabled behind it"
    )


def test_the_loss_warning_stays_out_of_the_modal():
    """A warning that only renders inside the modal disappears at exactly the
    moment the user has acted on it. The neutral notes have no such duty."""
    html = _html()
    modal = _modal_markup()
    assert 'id="collect-fields-warning"' in html
    assert 'id="collect-fields-warning"' not in modal, \
        "the loss warning is only visible while the modal is open"
    assert 'id="collect-fields-note"' in modal, \
        "the neutral note belongs next to the boxes it describes"

    fn = _fn(_ts(), "refreshCollectFields")
    warn = fn[fn.index("collectFieldsWarning"):]
    assert "namesOffNonLatin" in warn.split("collectFieldsNote")[0], \
        "the panel warning is not the non-Latin loss case"


# ── The illustration ─────────────────────────────────────────────────────────

def test_the_routing_reads_the_payload_owner_not_the_boxes():
    fn = _fn(_ts(), "collectDemoRouting")
    assert "collectFieldsFromForm()" in fn, (
        "the picture derives its own answer instead of reading the one the run "
        "uses — D-305, seventh surface"
    )
    for box in ("collectNamesBox", "collectTermsBox", "collectIdiomsBox"):
        assert box not in fn, f"the routing reads {box} directly"


def test_a_sense_bearing_name_survives_a_terms_only_run():
    """§2.1: turning Names off does not lose `The Black Swan` — the term pass
    asks for sense-bearing proper nouns directly, and that is the channel
    measured to change output (+12.2 pp, D-248). The picture has to agree, or it
    misrepresents the feature's headline saving as a loss."""
    fn = _fn(_ts(), "collectDemoRouting")
    branch = fn[fn.index("    s: "):]
    branch = branch[:branch.index("\n    m:")]
    assert "terms ?" in branch, "the sense-bearing route does not consult terms"
    assert '"sent"' in branch, (
        "a sense-bearing name never reaches the prompt in the illustration, "
        "which contradicts §2.1"
    )


def test_a_plain_name_is_held_on_a_latin_target_and_sent_otherwise():
    """The asymmetry the Names box turns on: stored-but-never-sent where the
    script matches (measured inert three times), the transliteration channel
    where it does not."""
    fn = _fn(_ts(), "collectDemoRouting")
    branch = fn[fn.index("    n: "):]
    branch = branch[:branch.index("\n    //")]
    assert 'nonLatin ? "sent" : "held"' in branch, (
        "the plain-name route no longer distinguishes the two scripts, which is "
        "the only thing that makes this box cheap on Swedish and costly on Russian"
    )


def test_the_illustration_offers_forms_for_both_scripts():
    """The mockup this came from rendered Swedish term forms under the Russian
    setting. Two languages are shown precisely because the alphabet is the
    variable, so a half-translated column defeats the demonstration."""
    src = _ts()
    block = src[src.index("const DEMO_FORMS"):src.index("let demoTarget")]
    for lang in ("sv:", "ru:"):
        assert lang in block, f"{lang} illustration missing"
    ru = block[block.index("ru:"):]
    for field in ("names:", "terms:", "sense:", "idiom:"):
        assert field in ru, f"the Russian illustration has no {field}"
    # Cyrillic in every Russian field, so none of them is a Swedish leftover.
    assert len(re.findall(r"[Ѐ-ӿ]", ru)) > 40, \
        "the Russian column is not actually in Cyrillic"


def test_the_demo_language_defaults_to_the_users_own_script():
    src = _ts()
    handler = src[src.index('collectOpenBtn?.addEventListener("click"'):]
    handler = handler[:handler.index("});")]
    assert "targetIsNonLatin()" in handler, (
        "the modal always opens on the same illustration, so a user translating "
        "into Russian first sees the case that does not apply to them"
    )


# ── The strings ──────────────────────────────────────────────────────────────

def test_every_key_the_modal_names_exists_in_english():
    """A missing key renders the key itself. i18next falls back to English, and
    English is this file — so a typo here is visible in all 42 languages."""
    catalog = json.loads(_EN.read_text(encoding="utf-8"))
    used = set(re.findall(r'"(glossary\.collect\.[a-zA-Z0-9.]+)"', _ts()))
    used |= set(re.findall(r'data-i18n(?:-html)?="(glossary\.collect\.[a-zA-Z0-9.]+)"', _html()))
    used |= set(re.findall(r'data-i18n="\[aria-label\](glossary\.collect\.[a-zA-Z0-9.]+)"', _html()))
    missing = sorted(k for k in used if k not in catalog)
    assert not missing, f"keys used but absent from en.json: {missing}"
