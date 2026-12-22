"""One colour for every control that spends money.

Libyx charges the user's own key, so "will this cost me something?" is a
question the interface should answer before the click rather than in the
receipt afterwards. `.btn-paid` is that answer, and this file exists to stop
the marking from rotting — which it would, silently, in exactly two ways:

  * **A new paid command appears and nobody marks its button.** The guard below
    knows the set of backend commands that spend money; adding one to `main.ts`
    fails the test until it is either marked or explicitly listed as free.
  * **A marked button stops being paid, or an unmarked one starts.** The two
    inventories are written out by name, so either drift is a diff.

The rule the inventory follows: mark the button where the DECISION to spend is
made, not the last "yes" in a dialog it opens, and not a button that merely
navigates to the screen where the decision lives. So the Library's Continue and
Resume are unmarked (they open the translate config screen, whose own Start
button is green) while Recover is marked (its dialog is a confirmation of a
decision already taken on the card).
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
INDEX_HTML = (REPO / "index.html").read_text(encoding="utf-8")
STYLES = (REPO / "src/styles.css").read_text(encoding="utf-8")

# Backend commands that put a paid call on the wire.
PAID_COMMANDS = {
    "start_translation", "start_batch_translation", "start_preview_chapter",
    "start_polish", "start_polish_batch", "start_polish_preview",
    "start_glossary", "recover_batch", "paragraph_action",
}

# Commands that LOOK like they might spend and do not. Each one needs a reason,
# because "it is probably free" is how the first wrong marking gets in.
FREE_COMMANDS_THAT_LOOK_PAID = {
    # One Haiku call at max_tokens 1 to see whether the key is valid. A
    # fraction of a cent, and marking it green would teach the reader that the
    # colour means "touches the network" rather than "spends your money".
    "test_key",
    "test_custom_endpoint",
    # Builds an EPUB out of chapters already on disk. No model, no charge.
    "rebuild_epub",
    # Opens the LAN listener an e-reader's browser fetches a finished book
    # from (ereader_send.rs). Bytes move across the user's own Wi-Fi; no model,
    # no provider, no charge.
    "start_ereader_send",
}

# The buttons that begin a paid flow, by id.
PAID_BUTTON_IDS = [
    "start-btn",                    # Start translation →
    "build-glossary-btn",           # Build glossary only
    "run-preview-btn",              # Run preview →
    "polish-start-btn",             # Start polish →
    "polish-preview-btn",           # Preview one chapter
    "glossary-edit-translate-btn",  # Start translation → (from the editor)
    "preview-polish-full-btn",      # Polish full book →
    "compare-term-apply",           # Fix it everywhere… (the term sweep)
]

# Buttons that are deliberately NOT marked, and why.
UNMARKED_BUTTON_IDS = {
    # Navigates to the translate config screen. Its Start button is the green
    # one, and the tooltip already says so ("Starts only after you confirm").
    "preview-translate-full-btn",
    # Opens the search panel on the term sweep's own row. Same case: the green
    # button is the one at the end of that row ("Fix it everywhere…", which IS
    # in PAID_BUTTON_IDS), and this only puts the panel in front of you. Marking
    # the door as well would put the money marker on two controls for one
    # payment, and the second one cannot take it.
    "compare-term-door",
    # Saves the glossary and goes to the Library. Writing a file is free.
    "glossary-edit-start-btn",
    # Builds an EPUB from chapters already on disk, and exports the two columns.
    "compare-build",
    "compare-export",
    # Clears the screen.
    "restart-btn",
}


def _button_tag(html: str, button_id: str) -> str:
    m = re.search(r"<button[^>]*\bid=\"" + re.escape(button_id) + r"\"[^>]*>", html)
    assert m, f"#{button_id} is gone from index.html"
    return m.group(0)


def test_every_paid_button_wears_the_colour():
    for bid in PAID_BUTTON_IDS:
        tag = _button_tag(INDEX_HTML, bid)
        assert "btn-paid" in tag, f"#{bid} starts a paid call and is not marked"


def test_the_free_lookalikes_stay_unmarked():
    """A marker that is right most of the time is worse than none: it teaches
    the reader to trust it, and then it is wrong about the one that matters."""
    for bid in sorted(UNMARKED_BUTTON_IDS):
        tag = _button_tag(INDEX_HTML, bid)
        assert "btn-paid" not in tag, \
            f"#{bid} spends nothing but is marked as if it did"


def test_no_paid_command_has_appeared_without_being_accounted_for():
    """The guard that keeps the inventory honest as the app grows. Every
    `invoke` of something that spends must be in PAID_COMMANDS, and anything
    new fails here until somebody decides which list it belongs in."""
    invoked = set(re.findall(r'invoke(?:<[^>]*>)?\(\s*"([a-z_]+)"', MAIN_TS))
    suspicious = {c for c in invoked
                  if c.startswith(("start_", "recover_", "paragraph_"))}
    unaccounted = suspicious - PAID_COMMANDS - FREE_COMMANDS_THAT_LOOK_PAID
    assert not unaccounted, (
        f"new command(s) that look like they spend money: {sorted(unaccounted)}. "
        "Add each to PAID_COMMANDS (and mark its button) or to "
        "FREE_COMMANDS_THAT_LOOK_PAID with a reason."
    )
    # …and the reverse: a command listed as paid that no longer exists is an
    # inventory describing an app that has moved on.
    for cmd in PAID_COMMANDS:
        assert cmd in invoked, f"{cmd} is in the paid list but nothing invokes it"


def test_the_library_marks_recover_and_leaves_navigation_alone():
    """Continue and Resume re-enter the config screen — they spend nothing, and
    the screen they open has a green Start. Recover runs the job."""
    assert "paid?: boolean;" in MAIN_TS, "LibraryAction lost its paid flag"
    assert 'a.paid ? " btn-paid" : ""' in MAIN_TS, \
        "the library renderer no longer applies the marker"
    recover = MAIN_TS[MAIN_TS.index('label: t("library.action.recover")'):][:600]
    assert "paid: true" in recover, "Recover runs a paid job and is unmarked"
    cont = MAIN_TS[MAIN_TS.index("label: t(`library.action.${contAction}`)"):][:400]
    assert "paid: true" not in cont, \
        "Continue/Resume are marked, but they only open the config screen"


def _blockbar_button_args(glyph: str) -> str:
    """The argument list of one `button(...)` call in the per-paragraph bar,
    up to its callback."""
    m = re.search(re.escape(f'button("{glyph}"') + r"(.*?)\(\) =>", MAIN_TS, re.S)
    assert m, f"the {glyph} control is gone from the block bar"
    return m.group(1)


def test_the_compare_paragraph_actions_wear_the_colour_too():
    """`paragraph_action` is the only paid command whose buttons are built in
    TypeScript instead of declared in index.html — which is how all three of
    them shipped grey while the inventory counted them as marked. They are also
    the only paid controls in the app with no confirmation step: the press puts
    the call on the wire.

    The free controls in the same floating bar must stay unmarked. Copying the
    original is a clipboard write and undo is local, and a bar where the colour
    covers everything says exactly as much as a bar without it."""
    loop = MAIN_TS[MAIN_TS.index("for (const action of COMPARE_PARA_ACTIONS)"):][:400]
    assert '"cmp-blockbar-paid"' in loop, \
        "the three model actions lost the class the colour is applied through"
    assert re.search(
        r'querySelectorAll\("\.cmp-blockbar-paid"\)[\s\S]{0,300}?toggle\("btn-paid"',
        MAIN_TS), "nothing gives the per-paragraph model actions the paid colour"
    for glyph, what in (("↺", "undo"), ("⧉", "copy the original")):
        assert "btn-paid" not in _blockbar_button_args(glyph), \
            f"{what} spends nothing but is marked as if it did"


def test_the_paragraph_colour_is_dropped_where_the_press_cannot_spend():
    """Both no-op paths are known before the click: with both columns in the
    target language there is no source to translate from, and with no paired row
    there is no source at all. Either press opens an explaining panel and bills
    nothing, so the marker comes off — a colour that is right most of the time
    teaches the reader to trust it and is then wrong about the one that
    matters."""
    show = MAIN_TS[MAIN_TS.index("function compareShowBlockBar"):][:1800]
    assert 'toggle("btn-paid"' in show, \
        "the block bar hands out the paid colour unconditionally"
    assert "compareIsCrossLang()" in show, \
        "the marker no longer asks whether a paid press is even possible"


def test_the_block_bar_does_not_reinvent_the_paid_colour():
    """One rule owns the fill. A second definition scoped to this surface is how
    the two drift apart and the colour stops meaning one thing."""
    start = STYLES.index(".cmp-blockbar-paid")
    rule = STYLES[start:STYLES.index("}", start) + 1]
    for tok in ("--paid", "--attention"):
        assert tok not in rule, \
            f"the block bar paints its own paid colour ({tok}) instead of using button.btn-paid"


def test_the_colour_outranks_every_base_variant_it_is_worn_over():
    """`.btn-paid` is always combined with `btn-primary`, `btn-secondary` or
    `btn-gear`, and those are plain single-class selectors scattered through the
    sheet — a bare `.btn-paid` wins against the ones above it and loses to the
    ones below. The term sweep's `.btn-gear` was exactly that: marked in the
    markup, unmarked on screen."""
    assert "button.btn-paid {" in STYLES, \
        "the marker is back to a bare class and loses to later base variants"
    assert re.search(r"^\s*--paid:\s*#", STYLES, re.M)
    dark = STYLES[STYLES.index("@media (prefers-color-scheme: dark)"):]
    assert "--paid:" in dark, "a pale fill was left to glare on the dark theme"
    for tok in ("--paid-ink", "--paid-border", "--paid-hover"):
        assert STYLES.count(tok + ":") >= 2, f"{tok} is missing from one theme"
