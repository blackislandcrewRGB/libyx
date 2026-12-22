"""The idle screen must not vouch for a book it no longer has loaded.

Reported from the field: after a standalone "Build glossary only" run the user
returned to the Translate tab and found the empty dropzone ("Drop an EPUB here")
sitting above a live chapter card ("30 of 36 · skipping image, copyright") and a
live scorecard ("Looks good to translate — Chapters checked: 33"). The language
row still said "(detected)" too.

The mechanism is structural, and it is why this file exists rather than a
one-line fix note. `#chapter-selection-panel` and `#translatability-panel` are
SIBLINGS of `#s-idle`/`#s-file-ready` inside `#translate-layout`, not children of
the file card (index.html). So the container swap that returns the dropzone to
the screen cannot hide them, and `clearTranslateForm()` is the ONLY function in
the app that does. The first fix put that call on each of the five exits that
reach idle while abandoning a book. That shape was the bug waiting to happen
again — a sixth exit would arrive with no reminder — so the contract moved:
**rendering idle IS "there is no book", and render's idle case owns the reset**
(docs/IDLE_SCREEN_RESET_INVESTIGATION.md, option B).

Why the reset and not just the two panels: the reported screen had THREE stale
surfaces, and the third is invisible to a panel-level fix. `detectedSourceLang`
is reset in exactly two places — `acceptEpubPath` and `clearTranslateForm` — so
hiding the panels inside `render()` would have left "(detected)" vouching for a
file that was gone, which is the same lie in smaller type. That marker and the
reuse banner had each already earned their own paragraph inside
clearTranslateForm from earlier rounds of this bug; the list is the asset, and
the fix is to route through it rather than to reimplement a subset of it.

Two callers survive the move and are asserted below precisely because they look
redundant: `startOver()`'s polish branch returns without ever rendering idle,
and `switchTab()` hand-rolls its own container reset and never calls render at
all. The tab-locking assertions are what make that second exemption checkable —
they close the set of "screens a user can leave by clicking a tab", so
switchTab's reset list can be checked for completeness rather than trusted.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = (REPO / "src/main.ts").read_text(encoding="utf-8")
INDEX = (REPO / "index.html").read_text(encoding="utf-8")


def _fn(name: str) -> str:
    head = f"function {name}("
    assert head in MAIN, f"{name} not found"
    return MAIN.split(head, 1)[1].split("\n}\n", 1)[0]


def _code(body: str) -> str:
    """Drop comment lines. Every assertion here is about what the code DOES, and
    these comments quote the very identifiers being searched for — the ordering
    test matched its own explanatory comment before this existed."""
    return "\n".join(ln for ln in body.splitlines()
                     if not ln.lstrip().startswith(("//", "*", "/*")))


def _listener(handle: str) -> str:
    """The body of a `<handle>.addEventListener("click", ...)` registration."""
    head = f'{handle}.addEventListener("click"'
    assert head in MAIN, f"{handle} click listener not found"
    # Listeners are registered back to back; the next registration is the fence.
    tail = MAIN.split(head, 1)[1]
    nxt = re.search(r'\n  \w+\.addEventListener\(', tail)
    return tail[: nxt.start()] if nxt else tail


# ─── The structural premise ─────────────────────────────────────────────────

def test_the_two_panels_are_siblings_of_the_dropzone_not_children():
    """The whole bug class follows from this. If the panels ever move INSIDE
    #s-file-ready, render() would hide them for free and every assertion below
    becomes redundant — so assert the layout that makes them necessary."""
    book = INDEX.split('<div id="translate-layout"', 1)[1].split("</div><!-- #translate-layout -->", 1)[0]
    for panel in ('id="chapter-selection-panel"', 'id="translatability-panel"'):
        assert panel in book, f"{panel} left translate-layout — re-derive this file"
    file_card = book.split('<div id="s-file-ready"', 1)[1].split("</div>", 1)[0]
    assert "chapter-selection-panel" not in file_card
    assert "translatability-panel" not in file_card


def test_clear_translate_form_is_the_only_thing_that_hides_the_panels():
    """The premise every assertion below leans on. Both panels are un-hidden by
    the renderers (that is expected); `hidden = true` is the scarce operation."""
    hides = re.findall(r"(translatabilityPanel|chapterSelectionPanel)\.hidden = true", MAIN)
    assert len(hides) == 4, f"expected 4 hide sites, found {len(hides)}"
    body = _fn("clearTranslateForm")
    assert "translatabilityPanel.hidden = true;" in body
    assert "chapterSelectionPanel.hidden = true;" in body
    # The other two are the renderers' own transient hides, not resets:
    # runTranslatabilityCheck (hides the chapter card while re-assessing) and
    # renderChapterSelectionPanel (a book with <=1 chapter has nothing to pick).
    assert "chapterSelectionPanel.hidden = true;" in _fn("runTranslatabilityCheck")
    assert "chapterSelectionPanel.hidden = true;" in _fn("renderChapterSelectionPanel")


# ─── The contract: rendering idle clears the book ───────────────────────────

def _render_case(kind: str) -> str:
    """The body of one `case "<kind>":` inside render's switch."""
    switch_body = _fn("render").split("switch (next.kind) {", 1)[1]
    m = re.search(rf'case "{re.escape(kind)}": \{{', switch_body)
    assert m, f'render has no case "{kind}"'
    return switch_body[m.end():].split("break;", 1)[0]


def test_render_idle_clears_the_form():
    """The whole fix. Every exit that reaches idle inherits the reset from here,
    which is what makes a sixth exit safe to add without knowing this file
    exists."""
    assert "clearTranslateForm();" in _render_case("idle")


def test_the_clear_runs_before_the_toggles_are_read():
    """Ordering, not decoration: clearTranslateForm calls restoreLastRunToggles,
    which moves the glossary toggle that willBuildGlossary() reads. Reversed,
    the idle screen would arm its glossary controls off the previous book's
    settings for one frame."""
    body = _code(_render_case("idle"))
    assert body.index("clearTranslateForm();") < body.index("willBuildGlossary()")


def test_clearing_from_inside_render_cannot_re_enter_it():
    """clearTranslateForm is called from within render, so neither it nor
    anything it calls may render or switch tabs — that would be unbounded
    recursion, and the four helpers below are the ones that touch view state."""
    for fn in ("clearTranslateForm", "annotateModelCards", "setGlossaryReuseLock",
               "restoreLastRunToggles", "updateLangSummary"):
        code = _code(_fn(fn))
        assert "render({" not in code, f"{fn} renders — recursion risk"
        assert "switchTab(" not in code, f"{fn} switches tabs — recursion risk"


# ─── The two callers that survive the move ──────────────────────────────────

def test_start_over_keeps_its_own_clear_for_the_polish_branch():
    """Looks redundant, is not: the polish branch returns before ever reaching
    render({kind:"idle"}), so this is the only clear on that path."""
    body = _fn("startOver")
    assert "clearTranslateForm();" in body
    polish = body.split('if (jobKind === "polish") {', 1)[1]
    assert "return;" in polish, "polish branch no longer returns early"
    assert "clearTranslateForm();" not in polish, "the clear must precede the branch"


def test_switch_tab_keeps_its_own_clear_and_only_renders_a_live_run():
    """The other survivor, and the one worth re-checking on any refactor.

    switchTab now delegates to render in exactly one case — a translate/polish
    run that is still going — because that is the one screen a tab click steps
    AWAY from rather than abandons, and `render(state)` is what re-evaluates the
    progress screen's visibility from the tab that was just switched to. It must
    never construct a state (`render({…})`): doing so would make switchTab a
    second author of screen state beside render, which is what its own
    hand-rolled reset list exists instead of."""
    body = _fn("switchTab")
    assert "clearTranslateForm();" in body
    assert "render({" not in _code(body), \
        "switchTab now builds a state — re-derive its reset list against render's"
    assert "render(state);" in _code(body), \
        "switchTab must re-render a live run when returning to the tab that owns it"


# ─── switchTab: the screens a user can leave by clicking a tab ──────────────

def _locked_screens() -> set:
    """The render cases that call setTabsLocked(true)."""
    switch_body = _fn("render").split("switch (next.kind) {", 1)[1]
    locked = set()
    # Read each label to the next `break;`. Fall-through labels ("translating"
    # above "cancelling") share the body below them, and that span covers it.
    for m in re.finditer(r'case "([\w-]+)":', switch_body):
        span = switch_body[m.end():].split("break;", 1)[0]
        if "setTabsLocked(true)" in span:
            locked.add(m.group(1))
    return locked


def test_only_the_glossary_editor_and_a_preview_lock_the_tabs():
    """Closes the set the next tests check.

    A screen that does not lock the tabs is a screen a tab click can leave, and
    each of those must be one of THREE things: idle/file-picked (nothing to
    reset), in switchTab's reset list (abandoned — the form is cleared), or a
    live run (stepped away from — `activeRun` keeps it and the strip leads back).

    The glossary editor stays locked because it holds unsaved text and owns its
    own resume path; a preview stays locked because it is one chapter, has no
    Library card until it finishes, and nothing would lead back to it."""
    locked = _locked_screens()
    assert {"preview-running", "preview-cancelling",
            "glossary-generating", "glossary-review"} <= locked
    assert "preview-config" not in locked, \
        "preview-config now locks tabs — its switchTab reset may be dead code"


def test_a_running_translation_does_not_lock_the_tabs():
    """The stage-1 contract, stated as its own assertion because it is the one
    thing here a well-meaning refactor would put back.

    A running translate/polish must be leavable: the run continues in the
    sidecar, the channel keeps delivering, and the Library card + the run strip
    are the way back in. Locking it again would restore the state measured in
    docs/BACKGROUND_JOBS_INVESTIGATION.md §2.1 — seven batch runs of 41 holding
    the whole app for over an hour, two for over four, one for fourteen."""
    locked = _locked_screens()
    assert "translating" not in locked and "cancelling" not in locked, \
        "a running translation must not lock the tabs — see BACKGROUND_JOBS_INVESTIGATION §3"


def test_switch_tab_resets_every_leavable_preview_screen():
    """preview-config/failed/cancelled were the twin of the glossary bug: none
    locks the tabs, and switchTab's force-idle branch drops `state` without
    touching the form. preview-config is included even though it holds a picked
    file, because that branch discards the file regardless — clearing is what
    makes the screen honest, not what loses the file."""
    body = _fn("switchTab")
    for kind in ("preview-result", "preview-config", "preview-failed", "preview-cancelled"):
        assert f's.kind === "{kind}"' in body, f"{kind} missing from switchTab's reset"
    # …and the finished-job screens keep their own (confirmed) reset.
    assert "clearTranslateForm();" in body.split("hasResult", 1)[1].split("preview-result", 1)[0]


def test_force_idle_branch_exempts_a_live_run():
    """The branch that makes the previous test necessary: leaving any non-idle,
    non-file-picked screen silently rewrites `state` to idle. If this ever grows
    its own clearTranslateForm call, the per-kind list above can be retired.

    `!runLive &&` is the exemption stage 1 added, and it is the whole difference
    between stepping away from a run and losing it: the branch also clears
    `currentJobId`, which is how the cancel button, the watchdog and the batch
    box address the job. Dropping it would leave a run billing with nothing in
    the UI able to name it."""
    body = _fn("switchTab")
    assert re.search(r'if \(!runLive && s\.kind !== "idle" && s\.kind !== "file-picked"\) \{\s*\n\s*state = \{ kind: "idle" \};',
                     body), "switchTab's force-idle branch changed shape"
    assert re.search(r'const runLive = s\.kind === "translating" \|\| s\.kind === "cancelling";',
                     body), "runLive is no longer derived from the two running kinds"
