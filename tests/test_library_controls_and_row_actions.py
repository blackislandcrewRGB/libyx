"""Library filter chips, the detail pane, the row's quick actions, and
focusable card radios.

docs/UX_REPORT_TRIAGE_INVESTIGATION.md B1/B3/G4/S1, and
docs/LIBRARY_V2_INVESTIGATION.md for the redesign these were rewritten against.
They pin properties that are invisible in a screenshot and therefore easy to
undo:

* an action must not move around the shelf depending on status, and the one
  irreversible action must not be reachable by a cursor passing over a row.
  Before B3 a card rendered up to nine buttons chosen by five status
  conditions; now the row promotes two and the pane holds the rest, which is a
  different shape with the same failure mode available to it;
* the row is a wrapper with SIBLING buttons, never a button inside a button —
  the design mockup nests them, which is invalid markup whose inner control is
  unreachable by keyboard;
* every card-shaped radio in the app was `display: none`, which removes the
  control from the accessibility tree AND from tab order, so a model could only
  be chosen with a mouse. That is one CSS line away from returning;
* the status chips are generated from the same map the rows label themselves
  from, which is what keeps a newly added status from being unreachable — and
  a chip is offered only for a status some book actually has, which is the one
  thing the <select> this replaced could not do.
"""
from __future__ import annotations

import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
HTML = (REPO / "index.html").read_text(encoding="utf-8")
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
CSS = (REPO / "src" / "styles.css").read_text(encoding="utf-8")


def _fn_body(sig: str) -> str:
    """A function's source from its signature to the matching closing brace."""
    i = TS.index(sig)
    depth = 0
    started = False
    for k in range(i, len(TS)):
        if TS[k] == "{":
            depth += 1
            started = True
        elif TS[k] == "}":
            depth -= 1
            if started and depth == 0:
                return TS[i:k + 1]
    raise AssertionError(f"unterminated function: {sig}")


# ── G4: card radios stay in the accessibility tree ──────────────────────────

def test_card_radios_are_visually_hidden_not_display_none() -> None:
    """`display: none` on these inputs makes Speed, model and intensity
    unreachable by keyboard and unannounced by a screen reader."""
    for family in ("speed-card", "model-card", "intensity-card"):
        assert not re.search(
            rf"\.{family} input\[type=\"radio\"\]\s*{{\s*display:\s*none",
            CSS,
        ), (
            f".{family}'s radio is back to display:none — the whole card group "
            "drops out of tab order and out of the accessibility tree"
        )

    # The replacement must actually be the clip-rect pattern, not merely absent.
    block = CSS[CSS.index('.speed-card input[type="radio"],'):]
    block = block[:block.index("}")]
    assert "clip: rect(0, 0, 0, 0)" in block and "position: absolute" in block, (
        "card radios are neither display:none nor visually hidden — check what "
        "replaced the rule"
    )


def test_card_focus_ring_moves_to_the_card() -> None:
    """A 2px outline on a 1px clipped input is invisible; the ring has to be
    drawn on the card the user is looking at."""
    for family in ("speed-card", "model-card", "intensity-card"):
        assert f".{family}:has(input:focus-visible)" in CSS, (
            f".{family} has no focus ring, so keyboard focus is invisible there"
        )
        assert f".{family} {{ position: relative; }}" in CSS \
            or re.search(rf"\.{family} \{{[^}}]*position: relative", CSS), (
            f".{family} is not positioned, so the hidden radio escapes its card "
            "and focusing it can scroll the viewport somewhere else"
        )


def test_blocked_batch_card_describes_itself() -> None:
    """The reason must reach a screen reader, not just the eye."""
    body = _fn_body("function renderBatchBlockReason(")
    assert "aria-describedby" in body, (
        "a blocked Batch card announces that it is unavailable but never why"
    )
    assert 'removeAttribute("aria-describedby")' in body, (
        "the describedby is never dropped, so a live card still points at an "
        "empty hidden node"
    )
    for el_id in ("mode-batch-block-reason", "polish-mode-batch-block-reason"):
        assert f'id="{el_id}"' in HTML, (
            f"#{el_id} is gone — aria-describedby would point at nothing"
        )


def test_blocked_batch_card_stops_selling_itself() -> None:
    """Badges hidden by CSS; the sales meta swapped for the reason in TS."""
    assert re.search(
        r"\.speed-card:has\(input:disabled\) \.speed-card-badges\s*{\s*display:\s*none",
        CSS,
    ), 'a greyed-out Batch card still shows "Recommended" and "−50%"'
    body = _fn_body("function renderBatchBlockReason(")
    assert "meta.hidden = reason !== null" in body, (
        "the half-price sales line is still shown on a card that cannot batch"
    )


# ── B3: one shape for the actions, whatever the status ─────────────────────
#
# The row carries NO actions: the detail pane carries all of them, and one
# press on the row opens it. It used to promote two onto the row itself, which
# is what these tests guarded. The invariant they were protecting survives the
# removal and gets stricter — an action must not move around the shelf
# depending on status, and now none of them is on the shelf at all.

def test_delete_is_never_on_the_row() -> None:
    """The only irreversible action must not sit on a row whose contents vary
    by status. It is last in the pane, danger-styled, behind its own confirm."""
    body = _fn_body("function _libActions(")
    m = re.search(
        r"acts\.push\(\{[^}]*library\.action\.delete_book[^}]*\}\)", body, re.S)
    assert m, "the delete action is no longer pushed as a descriptor"
    assert '"overflow"' in m.group(0), "Delete is promotable again"
    assert "danger: true" in m.group(0), "Delete no longer reads as destructive"


def test_the_row_carries_no_action_buttons() -> None:
    """The row is a jacket, a name, and a state column — nothing pressable but
    the row itself.

    Two hover-revealed buttons stood to the right of the state column and
    pushed it left on whichever row the cursor was over, so the status and the
    price, the one thing meant to be read straight down the shelf, moved as the
    hand moved. If a quick-action bar comes back, this fails.
    """
    body = _fn_body("function _libRow(")
    assert "library-row-actions" not in body, (
        "the row builds a quick-action bar again — the state column will shift "
        "under the cursor on whichever row is hovered"
    )
    assert "_libQuickActions" not in TS, (
        "the quick-action picker is back; the pane is the only action surface"
    )
    # As SELECTORS, not as text: the comment left in styles.css names both
    # classes to say why they went, and a bare substring test would read its
    # own tombstone as the thing being buried.
    assert not re.search(r"^\.library-(qa|row-actions)\b", CSS, re.M), (
        "the removed row-action styles are back in styles.css"
    )
    # Exactly one child is appended to the row, and it is the select button.
    assert body.count("row.appendChild(") == 1, (
        "the row appends something besides the select button"
    )
    assert "row.appendChild(select)" in body


def test_at_most_one_reveal_action_is_promotable() -> None:
    """A polished book has two files to reveal, and the pane ranks them: the
    polished file takes the promotable slot, the plain translation drops to
    overflow. The weights outlived the row — the pane's `lead` reads them to
    decide which single action is dressed as the decision."""
    body = _fn_body("function _libActions(")
    assert 'hasPolishedFile ? "overflow" : "inline"' in body, (
        "the plain Reveal is unconditionally inline, so a polished book has two "
        "candidates for the pane's one promoted slot"
    )


def test_the_row_never_nests_a_button_in_a_button() -> None:
    """The mockup puts clickable spans inside the row button. That is invalid
    markup, and the inner control is unreachable by keyboard — so the row stays
    a wrapper div even now that it holds a single child, because the day it
    holds two again a button wrapper would nest one inside the other."""
    body = _fn_body("function _libRow(")
    assert 'row = document.createElement("div")' in body, (
        "the row wrapper is an element other than a div — if it became a button "
        "again, any action added to it would be a nested control"
    )
    assert "select.appendChild(info)" in body


def test_the_pane_offers_every_action_the_descriptors_carry() -> None:
    """The pane replaced the row menu. If it rendered a subset, an action would
    have no way in at all — the row shows two, and nothing else is a door."""
    body = _fn_body("function renderLibraryDetail(")
    assert "const acts = _libActions(b);" in body
    assert re.search(r"for \(const a of acts\)", body), (
        "the pane iterates something other than the full descriptor list"
    )
    # The fixed order must not silently drop an id it does not know.
    assert "ORDER.indexOf" in body and "=== -1 ? ORDER.length" in body, (
        "an action whose id is missing from ORDER is dropped rather than sorted "
        "to the end"
    )


def test_escape_closes_the_pane_but_never_over_a_dialog() -> None:
    """A native <dialog> handles its own Escape. If the pane also acted, one
    keypress would close both — including a confirm the user was reading."""
    i = TS.index("_libState.sel === null) return;")
    window = TS[i - 400:i + 400]
    assert 'document.querySelector("dialog[open]")' in window, (
        "Escape closes the detail pane even while a modal is open"
    )
    assert 'currentTab !== "library"' in window, (
        "Escape steals the key on every tab, not just the Library"
    )


# ── B1: filter/sort over the already-fetched list ───────────────────────────

def test_status_chips_are_generated_from_the_chip_map() -> None:
    """Hand-listing the statuses is how one goes missing when a status is
    added — and it would cost nine new translatable strings."""
    body = _fn_body("function renderLibraryChips(")
    assert "Object.keys(_LIB_CHIP)" in body, (
        "the status chips no longer derive from _LIB_CHIP, so they can offer a "
        "status the shelf does not use — or miss one it does"
    )
    assert "t(_LIB_CHIP[status].key)" in body, (
        "chip labels no longer reuse the strings the rows label themselves with"
    )


def test_a_chip_is_only_offered_for_a_status_some_book_has() -> None:
    """The <select> this replaced could not do it: an <option> carries no count,
    so it offered all nine statuses whether or not any book had one."""
    body = _fn_body("function renderLibraryChips(")
    assert "if (count > 0)" in body, (
        "a status with no books still gets a chip, which filters to an empty "
        "shelf and teaches the reader the filter is broken"
    )


def test_both_flags_beside_the_status_are_reachable() -> None:
    """`recoverable` OVERRIDES the status shown on a row, so filtering by
    "Failed" would not find a failed-but-recoverable book; `polished` is
    invisible to a status filter altogether."""
    body = _fn_body("function renderLibraryChips(")
    assert "LIBRARY_FILTER_RECOVERABLE" in body
    assert "LIBRARY_FILTER_POLISHED" in body
    assert 't("library.chip.ready_to_recover")' in body, (
        "the recoverable chip invented a new string instead of reusing the "
        "row's own"
    )
    applied = _fn_body("function _libStatusOk(")
    assert "b.recoverable" in applied and "b.polished" in applied, (
        "a chip is offered but never applied"
    )


def test_month_headings_are_grouped_on_the_key_the_list_is_sorted_by() -> None:
    """The rows DISPLAY `uploaded_at` and the list is ORDERED by `updated_at`;
    on the reference library those fall in different months for 2 books of 106.
    Grouping on the displayed date would let one heading appear twice."""
    label = _fn_body("function _libMonthLabel(")
    assert "_libSortDate(b)" in label, (
        "month headings are computed from a date other than the sort key"
    )
    applied = _fn_body("function applyLibraryControls(")
    assert "_libSortDate(a) - _libSortDate(b)" in applied, (
        "the date sorts no longer order by the value the headings group on"
    )
    sort_date = _fn_body("function _libSortDate(")
    assert "uploaded_at" in sort_date, (
        "a book with no job row has updated_at 0, which as a date is 1970 — the "
        "upload-date fallback is gone"
    )


def test_the_view_choice_is_stored_as_a_deviation() -> None:
    """`ui_flags.json` holds booleans and only booleans (D-412). Storing STATE
    is unrecoverable for anything whose default is true; storing the DEVIATION
    makes absent and false mean the same thing."""
    body = _fn_body("async function setLibraryView(")
    assert 'value: view === "shelf"' in body, (
        "the view flag stores something other than the deviation from List"
    )
    hydrate = _fn_body("async function hydrateLibraryView(")
    assert 'shelf ? "shelf" : "list"' in hydrate


def test_filtering_never_re_fetches() -> None:
    """Every control is a pass over the already-fetched list; Refresh stays the
    only thing that calls the backend."""
    body = _fn_body("function applyLibraryControls(")
    assert "invoke(" not in body, (
        "applyLibraryControls calls the backend — typing in the search box "
        "would spawn a sidecar round trip per keystroke"
    )
    assert "_libraryBooks" in body


def test_the_three_empty_states_do_not_overlap() -> None:
    """No books at all, books but none matching, and a populated list are three
    different messages; showing two at once is worse than showing neither."""
    body = _fn_body("function applyLibraryControls(")
    assert "libraryEmpty.hidden = !noBooks" in body
    assert "noMatches.hidden = noBooks || shown.length > 0" in body


def test_the_filter_bar_cannot_strand_an_active_filter() -> None:
    """It hides itself on a small shelf — but deleting books down past the
    threshold while a filter is set would leave no way to clear it."""
    body = _fn_body("function applyLibraryControls(")
    assert "&& !filtering" in body, (
        "the filter bar can hide while a filter is still applied, leaving books "
        "invisible with no visible control to bring them back"
    )


def test_cost_sort_counts_glossary_only_spend() -> None:
    """A glossary-only book's spend lives in its own field and would otherwise
    sort as free."""
    body = _fn_body("function _libraryEntrySpend(")
    for field in ("translate_cost_usd", "glossary_cost_usd",
                  "polish_cost_usd", "glossary_only_cost_usd"):
        assert field in body, f"{field} is missing from the sort's total"


# ── S1: stats labels are not truncated ──────────────────────────────────────

def test_stats_bar_labels_wrap_instead_of_truncating() -> None:
    """Horizontal bars exist so long labels have somewhere to go. Two runs of
    one family read identically once an ellipsis cuts them."""
    block = CSS[CSS.index(".stats-bar-label {"):]
    block = block[:block.index("}")]
    assert "text-overflow: ellipsis" not in block, (
        "stats bar labels are truncated again — 'gemini/gemini-2.5…' appears "
        "twice at different prices and cannot be told apart"
    )
    assert "overflow-wrap: break-word" in block
    assert "clamp(" in block, "the label column is back to a fixed narrow width"
