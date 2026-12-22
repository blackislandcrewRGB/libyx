"""The pile's rows: dragged rather than stepped, and saying what they are.

`docs/COLLECT_REDESIGN_INVESTIGATION.md`. Three things are asserted that a
screenshot cannot show:

1. **The drag is pointer-based, not HTML5 `draggable`.** Tauri intercepts the
   OS drag session to deliver file drops — the very channel this view listens
   on for dropped EPUBs — and HTML5 drag-and-drop is built on that same
   machinery. A row drag that works on macOS and quietly does nothing on
   Windows is the kind of fault that ships, because the platform it breaks on
   is the one not being looked at. Pointer capture is also already this app's
   drag idiom (both resizable rails use it), so there is one pattern to know.
2. **The pile does not become mouse-only.** Replacing two buttons with a
   gesture removes the only keyboard route to reordering unless one is put
   back.
3. **The order still comes from the backend.** The drop sends `order` and the
   pile is replaced by what returns. The module comment above `pile` says why:
   an optimistic local move would be a second copy of the order, and the bug
   would be invisible until a bind came out wrong.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TS = _ROOT / "src" / "main.ts"
_CSS = _ROOT / "src" / "styles.css"
_EN = _ROOT / "src" / "i18n" / "locales" / "en.json"


def _ts() -> str:
    return _TS.read_text(encoding="utf-8")


def _fn(name: str) -> str:
    src = _ts()
    start = src.index(f"function {name}(")
    return src[start:src.index("\n}\n", start)]


# ── The drag ─────────────────────────────────────────────────────────────────

def test_the_drag_never_touches_the_os_drag_session():
    """HTML5 draggable would collide with Tauri's file-drop interception."""
    src = _ts()
    # The word itself appears in the comment explaining why it is not used, so
    # the assertion is on the two things that would actually turn it on.
    assert not re.search(r"\.draggable\s*=|draggable=", src), \
        "an HTML5 drag has appeared — it shares the OS machinery Tauri takes over"
    assert 'addEventListener("dragstart"' not in src


def test_the_drag_uses_this_app_s_own_pointer_idiom():
    wire = _fn("wirePileDrag")
    assert "setPointerCapture" in wire and "hasPointerCapture" in wire
    assert 'addEventListener("pointercancel"' in wire, \
        "a cancelled gesture would leave the row lifted out of the list"


def test_a_twitch_on_the_grip_is_not_a_reorder():
    src = _ts()
    assert "PILE_DRAG_SLOP" in src
    wire = _fn("wirePileDrag")
    assert "Math.abs(moved) < PILE_DRAG_SLOP" in wire


def test_the_drop_line_is_placed_and_not_inserted():
    """A placeholder element between rows reflows the list on every pointer
    move — which moves the midpoints the insertion index is computed from."""
    show = _fn("pileShowDropLine")
    assert "style.top" in show
    css = _CSS.read_text(encoding="utf-8")
    line = css[css.index(".collect-drop-line {"):]
    line = line[:line.index("}")]
    assert "position: absolute" in line
    assert "height: 3px" in line
    assert "pointer-events: none" in line, \
        "the line would take the pointer events the drag needs"
    # …which needs the list to be the positioning context.
    lst = css[css.index(".collect-list { display: flex;"):]
    assert "position: relative" in lst[:lst.index("}")]


def test_the_grip_does_not_scroll_the_page_instead():
    css = _CSS.read_text(encoding="utf-8")
    grip = css[css.index(".collect-grip {"):]
    assert "touch-action: none" in grip[:grip.index("}")]


def test_the_order_still_comes_back_from_the_backend():
    move = _fn("movePileTo")
    assert 'pileCall("order", order)' in move
    assert "pile.splice" not in move and "pile[" not in move, \
        "the pile was reordered locally — a second copy of the order"


def test_the_insertion_index_accounts_for_the_lifted_row():
    """Gap indices count the list BEFORE the row is taken out of it; dropping
    below your own position is otherwise off by one."""
    move = _fn("movePileTo")
    assert "insertAt > from ? insertAt - 1 : insertAt" in move


# ── The keyboard route ───────────────────────────────────────────────────────

def test_the_pile_does_not_become_mouse_only():
    wire = _fn("wirePileDrag")
    assert "e.altKey" in wire
    assert '"ArrowUp"' in wire and '"ArrowDown"' in wire
    assert "row.tabIndex = 0" in _fn("renderPile"), \
        "a row that cannot be focused cannot be moved from the keyboard"


def test_focus_follows_the_row_and_not_the_position():
    """Otherwise a second ⌥↓ moves whatever slid into the place under the
    cursor."""
    wire = _fn("wirePileDrag")
    assert 'data-index="${index + delta}"' in wire


# ── What a row says about itself ─────────────────────────────────────────────

def test_a_row_says_where_the_article_came_from():
    fn = _fn("clippingSource")
    assert "new URL(url).hostname" in fn
    assert 'replace(/^www\\./, "")' in fn
    assert "collect.row.pasted" in fn and "collect.row.epub" in fn


def test_an_older_clipping_is_not_guessed_at():
    """`origin` did not always exist. A guess would be wrong for exactly the
    rows that predate it."""
    fn = _fn("clippingSource")
    assert fn.rstrip().endswith('return "";')


def test_the_reading_time_is_never_zero():
    """An article that exists takes time to read; '0 min' reads as a broken
    counter rather than as a short piece."""
    fn = _fn("readingMinutes")
    assert "Math.max(1," in fn
    assert "WORDS_PER_MINUTE" in fn
    assert "const WORDS_PER_MINUTE = 230;" in _ts()


def test_remove_is_quiet_until_it_is_reached_for():
    """Removing is the one action here that cannot be undone, and a row of red
    crosses reads as a list of problems."""
    css = _CSS.read_text(encoding="utf-8")
    rule = css[css.index(".collect-remove {"):]
    assert "opacity: 0.55" in rule[:rule.index("}")]
    assert ".collect-row:hover .collect-remove" in css
    hover = css[css.index(".collect-remove:hover {"):]
    assert "var(--danger)" in hover[:hover.index("}")]


def test_the_stepper_is_gone_from_the_strings_too():
    keys = json.loads(_EN.read_text(encoding="utf-8"))
    assert "collect.moveUp" not in keys and "collect.moveDown" not in keys, \
        "the arrow buttons' strings outlived the arrows"
    assert "collect.reorder" in keys


def test_every_row_string_is_translatable():
    keys = set(json.loads(_EN.read_text(encoding="utf-8")))
    used = set(re.findall(r't\("(collect\.[^"]+)"', _fn("renderPile") + _fn("clippingSource")))
    missing = sorted(k for k in used if k not in keys)
    assert not missing, f"the rows ask for keys en.json does not have: {missing}"


# ── Picking several at once ──────────────────────────────────────────────────
# Curating a pile is mostly subtraction, and doing it one ✕ at a time — each
# with its own confirmation — was the chore this answers.

def test_the_bulk_remove_is_one_call_and_not_a_loop():
    """THE cost this prevents: every `pileCall` spawns the sidecar and reads the
    whole pile back. Looping the single-row path over eight ticked articles is
    eight processes, eight re-reads and eight redraws — and eight chances for
    the list to shift under a half-finished job."""
    body = _fn("removePickedFromPile")
    assert 'pileCall("remove", ids)' in body, \
        "the bulk remove no longer sends every id in one call"
    assert body.count("pileCall(") == 1, \
        "the bulk remove calls the backend more than once"


def test_the_backend_removes_every_id_it_was_given():
    """`args` was always a list and the dispatch read `args[0]`, so a caller
    asking for five got one removed and four silently kept — the worst shape of
    all, because the pile comes back looking like the call worked."""
    src = (_ROOT / "cli" / "sidecar.py").read_text(encoding="utf-8")
    block = src[src.index('elif action == "remove":'):]
    block = block[:block.index('elif action == "rename":')]
    # Code only. The comment above the dispatch quotes the `args[0]` it replaced,
    # and a test that reads its own explanation is a test about prose.
    code = "\n".join(l for l in block.splitlines() if not l.strip().startswith("#"))
    assert "for cid in args" in code, "the remove dispatch ignores ids again"
    assert "args[0]" not in code, "the remove dispatch is back to the first id only"


def test_the_selection_is_kept_by_id_and_pruned_to_the_pile():
    """The pile is dragged into a new order, renamed in place and rebuilt from
    the backend's answer after every call. A remembered POSITION would point at
    a different article after any of those, and a remembered id that has been
    removed would keep a count on the bar for a row that is gone."""
    assert "const pilePicked = new Set<string>();" in _ts(), \
        "the selection is no longer a set of ids"
    body = _fn("renderPile")
    assert "pilePicked.delete(id)" in body, \
        "a removed article can stay selected — the bar would count a row that is gone"
    assert body.index("pilePicked.delete(id)") < body.index("pile.forEach"), \
        "the selection is pruned after the rows are drawn, so a stale id draws a tick"


def test_the_bar_and_the_boxes_come_from_one_number():
    """Two readings of "is anything selected" is how a bar comes to stand open
    over a list that has stopped showing its checkboxes."""
    body = _fn("renderPileSelection")
    assert "const n = pilePicked.size;" in body
    for driven in ("collectSelBar.hidden = n === 0",
                   'collectList.classList.toggle("is-picking", n > 0)'):
        assert driven in body, f"{driven} no longer reads the one count"


def test_the_checkbox_is_quiet_until_it_is_reached_for():
    """Same rule as the ✕ beside it, and for the same reason: a standing column
    of checkboxes over three articles is chrome for an act nobody has started.
    Never `display:none` — the box has to stay in the layout so rows do not
    shift as the pointer crosses them, and stay reachable by Tab."""
    css = _CSS.read_text(encoding="utf-8")
    rule = css[css.index(".collect-pick {"):]
    rule = rule[:rule.index("}")]
    assert "opacity: 0" in rule
    assert "display: none" not in rule and "visibility" not in rule
    for reveal in (".collect-row:hover .collect-pick",
                   ".collect-row:focus-within .collect-pick",
                   ".collect-list.is-picking .collect-pick"):
        assert reveal in css, f"{reveal} no longer brings the box back"


def test_the_range_tick_reads_the_mouse_and_not_the_change():
    """`shiftKey` rides on the mouse event; `change` does not carry it. Wiring
    this to `change` would make shift-click a plain tick and the range would
    silently never happen."""
    body = _fn("renderPile")
    picker = body[body.index('pick.className = "collect-pick"'):]
    assert 'box.addEventListener("click"' in picker, \
        "the tick is wired to change, so shift-click cannot be seen"
    assert "shiftKey" in picker


def test_the_bulk_remove_names_the_number_before_it_runs():
    """The only act in this view that cannot be undone, and the whole point of
    it is that it touches more than one thing at a time."""
    body = _fn("removePickedFromPile")
    assert "tauriConfirm(" in body
    assert "collect.sel.removeConfirm" in body
    keys = json.loads(_EN.read_text(encoding="utf-8"))
    for form in ("_one", "_other"):
        assert f"collect.sel.removeConfirm{form}" in keys, \
            "the confirmation has no plural form — it would say '1 articles'"
        assert "{{count}}" in keys[f"collect.sel.removeConfirm{form}"]


# ── What the row says about itself ───────────────────────────────────────────

def test_a_row_says_when_the_article_turned_up():
    """The pile is ordered by HAND, so a row's position says nothing about when
    it arrived — and a pile collected over weeks is the one where that is the
    question being asked."""
    body = _fn("renderPile")
    assert "clip.added_at" in body, "the date is on the record and not drawn"
    assert "collect.metaAdded" in body
    keys = json.loads(_EN.read_text(encoding="utf-8"))
    assert "{{date}}" in keys["collect.metaAdded"]


def test_a_row_says_whether_the_article_has_been_into_a_book():
    """Binding does not empty the pile (`clippings.bind_clippings`), so without
    this an article used in June and one added five minutes ago are the same
    row. Said twice on purpose: an edge you see sweeping the list, words you
    read when you stop at one."""
    body = _fn("renderPile")
    assert "clip.bound_at" in body
    assert 'row.classList.toggle("is-bound"' in body, "no mark on the row itself"
    css = _CSS.read_text(encoding="utf-8")
    assert ".collect-row.is-bound" in css and ".collect-bound" in css
    keys = json.loads(_EN.read_text(encoding="utf-8"))
    assert "{{date}}" in keys["collect.metaBound.title"], \
        "the tooltip does not say WHEN, which is what decides a second binding"


def test_the_bound_mark_is_a_different_kind_of_mark_from_the_tick():
    """Two washes of one amber on a row read as one state at half strength. The
    tick already owns the background wash, so `is-bound` takes the edge — and
    not the accent, because the accent IS the selection here."""
    css = _CSS.read_text(encoding="utf-8")
    picked = css[css.index(".collect-row.is-picked {"):]
    picked = picked[:picked.index("}")]
    bound = css[css.index(".collect-row.is-bound {"):]
    bound = bound[:bound.index("}")]
    assert "background" in picked and "background" not in bound
    assert "border-left" in bound
    assert "var(--accent)" not in bound, "the bound mark wears the selection colour"


def test_the_bound_edge_does_not_move_the_row_it_marks():
    """A 3px border where a 1px one was pushes every bound row two pixels right,
    and a list where the marked rows do not line up reads as broken rather than
    as marked."""
    css = _CSS.read_text(encoding="utf-8")
    bound = css[css.index(".collect-row.is-bound {"):]
    bound = bound[:bound.index("}")]
    assert re.search(r"border-left:\s*3px", bound)
    assert re.search(r"padding-left:\s*calc\(", bound), \
        "the wider border is not given back, so bound rows sit 2px in"
