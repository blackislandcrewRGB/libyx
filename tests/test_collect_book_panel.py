"""The book so far — the Collect view's right-hand panel.

`docs/COLLECT_REDESIGN_INVESTIGATION.md`. The panel shows what the pile is
about to become: a cover carrying the book's name, a numbered table of
contents, the totals, and what translating it would cost.

Three things are asserted here that looking at the screen cannot show:

1. **The panel is a VIEW, never a second copy of the pile.** `renderPile` is
   the only thing that draws it, and it computes every number from `pile` at
   draw time. The old view already learned this lesson once — the module
   comment above the pile says an optimistic local edit would be a second copy
   of the order, and the ordering bug it caused would be invisible until a bind
   came out wrong. A panel that cached its own totals is the same defect.
2. **The cost line runs on the REAL estimator.** A words × rate multiplication
   would be a second price for the same run, and two prices that disagree is
   worse than either being wrong. It is the same `estimateJobCostUsd` the
   scorecard and the model cards use — which is also why the pile now records
   characters: that estimator is priced from characters, and a word count is
   not interchangeable with one.
3. **There is exactly one place to name the book.** The cover replaced the
   "Name the book" field; if the old input came back, two controls would set
   the same thing and the bind would have to pick one.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TS = _ROOT / "src" / "main.ts"
_HTML = _ROOT / "index.html"
_CSS = _ROOT / "src" / "styles.css"
_EN = _ROOT / "src" / "i18n" / "locales" / "en.json"


def _ts() -> str:
    return _TS.read_text(encoding="utf-8")


def _html() -> str:
    return _HTML.read_text(encoding="utf-8")


def _panel() -> str:
    """The body of `renderBookPanel`."""
    src = _ts()
    start = src.index("function renderBookPanel(")
    return src[start:src.index("\n}\n", start)]


def _collect_view() -> str:
    html = _html()
    start = html.index('<div id="view-collect"')
    return html[start:html.index("<!-- /#view-collect -->", start)]


# ── The panel is a view of the pile ──────────────────────────────────────────

def test_the_panel_is_drawn_only_by_the_pile_render():
    """One caller, so the panel cannot lag the list beside it."""
    src = _ts()
    calls = re.findall(r"(?<!function )renderBookPanel\(\)", src)
    # One call, inside renderPile, and nothing else. (The declaration matches
    # the same shape, so it is excluded by the keyword before it.)
    assert len(calls) == 1, f"renderBookPanel is called {len(calls)} times"
    render_pile = src[src.index("function renderPile("):]
    render_pile = render_pile[:render_pile.index("\n}\n")]
    assert "renderBookPanel();" in render_pile


def test_the_panel_holds_no_totals_of_its_own():
    """Every number is computed from the pile at draw time — from the part of it
    a bind would take (the ticked articles, else all), and the characters only
    from the articles that will be translated (D-683)."""
    body = _panel()
    assert "const set = pileBindSet();" in body
    assert "set.reduce((sum, c) => sum + c.words, 0)" in body
    assert "translated.reduce((sum, c) => sum + c.chars, 0)" in body


def test_the_contents_are_numbered_in_bind_order():
    """The list you can reorder and the contents beside it are the same order,
    or reordering means nothing."""
    body = _panel()
    assert "set.forEach((clip, index)" in body
    assert "String(index + 1)" in body
    # …and the set keeps the pile's order, whatever order the ticks were made in.
    src = _ts()
    bind_set = src[src.index("function pileBindSet("):]
    bind_set = bind_set[:bind_set.index("\n}\n")]
    assert "pile.filter(" in bind_set


# ── The cost line ────────────────────────────────────────────────────────────

def test_the_cost_line_uses_the_real_estimator():
    body = _panel()
    assert "estimateJobCostUsd(" in body, \
        "the panel priced the run itself instead of asking the estimator"
    # Characters, not words: the estimator's `bookChars` parameter.
    assert re.search(r"estimateJobCostUsd\([^)]*chars,", body), \
        "the estimate is being fed something other than the character total"


def test_an_unpriced_model_is_said_rather_than_quoted_as_zero():
    """A model with no published rate contributes 0, and 0 reads as free."""
    body = _panel()
    assert "est.unpriced.length" in body
    assert "collect.book.costUnpriced" in body


def test_the_estimate_is_priced_at_the_remembered_model():
    """D-156's memory first, the picker's own default second — so the fallback
    cannot drift away from what the app recommends."""
    src = _ts()
    fn = src[src.index("function bookEstimateModel("):]
    fn = fn[:fn.index("\n}\n")]
    assert "LS_KEY_TRANSLATE_MODEL" in fn
    assert "modelSelect.value" in fn


def test_the_cost_line_names_the_model_the_way_the_picker_does():
    body = _panel()
    assert "labelForModelValue(model)" in body, \
        "the price is attributed with the short name, not the picker's label"


# ── One place to name the book ───────────────────────────────────────────────

def test_the_name_the_book_field_is_gone():
    view = _collect_view()
    assert 'id="collect-title"' not in view
    assert "collect-title-input" not in view
    src = _ts()
    assert "collectTitleIn" not in src


def test_the_footer_summary_is_gone():
    """Its two jobs — the count and the word total — are stat rows now."""
    view = _collect_view()
    assert 'id="collect-total"' not in view
    assert "collectTotal" not in _ts()


def test_the_bind_button_reads_the_cover():
    src = _ts()
    fn = src[src.index("async function bindPile("):]
    fn = fn[:fn.index("\n}\n")]
    assert "bookTitle()" in fn
    title_fn = src[src.index("function bookTitle("):]
    title_fn = title_fn[:title_fn.index("\n}\n")]
    assert "collectCoverTitle.textContent" in title_fn
    assert "bookDefaultTitle()" in title_fn, \
        "an empty cover would bind an untitled book"


# ── Layout ───────────────────────────────────────────────────────────────────

def test_the_book_column_is_sticky_and_stacks_when_narrow():
    css = _CSS.read_text(encoding="utf-8")
    right = css[css.index(".collect-right {"):]
    right = right[:right.index("}")]
    assert "position: sticky" in right
    # …and stops being sticky once the columns stack, or it follows the reader
    # down a single-column page.
    narrow = css[css.index("@media (max-width: 900px) {\n  .collect-cols"):]
    narrow = narrow[:narrow.index("\n}\n")]
    assert "flex-direction: column" in narrow
    assert "position: static" in narrow


def test_the_empty_pile_disables_the_bind():
    body = _panel()
    assert "collectBindBtn.disabled = set.length === 0 || pileBusy;" in body
    assert "collect.book.bindEmpty" in body


# ── Strings ──────────────────────────────────────────────────────────────────

def test_every_string_in_the_view_is_translatable():
    """No hardcoded UI text: 42 languages regenerate from en.json alone."""
    keys = set(json.loads(_EN.read_text(encoding="utf-8")))
    view = _collect_view()
    used = set(re.findall(r'data-i18n="(?:\[[^\]]+\])?([^"]+)"', view))
    missing = sorted(k for k in used if k not in keys)
    assert not missing, f"markup names keys en.json does not have: {missing}"

    panel_keys = set(re.findall(r't\("(collect\.[^"]+)"', _panel()))
    missing = sorted(k for k in panel_keys if k not in keys)
    assert not missing, f"the panel asks for keys en.json does not have: {missing}"


# ── The cover is the field ───────────────────────────────────────────────────

def test_the_title_cannot_be_cleared_only_replaced():
    """An empty cover means the default name, not an untitled book — the same
    rule the old placeholder enforced, now that there is no placeholder."""
    src = _ts()
    fn = src[src.index("function commitBookTitle("):]
    fn = fn[:fn.index("\n}\n")]
    assert "|| bookDefaultTitle()" in fn


def test_enter_finishes_the_name_instead_of_starting_a_line():
    """A contenteditable takes Enter as a newline. A cover with a paragraph on
    it is not a cover."""
    src = _ts()
    wire = src[src.index("function wireCollect("):]
    wire = wire[:wire.index("\n}\n")]
    assert re.search(r'collectCoverTitle\.addEventListener\("keydown"', wire)
    assert 'event.key === "Enter"' in wire and "event.preventDefault()" in wire
    assert 'collectCoverTitle.addEventListener("blur", () => commitBookTitle());' in wire


def test_a_pasted_title_arrives_as_words_only():
    """Pasted out of the article it names, a title would otherwise carry the
    site's markup into the cover."""
    src = _ts()
    wire = src[src.index("function wireCollect("):]
    wire = wire[:wire.index("\n}\n")]
    paste = wire[wire.index('collectCoverTitle.addEventListener("paste"'):]
    assert 'getData("text/plain")' in paste
    assert "event.preventDefault();" in paste


def test_the_name_survives_a_restart():
    src = _ts()
    assert 'LS_KEY_BOOK_TITLE = "libyx.collectBookTitle"' in src
    restore = src[src.index("function restoreBookTitle("):]
    restore = restore[:restore.index("\n}\n")]
    assert "localStorage.getItem(LS_KEY_BOOK_TITLE)" in restore


def test_an_unnamed_book_stores_nothing():
    """So that switching the interface language shows the new default rather
    than yesterday's — the switch reloads, and a stored default would stick."""
    src = _ts()
    fn = src[src.index("function commitBookTitle("):]
    fn = fn[:fn.index("\n}\n")]
    assert "removeItem(LS_KEY_BOOK_TITLE)" in fn


def test_the_cover_reacts_when_an_article_joins():
    src = _ts()
    assert len(re.findall(r"(?<!function )bookBump\(\)", src)) >= 2, \
        "an ingestion path adds an article without the book showing for it"


def test_the_bump_is_asked_for_not_assumed():
    """Refused in both places: the caller checks, and the stylesheet refuses
    again — a media query is the guard a future caller cannot forget."""
    src = _ts()
    fn = src[src.index("function bookBump("):]
    fn = fn[:fn.index("\n}\n")]
    assert "prefers-reduced-motion: reduce" in fn
    css = _CSS.read_text(encoding="utf-8")
    guard = css[css.index("@media (prefers-reduced-motion: reduce) {\n  .book-cover.is-bump"):]
    assert "animation: none" in guard[:200]


# ── The cover picture ────────────────────────────────────────────────────────

def test_the_drop_is_routed_by_what_the_file_is():
    """Not by where it landed. Tauri reports a drop in PHYSICAL window pixels,
    whose relation to this document's coordinates cannot be checked without
    shipping — and a picture dropped on the cover that silently does nothing is
    the fault that would ship. Position buys nothing anyway: no file type means
    one thing over the pile and another over the cover."""
    src = _ts()
    fn = src[src.index("async function dropOnCollect("):]
    fn = fn[:fn.index("\n}\n")]
    # The article test lives in one predicate since Markdown and text joined the
    # EPUB (D-683); the picker and addToPile ask the same one.
    assert "isPileArticleFile" in fn and "png|jpe?g|webp" in fn
    kinds = src[src.index("function isPileArticleFile("):]
    kinds = kinds[:kinds.index("\n}\n")]
    assert ".epub" in kinds and "PILE_TEXT_FILE" in kinds
    assert "md|markdown|txt" in src[src.index("const PILE_TEXT_FILE"):][:80]
    assert "position" not in fn
    # …and one handler, so there is no second one for a drop to fall through to.
    assert len(re.findall(r"dropOnCollect\(", src)) == 2


def test_the_stored_cover_is_the_crop_that_was_shown():
    """`background-size: cover` crops what you see. A book whose cover is not
    the crop you approved is a small lie told at the last moment."""
    src = _ts()
    assert "const COVER_ASPECT = 150 / 210;" in src
    css = _CSS.read_text(encoding="utf-8")
    rule = css[css.index(".book-cover.has-image {"):]
    rule = rule[:rule.index("}")]
    assert "background-size: cover" in rule, "the cover would letterbox"
    box = css[css.index(".book-cover {"):]
    box = box[:box.index("}")]
    assert "width: 150px" in box and "height: 210px" in box, \
        "the panel and COVER_ASPECT have come apart"


def test_transparency_does_not_become_a_black_band():
    fn = _ts()[_ts().index("async function coverFromFile("):]
    fn = fn[:fn.index("\n}\n")]
    assert 'ctx.fillStyle = "#ffffff"' in fn
    assert fn.index("fillRect") < fn.index("drawImage"), \
        "the fill is painted over the picture instead of under it"


def test_the_book_does_not_balloon():
    src = _ts()
    assert "const COVER_MAX_EDGE = 1600;" in src
    assert "const COVER_QUALITY = 0.85;" in src
    fn = src[src.index("async function coverFromFile("):]
    fn = fn[:fn.index("\n}\n")]
    assert 'toDataURL("image/jpeg", COVER_QUALITY)' in fn
    assert "Math.min(1, COVER_MAX_EDGE" in fn, \
        "a small picture would be scaled UP to the cap"


def test_the_cover_state_comes_back_from_the_backend():
    """The same rule the pile follows: no local copy of a truth on disk."""
    src = _ts()
    fn = src[src.index("async function adoptCoverPath("):]
    fn = fn[:fn.index("\n}\n")]
    assert "read_picture_data_url" in fn
    assert "if (path === bookCoverPath) return;" in fn, \
        "the picture is re-read on every reorder and every rename"
    call = src[src.index("async function pileCall("):]
    call = call[:call.index("\n}\n")]
    assert 'if ("cover" in result) await adoptCoverPath(result.cover ?? null);' in call


def test_the_title_stays_legible_on_any_picture():
    css = _CSS.read_text(encoding="utf-8")
    scrim = css[css.index(".book-cover.has-image::before {"):]
    scrim = scrim[:scrim.index("}")]
    assert "linear-gradient" in scrim and "pointer-events: none" in scrim
    title = css[css.index(".book-cover.has-image .book-cover-title {"):]
    assert "text-shadow" in title[:title.index("}")]


def test_the_cover_can_be_taken_off_from_the_panel():
    src = _ts()
    assert 'collectCoverRemove.addEventListener("click", () => void removeBookCover());' in src
    fn = src[src.index("async function removeBookCover("):]
    fn = fn[:fn.index("\n}\n")]
    assert 'pileCall("uncover")' in fn


def test_replacing_the_cover_shows_the_new_picture():
    """The stored cover has ONE path, so a replacement arrives at the same
    address as the picture it replaces — and `adoptCoverPath`'s unchanged-path
    shortcut, right for every reorder and rename, would leave the old one up."""
    src = _ts()
    fn = src[src.index("async function setBookCover("):]
    fn = fn[:fn.index("\n}\n")]
    assert "bookCoverUrl = dataUrl;" in fn
    assert fn.index('pileCall("cover"') < fn.index("bookCoverUrl = dataUrl;"), \
        "the panel is set before the store confirms it took"


def test_an_empty_pile_is_nought_pages():
    """Unlike a row's reading time, the page count has no floor: "≈ 1 pages"
    beside "0 articles" reads as a counter that cannot count."""
    body = _panel()
    assert "const pages = words ? Math.max(1, Math.round(words / WORDS_PER_PAGE)) : 0;" in body
