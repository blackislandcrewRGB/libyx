"""Unit tests for app.chapter_detect (D-196, Fas 1a).

Covers the deterministic core: monolith detection, block flattening (wrapper-div
descent + cross-fragment indexing), heading-candidate filtering, the heuristic
first guess, and — the load-bearing new logic — anchor→block-index resolution
(strictly increasing, running-header first-occurrence, drop-unmatched). The LLM
call itself is exercised end-to-end against real books in the build session, not
here (it needs litellm + a key)."""

from types import SimpleNamespace

from app import chapter_detect as cd


def _doc(cid, inner_html):
    xhtml = (f'<?xml version="1.0" encoding="utf-8"?>'
             f'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>x</title></head>'
             f'<body class="calibre">{inner_html}</body></html>')
    return (cid, f"{cid}.html", xhtml.encode("utf-8"))


def _entry(section, words, ids):
    return SimpleNamespace(section=section, words=words, ids=tuple(ids))


# ── flatten_content_blocks ──────────────────────────────────────────────────
def test_flatten_descends_single_wrapper_div():
    # body > div.calibre1 > (p, p, p): partition the paragraphs, not the wrapper.
    doc = _doc("d0", '<div class="calibre1"><p>Alpha</p><p>Beta</p><p>Gamma</p></div>')
    blocks = cd.flatten_content_blocks([doc])
    assert [b.text for b in blocks] == ["Alpha", "Beta", "Gamma"]
    assert [b.index for b in blocks] == [0, 1, 2]
    assert all(b.doc_id == "d0" for b in blocks)


def test_flatten_indexes_across_fragments():
    d0 = _doc("d0", "<p>one</p><p>two</p>")
    d1 = _doc("d1", "<p>three</p>")
    blocks = cd.flatten_content_blocks([d0, d1])
    assert [b.index for b in blocks] == [0, 1, 2]
    assert [b.doc_id for b in blocks] == ["d0", "d0", "d1"]


def test_flatten_detects_bold():
    doc = _doc("d0", '<p><span class="bold">HEADING</span></p><p>body text</p>')
    blocks = cd.flatten_content_blocks([doc])
    assert blocks[0].bold is True
    assert blocks[1].bold is False


# ── extract_candidates / _heading_like ──────────────────────────────────────
def test_extract_candidates_keeps_headings_drops_noise():
    doc = _doc("d0",
               '<p><span class="bold">PROLOGUE</span></p>'      # bold + caps → keep
               "<p>199</p>"                                     # page number → drop
               "<p>The City of the Saints</p>"                  # title case → keep
               "<p>this is ordinary running body prose that continues for a while</p>"  # long/lowercase → drop
               "<p>• a bulleted fragment</p>")                  # bullet → drop
    blocks = cd.flatten_content_blocks([doc])
    cands = {c.text for c in cd.extract_candidates(blocks)}
    assert "PROLOGUE" in cands
    assert "The City of the Saints" in cands
    assert "199" not in cands
    assert not any("ordinary running body" in c for c in cands)
    assert not any(c.startswith("•") for c in cands)


def test_extract_candidates_counts_running_header():
    inner = "".join(f'<p><span class="bold">CHAPTER TWO</span></p><p>body {i}</p>'
                    for i in range(3))
    blocks = cd.flatten_content_blocks([_doc("d0", inner)])
    cands = cd.extract_candidates(blocks)
    ch2 = [c for c in cands if c.text == "CHAPTER TWO"]
    assert len(ch2) == 1                # deduped
    assert ch2[0].count == 3           # but counted
    assert ch2[0].block_index == 0     # first occurrence kept


# ── heuristic_boundaries ────────────────────────────────────────────────────
def test_heuristic_boundaries_numberwords_and_parts():
    doc = _doc("d0",
               "<p>ONE</p><p>The Beginning</p>"
               "<p>PART II</p>"
               "<p>TWO</p><p>The Middle</p>"
               "<p>PROLOGUE</p>")
    blocks = cd.flatten_content_blocks([doc])
    cands = cd.extract_candidates(blocks)
    bounds = cd.heuristic_boundaries(cands)
    kinds = {b.anchor: b.kind for b in bounds}
    assert kinds.get("ONE") == "chapter"
    assert kinds.get("TWO") == "chapter"
    assert kinds.get("PART II") == "part"
    assert kinds.get("PROLOGUE") == "frontmatter"
    # number-word chapter borrows the following line as its title
    one = next(b for b in bounds if b.anchor == "ONE")
    assert one.title == "The Beginning"


# ── resolve_boundaries (the critical new logic) ─────────────────────────────
def _blocks_from(texts):
    inner = "".join(f"<p>{t}</p>" for t in texts)
    return cd.flatten_content_blocks([_doc("d0", inner)])


def test_resolve_first_occurrence_of_running_header():
    # "CHAPTER 2" repeats (running header); the boundary must be its FIRST index.
    blocks = _blocks_from(["Intro", "CHAPTER 2", "body", "CHAPTER 2", "more", "CHAPTER 2"])
    out = cd.resolve_boundaries([{"anchor": "CHAPTER 2", "title": "Ch 2", "kind": "chapter"}], blocks)
    assert len(out) == 1
    assert out[0].block_index == 1


def test_resolve_is_strictly_increasing_and_ordered():
    blocks = _blocks_from(["A", "PROLOGUE", "x", "ONE", "y", "TWO", "z"])
    raw = [{"anchor": "PROLOGUE", "title": "P", "kind": "frontmatter"},
           {"anchor": "ONE", "title": "One", "kind": "chapter"},
           {"anchor": "TWO", "title": "Two", "kind": "chapter"}]
    out = cd.resolve_boundaries(raw, blocks)
    idxs = [b.block_index for b in out]
    assert idxs == sorted(idxs)
    assert all(idxs[i] < idxs[i + 1] for i in range(len(idxs) - 1))


def test_resolve_drops_unmatched_anchor():
    blocks = _blocks_from(["A", "ONE", "b"])
    raw = [{"anchor": "ONE", "title": "One", "kind": "chapter"},
           {"anchor": "NONEXISTENT HEADING", "title": "x", "kind": "chapter"}]
    out = cd.resolve_boundaries(raw, blocks)
    assert [b.anchor for b in out] == ["ONE"]


def test_resolve_same_anchor_twice_advances_cursor():
    # Two real sections both literally titled "Interlude" → each resolves to a
    # distinct, later occurrence (cursor advances past the first).
    blocks = _blocks_from(["Interlude", "aaa", "Interlude", "bbb"])
    raw = [{"anchor": "Interlude", "title": "First", "kind": "chapter"},
           {"anchor": "Interlude", "title": "Second", "kind": "chapter"}]
    out = cd.resolve_boundaries(raw, blocks)
    assert [b.block_index for b in out] == [0, 2]


# ── detect_monolith ─────────────────────────────────────────────────────────
def test_detect_monolith_flags_single_large_body():
    doc_items = [_doc("t", "<p>title</p>"), _doc("id1", "<p>body</p>")]
    entries = [_entry("front", 0, ["t"]), _entry("body", 118195, ["id1", "id2"])]
    rep = cd.detect_monolith(doc_items, entries)
    assert rep.is_monolith is True
    assert rep.body_docs == 1
    assert rep.monolith_ids == ("id1", "id2")


def test_detect_monolith_ignores_normal_book():
    entries = [_entry("body", 900, [f"c{i}"]) for i in range(76)]
    rep = cd.detect_monolith([], entries)
    assert rep.is_monolith is False


def test_detect_monolith_ignores_short_single_doc():
    # One body doc but only a pamphlet's worth of words → not worth re-splitting.
    entries = [_entry("front", 0, ["t"]), _entry("body", 4000, ["id1"])]
    rep = cd.detect_monolith([], entries)
    assert rep.is_monolith is False


# ── boundary_confidence (heuristic trustworthiness, no LLM) ──────────────────
def _b(idx, anchor, title="", kind="chapter"):
    return cd.Boundary(block_index=idx, title=title or anchor, kind=kind, anchor=anchor)


def test_confidence_high_for_clean_numbered_run():
    # ONE..FIVE spread across the book → reliable.
    bounds = [_b(i * 100, w) for i, w in
              enumerate(["ONE", "TWO", "THREE", "FOUR", "FIVE"])]
    v = cd.boundary_confidence(bounds, total_blocks=500)
    assert v.level == "high"
    assert "1–5" in v.reason_en
    assert v.reason_key == "detect.confidence.high"
    assert v.reason_params == {"last": 5}


def test_confidence_low_when_numbering_doesnt_start_at_one():
    # Numbers that start high (page numbers / running headers / partial match) →
    # no 1-based run → low, and the reason flags the not-starting-at-1 tell.
    bounds = [_b(i * 50, f"CHAPTER {20 + i}") for i in range(6)]
    v = cd.boundary_confidence(bounds, total_blocks=400)
    assert v.level == "low"
    assert "start at 1" in v.reason_en
    assert v.reason_key == "detect.confidence.lowPageNumbers"


def test_confidence_low_without_numbering():
    bounds = [_b(10, "Foreword", kind="frontmatter"), _b(200, "Some Title")]
    v = cd.boundary_confidence(bounds, total_blocks=500)
    assert v.level == "low"


def test_confidence_none_when_no_boundaries():
    v = cd.boundary_confidence([], total_blocks=500)
    assert v.level == "none"
    assert v.reason_key == "detect.confidence.none"


def test_confidence_low_when_boundaries_clustered():
    # A clean 1..5 run but all in the first 5% of the book → not spread → low.
    bounds = [_b(i, w) for i, w in enumerate(["ONE", "TWO", "THREE", "FOUR", "FIVE"])]
    v = cd.boundary_confidence(bounds, total_blocks=1000)
    assert v.level == "low"
