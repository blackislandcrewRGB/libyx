"""Pulling the articles out of a magazine and leaving the rest.

The goal these serve: read an issue of The Weekly Review as the
articles and nothing else, as chapters on a Kobo. That makes DISCARDING the
point rather than a side effect — and discarding is the one irreversible act in
the PDF chain, so the tests here are as much about what must survive as about
what must go.

Measured on a real 80-page issue: the body is set at 9pt and headlines at 18pt,
and 83 lines carry a continuation mark. Those are the two signals the module
runs on, and both are publication conventions rather than universal truths — if
a future magazine breaks them, these tests are where that shows up.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.pdf_extract import (  # noqa: E402
    REFERENCE_MARK,
    Block,
    ExtractedBook,
    Typography,
)
from app.pdf_magazine import (  # noqa: E402
    MIN_ARTICLE_CHARS,
    Article,
    is_listing_run,
    belongs_to_the_article_above,
    CONTINUES_MARKS,
    RESUMES_MARKS,
    drop_trailing_labels,
    give_back_inherited_endings,
    split_at_end_mark,
    is_dateline,
    is_kicker,
    looks_like_furniture,
    segment,
)

BODY = 9.0
HEADLINE = 18.0
TYPO = Typography(0.0, 0.0, False, None, 0.0, None, BODY, ("measure",))

# Public domain: Thoreau, *Walden* (1854). It replaced a real magazine's
# prose (D-643); what the tests need from it is a single sentence long
# enough to be a body block, repeated three times, carrying one phrase that
# occurs exactly once per repetition.
PROSE = ("I went to the woods because I wished to live deliberately, to "
         "front only the essential facts of life, and see if I could not "
         "learn what it had to teach, and not, when I came to die, "
         "discover that I had not lived. " * 3)


def issue(*blocks: Block) -> ExtractedBook:
    return ExtractedBook(blocks=list(blocks), typography=TYPO, furniture=[],
                         pages=max((b.page for b in blocks), default=0) + 1,
                         stats={})


def head(text: str, page: int = 0) -> Block:
    return Block("heading", text, page, HEADLINE)


def body(text: str = PROSE, page: int = 0) -> Block:
    return Block("paragraph", text, page, BODY)


# ── Articles become chapters ────────────────────────────────────────────────

def test_a_run_of_contents_entries_is_still_a_contents_listing():
    """`_LISTING_RE` asks whether a block IS an entry, and that has a length in
    it. When the block builder stopped breaking between entries, the contents
    page answered no to all of them — six blocks of 90-160 characters, each of
    them several entries end to end — cleared `MIN_ARTICLE_CHARS` and was
    published as a chapter called "Contents".
    """
    merged = ("43 Russia bans peace 44 Airports and drones 44 Could Moldova "
              "vanish? 45 Low Rhine, dry Danube 46 Charlemagne Europe's")
    assert is_listing_run(merged)
    assert looks_like_furniture(Block(kind="paragraph", text=merged, page=2))
    # A sentence that happens to carry numbers splits too, and its first piece
    # is not an entry — which is the whole guard.
    prose = "The bill passed 43 votes to 12 in the Senate 5 days later."
    assert not is_listing_run(prose)
    assert not looks_like_furniture(Block(kind="paragraph", text=prose, page=9))
    # Two entries are not a run. A magazine's prose opens on a figure often
    # enough that the floor has to be above the accident.
    assert not is_listing_run("12 Monkeys 7 Samurai")


def test_a_headline_opens_an_article():
    result = segment(issue(head("Reap what you sow"), body(), body()))
    assert [a.title for a in result.articles] == ["Reap what you sow"]
    assert result.articles[0].chars > MIN_ARTICLE_CHARS


def test_each_headline_starts_a_new_article():
    result = segment(issue(
        head("Reap what you sow"), body(), body(),
        head("Trading arm", page=1), body(page=1), body(page=1),
    ))
    assert [a.title for a in result.articles] == ["Reap what you sow", "Trading arm"]


def test_a_two_line_headline_is_one_title():
    """A headline set over two lines arrives as two blocks.

    Starting a fresh article on the second leaves the first as a stub and titles
    the piece with half its own name — the measured issue produced
    "boats, at last" and "from refuge" exactly that way.
    """
    result = segment(issue(head("Building its own"), head("boats, at last"),
                           body(), body()))
    assert [a.title for a in result.articles] == ["Building its own boats, at last"]


def test_a_stray_headline_is_not_an_article():
    """Too thin to be a piece: a listing, or a standfirst orphaned by a break."""
    result = segment(issue(head("Reap what you sow"), body("Short.", page=0),
                           head("Trading arm", page=1), body(page=1), body(page=1)))
    assert [a.title for a in result.articles] == ["Trading arm"]


# ── Continuations are stitched ──────────────────────────────────────────────

def test_an_article_split_by_an_advert_is_stitched_back():
    """⏩ ends a page, ▸ resumes it — 83 such marks in the measured issue.

    Between them sits a full-page advertisement, which is why the article is
    split at all.
    """
    result = segment(issue(
        head("Reap what you sow"),
        body(PROSE + " the story continues ⏩"),
        body("▸ and here it resumes with the rest of the argument. " + PROSE, page=2),
    ))
    assert len(result.articles) == 1
    text = result.articles[0].text
    assert "the story continues" in text and "here it resumes" in text
    assert "⏩" not in text and "▸" not in text, "the marks must not reach the reader"
    assert result.articles[0].pages == {0, 2}


def test_a_headline_inside_a_pending_continuation_is_not_a_new_article():
    """Between ⏩ and ▸ a large line is a pull quote, not the next piece."""
    result = segment(issue(
        head("Reap what you sow"),
        body(PROSE + " continues ⏩"),
        head("A PULL QUOTE IN LARGE TYPE", page=1),
        body("▸ resuming the argument. " + PROSE, page=2),
    ))
    assert len(result.articles) == 1


# ── What gets discarded, and the proof it was seen ──────────────────────────

def test_chart_internals_are_discarded():
    for junk in ("30", "2024 25 26", "0", "15"):
        assert looks_like_furniture(Block("paragraph", junk, 0, 7.0))


def test_a_block_set_smaller_than_the_body_is_furniture():
    """Chart labels, map place names and credits, told apart by size alone.

    The rule was written down and never wired up, so 209 blocks of a single
    issue reached the reader as prose — a median of eight characters each,
    "Kabul Herat Sarobi", 252 words between all of them. Each was billed as a
    paragraph and came back a label.
    """
    assert looks_like_furniture(Block("paragraph", "Kabul Herat Sarobi", 0, 7.0), 9.0)
    assert looks_like_furniture(
        Block("paragraph", "Unicorns* per one million people", 0, 7.5), 9.0)
    assert not looks_like_furniture(
        Block("paragraph", "The regime needs confidence that any deal binds her.",
              0, 9.0), 9.0)
    # Without a body size to measure against, the rule stays quiet.
    assert not looks_like_furniture(Block("paragraph", "Kabul Herat Sarobi", 0, 7.0))


def test_a_contents_listing_is_discarded():
    assert looks_like_furniture(Block("paragraph", "20 A new tariff weapon", 0, 9.0))
    assert looks_like_furniture(Block("paragraph", "24 Lexington: Lessons from Britain", 0, 9.0))


def test_a_chart_source_is_discarded():
    assert looks_like_furniture(
        Block("paragraph", "Source: MIT Election Data & Science Lab", 0, 6.0))


def test_a_sentence_beginning_with_a_number_survives():
    """The listing rule matches a whole line, not a prefix — or a paragraph
    opening "20 years ago the state voted differently" would vanish."""
    assert not looks_like_furniture(
        Block("paragraph", "20 years ago the state voted differently, and the "
                           "electorate has since changed in ways nobody planned.", 0, 9.0))


def test_the_label_above_a_headline_belongs_to_neither_article():
    """It is read before the headline, so it lands on the article ABOVE.

    46 of an issue's 69 articles ended on one — a stray "Venezuela" or "Oil"
    after the last sentence of a piece about something else.
    """
    headline = Block("heading", "Marco’s method", 7, 24.0)
    assert is_kicker(Block("paragraph", "Venezuela", 7, 9.5), headline)
    assert is_kicker(Block("paragraph", "Foreign policy", 7, 9.5), headline)
    # A real last paragraph is neither short nor unpunctuated…
    assert not is_kicker(
        Block("paragraph", "…the only thing that might rescue the village theatre "
                           "is its habit of selling out in May. ■", 7, 9.0), headline)
    # …and a label on the previous page is that page's, not this headline's.
    assert not is_kicker(Block("paragraph", "Venezuela", 6, 9.5), headline)


def test_a_dateline_is_apparatus_not_prose():
    assert is_dateline("DES MOINES")
    assert is_dateline("SINGAPORE")
    assert not is_dateline("TOM REED’S garden ornaments, to the extent that he has")


def test_an_advert_page_is_discarded_whole():
    """A page carrying almost no text is an advert or a plate."""
    result = segment(issue(
        head("Reap what you sow"), body(), body(),
        Block("paragraph", "No two businesses are alike.", 1, 24.0),
    ))
    assert len(result.articles) == 1
    assert any("No two businesses" in b.text for b in result.discarded)


def test_a_page_of_display_type_is_not_an_article():
    """An advertisement's problem is not that it is short.

    A full-page ad for a course clears MIN_PAGE_CHARS by 300 characters — a
    headline, a standfirst, six captioned portraits, a web address — and became
    a 599-character "article" of its own. Characters cannot tell the two apart;
    lines of BODY type can. Measured over one issue: the two advertisement pages
    carry 6 and 8 such lines and every page with a piece on it carries 68 or
    more.
    """
    blocks = [head("Reap what you sow"), body(), body(),
              head("Reason with rigour", page=1),
              Block("paragraph", "Ask smart questions. " * 30, 1, BODY)]
    prose = ExtractedBook(blocks=blocks, typography=TYPO, furniture=[], pages=2,
                          stats={}, body_lines={0: 90, 1: 6})
    result = segment(prose)
    assert [a.title for a in result.articles] == ["Reap what you sow"]
    assert any("Ask smart questions" in b.text for b in result.discarded)


def test_a_page_whose_line_count_is_unknown_is_not_condemned():
    """`body_lines` is empty when the blocks did not come from a PDF read. The
    count is then unknown, not zero, and must not discard every page."""
    result = segment(issue(head("Reap what you sow"), body(), body()))
    assert len(result.articles) == 1


def test_what_was_discarded_is_counted_and_kept():
    """Discarding is the one irreversible act in this chain.

    A reader who thinks something is missing has to be able to find out what
    went, so the blocks are kept rather than merely counted.
    """
    result = segment(issue(head("Reap what you sow"), body(), body(),
                           Block("paragraph", "30", 0, 7.0),
                           Block("paragraph", "Source: ONS", 0, 6.0)))
    assert result.stats["discarded_blocks"] == 2
    assert result.stats["discarded_chars"] > 0
    assert {b.text for b in result.discarded} == {"30", "Source: ONS"}


def test_text_before_the_first_headline_is_front_matter():
    result = segment(issue(body("A cover line about this week's issue."),
                           head("Reap what you sow"), body(), body()))
    assert len(result.articles) == 1
    assert any("cover line" in b.text for b in result.discarded)


# ── The article itself ──────────────────────────────────────────────────────

def test_an_article_keeps_its_prose_intact():
    """Whatever else changes, the words of the piece must arrive whole."""
    result = segment(issue(head("Reap what you sow"), body(), body()))
    # PROSE repeats its sentence three times, and two body blocks are passed.
    assert result.articles[0].text.count("I went to the woods") == 6
    assert len(result.articles[0].blocks) == 2


def test_article_records_every_page_it_ran_across():
    result = segment(issue(head("Reap what you sow"), body(page=0), body(page=1),
                           body(page=2)))
    assert result.articles[0].pages == {0, 1, 2}


def test_an_empty_issue_is_not_an_error():
    result = segment(issue())
    assert result.articles == []
    assert result.stats["articles"] == 0


def test_article_chars_counts_only_the_body():
    article = Article(title="A title nobody counts",
                      blocks=[Block("paragraph", "12345", 0, BODY)])
    assert article.chars == 5


def test_an_unclosed_continuation_cannot_swallow_the_issue():
    """One missing ▸ must not merge everything after it.

    The marks are a line-level convention; only the few landing at a block edge
    are visible to the segmenter, and measured on a real issue they do not pair
    up — the ⏩ on page 9 was "closed" by the ▸ on page 38, and three more never
    closed at all. Unbounded, that suppressed 59 headlines and collapsed the
    issue from 60 articles to 27. Nothing looked wrong: a merged article reads
    as a long article.
    """
    body = "x" * 600
    blocks = [
        Block("heading", "First piece", page=0, size=HEADLINE),
        Block("paragraph", body + " ⏩", page=0, size=BODY),
        # …and no ▸ ever arrives. Every later headline must still open.
        Block("heading", "Second piece", page=4, size=HEADLINE),
        Block("paragraph", body, page=4, size=BODY),
        Block("heading", "Third piece", page=9, size=HEADLINE),
        Block("paragraph", body, page=9, size=BODY),
    ]
    result = segment(issue(*blocks))
    assert [a.title for a in result.articles] == \
        ["First piece", "Second piece", "Third piece"]


def test_a_pull_quote_on_the_continued_page_still_does_not_open_an_article():
    """What the suppression is actually for, kept intact.

    A large line between a ⏩ and its resumption is the article quoting itself.
    Scoping the suppression to the page is what makes it survivable, not what
    switches it off.
    """
    body = "y" * 600
    blocks = [
        Block("heading", "The piece", page=0, size=HEADLINE),
        Block("paragraph", body + " ⏩", page=0, size=BODY),
        Block("heading", "A QUOTED LINE", page=0, size=HEADLINE),
        Block("paragraph", "▸ " + body, page=0, size=BODY),
    ]
    result = segment(issue(*blocks))
    assert [a.title for a in result.articles] == ["The piece"], (
        "a pull quote on the continued page opened a new article")


# ── The sentence a new headline was dropped into the middle of ──────────────

def _above(tail: str) -> Article:
    """A full-length article ending on ``tail``."""
    return Article(title="Where I lived",
                   blocks=[Block(kind="paragraph", text=PROSE, page=47),
                           Block(kind="paragraph", text=tail, page=47)],
                   pages={47})


def _opening() -> Article:
    """A new article that has printed only its standfirst so far."""
    return Article(title="Time to tune in",
                   blocks=[Block(kind="paragraph", page=47,
                                 text="The village choir has refused to set its "
                                      "piano straight")],
                   pages={47})


def test_a_continuation_after_a_new_headline_goes_to_the_article_above():
    """A piece begun at the foot of a column interrupts the one still running.

    The reader steps over the new headline and reads on; the extractor cannot,
    so the sentence's second half arrives after the new article has opened.
    """
    block = Block(kind="paragraph", page=47,
                  text="place in the account he keeps of his own days.")
    assert belongs_to_the_article_above(
        block, _opening(), _above("…among the things a man must have before "
                                  "he can call himself rich, given their")) is True


def test_an_article_that_finished_its_sentence_keeps_its_text():
    """The discrimination the rule exists for: a full stop above means no.

    Read as a bare text rule this fires on 24% of a real EPUB's paragraph
    pairs, so the state of the article ABOVE is what makes it safe.
    """
    block = Block(kind="paragraph", page=47,
                  text="place in the account he keeps of his own days.")
    assert belongs_to_the_article_above(
        block, _opening(), _above("audible from southern Halden, upper Norvik "
                                  "and Port Amsel.")) is False


def test_a_contents_stub_cannot_have_a_sentence_running_out_of_it():
    """Every entry of a contents page opens lower-case after another.

    Without this the stubs fed each other until one passed MIN_ARTICLE_CHARS
    and 13 fragments of a listing were published as a chapter.
    """
    stub = Article(title="Contents", pages={3},
                   blocks=[Block(kind="paragraph", text="Europe", page=3)])
    block = Block(kind="paragraph", text="infections", page=3)
    assert belongs_to_the_article_above(block, _opening(), stub) is False


def test_the_rule_is_silent_once_the_new_article_is_under_way():
    """Only the OPENING of an article can be somebody else's sentence."""
    started = _opening()
    started.blocks.append(Block(kind="paragraph", text=PROSE, page=47))
    started.blocks.append(Block(kind="paragraph", text=PROSE, page=47))
    block = Block(kind="paragraph", page=47, text="place in the account.")
    assert belongs_to_the_article_above(
        block, started, _above("given their")) is False


def test_the_two_halves_come_back_as_ONE_paragraph():
    """Filing them as neighbours still leaves the translator half a sentence."""
    book = issue(
        Block(kind="heading", text="Where I lived", page=47, size=HEADLINE),
        Block(kind="paragraph", text=PROSE, page=47, size=BODY),
        Block(kind="paragraph", page=47, size=BODY,
              text="among the things a man must have before he can call "
                   "himself rich, given their"),
        Block(kind="heading", text="Time to tune in", page=47, size=HEADLINE),
        Block(kind="paragraph", page=47, size=BODY,
              text="A lake is the landscape’s most beautiful feature"),
        Block(kind="paragraph", page=47, size=BODY,
              text="place in the account he keeps of his own days."),
        Block(kind="paragraph", text=PROSE, page=47, size=BODY),
    )
    first = segment(book).articles[0]
    assert "given their place in the account" in first.text
    assert not any(b.text.startswith("place in the account") for b in first.blocks)


# ── The ending an article inherited from the one above it ───────────────────

def _pair(*tail_blocks: Block) -> tuple[Article, Article]:
    """A finished article, and the piece whose headline landed inside it."""
    above = Article(title="Where I lived", pages={47},
                    blocks=[Block(kind="paragraph", text=PROSE, page=47)])
    below = Article(title="Time to tune in", pages={47},
                    blocks=[Block(kind="paragraph", page=47,
                                  text="The village choir has refused to set "
                                       "its piano straight"),
                            *tail_blocks,
                            Block(kind="paragraph", page=47,
                                  text="MOST MEN ARE naive when it "
                                       "comes to politics. " + PROSE)])
    return above, below


def test_an_article_gives_back_the_ending_it_inherited():
    """Every block of it is well formed, so only the ■ gives it away.

    The reader meets four paragraphs of the previous piece, end mark and all,
    before the article starts. Nothing that counts symptoms can see this.
    """
    above, below = _pair(
        Block(kind="paragraph", page=47,
              text="The mass of men lead lives of quiet desperation. " + PROSE[:200]),
        Block(kind="paragraph", page=47,
              text="A written word is the choicest of relics. ■"))
    give_back_inherited_endings([above, below])
    assert "The mass of men" in above.text
    assert above.blocks[-1].text.endswith("■")
    assert below.blocks[0].text.startswith("The village choir")
    assert below.blocks[1].text.startswith("MOST MEN ARE")


def test_an_article_keeps_its_own_standfirst():
    """The standfirst sits before the inherited text and belongs where it is."""
    above, below = _pair(Block(kind="paragraph", page=47,
                               text="Inherited paragraph. " + PROSE[:200] + " ■"))
    give_back_inherited_endings([above, below])
    assert "The village choir has refused" not in above.text
    assert below.blocks[0].text.startswith("The village choir")


def test_an_end_mark_deep_inside_an_article_is_its_own():
    """One piece carries its ■ legitimately before its last block — a by-lined
    essay whose author's credit follows the mark. By then it has printed 5,740
    characters against the 422-861 the real cases inherit."""
    above = Article(title="Above", pages={9},
                    blocks=[Block(kind="paragraph", text=PROSE, page=9)])
    essay = Article(title="BY INVITATION", pages={9}, blocks=[
        Block(kind="paragraph", text="The case for overhauling science", page=9),
        *[Block(kind="paragraph", text=PROSE, page=9) for _ in range(5)],
        Block(kind="paragraph", text="Making the case for this. ■", page=9),
        Block(kind="paragraph", text="She is director of the Office.", page=9),
    ])
    before = len(essay.blocks)
    give_back_inherited_endings([above, essay])
    assert len(essay.blocks) == before


def test_nothing_is_poured_into_a_contents_stub():
    """A stub has no ending to be given back, and 13 fragments of a listing
    were published as a chapter the last time this guard was missing."""
    stub = Article(title="Contents", pages={3},
                   blocks=[Block(kind="paragraph", text="Europe", page=3)])
    _, below = _pair(Block(kind="paragraph", page=3,
                           text="Inherited paragraph. " + PROSE[:200] + " ■"))
    give_back_inherited_endings([stub, below])
    assert len(stub.blocks) == 1


def test_the_inherited_half_sentence_is_joined_not_stacked():
    """Where the headline landed mid-sentence, both halves are one paragraph."""
    above = Article(title="Above", pages={47}, blocks=[
        Block(kind="paragraph", page=47,
              text=PROSE + " among the things a man must have, given their")])
    below = Article(title="Time to tune in", pages={47}, blocks=[
        Block(kind="paragraph", page=47, text="A standfirst of its own"),
        Block(kind="paragraph", page=47,
              text="place in the account he keeps of his own days. ■"),
        Block(kind="paragraph", page=47, text="MOST MEN ARE naive. " + PROSE)])
    give_back_inherited_endings([above, below])
    assert "given their place in the account" in above.text


def test_a_new_sentence_is_stacked_not_joined():
    """The tail may break off mid-WORD and still not be this block's other half.

    "…just another remedial class that stu-" is not continued by "The cheerful
    former prime minister…", and joining them welded two articles together.
    """
    above = Article(title="Above", pages={33}, blocks=[
        Block(kind="paragraph", page=33,
              text=PROSE + " just another remedial class that stu-")])
    below = Article(title="The last reformist", pages={33}, blocks=[
        # Long enough not to be read as this article's standfirst — the real one
        # ran 577 characters, being a whole paragraph of the piece above.
        Block(kind="paragraph", page=33,
              text="The cheerful former stationmaster would have found no "
                   "bench on the new platform today. " + PROSE[:400] + " ■"),
        Block(kind="paragraph", page=33, text="OLA BRENNER, Halden’s. " + PROSE)])
    give_back_inherited_endings([above, below])
    assert "that stu- The cheerful" not in above.text
    assert above.blocks[-1].text.startswith("The cheerful")


def test_a_charts_own_headline_is_furniture():
    """Its labels go by their size; its headline is set at the body size.

    Nothing about the TEXT of "Bakers did count those loaves for weeks" says it is
    a chart's, so the deferral flag is the only thing that can see it — and 26
    of them stood between two paragraphs of an article about something else.
    """
    heading = Block(kind="paragraph", text="Bakers did count those loaves for weeks",
                    page=44, size=BODY, aside=True)
    assert looks_like_furniture(heading, BODY) is True
    assert looks_like_furniture(Block(kind="paragraph", text=PROSE, page=44,
                                      size=BODY, aside=True), BODY) is False
    assert looks_like_furniture(
        Block(kind="paragraph", text="Bakers did count those loaves for weeks",
              page=44, size=BODY), BODY) is False


# ── The label welded to the end of the article above ────────────────────────

def test_nothing_follows_the_end_mark_inside_one_paragraph():
    """The ■ closes an article, so text after it is the NEXT piece's label.

    `is_kicker` already knows that shape, but only when the label arrives as a
    block of its own. Welded to the last sentence it was invisible — fifteen of
    one issue's articles ended "…could never hope to manage as much. ■ Chinese
    debt".
    """
    out = split_at_end_mark([Block(kind="paragraph", page=61, size=BODY,
                                   text="…could never hope to manage as much. ■ "
                                        "Chinese debt")])
    assert [b.text for b in out] == ["…could never hope to manage as much. ■",
                                     "Chinese debt"]


def test_an_article_ending_on_its_own_mark_is_left_whole():
    """The commonest case by far, and it must not be touched."""
    blocks = [Block(kind="paragraph", page=61, size=BODY, text="…the same. ■")]
    assert split_at_end_mark(blocks) == blocks


def test_a_freed_label_does_not_stay_at_the_end_of_the_article():
    """`is_kicker` asks about a label only when a headline follows on the SAME
    page, and the piece a freed label belongs to starts overleaf."""
    article = Article(title="The people’s petrol", pages={61}, blocks=[
        Block(kind="paragraph", text=PROSE, page=61),
        Block(kind="paragraph", text="…dream of doing the same. ■", page=61),
        Block(kind="paragraph", text="Chinese debt", page=61)])
    binned: list[Block] = []
    drop_trailing_labels([article], binned)
    assert [b.text for b in binned] == ["Chinese debt"]
    assert article.blocks[-1].text.endswith("■")


def test_an_article_ending_on_a_sentence_keeps_it():
    """Only a fragment goes. A closed sentence is the article's own."""
    article = Article(title="Whatever", pages={9}, blocks=[
        Block(kind="paragraph", text=PROSE, page=9),
        Block(kind="paragraph", text="And that was the end of it.", page=9)])
    binned: list[Block] = []
    drop_trailing_labels([article], binned)
    assert binned == []
    assert len(article.blocks) == 2


def test_a_headline_broken_inside_a_compound_keeps_no_space():
    """"The stuck-in-the-" | "middle men" is one hyphenated compound.

    A headline set over two lines arrives as two blocks and is joined with a
    space, which is right everywhere except across a hyphen.
    """
    book = issue(
        Block(kind="heading", text="The stuck-in-the-", page=38, size=HEADLINE),
        Block(kind="heading", text="middle men", page=38, size=HEADLINE),
        Block(kind="paragraph", text=PROSE, page=38, size=BODY),
    )
    assert segment(book).articles[0].title == "The stuck-in-the-middle men"


def test_an_ordinary_two_line_headline_keeps_its_space():
    """Starting a fresh article on the second line leaves the first as a stub
    and titles the piece with half its own name."""
    book = issue(
        Block(kind="heading", text="Building its own boats,", page=26, size=HEADLINE),
        Block(kind="heading", text="at last", page=26, size=HEADLINE),
        Block(kind="paragraph", text=PROSE, page=26, size=BODY),
    )
    assert segment(book).articles[0].title == "Building its own boats, at last"


def test_a_cross_reference_note_is_not_an_article():
    """"→ ALSO IN THIS SECTION", "→ Postcards may be addressed to the Editor
    at:". All 16 in the measured issue are apparatus, and the mark is the same
    kind of publication convention as the ■ and the ⏩."""
    for text in (f"{REFERENCE_MARK} ALSO IN THIS SECTION",
                 f"{REFERENCE_MARK} Letters should be addressed to the Editor "
                 f"at: The Weekly Review, 1 Example Street, London WC2N"):
        assert looks_like_furniture(
            Block(kind="paragraph", text=text, page=13, size=BODY), BODY) is True
    assert looks_like_furniture(
        Block(kind="paragraph", text=PROSE, page=13, size=BODY), BODY) is False


# ── Two articles interleaved across a page turn ─────────────────────────────

def test_a_resumption_goes_back_to_the_article_it_left():
    """One piece finishes in the column another's headline starts in.

    The ⏩ says "continues elsewhere" and the ▸ says "resuming here", and
    without reading them seven blocks and 2,600 characters of a piece about
    Singapore's stockmarket were published as the tail of a column about index
    funds — which had already ended properly two blocks earlier.
    """
    stop, go = CONTINUES_MARKS[0], RESUMES_MARKS[0]
    book = issue(
        Block(kind="heading", text="Equity stakes", page=62, size=HEADLINE),
        Block(kind="paragraph", text=PROSE, page=62, size=BODY),
        Block(kind="heading", text="BUTTONWOOD", page=63, size=HEADLINE),
        Block(kind="paragraph", page=63, size=BODY,
              text="Index funds have transformed markets"),
        Block(kind="paragraph", page=63, size=BODY,
              text=f"The sweetest taproot is the EQDP, {stop}"),
        Block(kind="paragraph", text=PROSE, page=63, size=BODY),
        Block(kind="paragraph", page=64, size=BODY,
              text=f"{go} a S$6.5bn pot of paint on offer to the neighbours."),
        Block(kind="paragraph", page=64, size=BODY,
              text="To earn a tin, streets are forming clubs. " + PROSE),
    )
    articles = {a.title: a for a in segment(book).articles}
    singapore = articles["Equity stakes"]
    assert "S$6.5bn pot of paint" in singapore.text
    assert "To earn a tin" in singapore.text
    assert "S$6.5bn" not in articles["BUTTONWOOD"].text


def test_the_resumed_sentence_is_one_paragraph():
    """The marks say in so many words that this is the same sentence."""
    stop, go = CONTINUES_MARKS[0], RESUMES_MARKS[0]
    book = issue(
        Block(kind="heading", text="Equity stakes", page=62, size=HEADLINE),
        Block(kind="paragraph", text=PROSE, page=62, size=BODY),
        Block(kind="heading", text="BUTTONWOOD", page=63, size=HEADLINE),
        Block(kind="paragraph", page=63, size=BODY, text="A standfirst"),
        Block(kind="paragraph", page=63, size=BODY,
              text=f"The sweetest taproot is the EQDP, {stop}"),
        Block(kind="paragraph", text=PROSE, page=63, size=BODY),
        Block(kind="paragraph", page=64, size=BODY,
              text=f"{go} a S$6.5bn pot of paint on offer. " + PROSE),
    )
    singapore = next(a for a in segment(book).articles
                     if a.title == "Equity stakes")
    assert "the EQDP, a S$6.5bn pot of paint" in singapore.text


def test_an_article_that_opens_on_continues_elsewhere_is_the_one_above():
    """A piece that has printed only its standfirst is not already carrying on
    somewhere else — that is the article above, finishing underneath the new
    headline. The mark IS the evidence, so no reading of the article above is
    needed; and it is passed as a flag because the text has had the mark
    stripped from it by the time this is asked."""
    above = _above("A sentence that has ended.")
    block = Block(kind="paragraph", text="The sweetest taproot is the EQDP,",
                  page=47)
    assert belongs_to_the_article_above(block, _opening(), above) is False
    assert belongs_to_the_article_above(block, _opening(), above,
                                        continues=True) is True
