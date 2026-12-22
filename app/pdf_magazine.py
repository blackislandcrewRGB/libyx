"""A magazine is not a book: pulling the articles out and leaving the rest.

The goal, stated plainly: read an issue of The Weekly Review translated, as the
articles and nothing else, as chapters on a Kobo. `app/pdf_extract.py` recovers a
page's prose correctly; this decides which of that prose is an ARTICLE, where each
one begins, and which parts of the issue are not articles at all.

The two modes are genuinely different jobs, which is why this is a separate
module and a user-facing choice rather than a heuristic:

    book       one long document → Detect chapters → chapters   (pdf_epub)
    magazine   articles → one chapter each, furniture discarded  (here)

**Everything here is read off the issue, exactly as in pdf_extract.** Measured on
a real 80-page issue:

    9.0pt   8416 lines   the body
    18.0pt   103 lines   article headlines
    24pt+     17 lines   section openers and the cover
    ≤8.0pt   597 lines   chart internals, credits, printer's marks

**Continuations are marked, and the marks are unambiguous.** The issue carries 83
of them: a line ENDING in ⏩ says this article continues elsewhere, and a line
BEGINNING with ▸ is the continuation resuming. That is what stitches an article
split by a full-page advertisement back into one chapter — and it is a
publication convention, so ``CONTINUES_MARKS``/``RESUMES_MARKS`` are the one
place to extend when another magazine uses different glyphs.

**Discarding is a decision, not a default.** The user asked for the articles and
nothing else, so chart labels, captions, boxed inserts and contents listings are
dropped rather than parked at the end. That is the one irreversible choice in the
PDF chain, so ``MagazineIssue.discarded`` keeps a count and a sample of what went
— a reader who thinks something is missing has to be able to find out.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace

from app.pdf_extract import FLOW_MARKS, REFERENCE_MARK, Block, ExtractedBook

logger = logging.getLogger(__name__)

# A line ending in one of these says "this article continues elsewhere"…
CONTINUES_MARKS = "⏩➔►▶"
# …and one starting with one of these is the continuation resuming.
RESUMES_MARKS = "▸▶►"
# Both sets are known to `app/pdf_extract.FLOW_MARKS`, which has to look past one
# of them when it lands between the halves of a word broken over a page turn.
# The test below keeps the two lists from drifting apart.
assert set(CONTINUES_MARKS + RESUMES_MARKS) <= set(FLOW_MARKS)
# How far a "continues elsewhere" may suppress the next headline. Zero means
# the same page, and that is not the mechanism switched off — it is the
# mechanism scoped to what it was built for. The suppression exists so a pull
# quote inside a continued article does not read as the next piece, and a pull
# quote is set on the page it is quoting.
#
# Unbounded, it was catastrophic. The marks are a LINE-level convention and the
# issue carries 83 of them, but only the handful landing at a BLOCK edge are
# visible here — and measured, those do not pair up at all: the ⏩ on page 9 was
# "closed" by the ▸ on page 38, the one on page 21 by the ▸ on page 48, and
# three more never closed. An unclosed mark suppressed every headline after it,
# 59 of them, collapsing the issue from 60 articles to 27. Nothing looked wrong:
# a merged article reads as a long article.
#
# Measured against the issue, page-local recovers three real pieces that the
# unbounded version had swallowed — "Wide awake", "Same Fed, different day",
# "Flame war" — and returns the article count to the 60 D-433 measured.
MAX_CONTINUATION_PAGES = 0
# A block set at least this much larger than the body is a headline.
HEADLINE_SIZE_FACTOR = 1.6
# Below this share of the body size a block is chart furniture or a credit, not
# something a reader was meant to read as prose.
FURNITURE_SIZE_SHARE = 0.95
# A page carrying less than this much text is an advertisement, a plate or a
# divider — there is no article on it to find.
MIN_PAGE_CHARS = 400
# …and neither is a page that carries text but no set PROSE. An advertisement is
# built of display type: a headline, a standfirst, six captioned portraits, a
# web address. That passes MIN_PAGE_CHARS comfortably — one full-page ad for a
# course cleared it by 300 characters and became a 599-character "article" of
# its own — because the test counts characters, and an advertisement's problem
# is not that it is short but that none of it is prose.
#
# Body-size LINES answer the right question, and the two populations do not
# overlap. Measured over one 80-page issue: the two advertisement pages carry 6
# and 8 lines of body type, the contents page 32, and every one of the 69 pages
# with an article on it carries at least 68. The threshold sits in the empty
# stretch between 8 and 32 — and it deliberately does not reach the contents
# page, which is a listing and is discarded further down for being one.
MIN_PAGE_BODY_LINES = 20
# An article needs at least this much body text. Below it the "article" is a
# stray headline, a standfirst orphaned by a page break, or a listing.
MIN_ARTICLE_CHARS = 500
# How far a resumption may reach back for the article it belongs to. The marks
# are a LINE convention and most end up inside a block, where `_MARKS_RE` strips
# them; at block level one issue carries exactly one matched pair, one page
# apart. Two is a bound, not a measurement — a pair that never matches simply
# leaves the text where it already was.
RESUME_MAX_PAGES = 2

# The longest a deferred aside's HEADING runs. Its labels are already caught by
# their size, but a chart's headline is set at the body size and is otherwise
# indistinguishable from a paragraph — which is how "Bakers did count those
# loaves for weeks" came to stand between two paragraphs of an article about
# something else. Measured over one issue: 44 such blocks, the longest 37
# characters, against a median article paragraph of 440. The bound is what lets
# a boxed insert of real PROSE survive, which the module is meant to keep.
ASIDE_FURNITURE_MAX_CHARS = 120

# The longest a subject label above a headline runs. The issue's own are 3-29
# characters ("Oil", "The transformation of Florida"); a paragraph that short and
# unpunctuated is not one.
KICKER_MAX_CHARS = 40
# A dateline is the city an article was filed from: short, and set in capitals.
_DATELINE_RE = re.compile(r"^[A-ZÅÄÖÉÈÀ][A-ZÅÄÖÉÈÀ \-'’.]{2,28}$")
# A listing entry: a page number and a title, which is what a contents box is
# made of. Matched whole, so a sentence beginning with a number survives.
_LISTING_RE = re.compile(r"^\d{1,3}\s+\S.{0,60}$")
# …and the seam BETWEEN two of them, for when the entries arrive as one block.
# `_LISTING_RE` asks whether a block IS one entry, which is a question about
# length as much as shape, and the moment the block builder stopped breaking
# between entries the contents page answered no to all of them: "43 Russia bans
# peace 44 Airports and drones 44 Could Moldova vanish?…" is 118 characters and
# matches nothing. So the run is split back into its entries and each is asked.
_LISTING_SEAM_RE = re.compile(r"\s+(?=\d{1,3}\s+\S)")
# How many entries a run needs before it is a listing rather than a sentence
# that happens to carry numbers. Three, and every piece has to be an entry —
# "The bill passed 43 votes to 12 in the Senate" splits into four pieces of
# which the first is not one, and survives on that alone.
LISTING_RUN_MIN_ENTRIES = 3
# A block whose sentences are cover blurbs reads like prose and passes every
# listing test above, but exists to send the reader to a page number rather
# than to be read on its own — the issue's five "On the cover" blurbs are what
# kept a "Contents" chapter alive after every listing row on it was discarded.
# Density, not mere presence: real prose can carry one page number too ("see
# the retraction on page 61") without being apparatus. Measured across four
# issues: the blurbs run 0.94-1.68 refs per 100 characters, a magazine's own
# "Continued from Page N" pointers 3.03-3.51, and the one false catch avoided —
# a real paragraph that happens to cite a page — 0.13. The threshold sits in
# the gap below the blurbs, seven times the size of the population it protects.
_PAGE_REF_RE = re.compile(r"\b[Pp]ages?\s+\d{1,3}\b")
PAGE_REF_DENSITY = 0.5
_WS_RE = re.compile(r"\s+")
# Every continuation glyph, wherever it lands. Built from the two sets above so
# a mark added for the next publication is removed from the prose as well as
# recognised at a block edge.
_MARKS_RE = re.compile(f"[{re.escape(CONTINUES_MARKS + RESUMES_MARKS)}]")


@dataclass
class Article:
    """One article, as it will become one chapter."""

    title: str
    blocks: list[Block] = field(default_factory=list)
    pages: set[int] = field(default_factory=set)

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks)

    @property
    def chars(self) -> int:
        return sum(len(b.text) for b in self.blocks)


@dataclass
class MagazineIssue:
    articles: list[Article]
    discarded: list[Block]
    stats: dict = field(default_factory=dict)


def _page_chars(book: ExtractedBook) -> dict[int, int]:
    counts: dict[int, int] = {}
    for block in book.blocks:
        counts[block.page] = counts.get(block.page, 0) + len(block.text)
    return counts


def _body_size(book: ExtractedBook) -> float:
    return book.typography.body_size or 9.0


def looks_like_furniture(block: Block, body_size: float = 0.0) -> bool:
    """Is this block part of the magazine rather than part of an article?

    Deliberately conservative about what it will throw away, and deliberately
    NOT conservative about the five shapes it recognises, because the user asked
    for the articles and nothing else.
    """
    text = block.text.strip()
    if not text:
        return True
    # Set smaller than the body: a chart's axis and series labels, a map's place
    # names, a photo credit, the subscription boilerplate. The issue's own sizes
    # leave no doubt and no middle ground — 674 blocks at 9.0pt carrying 57,162
    # words, then a gap, then 209 blocks at 7.0pt carrying 252 words between
    # them, a median of eight characters each ("Kabul Herat Sarobi", "2.0").
    # Translating those as prose bills for a sentence and returns a label.
    if body_size and block.size and block.size < body_size * FURNITURE_SIZE_SHARE:
        return True
    # A chart's axis, a page number, a year range: no letters at all.
    if not any(c.isalpha() for c in text):
        return True
    # "20 A new tariff weapon" — a contents listing, not a sentence.
    if _LISTING_RE.match(text) and len(text) < 64:
        return True
    if is_listing_run(text):
        return True
    # A block dense with "page N" cross-references exists to send the reader
    # elsewhere, not to be read here — see PAGE_REF_DENSITY.
    refs = _PAGE_REF_RE.findall(text)
    if refs and len(refs) / (len(text) / 100) >= PAGE_REF_DENSITY:
        return True
    # "Source: MIT Election Data & Science Lab", "Sources: national statistics"
    if re.match(r"^Sources?:", text):
        return True
    # A standing cross-reference or editorial note: "→ ALSO IN THIS SECTION",
    # "→ Postcards may be addressed to the Editor at:". Apparatus, not an
    # article, and all 16 in the measured issue are — this is the same kind of
    # publication convention as the ■ and the ⏩ above.
    if text.startswith(REFERENCE_MARK):
        return True
    # A chart or boxed insert that `pdf_extract` carried to the foot of its page.
    # Book mode keeps those deliberately; magazine mode was asked for the
    # articles and nothing else, and this is the only test that can see a chart's
    # own headline — nothing about the TEXT distinguishes it from a sentence.
    if block.aside and len(text) <= ASIDE_FURNITURE_MAX_CHARS:
        return True
    return False


def is_listing_run(text: str) -> bool:
    """Is this block several contents entries that arrived as one?

    `_LISTING_RE` asks whether a block IS an entry, and that question has a
    length in it — an entry is a page number and a title, so it is short. The
    contents page stopped answering it when the block builder stopped breaking
    between entries: six blocks of 90-160 characters, each of them three to six
    entries end to end, none of them matching anything, and the page cleared
    `MIN_ARTICLE_CHARS` and was published as a chapter called "Contents".

    Split at the seam and ask about each piece instead. The guard against a
    sentence carrying numbers is that EVERY piece has to be an entry, including
    the first: "The bill passed 43 votes to 12 in the Senate 5 days later"
    splits four ways and opens on "The bill passed", which is not one.
    """
    pieces = _LISTING_SEAM_RE.split(text.strip())
    return len(pieces) >= LISTING_RUN_MIN_ENTRIES and \
        all(_LISTING_RE.match(piece) for piece in pieces)


def is_dateline(text: str) -> bool:
    """"DES MOINES", "SINGAPORE" — where the piece was filed from.

    Part of the article's apparatus rather than its prose. Kept out of the body
    but used as evidence that a headline above it really was one.
    """
    return bool(_DATELINE_RE.match(text.strip()))


def is_kicker(previous: Block, headline: Block) -> bool:
    """Is ``previous`` the subject label sitting above ``headline``?

    "Venezuela", "Oil", "Foreign policy" — the word the page carries above a
    headline to say what section of the world the piece is about. Only ever
    asked of the block immediately before a headline on the same page, which is
    what keeps the test this simple: short, and not the end of a sentence.
    """
    text = previous.text.strip()
    return (previous.page == headline.page
            and 0 < len(text) <= KICKER_MAX_CHARS
            and text[-1] not in ".!?■")


# The magazine's end mark. A block ending in it is the last block of SOME
# article — and when it turns up in the opening of the next one, that article is
# holding the previous one's ending.
END_MARK = "■"
# A standfirst is the one short block an article legitimately opens with, and it
# has to be stepped over before the inherited text starts. Measured over one
# issue: the standfirsts of the six affected articles run 47-81 characters and
# the inherited tails 246-577, so the threshold sits in the gap.
STANDFIRST_MAX_CHARS = 150
# …and the end mark has to fall in the OPENING. One piece in the issue carries
# its ■ legitimately before its last block — a by-lined essay whose author's
# credit follows the mark — and by then it has printed 5,740 characters against
# the 422-861 the five real cases inherit. An article this far in has started.
INHERITED_ENDING_MAX_CHARS = 1500

# How far into an article the opening region reaches. A piece begins with its
# standfirst and then its prose; a block arriving in that window that carries on
# somebody else's sentence is the previous article's, not this one's.
OPENING_REGION_BLOCKS = 2
# What counts as a finished sentence at the end of an article. The ■ is this
# magazine's end mark and is the strongest of them.
_SENTENCE_ENDS = tuple(".!?■”\"'’)")
# A sentence resumes on a lower-case letter, and may resume inside a quotation
# or a bracket the typesetter opened on the line before.
_OPENS_MID_SENTENCE = re.compile(r"^[“\"'‘(]?[a-zåäöéèüàçñ]")


def split_at_end_mark(blocks: list[Block]) -> list[Block]:
    """Nothing follows the end mark inside one paragraph.

    The ■ closes an article, so text after it is the NEXT piece's — normally
    its subject label, read before its headline because the label is set above
    it. `is_kicker` already knows that shape and discards it, but only when the
    label arrives as a block of its own. Set at the body size and on the same
    baseline run, it is instead welded to the last sentence of the article
    above: "…the rival bakery could never hope to manage as much. ■ Chinese
    debt". Fifteen of one issue's articles ended that way.

    Splitting here rather than in `pdf_extract` because the ■ is a publication
    convention this module already owns, and because book mode has no articles
    for it to end.
    """
    out: list[Block] = []
    for block in blocks:
        pieces = block.text.split(END_MARK)
        if len(pieces) == 1 or not any(p.strip() for p in pieces[1:]):
            out.append(block)
            continue
        for index, piece in enumerate(pieces):
            # The mark belongs to the text it closes, not to what follows.
            text = f"{piece}{END_MARK}" if index < len(pieces) - 1 else piece
            if text.strip():
                out.append(replace(block, text=text.strip()))
    return out


def belongs_to_the_article_above(block: Block, current: Article,
                                 previous: Article | None,
                                 continues: bool = False) -> bool:
    """Is this opening block the previous article's sentence, still running?

    A magazine starts a piece where there is room for it, which is often the
    foot of a column whose article carries on at the top of the next one. The
    reader steps over the new headline and its standfirst and reads on; the
    extractor cannot, so the sentence's second half arrives after the new
    article has already opened and is filed under it:

        Where I lived        …among the things a man must have before he
                              can call himself rich, given their
        Time to tune in     A lake is the landscape's most beautiful feature
                             place in the account he keeps of his own days…

    Three things have to agree before a block is moved, and it is the third that
    makes this narrow enough to be safe. Read as a bare text rule — "this opens
    lower-case, join it upward" — the same test fires on 24% of the paragraph
    pairs of a real EPUB, because lists, notes and verse open lower-case all the
    time. Here it may only speak at an article's opening, about a block that
    opens mid-sentence, when the article above ENDED mid-sentence too. On the
    measured issue that fires three times, all three correct, and declines twice
    — once because the article above ends "…north Africa and Port Amsel." and
    is plainly finished, which is exactly the discrimination wanted.

    …and the article above has to BE one. On the contents page every entry is a
    stub that opens lower-case after another stub — 'Europe', 'infections',
    'uniters' — and without this the rule fed them to each other until one grew
    past `MIN_ARTICLE_CHARS` and 13 fragments of a contents listing were
    published as a chapter. A stub cannot have a sentence running out of it,
    because it has no sentences.

    Self-limiting: once the block is moved the previous article ends on its own
    full stop, so the next one is not taken.
    """
    if previous is None or current.blocks and len(current.blocks) > OPENING_REGION_BLOCKS - 1:
        return False
    if not previous.blocks or previous.chars < MIN_ARTICLE_CHARS:
        return False
    if block.page - max(previous.pages) > 1:
        return False
    # "Continues elsewhere" is a boundary mark of SOME article, and a piece that
    # has printed only its standfirst is not already carrying on somewhere else.
    # Unlike the sentence case this needs no evidence from the article above:
    # the mark IS the evidence. Passed as a flag rather than read off the text,
    # which has had the mark stripped from it by the time this is asked.
    if continues:
        return True
    if not _OPENS_MID_SENTENCE.match(block.text):
        return False
    return not previous.blocks[-1].text.rstrip().endswith(_SENTENCE_ENDS)


def drop_trailing_labels(articles: list[Article], discarded: list[Block]) -> None:
    """Take the next piece's subject label off the end of this one, in place.

    `is_kicker` already knows the shape and is asked about it — but only when a
    headline turns up on the SAME page, which is what keeps that test as simple
    as it is. A label freed by `split_at_end_mark` has no headline behind it on
    its own page: the piece it belongs to starts overleaf. So it stayed, and six
    articles ended on "Venezuela", "Chinese debt", "Literary fiction".

    Safe because the position does the work the page test was doing. An article
    that has run its course does not close on a fragment: across the measured
    issue's 70, none did.
    """
    for article in articles:
        while len(article.blocks) > 1:
            last = article.blocks[-1].text.strip()
            if not last or len(last) > KICKER_MAX_CHARS or last[-1] in ".!?■":
                break
            discarded.append(article.blocks.pop())


def give_back_inherited_endings(articles: list[Article]) -> None:
    """Return the ending an article inherited from the one above it, in place.

    `belongs_to_the_article_above` catches the case where the inherited text is
    a sentence still running, because a block that opens lower-case says so. It
    cannot see the commoner one, where the magazine drops a new headline into a
    column and the article above finishes in whole paragraphs underneath it:

        Time to tune in   A lake is the landscape's most beautiful feature
                           The mass of men lead lives of quiet desperation…
                           …simplify, simplify. ■
                           MOST MEN ARE naive when it comes to…

    Every one of those blocks is well formed — opens on a capital, closes on a
    full stop — so nothing that counts symptoms can see it, and the reader meets
    four paragraphs of the previous piece, end mark and all, before the article
    starts. It was found by READING one article, not by measuring 70.

    The ■ is what gives it away, and it is unambiguous: a block carrying it is
    the last block of some article, so an article holding one anywhere but at
    its own end is holding somebody else's. Five of the issue's 70 were.
    """
    for above, article in zip(articles, articles[1:]):
        # A contents stub has no ending to be given back, and nothing may be
        # poured into it — see `belongs_to_the_article_above` for the listing
        # that got published as a chapter when this guard was missing.
        if above.chars < MIN_ARTICLE_CHARS or len(article.blocks) < 2:
            continue
        # ONE block, not a run of them. An article has one standfirst, and
        # skipping every short block in front stepped straight over an inherited
        # ending that happened to be short — which is most of what a piece
        # finishing under somebody else's headline consists of.
        start = 1 if len(article.blocks[0].text) <= STANDFIRST_MAX_CHARS else 0
        seen = 0
        mark: int | None = None
        # Never the last block: there the mark is the article ending normally.
        for index in range(start, len(article.blocks) - 1):
            seen += len(article.blocks[index].text)
            if seen > INHERITED_ENDING_MAX_CHARS:
                break
            if article.blocks[index].text.rstrip().endswith(END_MARK):
                mark = index
                break
        if mark is None:
            continue
        moved = article.blocks[start:mark + 1]
        del article.blocks[start:mark + 1]
        # The first block back may be the second half of the sentence the
        # headline landed in, in which case it is joined rather than stacked —
        # the same reading `belongs_to_the_article_above` makes.
        tail = above.blocks[-1]
        # BOTH ends have to say so. Testing only the tail joined an article that
        # breaks off mid-WORD — "…just another remedial class that stu-" — to a
        # block opening "The pragmatic former prime minister…", which is a new
        # sentence and not that word's other half.
        if moved and not tail.text.rstrip().endswith(_SENTENCE_ENDS) \
                and _OPENS_MID_SENTENCE.match(moved[0].text):
            head = moved.pop(0)
            above.blocks[-1] = Block(kind=tail.kind, page=tail.page,
                                     text=f"{tail.text} {head.text}")
        above.blocks.extend(moved)
        above.pages |= {b.page for b in moved}


def segment(book: ExtractedBook) -> MagazineIssue:
    """Split an extracted issue into articles, discarding everything else.

    Headlines are found by size: a magazine sets them unmistakably larger than
    its body, 18pt against 9pt in the measured issue, and that is the only
    signal on the page that reliably says "a new piece starts here".
    """
    body_size = _body_size(book)
    page_chars = _page_chars(book)
    headline_floor = body_size * HEADLINE_SIZE_FACTOR

    articles: list[Article] = []
    discarded: list[Block] = []
    current: Article | None = None
    pending_resume = False
    pending_page: int | None = None
    # The article a ⏩ left unfinished, waiting for the ▸ that resumes it.
    suspended: Article | None = None
    suspended_page: int | None = None

    for block in split_at_end_mark(book.blocks):
        size = block.size or body_size
        text = block.text.strip()

        # A continuation that never arrives must not suppress the rest of the
        # issue. See MAX_CONTINUATION_PAGES: unbounded, one unmatched mark cost
        # 59 headlines and merged two-thirds of the issue into its neighbours.
        if pending_resume and pending_page is not None and \
                block.page - pending_page > MAX_CONTINUATION_PAGES:
            pending_resume = False
            pending_page = None

        # 1. Whole pages that are not articles: adverts, plates, dividers.
        #    `body_lines` is empty when the blocks did not come from a PDF read
        #    — the line count is then unknown, not zero, and must not condemn
        #    every page.
        if page_chars.get(block.page, 0) < MIN_PAGE_CHARS or \
                (book.body_lines and
                 book.body_lines.get(block.page, 0) < MIN_PAGE_BODY_LINES):
            discarded.append(block)
            continue

        # 2. Furniture, whatever page it is on.
        if looks_like_furniture(block, body_size):
            discarded.append(block)
            continue

        # 3. A headline opens a new article — unless the previous one is still
        #    waiting for its continuation, in which case a large word is a
        #    standfirst or a pull quote inside it rather than a new piece.
        if size >= headline_floor and not pending_resume:
            # A headline set over two lines arrives as two blocks. Starting a
            # fresh article on the second one leaves the first as a stub and
            # titles the piece with half its own name — the issue produced
            # "boats, at last" and "from refuge" that way.
            if current is not None and not current.blocks and current.title:
                # …and the break may fall inside a hyphenated compound, where a
                # space does not belong: "The left-on-the-" | "doorstep men".
                # The hyphen stays. A magazine sets its headlines flush left in
                # display type and does not hyphenate them to fit, so a hyphen
                # up there is the author's — this issue's one case is
                # "stuck-in-the-middle", and there is no counter-example in it.
                seam = "" if current.title.rstrip().endswith("-") else " "
                current = Article(title=f"{current.title}{seam}{text}".strip(),
                                  pages=current.pages | {block.page})
                articles[-1] = current
            else:
                # The subject label above a headline is read BEFORE it, so it
                # lands on the article above — where it reads as one stray word
                # after the last sentence. 46 of an issue's 69 articles ended
                # that way, on "Venezuela", "Oil", "Foreign policy". It belongs
                # to neither article: like a dateline it is apparatus.
                if current is not None and current.blocks and \
                        is_kicker(current.blocks[-1], block):
                    discarded.append(current.blocks.pop())
                current = Article(title=text, pages={block.page})
                articles.append(current)
            continue

        if current is None:
            # Text before the first headline is front matter.
            discarded.append(block)
            continue

        # 4. A dateline is apparatus, not prose.
        if is_dateline(text):
            continue

        # 5. Continuation marks. A block ending in ⏩ says the article carries on
        #    elsewhere; the next block that begins with ▸ resumes it.
        stripped = text
        continues = resumed = False
        if stripped and stripped[-1] in CONTINUES_MARKS:
            stripped = stripped[:-1].rstrip()
            continues = True
            pending_resume = True
            pending_page = block.page
        elif stripped and stripped[0] in RESUMES_MARKS:
            stripped = stripped[1:].lstrip()
            pending_resume = False
            pending_page = None
            # …and it goes back to the article the ⏩ belonged to, not to
            # whichever piece has opened over the top of it. Two articles
            # interleave across a page turn — one finishes in the column the
            # other's headline starts in — and without this, seven blocks and
            # 2,600 characters of a piece about Singapore's stockmarket were
            # published as the tail of a column about index funds that had
            # already ended properly two blocks earlier.
            if suspended is not None and suspended_page is not None \
                    and block.page - suspended_page <= RESUME_MAX_PAGES:
                current, suspended, suspended_page = suspended, None, None
                resumed = True

        # A mark that ends up INSIDE a block is invisible to the tests above and
        # was reaching the reader as a literal ⏩ or ▸ in the middle of a
        # sentence — 46 of them in one issue. The marks are typesetting
        # instructions to a person holding the paper; once the article is one
        # continuous chapter they mean nothing and must not be read.
        stripped = _MARKS_RE.sub(" ", stripped)
        stripped = _WS_RE.sub(" ", stripped).strip()

        if stripped:
            moved = Block(kind=block.kind, text=stripped, page=block.page)
            # 6. The sentence the new article's headline interrupted belongs to
            #    the article above it, not to the one that happens to have
            #    opened over the top of it.
            above = articles[-2] if len(articles) > 1 and current is articles[-1] else None
            # A ⏩ already named where the article above resumes — a block that
            # is not the ▸ is not that continuation, however it opens. Without
            # this, an article still waiting for its ▸ donates its unfinished
            # sentence to whatever happened to open over the top of it, through
            # the lower-case rule below: the mark is stronger evidence than the
            # text is, and both cannot be believed at once.
            if above is not None and above is suspended and not continues:
                above = None
            target = above \
                if belongs_to_the_article_above(moved, current, above, continues) \
                else current
            tail = target.blocks[-1] if target.blocks else None
            # Joined at a seam only — where a headline interrupted the sentence
            # (`target is above`) or where the ⏩/▸ pair says in so many words
            # that this is the same sentence carrying on. Read as a bare text
            # rule the same test fires on 24% of a real EPUB's paragraph pairs.
            if (target is above or resumed) and tail is not None \
                    and not tail.text.rstrip().endswith(_SENTENCE_ENDS) \
                    and _OPENS_MID_SENTENCE.match(moved.text):
                # Joined, not appended. The two are one paragraph that a
                # headline was dropped into the middle of, and filing them as
                # neighbours in the right article still leaves the reader a
                # sentence broken in two — and the translator two payloads,
                # neither of which is a sentence.
                target.blocks[-1] = Block(kind=tail.kind, page=tail.page,
                                          text=f"{tail.text} {moved.text}")
            else:
                target.blocks.append(moved)
            target.pages.add(block.page)
            if continues:
                suspended, suspended_page = target, block.page

    give_back_inherited_endings(articles)
    drop_trailing_labels(articles, discarded)

    # An "article" too thin to be one is a stray headline or an orphaned
    # standfirst. Its text still goes to the discard pile rather than nowhere.
    keep: list[Article] = []
    for article in articles:
        if article.chars >= MIN_ARTICLE_CHARS:
            keep.append(article)
        else:
            discarded.extend(article.blocks)

    stats = {
        "articles": len(keep),
        "article_chars": sum(a.chars for a in keep),
        "discarded_blocks": len(discarded),
        "discarded_chars": sum(len(b.text) for b in discarded),
        "body_size": body_size,
    }
    logger.info("pdf_magazine: %d articles, %d blocks discarded (%d chars)",
                len(keep), len(discarded), stats["discarded_chars"])
    return MagazineIssue(articles=keep, discarded=discarded, stats=stats)
