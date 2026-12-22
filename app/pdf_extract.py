"""Turning positioned ink back into paragraphs — the step that decides the bill.

Step 2 of docs/PDF_TRANSLATION_INVESTIGATION.md §13.3, and per §4.2 the single
most important quality variable in the whole PDF feature. A PDF stores lines,
because a line is where the typesetter ran out of width. A book is made of
paragraphs, because a paragraph is where the author finished a thought. Getting
that wrong is not cosmetic here:

  * the payload is one LLM object per block element (`app/translator.py:6355`)
    and 64 blocks go per call (`_MAX_BLOCKS_PER_BATCH`), so one `<p>` per LINE
    instead of per paragraph is roughly 5x the calls — and D-425 established that
    the estimator's error lives in the *number of calls*;
  * the model would be translating line fragments with no sentence context;
  * drift detection pairs block against block, and pairing 15 000 fragments is
    weaker than pairing 3 000 paragraphs.

**There are no universal constants, and that is the main finding.** Measured
across 31 real books that exist in both PDF and EPUB:

    signal              range across books        books where it is absent
    paragraph indent    1 – 30 pt                 2 (no indent at all)
    line leading        0.16 – 7.05 pt            —
    paragraph gap       0 – 42% of line breaks    3 (uniform leading)
    right margin        justified or ragged       ~6 are ragged-right

A fixed threshold would be wrong for most books. So ``measure_typography`` reads
the conventions off the book first — where its body margin is, whether it indents,
whether it is justified, what its normal leading is — and ``_starts_paragraph``
then applies only the rules that book actually carries. A book that carries none
is reported as such (``Typography.signals`` is empty) rather than silently
shredded into a paragraph per line, because that failure is the expensive one and
it is invisible in the output.

**Two mechanical hazards the geometry hides.**

*Fragments.* pdfminer splits one visual line into several ``LTTextLine`` objects
when a justified line has wide word spacing, and hands them back out of order —
in one corpus book, "perfect happiness. We won't" arrives as "happiness. We
won't" followed by "perfect". Up to 21% of lines in some books. Everything here
runs after ``_merge_baseline_fragments`` for that reason.

*Tabs.* Some PDFs separate words with U+0009 rather than spaces, so naive
splitting produces one giant word. Normalised in ``_line_text``.

**Hyphens are decided against the book, not a dictionary.** A line ending in "-"
may be a word broken across the line, or a real hyphen in a compound. Calibre's
trick (B3 in the research report) settles it from the book's own vocabulary: if
the joined form appears elsewhere unhyphenated, the hyphen was the typesetter's;
if the hyphenated form appears elsewhere, it is the author's. Language-independent
by construction, which matters with 22 source languages.

**Measured, not asserted.** `scripts/measure_pdf_paragraphs.py` counts the blocks
this produces against the same book's real EPUB, using the pipeline's own block
definition (`translator._find_paragraphs`) — the thing the payload is built from
and therefore the thing that gets billed. Over the 31 pairs:

    median ratio to the real book   1.00
    within ±25% of it               22 / 31
    shredded (>2x)                   0 / 31
    run together (<0.5x)             3 / 31

So §4.2's 5x fear does not materialise, and the remaining error leans towards
merging rather than splitting — the cheaper direction. The three merged books are
layout-heavy technical manuals whose "indent" is a whole indented body region
rather than a paragraph opening; novels, which §5 names as the target, sit at
0.98–1.16. One book scores 0.00 because it has no text layer at all, and
`app/pdf_classify.py` refuses it before this module would ever run.

Nothing here is EPUB-aware. The output is blocks of text; step 3 wraps them in a
container, and per §7 no new code goes below that point.
"""

from __future__ import annotations

import logging
import re
import statistics
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Tuning ──────────────────────────────────────────────────────────────────
# Pages read to learn the book's typography before extracting anything. Drawn
# from the middle of the book, where the body text is.
TYPOGRAPHY_SAMPLE_PAGES = 24
# Two lines belong to the same visual line when their type bands overlap by more
# than this share of the shorter one's height. The band, not the bounding box —
# see TextLine.band.
_BASELINE_OVERLAP = 0.5
# No line of type is taller than this. Only used to stop a backwards scan early;
# a display line twice this size costs a few extra comparisons, not a wrong
# answer.
_MAX_LINE_HEIGHT = 72.0
# A line whose box stands this much taller than its type carries an outsized
# opening capital. See TextLine.has_initial for the measurement.
_INITIAL_HEIGHT_FACTOR = 2.0
# An x0 cluster this far right of the body margin, carrying at least
# INDENT_MIN_SHARE of lines, is the book's paragraph indent. The lower bound
# excludes optical jitter; the upper excludes block quotes and verse, which are
# indented much further and are not paragraph openings.
INDENT_MIN_DELTA = 5.0
INDENT_MAX_DELTA = 60.0
INDENT_MIN_SHARE = 0.02
# How many of a book's pages have to share a left margin before it counts as one
# of the book's FRAMES rather than a handful of odd pages. A quarter: a sheet
# printed on both sides gives each hand about half, and the slack is for the
# pages a book sets differently anyway — plates, part titles, an index.
FRAME_MIN_SHARE = 0.25
# A line reaching within this many points of the measure counts as full. In a
# justified book the spread is under a point; the allowance is for the ragged
# books, where it is read off the text instead (see _measure_typography).
JUSTIFIED_TOLERANCE = 8.0
# An inset block — an abstract, a block quote, a deposition — is set to a measure
# of its own, and every one of its lines therefore ends short of the PAGE's. Read
# against the page, each line looks like the last line of a paragraph, so the
# whole block shreds into one paragraph per line.
#
# What identifies the block's own measure is that it is a MEASURE: set text is
# exact, so a run of lines ending at the same x within a point of each other is a
# setting, while a paragraph's last line ends where its sentence happened to
# stop. Measured on the paper this comes from — the abstract page carries 15
# lines at x1≈492 against the page's own 527, and the two ordinary body pages
# beside it carry no second cluster at all.
#
# Four lines, not two: two lines can end together by chance, and a real inset
# worth rescuing is longer than that. Two points, not `JUSTIFIED_TOLERANCE`'s
# eight: the wide allowance exists for ragged books, where line ends carry no
# information at all, and using it here would let three unrelated sentence
# endings within 8pt of each other invent a measure.
INSET_MEASURE_MIN_LINES = 4
INSET_MEASURE_TOLERANCE = 2.0
# …and the same question asked from the LEFT, where the evidence is stronger and
# the threshold can therefore be lower. A paragraph indents its FIRST line; a
# quotation indents every line of itself, so a RUN of consecutive lines sharing
# an indented left edge is not a coincidence the way a shared right edge can be.
# It has to be read from the left, because on the reported paper the two indents
# are the same distance: `indent_x` is 127.0 and the quotation's left edge is
# 127.5. Three lines rather than four, because the right-edge rule needs FIVE to
# fire on a quotation — the last line of a block stops short of the measure like
# any other last line, so a four-line quotation offers it only three — and a
# four-line quotation is exactly what came out as four separate paragraphs.
INDENTED_BLOCK_MIN_LINES = 3
# `inset_margin`'s guards on a page read as prose plus quotation: the share of
# lines at the quotation's edge that stop short of the page's measure, and how
# many separate runs of them the page may hold. Both set on the pages that
# broke the first version — a notes page and an index — see that function.
INSET_SHORT_SHARE = 0.8
INSET_MAX_RUNS = 3
# A line that has finished its sentence. Closing quotes and brackets are allowed
# after the stop because a quoted item ends inside them — see `per_line_runs`.
_TERMINAL_PUNCTUATION_RE = re.compile(r"[.!?][”\"'’\)\]]?\s*$")
# How many units must open AT the margin before a page is read as a hanging
# indent — a glossary, a bibliography, a list of notes, where the entry stands
# out and its continuation stands in. See `hanging_indent_pages`: the verdict
# also requires that NOT ONE unit on the page opens on a step in, which is what
# a first-line indent does on every page of prose ever set, so the threshold is
# only guarding against a page too thin to have said anything either way.
HANGING_MIN_OPENINGS = 5
# …and how OFTEN a unit must open there, as a share of the page's lines. A list
# opens one every two to four lines; a page where units open once in twenty is
# not a list, it is a page where a handful of things happened to line up.
#
# Both edges measured, over the 234 corpus pages that carry a step-in for the
# verdict to suppress: four sit below 0.15 and all four are pages of one
# three-column magazine read in book mode, where the columns interleave; the
# lowest genuine list page is 0.167 and the highest of the four is 0.087. This
# sits in the middle of that empty band.
HANGING_MIN_OPENING_SHARE = 0.12
# A book counts as justified when at least this share of lines end at the
# measure. Below it the right edge carries no information and the short-line
# rule is switched off rather than applied to noise.
JUSTIFIED_MIN_SHARE = 0.55
# …and a size must carry at least this many lines ON A PAGE before that page is
# allowed to call it ragged. A handful of lines cannot tell a rag from a run of
# short paragraphs. See `ragged_sizes`.
RAGGED_SIZE_MIN_LINES = 12
# How much of a line has to be in the other face before it is a crosshead and
# not a paragraph that merely OPENS in one. A run-in — "The preparation phase.
# You badly" — is bold for two thirds of its line and body for the rest, and
# breaking after it cuts the sentence the run-in opens. Measured over the issue
# and five books: crossheads sit at 1.00, run-ins and small-caps openings at
# 0.50-0.89, and a book of index entries goes from 174 candidates to 2.
CROSSHEAD_MIN_FACE_SHARE = 0.95
# …and it must still stop short of the measure. What is left after the share
# test is a line set WHOLLY in another face and running the full width — an
# index entry, a contents line — which is not a subheading over a paragraph.
CROSSHEAD_MAX_FILL = 0.98

# A paragraph is set in ONE size, so a change of type between two lines is the
# typesetter saying they are different objects. A fifth, not a tenth: a magazine
# opens its articles in small caps set a point under the body (1.11x), and a
# tenth would have broken the paragraph after the first line of every article.
# Measured over one issue, 9,456 line pairs sit at exactly 1.00x and 275 above
# 1.20x; the only thing in between is a map's labels, which ought to break too.
SIZE_CHANGE_FACTOR = 1.2
# A vertical gap exceeding the normal leading by this multiple of the leading
# opens a new paragraph — where the book uses gaps at all.
PARA_GAP_FACTOR = 1.6
# …and never less than this many points ABOVE the leading, however tightly the
# book is set. The factor is a ratio, so on a book leading 1.0pt of white space
# it leaves 0.6pt of headroom — smaller than the noise in the measurement it is
# reading. `_leading_gap` measures between BOXES, and a box is as tall as the
# ink in it: on one journal a line holding only "theory." stands 2.15pt lower
# than a line carrying capitals and quote marks, which cleared a 2.40pt
# threshold and made the last word of the paragraph a paragraph. The magazine
# does the same at 2.3pt against 1.60.
#
# 2.5 sits above both, and it is measured rather than chosen: across the 26-pair
# corpus and the four papers, the smallest gap any book uses to open a real
# paragraph clears leading + 2.5 in every case but one, and that one's faults
# are elsewhere. See docs/SCIENTIFIC_ARTICLE_INVESTIGATION.md §21.
PARA_GAP_MIN_HEADROOM = 2.5
# …but only if gaps that large are actually a minority. If most line breaks
# clear the threshold, the "gap" is just this book's leading and means nothing.
PARA_GAP_MAX_SHARE = 0.45
# Boxed inserts. A rule is a filled rectangle no thicker than this…
_RULE_MAX_THICKNESS = 2.0
# …and at least this long, so a decorative tick is not mistaken for one.
_RULE_MIN_LENGTH = 20.0
# A rule must span most of its column to fence anything off.
_BOX_RULE_MIN_WIDTH = 0.8
# Two rules bound a region; ONE is a heading underline, and fencing off
# everything below a heading would swallow the article.
_BOX_MIN_RULES = 2
# A bullet the typesetter DREW rather than typed. A list marked with a real
# character arrives in the text and needs none of this; these are vector discs
# painted beside the line, and they reach the text pipeline as nothing at all —
# the seven items of one book's list arrived as one paragraph of running prose
# because the only thing separating them was a mark that was never text. See
# `bullet_columns` for the shape, and why each of these bounds is here.
#
# Round, and no bigger than a lowercase letter: 4.5pt discs in the measured
# book, 2.8pt in another. The squareness test is what keeps a rule or a hairline
# box out — a rule is 20pt by 1pt and fails it on the first comparison.
_BULLET_MIN_SIZE = 1.0
_BULLET_MAX_SIZE = 12.0
_BULLET_MAX_OVALNESS = 1.0
# How far the text may stand to the RIGHT of the mark. 9.4pt in the measured
# book; 30 is loose enough for a wide-set list and still far short of the next
# column. Left of the mark is not a bullet at all, so the gap must be positive.
_BULLET_MAX_GAP = 30.0
# Discs in one list are struck from one glyph, so they are the same size to
# within rounding. This is the bound that separates a LIST from a MAP: a
# corpus magazine's map of Afghanistan paints city markers of six different
# sizes, from 1.3pt to 11.8pt, each near a place name — and scored 57 "items"
# on two pages until the sizes were required to agree.
_BULLET_SIZE_TOLERANCE = 0.6
# A box's own heading sits just above its first rule, and belongs with it — and
# a chart's does not sit alone up there. The magazine's charts carry a headline
# AND a standfirst above their first gridline and a source note below their
# last, which reach 31.9pt and 21.1pt clear of the rules. At 18 the standfirst
# was pulled out and the headline left behind, so the headline landed in the
# middle of the sentence the chart interrupted.
_BOX_HEADING_MARGIN = 34.0
# …but only furniture may be claimed by that margin. A line filling this much of
# the column measure is set prose, and pulling it out of the flow breaks a
# sentence — sometimes a word. Measured over one magazine issue: 20 lines the
# margin caught ran 3–88% of the measure, 5 ran 92–99%, and nothing fell
# between, so the threshold sits in the gap.
BOX_MARGIN_MAX_FILL = 0.9
# …and a line set smaller than the page's own type is furniture whatever its
# width. The width test is there to protect SET PROSE, and prose is set at the
# body size, so asking it of a source note is asking the wrong question. One ran
# 91.4% of its chart's width — inside the band the measurement above had found
# empty — stayed in the flow, and cut a sentence in two.
BOX_MARGIN_SMALL_TYPE = 0.95
# A chart drawn without a grid gives `find_ruled_boxes` nothing to find, so the
# only thing left that marks it is its type: a chart's labels, key and source
# note are all set under the body size. One line of small type is not a chart
# though — it is a running head the furniture list never learned, and one book
# had 248 of them — so a seed has to come with company. Three lines within
# `_CHART_SEED_SPAN` of each other; measured over 26 books, the run test alone
# takes the count in that book from 248 to 35, all of them a contents page.
_CHART_SEED_MIN_RUN = 3
_CHART_SEED_SPAN = 36.0
# How far a deferred region reaches for the next line of the same chart, once
# it has started. Measured from the deferred TEXT and not from the rules, so it
# is a step between two lines rather than a reach across the whole chart: the
# steps a chart's own furniture takes are 1.3, 4.8 and 15.0pt. See `_grow_aside`.
_ASIDE_GROW_GAP = 18.0
# …and how wide a candidate may be before it is the ARTICLE rather than the
# chart's heading, as a share of the widest line standing beside the region.
# A chart drawn across the gutter narrows the columns around it, so `short` —
# measured against the whole column — is true of every wrapped line of prose and
# cannot tell one from a heading. The measure can: on the page this comes from
# the wrap runs 182.5-182.8pt in both columns while the chart's own furniture
# runs 6.4-80.2pt, and a justified wrap is the same width line after line. 0.97
# is that near-identity with a point of slack; nothing in between was observed.
ASIDE_WRAP_FILL = 0.97
# Column detection. A page with fewer lines than this is a title page or a
# plate — too little to infer a layout from, and nothing is gained by trying.
_MIN_LINES_FOR_COLUMNS = 25
# Horizontal resolution of the coverage projection, in points.
_COVERAGE_STEP = 2.0
# A gutter carries at most this share of the busiest column's line count. Not
# zero: a headline set across the full width crosses every gutter, and a strict
# zero test would then find one column on a page that plainly has three.
_GUTTER_MAX_COVERAGE = 0.08
# …and is at least this wide. Narrower than this is word spacing, not a gutter.
_MIN_GUTTER_PT = 8.0
# …and no wider than this share of the narrowest column it separates. Above it
# the white space is a table's, not a gutter's. See detect_columns.
_GUTTER_MAX_SHARE = 0.5
# The widest column a page's grid may run against its narrowest. See
# detect_columns: above this the "columns" are not a grid.
_COLUMN_WIDTH_RATIO = 3.0
# Every column must hold at least this share of the page's lines. A "column"
# with a handful is a pull quote or a marginal note, and splitting the page on
# it reorders the reading for no reason. See `_absorb_slivers` for what is done
# with one instead of felling the page.
_MIN_COLUMN_SHARE = 0.12
# A rule divides a page into regions only if it has this many lines of text on
# both sides, within the columns it crosses. Measured over one 80-page issue:
# the 45 rules sitting under a running head carry 2-5 lines above them, the 11
# real dividers carry 26-73, and this sits in the empty stretch. See
# `band_rules`.
_BAND_RULE_MIN_LINES = 12
# Two pieces on one page, with nothing between them but white. A weekly magazine
# stacks two short pieces vertically, each running across all three columns: the
# first ends level in every column and the second starts level in every column,
# and there is no rule, no picture and no spanning line to say so. `spans()` and
# `band_rules` between them see nothing, so `order_by_columns` reads each column
# whole and hands the first piece's tail straight to the second piece's head —
# four welds on one page, three of them mid-word ("…aggregating Presi" +
# "specialist on the country, said").
#
# The evidence is a horizontal strip every column is blank across at the same
# height. On the measured page it runs 23.1pt against a 12.0pt leading. The
# threshold sits below that and above an ordinary paragraph space, and the rule
# is deliberately expensive to satisfy — a blank strip in EVERY column, with
# real text either side of it in every column. Over the whole 80-page issue it
# fires on exactly one page, which is the one that needed it.
STACK_MIN_GAP = 1.5
STACK_MIN_LINES = 3
# Text set smaller than this share of the body size is not for the reader: a
# printer's control mark, a colour bar's label, a registration code. One
# magazine sets 'C002' in 1pt against a 9pt body, and it arrived glued to the
# front of an article. Well below any real footnote or caption, which run at
# 70-85% of the body.
MIN_READABLE_SIZE_SHARE = 0.5
# ── Pictures ────────────────────────────────────────────────────────────────
# An image covering more than this share of the page IS the page — a scanned
# leaf, or a rasterised magazine spread with its text burnt in. Carrying it
# would re-import the source-language text as a picture, on top of the text we
# just extracted. Measured over 8 books/94 illustrated pages: 2 images land
# between 40% and 90%, then 59 sit above 90%. The cut is inside that gap.
IMAGE_MAX_PAGE_SHARE = 0.90
# Pictures below this share of the page are decoration — a section icon, a
# hairline, a logo. Unlike the classifier's thresholds this one does NOT sit in
# an empty gap; the small end is a smooth continuum, so it is a judgement, and
# what it discards is recorded rather than merely counted.
IMAGE_MIN_PAGE_SHARE = 0.004
# A picture thinner than this in either direction is a rule, not a picture —
# one corpus book draws its section dividers as 50x1-pixel images.
IMAGE_MIN_EDGE_PT = 4.0
# Exporters sometimes slice ONE illustration into a grid of adjacent fragments;
# a magazine page carried 44 of them, each a near-blank smudge on its own, and
# reassembling them would mean decoding and stitching every tile. A cluster this
# large is therefore dropped whole. The gap this sits in is enormous: across 94
# illustrated pages the largest cluster on 93 of them is 2, and on the 94th
# it is 44.
IMAGE_MAX_CLUSTER = 6
# Boxes within this distance of each other count as touching, for the cluster
# test above.
_IMAGE_CLUSTER_PAD = 2.0
# A line whose top clears a picture's lower edge by no more than this is that
# picture's caption. See `_defer_captions` for the measurement: the captions
# land at 2.6pt, the next line down at 7.6, and the first line of ordinary prose
# set beneath a picture at 10.9. The threshold sits in the empty stretch.
CAPTION_MAX_GAP = 9.0
# …and must sit under the picture rather than merely beside it: this share of
# the line's own width has to fall within the picture's.
CAPTION_MIN_OVERLAP = 0.5
# How near the page's own line pitch a step must fall for the line above it to
# count as still standing on the column's baseline grid. Set text is exact, so
# this is a rounding tolerance and not a threshold to tune: measured over the
# seven corpus books that carry captions at all, an on-grid step misses the
# pitch by at most 0.3pt and the NEAREST genuine caption misses it by 1.6.
CAPTION_GRID_TOLERANCE = 0.6
# A caption whose picture is a DRAWING has no picture box to be placed by:
# `_picture_boxes` reads rasters, and pages 14-16 of one issue carry vector art
# and zero boxes. What is left as evidence is the caption's own isolation — it
# sits at the foot of a column the prose left long ago. Measured over that whole
# 80-page issue, "italic, larger than the page's body size, and standing more
# than this many leadings clear of the line above it in its own column" is true
# of exactly ONE line, and it is the credit that had welded two people's names
# into the middle of somebody's sentence. The gap above it is 214.1pt, about
# eighteen lines of white, against the 30pt this threshold asks for; the margin
# is enormous because the populations are not close.
CAPTION_ADRIFT_GAP = 2.5

# A margin line that CONTAINS a known furniture string is that furniture with
# something else set on the same line — a folio, a section name — and the whole
# line goes. The share guard is what keeps this from reaching into prose: the
# recurring string must account for at least this much of the line. Measured on
# one magazine issue the real cases land at 0.72, 0.93 and 0.93.
FURNITURE_MATCH_MIN_SHARE = 0.5
# How many baselines a head or foot band may grow to while it looks for the gap
# that separates it from the text block. A running head is normally one line,
# but it can be set as two — see `_margin_bands`, where growing is what stopped
# a section head from landing in the middle of a sentence. Three is a limit, not
# a measurement: nothing in the corpus needed a second baseline more than once.
MARGIN_BAND_MAX_ROWS = 3

# At a column or page boundary the vertical gap is a jump between coordinate
# frames, so the gap rule cannot speak and the two columns' text runs together.
# A line filling less than this share of the widest line on its own page, sitting
# at such a boundary, has ended its paragraph — and joining it to the next
# column's opening is what cut words in half: a photo caption at the foot of a
# column ("Where did my hat go?") was glued to the top of the next
# ("ic furniture—might make it vanish").
#
# The page's OWN widest line, not the book's measure: a magazine sets three
# columns on one page and two on the next, so a global measure calls a full
# narrow line short. That is not a refinement — it was tried as one, and turning
# the book-wide short-line rule on for the magazine shredded it from 666
# paragraphs to 2035.
#
# There is no gap in the data to site this in (70, 116, 154, 186 transitions as
# it loosens from 55% to 85%), so it is a judgement, set conservatively: at 55%
# every case it fires on is a line that plainly stopped early.
COLUMN_BREAK_MAX_FILL = 0.55
# …and a line that OVERRUNS the measure is not a body line of that column
# either, so it cannot be continued into the next one. A headline, a standfirst,
# a chart label and a source note are all set to their own width. Measured over
# one magazine issue: of 13 over-running lines at a boundary, everything from
# 1.21x up is furniture or a standfirst, and the genuine continuations sit at
# 1.08x — a line whose own '⏩ continues' glyph pushes it past the measure.
# Nothing falls between 1.13 and 1.21, so the threshold sits in that gap.
COLUMN_BREAK_MIN_OVERRUN = 1.15

# A block this short, set clear of the body margin on both sides, is a heading
# rather than a paragraph.
HEADING_MAX_CHARS = 80
# …and this much, for a block set wholly in display type in a document the caller
# has said is a paper. A paper's section headings are sentences — "3 Kracauer's
# Detective Novel: From the Criticism of Judgment to the Criticism of 'Ratio'"
# is 88 characters — so 80 refuses them; but lifting the cap ENTIRELY promotes a
# picture-book's standfirsts, which are also one face at one size above the body.
#
# The threshold sits in a gap with a population on each side, the way
# `COLUMN_BREAK_MIN_OVERRUN` does. One journal's six real headings measure 16,
# 26, 50, 88, 106 and 119 characters. Reading a 5,938-block popular-science book
# as a paper — the wrong button, but the only place this can be wrong — promotes
# 35 blocks over 80 characters, and the shortest of those is 151, running up to
# 553. Nothing at all falls between 119 and 151.
HEADING_MAX_CHARS_DISPLAY = 135
# How far a line's step may differ from the run's own leading and still be the
# next line of it. Set text is exact — a three-line title on one journal article
# steps 15.60 then 15.60, and the byline under it steps 31.11 — so this is a
# rounding tolerance, not a threshold with a population on either side of it.
DISPLAY_RUN_LEADING_TOLERANCE = 1.0
# How far two lines' midpoints may stand apart and still be centred on one axis.
# Also a rounding tolerance, and the gap it sits in is enormous: of the 23
# consecutive same-face display pairs in Marlow's *Rule by Many*, 22 are the two
# halves of a section heading and measure 1.30 to 3.39 points apart, while the
# 23rd is a block quotation's last two lines at **51.32**. Optical centring
# moves an axis by a point or two; nothing moves it by five.
CENTRED_AXIS_TOLERANCE = 5.0
# …and how lopsided one line's own two margins may be before it is not centred
# at all. Same measurement: the heading halves run 31.7/31.5 to 98.8/101.2 —
# under 3% apart — and the quotation's last line stands 10.5 from the margin and
# 102.8 from the measure. Borrowed from `_looks_like_heading`, which asks the
# same question of a finished block with the same number.
CENTRED_MAX_SKEW = 0.6
# …and the largest step, in multiples of the type size, that two lines of one
# centred run of SMALL print may stand apart. Small print is set tight: a
# copyright page's 7pt lines step 1.14x their own size. What this refuses is two
# DIFFERENT objects that happen to be centred and alike — an interview
# transcript sets its speaker's name over each turn in 8.4pt small caps, and two
# consecutive names stand 8.6x apart. Without the cap the first pair of any run
# sets whatever leading it likes, and 2,051 blocks of one book became 540 fewer
# speaker labels welded to each other.
#
# Not asked of type at or above the body's, which is leaded generously on
# purpose: a part title set "PART I" over "MIND ♦ SPIRIT ♦ BODY" came apart at
# 2.5x when the cap reached it.
CENTRED_MAX_LEADING = 2.5
# Below this share of a page's own type size, a line at the FOOT of a column is
# apparatus rather than prose. One journal sets its notes at 10pt against a 12pt
# page and another at 8 against 9.5 — 0.95 clears both by a wide margin and is
# the same share `pdf_magazine.FURNITURE_SIZE_SHARE` uses for the same question.
FOOTNOTE_MAX_SIZE_SHARE = 0.95
# How far from the size a page sets its notes in a line may be and still be one.
# The same slack every other size comparison in the module allows.
NOTE_SIZE_TOLERANCE = 0.6

# The journal's own apparatus, said in the journal's own words. Lives here rather
# than in `pdf_epub` — which is where it was written and is still its main reader
# — because two stages need the same answer: this one to keep the apparatus out
# of the reader's sentence, and that one to keep it out of the bill.
#
# The action either way is to MOVE the text or to carry it untranslated, never to
# remove it, and that is what makes a list of patterns acceptable at all. A false
# positive costs one line read at the foot of its page instead of where it was
# printed — visible in the finished book. A rule that DELETED on this evidence
# would be spending the same confidence on an error nobody can see, which is the
# standard `find_furniture` is held to and the reason it only strikes what
# recurs.
APPARATUS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^issn[:\s]", re.I),
    re.compile(r"^e?-?issn[:\s]", re.I),
    re.compile(r"^doi[:\s]", re.I),
    re.compile(r"^https?://(dx\.)?doi\.org/", re.I),
    re.compile(r"^https?://orcid\.org/", re.I),
    re.compile(r"^(©|\(c\))\s", re.I),
    # "Copyright 2026, The Author(s)" — but NOT "Copyright law in the United
    # States…", which is a sentence a paper about copyright opens with. The
    # notice always names a year, a symbol or a holder right after the word.
    re.compile(r"^copyright\s+(©|\(c\)|\d{4}|by\b)", re.I),
    # "Received January 3, 2026; accepted March 13, 2026; published online…"
    re.compile(r"^received\b.{0,80}\baccepted\b", re.I | re.S),
    re.compile(r"^\*?\s*corresponding author\b", re.I),
    # A line that is nothing but an address is never prose.
    re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$"),
)

# The licence paragraph every open-access publisher prints, in whichever of its
# many wordings. Both halves are required: a paper may well DISCUSS Creative
# Commons, and a sentence that does will not also be granting a licence.
_LICENCE_RE = re.compile(r"creative commons", re.I)
_LICENCE_CORROBORATION_RE = re.compile(r"licen[sc]", re.I)
# Font size this much larger than the body size marks a heading on its own.
HEADING_SIZE_FACTOR = 1.15

_WS_RE = re.compile(r"[ \t  - ]+")
_DIGITS_RE = re.compile(r"\d+")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
# A hyphen at the very end of a line, with the word it belongs to.
# The glyphs a magazine sets to say "continues elsewhere" / "resumes here".
# `app/pdf_magazine.py` owns what they MEAN and where they may appear; they are
# named here because one of them can land between the two halves of a broken
# word, and a typesetting instruction is not part of either half.
FLOW_MARKS = "⏩➔►▶▸"
_TRAILING_HYPHEN_RE = re.compile(f"(\\w+)[-‐­][{re.escape(FLOW_MARKS)}\\s]*$")
# The six-letter tag a PDF puts in front of an embedded font subset.
_FONT_SUBSET_RE = re.compile(r"^[A-Z]{6}\+")
# A gap this large, relative to the type size, is a word space rather than
# kerning. Measured on one 9pt line: the gaps inside words run -0.2 to 0pt and
# the gaps between them 1.7pt, so at 9pt this sits at 1.35 — between the two.
_STAMP_WORD_GAP = 0.15
# A "stamp" longer than this share of the line is not a stamp on somebody's
# text. The two real ones run 0.36 and 0.38 of their lines.
_STAMP_MAX_SHARE = 0.5
# Above this share of a page's lines, a font is part of how the page is SET and
# cannot be something a third party added to it. Measured: the corpus's one real
# stamp reaches 1.1% of its page, and an invisible OCR layer that supplies a
# publisher's word spacing reaches 87-100%. Half is the middle of an enormous
# empty stretch, not a tuned number.
STAMP_PAGE_WIDE_SHARE = 0.5
# A printer's ORNAMENT is a picture drawn as a glyph. A weekly magazine ends each
# short piece with a decorative band that is not a rule object at all but the
# single character "1", set at 40pt in a font whose family is called
# `…YoshiRule`, stretched across the column measure. pdfminer hands it back as
# text, and it did three separate kinds of damage in one issue: merged onto the
# line beside it, its 40pt band took the merged line's median size to 25.3
# against a 10.5 body, so `_block_kind` filed a line of prose as a HEADING and
# magazine mode discarded it; merged onto a byline, its box put the byline a line
# higher than it is printed, in the middle of somebody's sentence; and on its own
# it reads as a headline, which is how an article came to be titled "…pointing to
# a motif in 1".
#
# What separates it from a letter is that a letter cannot be much wider than an
# em. Measured over 283,501 inked glyphs of one issue: everything real sits at or
# below 2.34x its own type size, and the seven ornaments sit at 3.94x. The gap is
# empty between 2.4 and 3.5.
ORNAMENT_MIN_STRETCH = 2.5
# …but width alone is not enough. A credit line set sideways up the page edge
# reports a rotated box, and its glyphs measure 1.5-3.9x by the same arithmetic
# at type sizes of 1.6-4.0pt. So the second half of the test is what the FONT
# does on the page: an ornament font inks one character and no more. A text font
# inks dozens.
ORNAMENT_MAX_ALPHABET = 1
# …and the third half, which the CORPUS wrote rather than the magazine. A
# scanned book's text layer supplies its hyphens from a one-character subset
# font of its own, and that glyph measures 3.96x its own size — wider than the
# ornament's 3.94x. Deleting it takes a hyphen out of the middle of a word,
# which is the same damage `_strip_stamped` records itself doing before it was
# narrowed. Width and alphabet together are not enough.
#
# What separates them is SCALE: an ornament is set at display size and a hyphen
# substitute at the prose's. Measured against each page's own median inked glyph
# over 32 books — every font that passes the two tests above, 15 of them:
#
#     3.81  a weekly's section break, drawn as "1"        ORNAMENT
#     2.57  a university press's dinkus, drawn as "1"     ORNAMENT
#     1.80  a scanned plate's rule, unmappable glyph      ORNAMENT
#     1.25  the same press's dinkus on its title page     ORNAMENT
#     ────────────────────────────────────────────────
#     0.63  a scanned "i"
#     0.55  a scanned "i"
#     0.32  a scanned hyphen
#     …down to 0.30
#
# The four real ones are decorative rules and every rejected one is a piece of
# a word. The threshold is the middle of that gap; 1.25 is the closest true
# ornament and 0.63 the closest false one, so it has room on both sides.
ORNAMENT_MIN_SIZE_SHARE = 1.0


@dataclass(frozen=True)
class TextLine:
    """One visual line, after fragments have been remerged."""

    text: str
    x0: float
    x1: float
    y0: float
    y1: float
    size: float
    page: int
    # Where the line's TEXT sits, which is not always where its box sits. A drop
    # cap is one character of a line and three lines tall, so the box bottom is
    # two lines below the words. Read off the characters' own median, so the one
    # outsized glyph cannot move it. ``None`` for lines built without characters
    # to measure (tests, and the shifted copies `_align_columns` makes).
    base: float | None = None
    # The face this line is set in, subset prefix stripped, weight kept. A
    # change of face is the typesetter naming a different object exactly as a
    # change of size is — and it is the only thing that separates a crosshead
    # from the paragraph beneath it, since the two are the same size and the
    # same width and stand a normal leading apart.
    font: str = ""
    # How much of the line that face accounts for. A crosshead is set WHOLLY in
    # another weight; a paragraph that opens on a bold run-in — "The preparation
    # phase. You badly" — only begins in one, and the dominant face alone cannot
    # tell them apart. Breaking after the run-in cuts the sentence it opens.
    font_share: float = 1.0
    # The colour this line is set in, and how much of it that colour accounts
    # for — the same pair as `font`/`font_share`, and read in the same pass.
    # Empty where the PDF names no colour for the characters.
    #
    # Kept because a magazine has TWO ways of setting a subheading apart, and
    # the face is only one of them. A boxed feature set wholly in the crosshead's
    # own semibold offers no change of face anywhere in it; what separates the
    # heading from the box is that the heading is red. Only `_crosshead_ends`
    # reads this, and only where the face has already failed to answer.
    colour: tuple[float, ...] = ()
    colour_share: float = 1.0
    # Set on the lines `_defer_boxed_inserts` carries to the foot of the page.
    # The seam it leaves is a jump between two flows, and `_changes_flow` is the
    # only rule that can see it — geometry cannot, because the aside keeps the
    # coordinates it had inside the article.
    aside: bool = False
    # WHY it was deferred. `aside` alone says a line left the flow; it does not
    # say what left, and three different rules set it — `_defer_footnotes`,
    # `_defer_captions`, `_defer_boxed_inserts`. Anything that wants to MOVE the
    # notes has to tell a note from a table cell first: on the two-column
    # journal article, 24 of 36 aside blocks are table cells and figure
    # captions, not notes.
    aside_kind: str = ""  # "" | "note" | "caption" | "insert"
    # This line opens a list item whose bullet was DRAWN rather than typed — see
    # `bullet_columns`. It carries no text of its own, so nothing downstream can
    # rediscover it from the words: the mark is a vector disc that the text
    # pipeline never sees, and without this flag the item is a naked indented
    # line indistinguishable from the next line of a quotation.
    bullet: bool = False
    # This line is one ROW of a table, and these are its cells. `text` is the
    # same cells joined by a space — that is, byte-for-byte what this line was
    # before tables were read at all — so every rule downstream sees exactly
    # what it has always seen and only the container reads the structure. See
    # `_table_regions` for why the cells cannot be recovered any later: the
    # join that destroys them is the same join that makes justified prose
    # readable, so the only place to ask the question is before it happens.
    cells: tuple[str, ...] = ()

    @property
    def band(self) -> tuple[float, float]:
        """The strip of the page this line's TYPE occupies, bottom then top.

        The bounding box is the wrong strip whenever one glyph is bigger than
        the line: an initial capital gave the opening line of every article a box
        26pt tall against a 9.5pt body, and `_merge_baseline_fragments` then read
        the two lines underneath as fragments of it and glued them into one. That
        cost a broken word at the head of some 24 articles in one issue —
        "re- marked", "Milwau- kee" — because dehyphenation runs BETWEEN lines and
        there was no longer a break between them.

        Anchored on the baseline and one type size tall, so a line is as tall as
        the words in it rather than as tall as its largest ornament.
        """
        bottom = self.y0 if self.base is None else self.base
        height = self.size if self.size > 0 else self.y1 - self.y0
        return bottom, bottom + height

    @property
    def has_initial(self) -> bool:
        """Does an outsized opening capital hang below this line?

        Which matters because the lines set BESIDE such a capital are pushed
        right by it — and a line pushed right is exactly what `_starts_paragraph`
        reads as an indent. It opened a paragraph between "…sent American spe-"
        and "cial carpenters to raise…" at the head of an article.

        Measured over four PDFs, 20,880 lines: the box is the same height as the
        type on 19,565 of them and within 1.4x on all but 70, which carry an
        initial at 2.7-3.4x. Nothing lands between, so the test is set across the
        middle of that empty stretch.
        """
        low, high = self.band
        return high > low and (self.y1 - self.y0) > (high - low) * _INITIAL_HEIGHT_FACTOR


@dataclass(frozen=True)
class Typography:
    """What this particular book does, read off the book itself.

    ``signals`` names the paragraph rules this book supports. An empty tuple
    means the book's own layout does not distinguish paragraphs from line
    breaks — the caller must not treat the resulting blocks as paragraphs.
    """

    body_left: float
    right_edge: float
    justified: bool
    indent_x: float | None
    leading: float
    para_gap: float | None
    body_size: float
    signals: tuple[str, ...]
    # The face the book sets its body in, subset prefix stripped and weight
    # kept. Only `_crosshead_ends` reads it, to tell a subheading set in another
    # weight from the paragraph it heads.
    body_font: str = ""

    @property
    def usable(self) -> bool:
        return bool(self.signals)

    @property
    def indent_delta(self) -> float | None:
        """How far a first line steps in from its page's margin.

        The DISTANCE, which is what a page set on the other hand of the sheet
        has to be asked. `indent_x` is the same fact stated against the book's
        own `body_left`, and on a book printed on one frame the two are the same
        question — 5 of 30 measured documents are not printed on one frame.
        """
        return None if self.indent_x is None else self.indent_x - self.body_left


@dataclass(frozen=True)
class Block:
    """A paragraph or a heading, as it will be handed to the container."""

    # "crosshead" is a subheading INSIDE a piece — "Turning into a great gig" —
    # recognised by `_crosshead_ends` off the face it is set in. It is not a
    # "heading": a heading here is a chapter or an article title, and a reader
    # that treats the two alike gets a book whose chapters break at every
    # subheading. What each container does with one is the container's call.
    kind: str  # "paragraph" | "heading" | "crosshead" | "table"
    text: str
    page: int
    # The size it was set in. Magazine mode finds article headlines by it —
    # 18pt against a 9pt body in the measured issue — and there is no way back
    # to it once the lines have been joined into text.
    size: float = 0.0
    # Whether this block came from a deferred aside — a ruled insert, an unruled
    # chart, a picture caption. Book mode keeps them: they are somebody's text
    # and dropping them silently is the one error here that cannot be seen. But
    # the flag has to SURVIVE the join into blocks, because magazine mode was
    # asked for the articles and nothing else, and a chart whose labels it can
    # discard by their size leaves its HEADING behind — set at the body size,
    # indistinguishable from a paragraph, stranded between two of them.
    aside: bool = False
    # Which rule deferred it — see `TextLine.aside_kind`. Carried onto the block
    # because moving a paper's notes to the foot of their chapter must not move
    # its tables with them.
    aside_kind: str = ""
    # Every line of it was pulled in from the page's margin — a quotation set as
    # its own block, not a paragraph that merely opens on an indent. What a
    # container does with one is the container's call, exactly as with a
    # crosshead: a paper marks it up, a book has not been measured.
    inset: bool = False
    # Top of the block on its page, in PDF points (y grows upward, so larger is
    # higher). Only the container uses it, to drop pictures back into the text
    # at the height they were printed at. Recording it here rather than placing
    # images inside the text pipeline is deliberate — see `read_page_images`.
    top: float = 0.0
    # Where the block's first line STARTS, in the same points. Kept for the one
    # question that cannot be asked of joined text: whether two blocks stand in
    # the same column. `pdf_epub.note_groups` reads it to tell a note continued
    # over a page turn from a displayed quotation the note deferral swallowed —
    # the two are alike in every other respect and differ by 17pt of left edge.
    left: float = 0.0
    # Did the block's LAST line reach the measure it was set to — that is, did
    # the text stop here, or did it run on? Deferred NOTES only, because
    # `note_measures` reads the measure off the note margins alone; False on
    # everything else rather than misleadingly absent. Kept for `note_groups`'
    # second unaskable question: a paper that sets its note labels at the note's
    # own size gives "24 December 1911" the same shape as note 24, and the only
    # thing that says it is the rest of note 18 is that note 18's last line was
    # still full when the page ran out.
    ends_full: bool = False
    # This block is one item of a list whose bullet was DRAWN — see
    # `bullet_columns`. The mark itself is never text and is not put back into
    # the words: what a container does with the fact is the container's call,
    # exactly as with `inset` and a crosshead. A container that ignores it gets
    # what it always got, minus the welding.
    bullet: bool = False
    # The rows of a table, each a tuple of cells, when `kind` is "table". `text`
    # is the same cells in the same order joined by spaces — which is exactly the
    # string this block carried before tables were read — so a container that
    # ignores this gets what it always got, and everything that COUNTS blocks or
    # words counts the same thing it counted before. See `_table_regions`.
    cells: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class PageImage:
    """A picture on the page, with the bytes that will go into the EPUB.

    ``data`` is the image file exactly as the PDF stored it. See
    `read_page_images` for why nothing is ever re-encoded.
    """

    page: int
    top: float
    x0: float
    y0: float
    x1: float
    y1: float
    data: bytes
    media_type: str = "image/jpeg"

    @property
    def extension(self) -> str:
        return {"image/jpeg": ".jpg", "image/png": ".png"}.get(self.media_type, ".img")


@dataclass(frozen=True)
class ExtractedBook:
    blocks: list[Block]
    typography: Typography
    furniture: list[str]
    pages: int
    stats: dict = field(default_factory=dict)
    # Pictures are kept OUT of `blocks` on purpose. `blocks` is the thing the
    # payload is built from and the thing M2 counts, so mixing pictures into it
    # would change a measured number for a reason that has nothing to do with
    # paragraphing. The container interleaves the two lists by (page, top).
    images: list[PageImage] = field(default_factory=list)
    # What was found and thrown away, and why — one line per rejected picture.
    # Discarding silently is the one failure here that cannot be seen in the
    # output, which is the same reason D-433 keeps the magazine's discarded
    # furniture instead of counting it.
    discarded_images: list[str] = field(default_factory=list)
    # Lines of BODY type on each page, by page number: how much set prose the
    # page carries. A count taken from `blocks` cannot answer that — an
    # advertisement's display type arrives as a handful of blocks that read,
    # one by one, exactly like an article's. `app/pdf_magazine.py` uses this to
    # tell the two apart.
    body_lines: dict[int, int] = field(default_factory=dict)
    # The line-break hyphens `_join_hyphenated` had to GUESS at, because the
    # book writes neither the closed form nor the hyphenated one anywhere. 69
    # per book across the corpus, and the guess is right 64.7% of the time
    # against the publishers' own EPUBs. Recorded rather than resolved: the
    # question is a fact about the language, not about the book, and what to do
    # about that is `app/hyphen_repair.py`'s decision and the user's.
    hyphen_candidates: list = field(default_factory=list)


def is_apparatus_text(text: str) -> bool:
    """Whether this text is the journal speaking rather than the author.

    Asked of one printed LINE by `_defer_footnotes` and of a whole block by
    `pdf_epub._is_apparatus`; the patterns are anchored at the start, so a
    multi-line notice is recognised by its first line only. That is the right
    half to recognise for the block reader and enough for the line reader, whose
    cases — a DOI, an ORCID, an ISSN, a bare address — are printed one to a line.
    """
    text = _WS_RE.sub(" ", text).strip()
    if not text:
        return False
    if any(pattern.search(text) for pattern in APPARATUS_PATTERNS):
        return True
    return bool(_LICENCE_RE.search(text) and _LICENCE_CORROBORATION_RE.search(text))


# ── Reading lines off the page ──────────────────────────────────────────────

def _line_text(line) -> str:
    """The line's text with its whitespace normalised.

    Tabs are word separators in some PDFs — one corpus book sets every word gap
    as U+0009, and splitting on spaces alone turns the line into a single word.
    A soft hyphen (U+00AD) is a typesetting instruction, so it is folded onto the
    ordinary hyphen the dehyphenation rules already know how to judge.
    """
    raw = line.get_text().replace("­", "-")
    return _WS_RE.sub(" ", raw.replace("\n", " ")).strip()


# A note marker is a digit set SMALLER than its own line and sitting ABOVE its
# baseline. Both, never one: a line of small print is not a marker, and a digit
# that merely rides high in a font's metrics is not either. Measured over the
# first thirteen pages of each paper, every hit is a real marker — 7.0pt against
# a 12.0pt line, 8.0 against 12.0, 6.3 against 9.5 — and the journal with no
# footnotes at all returns 3 across the whole article, all of them affiliation
# marks in the byline. The shares are loose because the populations are far
# apart; tightening them would only start rejecting real markers.
SUPERSCRIPT_MAX_SIZE_SHARE = 0.92
SUPERSCRIPT_MIN_RISE = 0.12
# Private-use fences around a marker, carried IN the text rather than as offsets
# beside it. Everything between here and `pdf_epub.blocks_to_xhtml` rewrites this
# string — lines are joined, hyphens repaired across the seam, words looked up —
# and an offset would have to survive all of it correctly to be worth anything. A
# character survives by construction. `blocks_to_xhtml` turns each fenced run
# into a real EPUB note reference and strips any that is left over, so nothing
# downstream, and no payload sent to a model, ever sees one.
NOTE_MARK_OPEN = "\ue000"
NOTE_MARK_CLOSE = "\ue001"
_NOTE_MARK_RE = re.compile(f"{NOTE_MARK_OPEN}(\\d{{1,3}}){NOTE_MARK_CLOSE}")
_ANY_NOTE_MARK_RE = re.compile(f"[{NOTE_MARK_OPEN}{NOTE_MARK_CLOSE}]")
# A note's OWN number, which is not always a superscript: one journal sets its
# note labels at the note's own size, so requiring the raised form found 0 of 22
# there while finding 63 of 70 in the paper beside it. The lookahead is what
# keeps "2013 Edition), Edward N. Zalta" from being note 201 — a label is
# followed by a space or by the first letter of the note, never by another digit.
_NOTE_LABEL_RE = re.compile(
    f"^(?:{NOTE_MARK_OPEN})?" + r"(\d{1,3})" + f"(?:{NOTE_MARK_CLOSE})?"
    + r"""[.)]?(?=\s|[A-Za-z\u201c\u2018"'(])""")


# The RAISED form alone, anchored. A superscript at the very start of a line the
# note deferral has claimed is that note's own number and cannot be anything
# else — which is the one thing geometry cannot tell `_starts_paragraph`, since
# the note above may have filled its measure to the last point. See
# `_note_label_opens`.
_RAISED_LABEL_RE = re.compile(f"^{NOTE_MARK_OPEN}" + r"\d{1,3}" + f"{NOTE_MARK_CLOSE}")
# Any fenced run of digits, however long. `_NOTE_MARK_RE` stops at three because
# a note number does; two markers set side by side with no space between them
# arrive as one run of four or more, and `pdf_epub.split_adjacent_refs` is what
# takes them apart.
_NOTE_MARK_RUN_RE = re.compile(f"{NOTE_MARK_OPEN}(\\d+){NOTE_MARK_CLOSE}")


def note_label(text: str) -> str | None:
    """The number a note block opens with, superscript or not."""
    match = _NOTE_LABEL_RE.match(text.strip())
    return match.group(1) if match else None


def note_references(text: str) -> list[str]:
    """Every note number referred to from prose — the RAISED form only.

    A plain digit in a sentence is a year, a page, a quantity. Only the fence
    `_text_with_note_marks` put there says a typesetter raised it.
    """
    return _NOTE_MARK_RE.findall(text)


def strip_note_marks(text: str) -> str:
    """The text as a reader would see it, fences removed."""
    return _ANY_NOTE_MARK_RE.sub("", text)


def _text_with_note_marks(items) -> str:
    """`_line_text` over an explicit child list, with the superscripts fenced.

    Offered only when the caller has said the document is a paper. A book's
    superscripts are as often an ordinal or a trademark, and the machinery that
    would turn them into note references does not exist on that path.
    """
    from pdfminer.layout import LTChar

    chars = [c for c in items if isinstance(c, LTChar)]
    if not chars:
        return ""
    med_size = statistics.median([c.size for c in chars])
    med_base = statistics.median([c.y0 for c in chars])
    out: list[str] = []
    inside = False
    for item in items:
        glyph = item.get_text()
        raised = (isinstance(item, LTChar) and glyph.isdigit()
                  and item.size < med_size * SUPERSCRIPT_MAX_SIZE_SHARE
                  and item.y0 > med_base + med_size * SUPERSCRIPT_MIN_RISE)
        if raised and not inside:
            out.append(NOTE_MARK_OPEN)
            inside = True
        elif inside and not raised:
            out.append(NOTE_MARK_CLOSE)
            inside = False
        out.append(glyph)
    if inside:
        out.append(NOTE_MARK_CLOSE)
    raw = "".join(out).replace("\u00ad", "-")
    return _WS_RE.sub(" ", raw.replace("\n", " ")).strip()


# Foundry and format markers that ride on the family NAME rather than telling
# you anything about the typeface. Trailing only, longest first. Measured, and
# the measurement is why this is not a longer list: after the two rules in
# `_strip_stamped` the whole corpus had one amputation left, and it was
# "TimesNewRomanPSMT" beside "TimesNewRomanPS-ItalicMT" — one typeface read as
# two, which deleted the word "Comments" from a heading.
_FONT_FOUNDRY_SUFFIXES = ("psmt", "ps", "mt")


def _font_family(name: str) -> str:
    """``LIGBPI+ReviewSerif-Light`` → ``reviewserif``.

    The six-letter prefix marks an embedded subset and says nothing about the
    typeface; the suffix is the weight or the slope. What is left is the family,
    which is the level at which `_strip_stamped` asks its question — an italic
    word inside a roman line is the same typeface, a second typeface is not.

    That last sentence was not true of Times New Roman, the commonest typeface
    there is. Word writes its roman as ``TimesNewRomanPSMT`` and its italic as
    ``TimesNewRomanPS-ItalicMT``, so splitting on the hyphen leaves
    ``timesnewromanpsmt`` beside ``timesnewromanps`` — two families for one face.
    """
    family = _FONT_SUBSET_RE.sub("", name or "").split("-")[0].split(",")[0].lower()
    for suffix in _FONT_FOUNDRY_SUFFIXES:
        if family.endswith(suffix) and len(family) > len(suffix):
            return family[: -len(suffix)]
    return family


def _font_face(name: str) -> str:
    """``LIGBPI+ReviewSerif-Light`` → ``reviewserif-light``.

    Like `_font_family` but keeping the WEIGHT, because that is the question
    here: the magazine sets its crossheads in ReviewSerif-SemiBold against a
    body of ReviewSerif-Light, and the two are the same family. Only the
    six-letter subset prefix goes — it is an artefact of embedding and the same
    face carries a different one on every page it is subset for.
    """
    return _FONT_SUBSET_RE.sub("", name or "").lower()


# What a face NAME says about its weight, longest token first so "semibold" is
# not read as "bold" and "extralight" not as "light". Anything the name does not
# say is regular — which is the right default twice over: an unweighted name IS
# the regular cut, and two faces that both fall through here compare equal, so
# an ITALIC compares equal to its own roman and cannot pass for a heading.
_FONT_WEIGHTS = (
    ("extrablack", 950), ("ultrablack", 950),
    ("extralight", 200), ("ultralight", 200),
    ("extrabold", 800), ("ultrabold", 800),
    ("semibold", 600), ("demibold", 600),
    ("hairline", 100),
    ("black", 900), ("heavy", 900),
    ("light", 300), ("bold", 700), ("medium", 500), ("thin", 100),
)


# …and the same statement made in shorthand. One typesetting system names its
# cuts with a one-letter suffix — `AdvOT9d51072e.B` for the bold, `.I` for the
# italic — which says nothing the table above can read, so a book set in it has
# no crossheads at all: 20 of one book's 36 numbered section headings were
# delivered as ordinary paragraphs while the other 16 came out as headings, on
# no difference but how long the words were.
#
# Read as a SUFFIX, never as a substring, and only for the bold. A trailing ".b"
# is a weight; a trailing ".i" is a slope, and the whole point of judging on the
# name is that an italic compares equal to its own roman and cannot pass for a
# subheading. Over the 57-book corpus exactly two books name a face this way,
# six faces between them, and both are set by the same system.
_FONT_WEIGHT_SUFFIXES = {".b": 700}


def _font_weight(name: str) -> int:
    """How heavy the face NAME says it is — 400 where it says nothing."""
    lowered = (name or "").lower()
    for token, weight in _FONT_WEIGHTS:
        if token in lowered:
            return weight
    for suffix, weight in _FONT_WEIGHT_SUFFIXES.items():
        if lowered.endswith(suffix):
            return weight
    return 400


def _heavier_than_body(face: str, typo: Typography) -> bool:
    """Is ``face`` a heavier cut than the one the book sets its body in?

    What separates a subheading from every other line a typesetter sets apart —
    a standfirst, an epigraph, a figure caption, a letter-writer's city. An
    italic names no weight, so it compares equal to its own roman and cannot
    pass; that is the whole point and it is why the test is on the NAME.

    An unnamed face is not a light one. Where either side is unknown — a PDF
    that embeds no font names, a `Typography` measured off too few lines — the
    question cannot be asked, and an unanswered question must not read as "no":
    that would silently refuse every crosshead in such a document.
    """
    if not face or not typo.body_font:
        return True
    return _font_weight(face) > _font_weight(typo.body_font)


def _page_wide_fonts(layout) -> frozenset[str]:
    """Font families that appear on more than half of this page's lines.

    Read per page for `_strip_stamped`, which asks whether a font that only
    SPACES a line was brought by somebody else. A font that spaces most of the
    page is not something added to the document; it is how the document is set.
    Some publishers ship an invisible OCR layer whose only job is to supply the
    word spacing the real font has no glyph for, and on one journal article it
    reaches 87-100% of every page's lines — against the 1.1% the one real stamp
    in the corpus reaches. The threshold sits in that gap and is nowhere near
    either edge of it.
    """
    from pdfminer.layout import LTChar, LTTextLineHorizontal

    seen: dict[str, int] = {}
    total = 0
    stack = [layout]
    while stack:
        element = stack.pop()
        if isinstance(element, LTTextLineHorizontal):
            total += 1
            for family in {_font_family(c.fontname) for c in element
                           if isinstance(c, LTChar)}:
                seen[family] = seen.get(family, 0) + 1
            continue
        if hasattr(element, "__iter__"):
            stack.extend(element)
    if not total:
        return frozenset()
    return frozenset(f for f, n in seen.items() if n > total * STAMP_PAGE_WIDE_SHARE)


def _ornament_fonts(layout) -> frozenset[str]:
    """Font families on this page that DRAW rather than set — see `ORNAMENT_MIN_STRETCH`.

    Read per page for the same reason `_page_wide_fonts` is: the question is what
    a font does on the page in front of us, and a family that sets prose on one
    page is not an ornament on another.

    Both halves are needed. Width alone catches a credit line set sideways up the
    page edge, whose rotated box makes 3.3pt letters measure 1.9x their own size.
    Alphabet alone would catch a drop cap. Together they describe one thing: a
    font that contributes a single character, and draws it far wider than any
    letter can be.
    """
    from pdfminer.layout import LTChar

    alphabet: dict[str, set[str]] = {}
    biggest: dict[str, float] = {}
    narrow: set[str] = set()
    sizes: list[float] = []
    stack = [layout]
    while stack:
        element = stack.pop()
        if isinstance(element, LTChar):
            glyph = element.get_text()
            if not glyph.strip() or element.size <= 0:
                continue
            sizes.append(element.size)
            family = _font_family(element.fontname)
            alphabet.setdefault(family, set()).add(glyph)
            biggest[family] = max(biggest.get(family, 0.0), element.size)
            if element.x1 - element.x0 < element.size * ORNAMENT_MIN_STRETCH:
                narrow.add(family)
            continue
        if hasattr(element, "__iter__"):
            stack.extend(element)
    if not sizes:
        return frozenset()
    body = statistics.median(sizes)
    return frozenset(
        family for family, glyphs in alphabet.items()
        if family not in narrow
        and len(glyphs) <= ORNAMENT_MAX_ALPHABET
        # One CHARACTER, not one string: a scanned page hands back "e-o" as a
        # single item, and dropping that takes three letters out of a word.
        and all(len(g) == 1 for g in glyphs)
        and body > 0 and biggest[family] >= body * ORNAMENT_MIN_SIZE_SHARE)


def _strip_ornaments(items: list, ornaments: frozenset[str]) -> list | None:
    """``items`` without the ornament glyphs, or ``None`` when there are none."""
    from pdfminer.layout import LTChar

    if not ornaments:
        return None
    kept = [item for item in items
            if not (isinstance(item, LTChar)
                    and _font_family(item.fontname) in ornaments)]
    return kept if len(kept) != len(items) else None


def _strip_stamped(element, page_wide: frozenset[str] = frozenset()) -> list | None:
    """The line's items with a run stamped onto it by a third party removed.

    Returns ``None`` when there is nothing to remove, which is almost always.

    A file passed around outside its publisher sometimes arrives with a line of
    advertising written across the page. One issue carries two such fragments,
    and they are not laid over the margin but set INTO the text, at the body
    size, on the body's own baseline, in the body's own font — the tool that
    added them reused the page's font resources. So nothing about the words
    themselves gives them away, and glued to the prose they broke two sentences.

    What the tool could not reuse is the SPACE. The page's own text carries no
    space glyphs at all — pdfminer infers word gaps from the positions — so the
    stamp had to bring its own, and brought them in Helvetica. A font that inks
    nothing on a line and only spaces it is not setting that line. Measured over
    the whole issue: 52 lines mix fonts, 50 of them an italic or a second weight
    of the line's own family, which inks words as well as spaces; the two that a
    font touches only as whitespace are exactly the two stamped lines.

    The run then reaches from the last word boundary before the first such space
    to the last one — a boundary being an explicit space, a gap wide enough to be
    one, or a capital following a lower-case letter or a mark, which is what
    "…out last year,For Free Mags" leaves behind when a stamp butts up against
    the prose with no gap at all.

    **Two things the measurement above could not see, because one issue is not
    the world.** Both were found by running the rule over the whole PDF corpus:
    it fires on 13 of 57 books and deletes 409 characters, of which the two
    stamped lines it was written for are the only ones it should have taken. It
    removed "two" from a sentence about two contradictory points of view, and an
    author's given name from his own byline.

    *A line that spaces itself is not stamped.* The premise is that the page's
    text carries no space glyphs at all, so the stamp had to bring its own — and
    a line that already has spaces of its own has not. A Word document whose
    space runs carry a different font from its prose looks identical to a stamp
    without this. Measured: the two real stamps carry 0 spaces of their own; the
    false positives in one article carry 7, 9, 13 and 7.

    *A font that spaces the whole page is the document's, not a stamp's.* See
    `_page_wide_fonts`.
    """
    from pdfminer.layout import LTChar

    items = list(element)
    chars = [n for n, item in enumerate(items) if isinstance(item, LTChar)]
    if len(chars) < 4:
        return None
    inked = {_font_family(items[n].fontname) for n in chars
             if items[n].get_text().strip()}
    if any(not items[n].get_text().strip()
           and _font_family(items[n].fontname) in inked for n in chars):
        return None
    blank = [i for i, n in enumerate(chars)
             if not items[n].get_text().strip()
             and _font_family(items[n].fontname) not in inked
             and _font_family(items[n].fontname) not in page_wide]
    if not blank:
        return None

    start, last = blank[0], blank[-1]
    while start > 0:
        here, prev = items[chars[start]], items[chars[start - 1]]
        if not prev.get_text().strip():
            break
        if here.x0 - prev.x1 > here.size * _STAMP_WORD_GAP:
            break
        if here.get_text().isupper() and not prev.get_text().isupper():
            break
        start -= 1
    if last + 1 - start > len(chars) * _STAMP_MAX_SHARE:
        # More than half the line — this is not a stamp on somebody's text, and
        # whatever it is, cutting it would lose more than it saves.
        return None
    cut = set(chars[start:last + 1])
    kept = [item for n, item in enumerate(items) if n not in cut]
    return kept if any(isinstance(i, LTChar) for i in kept) else None


# The typographic ligatures a PDF text layer hands back as ONE codepoint. A
# magazine that sets every "fi" as a ligature delivers "ﬁrst", "scientiﬁc",
# "inﬂation" — 712 of them in one 80-page issue, across 316 distinct words — and
# they reach the reader, the translator's payload, the glossary and the reader's
# search box exactly as they came off the page.
#
# Only this block, never NFKC. Full compatibility folding also turns "…" into
# three periods and rewrites superscripts, fractions and the spaces a typesetter
# chose; these seven are the whole of the problem and none of them is a decision
# anybody made about the text. `_letters` already NFKD-normalises to COUNT
# letters, for this reason and only for that — it throws the normalised string
# away, so nothing downstream ever saw the repair.
_LIGATURES = str.maketrans({
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl",
    "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
})
# …and the same set as STRINGS, both as the codepoint and as what it folds to.
# pdfminer hands a ligature back either way — the character U+FB01 when the font
# says so, and the two-letter string "fi" when its ToUnicode CMap does — and
# `_drop_phantom_spaces` has to recognise both.
_LIGATURE_FORMS = frozenset(_LIGATURES.values()) | \
    frozenset(chr(code) for code in _LIGATURES)


def _fold_ligatures(text: str) -> str:
    """``"ﬁrst"`` → ``"first"``. See `_LIGATURES`.

    Applied where the line's TEXT is first assembled, so it lands before
    `build_vocabulary` learns the book's words, before lines are joined into
    blocks, and before a single character is billed to a provider.
    """
    return text.translate(_LIGATURES)


# pdfminer's admission that it could not read a glyph at all: the font gave it
# neither a ToUnicode entry nor a glyph name its Adobe list knows. See
# `_drop_unmappable`.
# How much room the page may leave between a ligature and the letter after it
# before the space drawn between them counts as a word gap, as a share of the
# type size. Belt and braces: the ligature anchor below is the guard that carries
# the rule, and these two only keep it off a page whose glyph boxes are nonsense.
# Measured phantoms sit between -0.006 and +0.004; the tightest real word space
# measured anywhere in the corpus, on any neighbours, is 0.028.
PHANTOM_SPACE_MAX_GAP = 0.02
PHANTOM_SPACE_MIN_GAP = -0.01


def _drop_phantom_spaces(items: list) -> list | None:
    """The space glyphs the page leaves NO ROOM for, removed.

    Returns ``None`` when there are none, which is the common case.

    One PDF producer sets a word's ligature and then draws a space character
    positioned back INSIDE it — the ﬁ of "figures" spans x 114.62-118.70, the
    space is drawn at 116.66-118.36, and the "g" begins at 118.70, exactly where
    the ligature ended. The reader sees "figures"; the extractor read
    "key ﬁ gures", and `_fold_ligatures` then spelled it out as "key fi gures".
    Over the corpus this repairs **7,511 broken words** across a dozen books —
    "first", "find", "significant", "influence", "definition", "conflict" — every
    one of which was otherwise paid for as two payload items and delivered to the
    reader misspelt.

    Nothing about the CHARACTERS gives it away — it is an ordinary U+0020 in an
    ordinary font. What gives it away is that the glyph before it and the glyph
    after it TOUCH, with the ligature's own width standing in for both.

    **Anchored on the LIGATURE, and that is the whole of its safety.** The wider
    rule — any space between two letters whose neighbours touch — was built and
    measured, and it reads 1,016 welded words into the corpus: an OCR'd book
    whose glyph boxes overlap by a third of a character gives "claimthat",
    "believethat", "assumethat", and a natural-history book's display line gives
    "Australopithecusafarensis". Held to a ligature, that book and three others
    are left untouched entirely and not one welded word survives — because the
    fault is a producer's bookkeeping for a glyph that stands for two characters,
    and nothing else has that shape.

    pdfminer hands the ligature back two ways — the character U+FB01 where the
    font says so, the string "fi" where its ToUnicode CMap does — and both count.

    The same shape appears around a hyphen or a slash — "10.1093/ oso/
    9780197558812", "COVID- 19" — and is left alone for the same reason: those
    are neighbours on which a real word space also reads as touching.

    **Asked after `_strip_stamped`, never before.** That rule identifies a line
    stamped on by a third party precisely BY its drawn space glyphs, on a page
    whose own text carries none; taking them away first would blind it.
    """
    from pdfminer.layout import LTChar

    phantom: set[int] = set()
    for index in range(1, len(items) - 1):
        char = items[index]
        if not isinstance(char, LTChar) or char.get_text() not in (" ", "\u00a0"):
            continue
        before, after = items[index - 1], items[index + 1]
        if not isinstance(before, LTChar) or not isinstance(after, LTChar):
            continue
        if not after.get_text().isalpha():
            continue
        if _fold_ligatures(before.get_text()) not in _LIGATURE_FORMS:
            continue
        size = max(char.size, before.size, after.size)
        if size <= 0:
            continue
        room = (after.x0 - before.x1) / size
        if PHANTOM_SPACE_MIN_GAP <= room <= PHANTOM_SPACE_MAX_GAP:
            phantom.add(index)
    if not phantom:
        return None
    return [item for index, item in enumerate(items) if index not in phantom]


_UNMAPPABLE_RE = re.compile(r"\(cid:\d+\)")


def _drop_unmappable(text: str) -> str:
    """``"(cid:2) shared greenhouses"`` → ``"shared greenhouses"``.

    ``(cid:N)`` is not text and never was: it is the marker pdfminer prints where
    a font offered no way to know what character a glyph is. Carried through, it
    reaches the reader's book verbatim — one corpus book opens on a list of its
    own contents set with "(cid:2)" where the bullets are — and it is paid for
    twice over, once as payload and once as whatever the model makes of it.

    **Replaced by a SPACE, never by nothing.** The same marker stands for two
    different things in one book: a bullet, where the space is harmless, and a
    word gap, where a font named the glyph honestly (`nobreakspace`) and only
    pdfminer's glyph list lacks the name — "This(cid:2)page(cid:2)intentionally"
    is three words, and deleting the marker would weld them into one. A space
    reads both correctly and cannot invent a character neither the PDF nor
    pdfminer was willing to name.

    The line's BOX is left alone, for `_strip_stamped`'s reason: the glyph
    occupied its place on the page whatever it was, and narrowing the box would
    tell the paragraph rules the line started or stopped somewhere it did not.

    A book where this fires often is not a book: `app/pdf_classify.py` measures
    the same marker as a share of all glyphs and refuses above `MAX_CID_RATIO`,
    before anything is registered or billed. What reaches here is the trace under
    that bar.
    """
    if "(cid:" not in text:
        return text
    return _WS_RE.sub(" ", _UNMAPPABLE_RE.sub(" ", text)).strip()


def _char_colour(char) -> tuple[float, ...]:
    """The non-stroking colour a character is painted in, as a tuple.

    pdfminer hands this back in whatever shape the PDF's colour space uses — a
    float for greyscale, three for RGB, four for CMYK, and ``None`` where the
    page never sets one. Normalised to a tuple here so two lines can be compared
    at all, and so the value can go in a ``Counter``.
    """
    ink = getattr(getattr(char, "graphicstate", None), "ncolor", None)
    if ink is None:
        return ()
    if isinstance(ink, (int, float)):
        return (float(ink),)
    try:
        return tuple(float(component) for component in ink)
    except (TypeError, ValueError):
        return ()


def _iter_text_lines(element, page: int,
                     page_wide: frozenset[str] = frozenset(),
                     mark_notes: bool = False,
                     ornaments: frozenset[str] = frozenset(),
                     unmappable: "Counter[str] | None" = None):
    """Yield every ``LTTextLine`` under ``element``, at any depth.

    Recursion for the same reason as in ``app/pdf_classify.py``: text inside a
    Form XObject arrives nested in an ``LTFigure`` and a top-level loop never
    sees it.
    """
    from pdfminer.layout import LTChar, LTTextLineHorizontal

    if isinstance(element, LTTextLineHorizontal):
        kept = _strip_stamped(element, page_wide)
        drawn = _strip_ornaments(list(element) if kept is None else kept, ornaments)
        if drawn is not None:
            kept = drawn
        # …and last of the three, because it is the only one that reads the
        # NEIGHBOURS of a glyph: a stamp or an ornament taken out first would
        # leave two characters looking adjacent that never were.
        phantom = _drop_phantom_spaces(list(element) if kept is None else kept)
        if phantom is not None:
            kept = phantom
        if kept is None:
            text = (_text_with_note_marks(list(element)) if mark_notes
                    else _line_text(element))
            chars = [c for c in element if isinstance(c, LTChar)]
        elif mark_notes:
            chars = [c for c in kept if isinstance(c, LTChar)]
            text = _text_with_note_marks(kept)
        else:
            # The BOX is left alone. A stamp lands at the edge of a line, where
            # it stands in the place the typesetter's own measure ran to, and
            # narrowing the box there tells the paragraph rules the line stopped
            # early or started indented when it did neither. Trimming to the
            # surviving characters opened a paragraph in the middle of a
            # sentence on the one line this fires on.
            chars = [c for c in kept if isinstance(c, LTChar)]
            text = _WS_RE.sub(" ", "".join(i.get_text() for i in kept)
                              .replace("­", "-").replace("\n", " ")).strip()
        text = _fold_ligatures(text)
        if unmappable is not None:
            unmappable["unmappable_glyph"] += len(_UNMAPPABLE_RE.findall(text))
        text = _drop_unmappable(text)
        box = (element.x0, element.y0, element.x1, element.y1)
        if drawn is not None and chars:
            # The box is NOT left alone here, and that is the whole difference
            # from a stamp: an ornament's box IS the damage. A 40pt band glued
            # to an 11pt byline reported the byline 30 points higher than it is
            # printed, and `order_by_columns` sorts on y1 — so the byline was
            # read a line early, in the middle of somebody's sentence.
            box = (min(c.x0 for c in chars), min(c.y0 for c in chars),
                   max(c.x1 for c in chars), max(c.y1 for c in chars))
        if text and chars:
            sizes = [c.size for c in chars]
            bottoms = [c.y0 for c in chars]
            # The DOMINANT face, so an italicised word or a bold name inside a
            # sentence does not make the line a different object.
            faces = Counter(_font_face(c.fontname) for c in chars)
            top = faces.most_common(1)[0] if faces else ("", 0)
            # …and the dominant colour, on the same pass over the same
            # characters. See `TextLine.colour`.
            inks = Counter(_char_colour(c) for c in chars)
            ink = inks.most_common(1)[0] if inks else ((), 0)
            yield TextLine(
                text=text,
                x0=box[0], x1=box[2], y0=box[1], y1=box[3],
                size=statistics.median(sizes) if sizes else 0.0,
                page=page,
                base=statistics.median(bottoms) if bottoms else None,
                font=top[0],
                font_share=top[1] / sum(faces.values()) if faces else 1.0,
                colour=ink[0],
                colour_share=ink[1] / sum(inks.values()) if inks else 1.0,
            )
        return
    if hasattr(element, "__iter__"):
        for child in element:
            yield from _iter_text_lines(child, page, page_wide, mark_notes,
                                        ornaments, unmappable)


@dataclass(frozen=True)
class Column:
    """One vertical text column on a page."""

    x0: float
    x1: float

    def holds(self, line: TextLine) -> bool:
        """Does this line sit in this column? Judged on its midpoint."""
        middle = (line.x0 + line.x1) / 2
        return self.x0 - 1.0 <= middle <= self.x1 + 1.0


def _companioned(lines: list[TextLine]) -> list[TextLine]:
    """The lines that share their height with another line.

    Same band test `_merge_baseline_fragments` groups on, asked of a whole page
    rather than of one column: two lines are at the same height when their type
    bands overlap by more than half of the shorter one.
    """
    ordered = sorted(lines, key=lambda l: l.band[0])
    bands = [l.band for l in ordered]
    out: list[TextLine] = []
    for index, (low, high) in enumerate(bands):
        found = False
        for other in range(index - 1, -1, -1):
            other_low, other_high = bands[other]
            if other_high <= low:
                # Sorted by band bottom, so once a band ends below this one
                # starts, every band further back ends lower still — except that
                # a taller band can still reach up. Only a full type size of them
                # can, so stop looking beyond that.
                if low - other_low > _MAX_LINE_HEIGHT:
                    break
                continue
            if _shares_band((low, high), (other_low, other_high)):
                found = True
                break
        if not found:
            for other in range(index + 1, len(bands)):
                other_low, other_high = bands[other]
                if other_low >= high:
                    break
                if _shares_band((low, high), (other_low, other_high)):
                    found = True
                    break
        if found:
            out.append(ordered[index])
    return out


def _readable(lines: list[TextLine]) -> list[TextLine]:
    """The lines big enough to be text, judged by the page's own median size.

    Same rule as `_drop_subvisible`, asked of one page instead of the book,
    because a page's columns are settled long before the book's body size is
    known — and a mark too small to read must not be allowed to say where the
    page's text begins. One 1pt printer's code sitting at x=0 did exactly that
    on 68 of an issue's 80 pages: it put the first column's origin at 0 instead
    of 31, so `_align_columns` slid every other column 31pt PAST the body
    margin rather than onto it, and the two columns of a page ended up with two
    different margins and two different indents. The indent rule then read one
    column's ordinary lines as paragraph openings and missed the other's
    altogether.
    """
    if not lines:
        return []
    median = statistics.median(l.size for l in lines)
    if median <= 0:
        return list(lines)
    return [l for l in lines if l.size >= median * MIN_READABLE_SIZE_SHARE]


def _shares_band(one: tuple[float, float], two: tuple[float, float]) -> bool:
    overlap = min(one[1], two[1]) - max(one[0], two[0])
    height = min(one[1] - one[0], two[1] - two[0])
    return height > 0 and overlap / height > _BASELINE_OVERLAP


# How many times a column may be re-examined for a gutter inside it. Two is
# enough for every grid measured: a page is split into its bands, and each band
# into its columns. A third level has nothing left to find, and the limit is what
# guarantees the recursion ends whatever a pathological page projects.
_MAX_COLUMN_DEPTH = 2


def detect_columns(lines: list[TextLine], _depth: int = 0) -> list[Column]:
    """Split a page into columns, then look inside each one for a gutter it hid.

    The second half is not a refinement — it is the whole answer to a magazine's
    article-opening page. `_columns_once` counts only lines that share a baseline
    with another line, because display type spans every gutter there is and would
    fill them all. That guard holds when the headline "has the page's width to
    itself". It does not hold here: a photograph fills the top left, so columns 1
    and 2 exist only in the lower half while column 3 runs the full page height —
    and every one of the five display lines (kicker, headline, standfirst,
    byline, caption) finds a companion in column 3 at its own height. Measured on
    that page, the gutter between columns 1 and 2 carried a coverage of 5 against
    a floor of 1.92 and was missed, while the gutter beside it carried 0 and was
    found. The two columns were read as one and their lines interleaved word by
    word: "or the Stolper- munist leader, seized the opportunity steine (or
    stumbling stones) embedded to remake the ravaged city…"

    Asking the same question of one column's OWN lines is what breaks it open: in
    that restricted set the display lines lose their companions — every companion
    was in column 3, which is not in the set — so they drop out of the projection
    and the gutter falls to zero coverage.
    """
    columns = _columns_once(lines)
    if _depth >= _MAX_COLUMN_DEPTH or len(columns) < 2:
        return columns
    split: list[Column] = []
    for column in columns:
        own = [line for line in lines if column.holds(line)]
        inner = detect_columns(own, _depth + 1) if own else []
        # A single answer from the inner pass is not adopted, even when its
        # bounds are tighter: narrowing a band can disown the lines that sit at
        # its edge, and this pass exists to find a SPLIT, not to trim.
        split.extend(inner if len(inner) > 1 else [column])
    return split


def _columns_once(lines: list[TextLine]) -> list[Column]:
    """Split a page into columns along its vertical gutters.

    Without this a magazine is scrambled rather than translated. Three columns
    of a real page share every baseline, so a reader that sorts by (-y, x)
    interleaves three unrelated sentences on every line:

        'walk in groups. Malaysia's government cerns about a haze episode
         comparable to Japan now routinely turns away or detai…'

    The method is a coverage projection: count, for each x across the page, how
    many lines span it. A gutter is a run of x where almost nothing does.

    The projection counts only lines that SHARE A BASELINE with another line,
    and that restriction is the whole reliability of the test. A gutter is a
    strip that text either side of it coexists across, so the only lines that can
    testify about one are lines with a neighbour at their own height. A headline,
    a kicker, a standfirst — display type set across the measure — has the page's
    width to itself and crosses every gutter there is. Counting those made the
    test fail exactly where a magazine needs it most: on a leader page carrying
    two articles, six such lines crossed the gutter against a floor of four, the
    page was read as one column, and its two columns came out interleaved line by
    line ("…Nicolás Ma-" then, three words later, "duro, in January").

    Returns a single column spanning the text when the page is not columnar,
    which makes every caller's ordinary path the one-column path.
    """
    body = [l for l in lines if l.x1 > l.x0]
    if len(body) < _MIN_LINES_FOR_COLUMNS:
        return _single_column(body)
    # Geometry is read off the lines a reader could see. A printer's mark is not
    # a margin — see `_readable`.
    body = _readable(body)
    if len(body) < _MIN_LINES_FOR_COLUMNS:
        return _single_column(body)
    # …and a page needs that many lines WITH COMPANIONS before its gutters can be
    # read off, for the same reason: on a page of solo lines the projection is
    # built from too little to mean anything, and any ragged right edge reads as
    # a gutter.
    paired = _companioned(body)
    if len(paired) < _MIN_LINES_FOR_COLUMNS:
        return _single_column(body)

    left = min(l.x0 for l in body)
    right = max(l.x1 for l in body)
    width = right - left
    if width <= 0:
        return _single_column(body)

    buckets = max(int(width / _COVERAGE_STEP), 1)
    coverage = [0] * buckets

    def bucket_of(x: float) -> int:
        return min(int((x - left) / width * buckets), buckets - 1)

    for line in paired:
        for index in range(bucket_of(line.x0), bucket_of(line.x1) + 1):
            coverage[index] += 1

    peak = max(coverage)
    if not peak:
        return _single_column(body)
    # A gutter carries far less than the columns beside it, but not necessarily
    # nothing — spanning headlines and rules cross it.
    floor = peak * _GUTTER_MAX_COVERAGE
    gaps: list[tuple[int, int]] = []
    start: int | None = None
    for index, count in enumerate(coverage):
        if count <= floor:
            start = index if start is None else start
        elif start is not None:
            gaps.append((start, index))
            start = None
    # A trailing run touches the page edge and is a margin, not a gutter.

    min_gutter = max(int(_MIN_GUTTER_PT / width * buckets), 1)
    gutters = [(a, b) for a, b in gaps if b - a >= min_gutter and a > 0]
    if not gutters:
        return _single_column(body)

    edges = [0]
    for a, b in gutters:
        edges.extend([a, b])
    edges.append(buckets)
    columns: list[Column] = []
    for a, b in zip(edges[::2], edges[1::2]):
        if b <= a:
            continue
        columns.append(Column(left + a / buckets * width, left + b / buckets * width))

    columns = _absorb_slivers(columns, body)
    if len(columns) < 2:
        return _single_column(body)
    # A gutter is a thin white line between columns of type. The space between
    # the cells of a table is not, and reading a table as columns takes it apart:
    # on one page of a logic book the three cells of each row stand 46pt and 38pt
    # apart across columns 58pt and 50pt wide, and column order delivers every
    # sign, then every number, then every meaning, in three lists.
    #
    # Measured over 68 multi-column pages of a magazine and a book's genuine
    # two-column index, the widest gutter runs 0.185 of the narrowest column it
    # separates. The two table pages run 0.92 and 2.43. Nothing lands between, so
    # the line is drawn across the middle of the empty stretch.
    widths = [c.x1 - c.x0 for c in columns]
    gutters = [columns[i + 1].x0 - columns[i].x1 for i in range(len(columns) - 1)]
    if gutters and max(gutters) > min(widths) * _GUTTER_MAX_SHARE:
        return _single_column(body)
    # Columns are set on a grid, so they are the same width. One five times its
    # neighbour is not part of a grid, and the page of endnotes that produced
    # one shows what it costs: set justified with 40-65pt word spaces, its lines
    # reach here as fragments, every row happens to break just after its short
    # first word, and the recurring hole reads as a gutter 70pt from the margin.
    # Measured, real grids stay under 2.24 — 68 multi-column magazine pages and a
    # book's two-column index — while that page runs 5.46.
    if max(widths) > min(widths) * _COLUMN_WIDTH_RATIO:
        return _single_column(body)
    # Every column must actually carry text of its own. A "column" holding a
    # handful of lines is a pull quote or a marginal note, not a column, and
    # splitting on it reorders the page for no reason.
    held = [sum(1 for l in body if c.holds(l)) for c in columns]
    if min(held) < len(body) * _MIN_COLUMN_SHARE:
        return _single_column(body)
    return columns


def _absorb_slivers(columns: list[Column], lines: list[TextLine]) -> list[Column]:
    """Fold near-empty "columns" into the neighbour they sit closest to.

    A strip holding a handful of lines is not a column — that much
    `_MIN_COLUMN_SHARE` already says. What it did about it was abandon the page's
    whole column structure, and on an irregular page that is the wrong remedy:
    the contents page of one magazine is plainly two halves, and its right-hand
    titles are ragged enough that the coverage projection reads three extra
    gutters into their short lines. Three slivers of 0, 1 and 7 lines then felled
    a page whose real layout the other four gutters had found exactly, and
    `_read_page` fell back to merging every shared baseline ACROSS the centre —
    which is how two unrelated listings came out on one line, 38 times.

    Absorbing instead keeps the reading order the page actually has. The sliver
    joins the neighbour on the side of its narrower gutter, because a ragged tail
    belongs to the column it is the tail of, and the merged span is retested — so
    a page of genuine slivers still ends up as one column, by the ordinary route.
    """
    if len(columns) < 2 or not lines:
        return columns
    floor = len(lines) * _MIN_COLUMN_SHARE
    columns = list(columns)
    while len(columns) > 1:
        held = [sum(1 for l in lines if c.holds(l)) for c in columns]
        index = min(range(len(columns)), key=lambda i: held[i])
        if held[index] >= floor:
            break
        if index == 0:
            other = 1
        elif index == len(columns) - 1:
            other = index - 1
        else:
            before = columns[index].x0 - columns[index - 1].x1
            after = columns[index + 1].x0 - columns[index].x1
            other = index - 1 if before <= after else index + 1
        low, high = min(index, other), max(index, other)
        columns[low:high + 1] = [Column(columns[low].x0, columns[high].x1)]
    return columns


def _single_column(lines: list[TextLine]) -> list[Column]:
    if not lines:
        return [Column(0.0, 0.0)]
    return [Column(min(l.x0 for l in lines), max(l.x1 for l in lines))]


def band_rules(rules: list[tuple[float, float, float]], columns: list[Column],
               lines: list[TextLine]) -> dict[int, list[float]]:
    """Per column, the heights at which a rule divides the page into regions.

    A page is not always the same shape all the way down. One magazine sets a
    letters page as four columns and then fences off the lower half of the
    middle two for a single long letter; another runs an article across three
    columns and gives the bottom of two of them to a tinted box. Read as plain
    columns, the fenced-off piece is spliced into the middle of its neighbours:
    the letter's own sentence was cut at "Overall, the prime min-" and resumed
    forty lines later, with another correspondent's paragraph in between.

    A rule that crosses two columns and has text on both sides is the typesetter
    saying so. The cut is recorded PER COLUMN — only the columns the rule
    actually crosses are divided by it — because the columns it does not cross
    run the full height of the page and cutting them there would break the
    prose that flows down them.

    Two guards, both measured over one 80-page issue, which carries 87 rules
    that cross two or more columns:

    * The rule must span each column it crosses. Seven of a chart's gridlines
      overlap two columns without spanning either; nothing else on the page does
      that, and the span test removes all seven.
    * There must be text on both sides of it, within those columns. 45 of the
      remaining rules sit under a running head with 2-5 lines above them, and 11
      have 26-73 — the divider is the second population, and the threshold sits
      in the empty stretch between.
    """
    if len(columns) < 2:
        return {}
    cuts: dict[int, list[float]] = {}
    for x0, x1, y in rules:
        crossed = [i for i, c in enumerate(columns)
                   if min(x1, c.x1) - max(x0, c.x0) >= (c.x1 - c.x0) * _BOX_RULE_MIN_WIDTH]
        if len(crossed) < 2:
            continue
        owned = [l for l in lines if any(columns[i].holds(l) for i in crossed)]
        above = sum(1 for l in owned if l.y0 > y)
        below = sum(1 for l in owned if l.y1 < y)
        if min(above, below) < _BAND_RULE_MIN_LINES:
            continue
        for i in crossed:
            cuts.setdefault(i, []).append(y)
    return {i: sorted(ys, reverse=True) for i, ys in cuts.items()}


# How much larger than the page's own body type a line must be set before its
# standing above the columns is read as "this is the page's title" rather than
# "this column starts high".
#
# Measured over a weekly's 80 pages: the positional test alone catches 102 lines,
# and most are prose — a contents blurb, an article's own first line. Gating on
# size takes it to SIX, all of them genuine section titles (THE DESK, NOTES ABOUT
# THE CITY, DRIFTERS, NO QUARTER, THE REVIEWS, HOW TO LOSE A WAR) with nothing
# false among them. The threshold is insensitive across 1.3-2.0x — every value in
# that range catches the same six — because the populations sit at 1.14x and
# 2.10x with nothing between. Over eight books the positional test catches
# nothing at all, so this cannot reach a single-column page.
PAGE_HEADER_MIN_SIZE = 1.5


def _page_headers(lines: list[TextLine], columns: list[Column]) -> set[int]:
    """Ids of the lines that stand ABOVE the columns rather than inside one.

    `Column.holds` judges ownership on a line's midpoint, so a title centred over
    an ODD number of columns lands inside the middle one and is emitted as that
    column's first line — after the last line of the column before it. On one
    weekly's letters page that put the page's own title between "may be offer-"
    and "ing the industry", welded into the middle of a hyphenated word.

    The test is what a crosshead cannot pass: a crosshead opens a column with its
    neighbours' text beside it at the same height, and a page header has nothing
    at its own height in any other column. Compared against the OTHER columns
    only, so a header's own presence in its column cannot raise the bar it has
    to clear.

    "Above the columns" has to be measured on the columns' own BODY text, not on
    every line in them — a running head (folio, section name) is set smaller
    than the body and sits at the true top of the page in every column, so
    measuring against it made this fire zero times on a real 91-page magazine.
    Body-sized and up, but excluding the candidate's own size class, so a
    two-line title ("BUTTONWOOD" / "The Great Gamble", stacked in one column) is
    never compared against itself.

    Body size is read off the page rather than from `Typography` for the reason
    `_column_pitch` documents: this runs before `measure_typography`.
    """
    if len(columns) < 2:
        return set()
    sizes = Counter(round(l.size, 1) for l in lines if l.size)
    if not sizes:
        return set()
    body = sizes.most_common(1)[0][0]
    header_floor = body * PAGE_HEADER_MIN_SIZE

    def body_top(column: Column) -> float:
        return max((l.y1 for l in lines if column.holds(l) and l.size
                    and body - 0.3 <= l.size < header_floor),
                   default=float("-inf"))

    body_tops = [body_top(c) for c in columns]
    out: set[int] = set()
    for line in lines:
        owners = [i for i, c in enumerate(columns) if c.holds(line)]
        if len(owners) != 1:
            continue          # spans, or sits in no column — already handled
        if line.size < header_floor:
            continue
        text = line.text.strip()
        # A drop cap is one outsized character at the top of a column and is the
        # paragraph's, not the page's. A folio is a number.
        if len(text) < 2 or not _WORD_RE.search(text):
            continue
        index = owners[0]
        if any(c.holds(other) and other.y0 < line.y1 and other.y1 > line.y0
              for i, c in enumerate(columns) if i != index
              for other in lines if other is not line):
            continue
        if any(line.y0 < top for top in body_tops if top != float("-inf")):
            continue
        out.add(id(line))
    return out


def _adrift_lines(lines: list[TextLine], columns: list[Column]) -> set[int]:
    """Lines cut off from the flow of every column they touch — see `CAPTION_ADRIFT_GAP`.

    A caption for art the page DRAWS has no picture box to be placed by, so what
    identifies it is that the prose left it behind: it stands at the foot of the
    page, hundreds of points below the last line of every column it reaches.

    Asked of the columns a line TOUCHES rather than the one that holds it,
    because the two cases are the same object seen twice. A photo credit sits
    inside one column; a cartoon's caption straddles a gutter and is held by
    none — and that one has to be recognised HERE, before `order_by_columns`,
    because `spans()` would otherwise read it as a headline and cut a band across
    the whole page at the foot of it. On the measured page that stranded the last
    line of the column the caption does not even touch, which welded a word in
    half two columns away and again on the page after.
    """
    if not lines or not columns:
        return set()
    body_size = Counter(round(l.size, 1) for l in lines).most_common(1)[0][0]
    pitch, _ = _column_pitch(lines, columns)
    if pitch <= 0:
        return set()
    out: set[int] = set()
    for line in lines:
        if "italic" not in line.font or line.size <= body_size:
            continue
        touched = [c for c in columns
                   if c.holds(line) or (line.x0 < c.x1 and line.x1 > c.x0)]
        if not touched:
            continue
        for column in touched:
            above = [l.y0 for l in lines
                     if l is not line and column.holds(l) and l.y0 >= line.y1]
            # Nothing above it in this column: it is the column's own first
            # line, and a first line is not adrift from anything.
            if not above or min(above) - line.y1 <= pitch * CAPTION_ADRIFT_GAP:
                break
        else:
            out.add(id(line))
    return out


def _stacked_bands(lines: list[TextLine], columns: list[Column]) -> list[float]:
    """The heights at which a page stops being one piece and starts being another.

    See `STACK_MIN_GAP`. Each column's own vertical gaps are collected, and only
    a gap that every OTHER column also has, at an overlapping height, survives —
    the intersection is the strip, and its middle is the cut. Read off the page's
    own leading rather than any constant, because this runs long before
    `measure_typography` knows the book's.
    """
    if len(columns) < 2:
        return []
    per = [sorted((l for l in lines if c.holds(l)), key=lambda l: -l.y1)
           for c in columns]
    if any(len(own) < STACK_MIN_LINES * 2 for own in per):
        return []
    steps: Counter[float] = Counter()
    for own in per:
        for above, under in zip(own, own[1:]):
            steps[round(above.y1 - under.y1, 1)] += 1
    pitch = steps.most_common(1)[0][0] if steps else 0.0
    if pitch <= 0:
        return []

    gaps: list[list[tuple[float, float]]] = []
    for own in per:
        here: list[tuple[float, float]] = []
        for n, (above, under) in enumerate(zip(own, own[1:])):
            if above.y0 - under.y1 < pitch * STACK_MIN_GAP:
                continue
            # …with real text either side of it, in this column. A gap with two
            # lines under it is the foot of a piece, not the seam between two.
            if n + 1 < STACK_MIN_LINES or len(own) - n - 1 < STACK_MIN_LINES:
                continue
            here.append((under.y1, above.y0))
        if not here:
            return []
        gaps.append(here)

    found: list[float] = []
    for low, high in gaps[0]:
        for other in gaps[1:]:
            met = [(l, h) for l, h in other if h > low and l < high]
            if not met:
                low = None
                break
            low = max(low, max(m[0] for m in met))
            high = min(high, min(m[1] for m in met))
            if low >= high:
                low = None
                break
        if low is not None and high - low >= pitch:
            found.append((low + high) / 2)
    return sorted(found, reverse=True)


def order_by_columns(lines: list[TextLine], columns: list[Column],
                     cuts: dict[int, list[float]] | None = None,
                     headers: set[int] | None = None,
                     adrift: set[int] | None = None) -> list[TextLine]:
    """Reading order down each column in turn, in bands under any spanning line.

    A magazine page is not simply "column 1 then column 2": a headline set across
    the full width starts a new article, and the columns below it belong to that
    article rather than continuing the one above. So the page is cut into bands
    at every such line, and the columns are read within each band.

    ``cuts`` adds the regions a RULE marks off — see `band_rules`. They are read
    in region order across the page: every column's first region in turn, then
    every column's second, so a column no rule crosses stays whole and is read
    before the fenced-off piece rather than shredded by it.

    A line spanning only SOME of the columns joins ``cuts`` rather than cutting
    a band, so it divides the columns it reaches and leaves the rest whole. Only
    a line reaching every column — or the page's own title block — cuts a band
    across the page.
    """
    if len(columns) < 2:
        return sorted(lines, key=lambda l: (-l.y1, l.x0))
    cuts = cuts or {}

    headers = headers or set()
    adrift = adrift or set()

    def spans(line: TextLine) -> bool:
        """Set ACROSS the columns rather than inside one.

        A line no column holds sits on a gutter, and the question is whether it
        reaches the columns either side of that gutter or merely lives in it. An
        earlier test asked instead for a line 1.3x the column measure, and a
        centred headline is not that wide: the second leader on a page announced
        itself in 203pt against a 363pt bar, no band was cut there, and both
        leaders' first columns were read before either one's second — two
        articles alternating a paragraph at a time.
        """
        # …or ABOVE them. A page title centred over an odd grid is held by the
        # middle column and reaches no other, so the width test alone cannot see
        # it — see `_page_headers`.
        if id(line) in headers:
            return True
        # …but a caption that straddles a gutter announces nothing. See
        # `_adrift_lines`.
        if id(line) in adrift:
            return False
        if sum(1 for c in columns if c.holds(line)) == 1:
            return False
        return len(reaches(line)) >= 2

    def reaches(line: TextLine) -> list[int]:
        """The columns this line overlaps at all, left to right."""
        return [i for i, c in enumerate(columns)
                if line.x0 < c.x1 and line.x1 > c.x0]

    # A spanning line cuts a band — but only across the columns it REACHES. The
    # cut is recorded per column, exactly as `band_rules` records a rule's, and
    # for the same reason: a column the line does not reach runs the full height
    # of the page, and cutting it there dices the prose flowing down it.
    #
    # A section front sets its masthead and a standfirst across two of three
    # columns and gives the third to listings. Read as page-wide cuts, each of
    # that page's 15 wide lines flushed the whole page, so the listings column
    # came out one line at a time between them: "…after a noisy quarrel with
    # and departure from" / "What we’re planting, mending, and cooking this
    # month." / "Halden, her studio of nine years, which she". Two pieces
    # alternating a line at a time, which is unreadable rather than untidy.
    #
    # Measured over the 80-page issue that reported it: 46 lines span some but
    # not all columns, on 11 pages, and every one of them cut a column with
    # prose on both sides of the cut. The hard count is words the ORDER cut in
    # half — a line ending in a hyphen followed by anything but its column's
    # next line — which goes from 8 to 0. Scored more loosely, by how often the
    # order continues to a column's next line at all, all 11 pages improve and
    # none worsens (363 breaks to 317).
    #
    # A line the page's own title block owns is page-wide however little of the
    # width it covers — see `_page_headers`. It announces the page, not a piece
    # of it, and cutting only the column it happens to sit over would let the
    # other columns' text run up past the title.
    cuts = {index: list(ys) for index, ys in cuts.items()}
    owner: dict[int, int] = {}
    page_wide: set[int] = set()
    for line in lines:
        if not spans(line):
            continue
        reached = reaches(line)
        if (id(line) in headers or len(reached) < 2
                or len(reached) >= len(columns)):
            page_wide.add(id(line))
            continue
        for index in reached:
            cuts.setdefault(index, []).append(line.y1)
        # Held by no column — `spans` has already excluded the lines that are —
        # so the band would otherwise disown it and emit it at the page's foot.
        owner[id(line)] = reached[0]
    cuts = {index: sorted(set(ys), reverse=True) for index, ys in cuts.items()}

    ordered: list[TextLine] = []
    band: list[TextLine] = []

    def region(index: int, line: TextLine) -> int:
        """Which of column ``index``'s rule-marked regions this line sits in."""
        middle = (line.y0 + line.y1) / 2
        return sum(1 for y in cuts.get(index, ()) if y > middle)

    def flush() -> None:
        regions = max((len(ys) for ys in cuts.values()), default=0) + 1
        for level in range(regions):
            for index, column in enumerate(columns):
                ordered.extend(sorted(
                    (l for l in band
                     if (column.holds(l) or owner.get(id(l)) == index)
                     and region(index, l) == level),
                    key=lambda l: (-l.y1, l.x0)))
        # Anything the columns disown (a marginal note in a gutter) still has to
        # appear; losing it would silently delete text.
        placed = {id(l) for l in ordered}
        ordered.extend(sorted((l for l in band if id(l) not in placed),
                              key=lambda l: (-l.y1, l.x0)))
        band.clear()

    # A band ends where a spanning line starts a new one — and also where the
    # page simply stops being one piece. See `_stacked_bands`.
    stacked = _stacked_bands(lines, columns)
    for line in sorted(lines, key=lambda l: (-l.y1, l.x0)):
        while stacked and line.y1 < stacked[0]:
            flush()
            stacked.pop(0)
        if id(line) in page_wide:
            flush()
            ordered.append(line)
            continue
        band.append(line)
    flush()
    return ordered


def find_ruled_boxes(rules: list[tuple[float, float, float]],
                     columns: list[Column]) -> list[tuple[float, float, float, float]]:
    """Regions fenced off by horizontal rules, as ``(x0, x1, y0, y1)``.

    A magazine sets an insert — "ALSO IN THIS SECTION", a fact box, a table —
    inside one column, ruled off from the article around it. Read as part of the
    column it sits in, it lands in the middle of a sentence: the article ran
    "…the northern orchards ripen early, Halden is", then seven lines of
    contents listing, then "offering a different example…".

    The tell is the rules themselves. That page carries eight of them, all
    exactly one column wide, stacked between y=27 and y=132. Two or more rules
    sharing a column's width bound a region, and the text inside it is an aside
    rather than the next thing to read.

    ``rules`` are ``(x0, x1, y)`` for horizontal rules only. A single rule is
    not a box — a heading underline is one rule, and fencing off everything
    below it would swallow the article.
    """
    boxes: list[tuple[float, float, float, float]] = []
    for column in columns:
        width = column.x1 - column.x0
        if width <= 0:
            continue
        inside = [r for r in rules
                  if r[0] >= column.x0 - 2 and r[1] <= column.x1 + 2
                  and (r[1] - r[0]) > width * _BOX_RULE_MIN_WIDTH]
        if len(inside) < _BOX_MIN_RULES:
            continue
        ys = sorted(r[2] for r in inside)
        # Rules far apart belong to different boxes; split on any gap much
        # larger than the typical spacing between them.
        spacings = [b - a for a, b in zip(ys, ys[1:])]
        typical = statistics.median(spacings) if spacings else 0.0
        group = [ys[0]]
        for previous, current in zip(ys, ys[1:]):
            if typical and (current - previous) > typical * 3:
                if len(group) >= _BOX_MIN_RULES:
                    boxes.append((column.x0, column.x1, group[0], group[-1]))
                group = [current]
            else:
                group.append(current)
        if len(group) >= _BOX_MIN_RULES:
            boxes.append((column.x0, column.x1, group[0], group[-1]))
    return boxes


def _horizontal_rules(element, out: list, depth: int = 0) -> None:
    """Collect ``(x0, x1, y)`` for every hairline-thin horizontal rule."""
    from pdfminer.layout import LTLine, LTRect

    if isinstance(element, (LTRect, LTLine)):
        if element.height <= _RULE_MAX_THICKNESS and element.width > _RULE_MIN_LENGTH:
            out.append((element.x0, element.x1, (element.y0 + element.y1) / 2))
        return
    if depth < 4 and hasattr(element, "__iter__"):
        for child in element:
            _horizontal_rules(child, out, depth + 1)


def _bullet_marks(element, out: list, depth: int = 0) -> None:
    """Collect ``(x0, x1, y0, y1)`` for every small round vector mark.

    Same walk and the same shape as `_horizontal_rules`, because the reason is
    the same: a mark placed through a Form XObject arrives nested inside an
    ``LTFigure`` and a top-level loop never sees it.

    A ``LTCurve`` is any painted path, so this collects far more than bullets —
    map markers, chart dots, the round end of a bracket. Nothing here tries to
    tell them apart; that is `bullet_columns`' job, and it needs candidates
    rather than verdicts.
    """
    from pdfminer.layout import LTCurve

    if isinstance(element, LTCurve):
        width, height = element.x1 - element.x0, element.y1 - element.y0
        if (_BULLET_MIN_SIZE <= width <= _BULLET_MAX_SIZE
                and _BULLET_MIN_SIZE <= height <= _BULLET_MAX_SIZE
                and abs(width - height) <= _BULLET_MAX_OVALNESS):
            out.append((element.x0, element.x1, element.y0, element.y1))
        return
    if depth < 4 and hasattr(element, "__iter__"):
        for child in element:
            _bullet_marks(child, out, depth + 1)


def bullet_columns(lines: list[TextLine],
                   marks: list[tuple[float, float, float, float]],
                   ) -> set[int]:
    """The ids of lines that OPEN a drawn-bullet list item.

    A list whose marker is a real character needs nothing from this — the
    character is in the text, and `_starts_paragraph` has always been able to
    see it. These are the lists whose marker the typesetter DREW: a vector disc
    painted beside each line, which reaches the text pipeline as nothing at all.
    The line is then a naked, short, indented line among other naked, short,
    indented lines, and `_starts_paragraph` deliberately joins those into one
    block — a run at one indent is a quotation, and shredding it is the fault
    that rule exists to prevent. So a seven-item list arrived as one paragraph
    of running prose: "Sweep the step. Rinse every cup on the shelf. Hang
    the coats." — with every item's full stop still in it, and no way to see from
    the text that they were ever separate.

    **Four conditions, and each of them is a false positive that was measured.**
    The candidates are every small round mark on the page, which on a magazine
    page means a map:

    1. Each mark claims AT MOST ONE line, and each line AT MOST ONE mark. A map
       of Afghanistan sets six city markers along one latitude, and without the
       1:1 rule every one of them paired with the same place name — one corpus
       magazine scored 57 "items" on two pages, all of them the words "Sarobi",
       "Kabul" and "TAJIKISTAN" counted over and over.
    2. The marks share a LEFT EDGE. A bullet column is struck at one x; a
       map's markers stand where the cities are, and a timeline's where the
       dates fall — one natural history's chart puts six labels at six
       different left edges across the page.
    3. The marks share a SIZE, to within `_BULLET_SIZE_TOLERANCE`. One list is
       struck from one glyph. The same map paints its markers from 1.3pt to
       11.8pt, which is what tells a legend from a list.
    4. The LINES share a left edge too, and there must be
       `INDENTED_BLOCK_MIN_LINES` of them — the same floor, and for the same
       reason, that `indented_runs` uses: two lines can agree by chance.

    Against the 57-PDF corpus, all four together find 4 books and 84 items where
    the first condition alone finds 8 and 388. The three that are real are a
    habit book's chapter summaries, an economics book's chapter questions, and
    the book this was measured on; the fourth is a natural history's timeline,
    six labels that happen to align. Everything a magazine drew is gone.
    """
    if len(marks) < INDENTED_BLOCK_MIN_LINES:
        return set()
    # Tallest first, so a column is read down the page and the pairing is
    # deterministic rather than dependent on the order pdfminer painted in.
    taken: set[int] = set()
    pairs: list[tuple[tuple[float, float, float, float], TextLine]] = []
    for mark in sorted(marks, key=lambda m: -m[3]):
        middle = (mark[2] + mark[3]) / 2
        best: TextLine | None = None
        for line in lines:
            if id(line) in taken:
                continue
            if line.y0 - 2 <= middle <= line.y1 + 2 \
                    and 0 < line.x0 - mark[1] <= _BULLET_MAX_GAP:
                # The NEAREST line to the mark's right, so a mark standing in a
                # left column cannot reach across into the right one.
                if best is None or line.x0 < best.x0:
                    best = line
        if best is not None:
            taken.add(id(best))
            pairs.append((mark, best))
    columns: list[list[tuple[tuple[float, float, float, float], TextLine]]] = []
    for mark, line in pairs:
        for column in columns:
            first_mark, first_line = column[0]
            if (abs(first_mark[0] - mark[0]) <= INSET_MEASURE_TOLERANCE
                    and abs((first_mark[1] - first_mark[0])
                            - (mark[1] - mark[0])) <= _BULLET_SIZE_TOLERANCE
                    and abs(first_line.x0 - line.x0) <= INSET_MEASURE_TOLERANCE):
                column.append((mark, line))
                break
        else:
            columns.append([(mark, line)])
    return {id(line) for column in columns
            if len(column) >= INDENTED_BLOCK_MIN_LINES
            for _mark, line in column}


def _is_folio_token(line: TextLine) -> bool:
    """A page number: a short run of digits and nothing else.

    The gap test alone is not enough, and the corpus said so. Split on width
    alone, a scanned book's facsimile plates — a page of handwriting whose text
    layer is fragments like `'ii#f -w;rf..'` standing 150pt apart — come apart
    into one block per scrap, and one book went from 1.73 to 2.12 times its real
    length. Those pages are already wrong; making them wronger is not the price
    of removing a running head.

    So the rule is narrowed to what it was built for: a folio glued to the
    running head beside it. One side of the gap has to BE a page number, which
    facsimile noise is not.
    """
    text = line.text.strip()
    return (0 < len(text) <= FOLIO_MAX_CHARS
            and any(c.isdigit() for c in text)
            and not _WORD_RE.search(text))


def _sets_apart_by_size(left: TextLine, right: TextLine) -> bool:
    """Two fragments on one baseline that are set in different type.

    One printed line is set in one size. Where two fragments sharing a baseline
    are not — and stand further apart than a word space while they are at it —
    they are two objects pdfminer handed back together, not one line it took
    apart. See `FRAGMENT_SIZE_RATIO` for the page that made this necessary and
    for what it costs a book (nothing measurable: no prose split in four).

    Deliberately NOT a test on the gap alone: `MAX_FRAGMENT_GAP` is what a
    stretched word space can reach, and the chart labels this exists for sit
    under it — 3.16x on the measured page. The change of size is the evidence;
    the gap only rules out a run-in opening set in small capitals, a superscript
    note mark, and the other places one line legitimately changes size, all of
    which sit against the word beside them.
    """
    size = min(left.size, right.size)
    if size <= 0 or max(left.size, right.size) <= 0:
        return False
    if right.x0 - left.x1 <= size * FRAGMENT_SIZE_GAP:
        return False
    if size / max(left.size, right.size) >= FRAGMENT_SIZE_RATIO:
        return False
    larger, smaller = (left, right) if left.size > right.size else (right, left)
    return (len(larger.text.strip()) >= FRAGMENT_PROSE_CHARS
            and bool(_WORD_RE.search(larger.text))
            and len(smaller.text.strip()) <= FRAGMENT_LABEL_CHARS)


def _baseline_groups(lines: list[TextLine]) -> list[list[TextLine]]:
    """The lines of one column, grouped into the printed ROWS they stand on.

    Two lines are on one row when their type bands overlap by more than half of
    the shorter one — the same test `_companioned` asks of a whole page, asked
    here of a column. Extracted from `_merge_baseline_fragments` so the table
    reader groups on the identical rule rather than a second copy of it: the two
    disagreeing about what a row IS would put a table's cells in one grouping
    and its corridors in another.

    Groups come back top of the page first, and each is sorted left to right.
    """
    if not lines:
        return []
    ordered = sorted(lines, key=lambda l: (-l.y1, l.x0))
    groups: list[list[TextLine]] = []
    group: list[TextLine] = [ordered[0]]
    for line in ordered[1:]:
        head_low, head_high = group[0].band
        low, high = line.band
        overlap = min(head_high, high) - max(head_low, low)
        height = min(head_high - head_low, high - low)
        if height > 0 and overlap / height > _BASELINE_OVERLAP:
            group.append(line)
        else:
            groups.append(group)
            group = [line]
    groups.append(group)
    return groups


#: How many printed rows a table must have before it is read as one. Two rows
#: standing side by side are a running head and its folio, a byline and a date,
#: a heading and the page number beside it — the shapes `MAX_FRAGMENT_GAP` was
#: measured to separate. Three rows agreeing on where their columns stand is a
#: grid, and nothing else in a book is.
_TABLE_MIN_ROWS = 3
#: …and how many cells wide. THREE is a deliberately narrow start, not the true
#: boundary: a two-cell row is also what a table of CONTENTS is made of (a
#: number and a chapter title), what an index is, and what a glossary is, and
#: `_CONTENTS_MIN_SHARE` above exists because reading those wrong was expensive.
#: Every table measured in the PDF corpus that a reader would call a table is
#: three columns or more. Widening this to two is a separate change with its own
#: measurement — do not do it by eye.
_TABLE_MIN_COLUMNS = 3


def _row_cells(group: list[TextLine]) -> list[list[TextLine]]:
    """One printed row, split at the gaps too wide to be a word space.

    Same threshold as the folio split in `_merge_baseline_fragments` and for the
    same measured reason: over four books a justified line's widest stretched
    word space is 2.90x the type size and nothing legitimate reaches 3.0x, so a
    gap past `MAX_FRAGMENT_GAP` is two objects rather than one line pdfminer took
    apart. A cell that pdfminer itself split into fragments stays one cell —
    the fragments are closer to each other than the cells are.
    """
    ordered = sorted(group, key=lambda l: l.x0)
    runs: list[list[TextLine]] = [[ordered[0]]]
    for previous, line in zip(ordered, ordered[1:]):
        size = min(previous.size, line.size)
        if size > 0 and line.x0 - previous.x1 > size * MAX_FRAGMENT_GAP:
            runs.append([line])
        else:
            runs[-1].append(line)
    return runs


def _cell_gaps(runs: list[list[TextLine]]) -> list[tuple[float, float]]:
    """The empty x-interval between each pair of neighbouring cells."""
    return [(max(l.x1 for l in left), min(l.x0 for l in right))
            for left, right in zip(runs, runs[1:])]


def _table_row(runs: list[list[TextLine]]) -> TextLine:
    """One row of a table, as a single line that remembers its cells.

    ``text`` is built exactly as `_merge_baseline_fragments`' own `join` builds
    it — the cells in x order, joined by one space — so a row reaching the rest
    of the pipeline is byte-for-byte the line it was before tables were read.
    The face is deliberately not carried, for `join`'s reason.
    """
    cells = tuple(" ".join(l.text for l in run) for run in runs)
    flat = [line for run in runs for line in run]
    bases = [l.base for l in flat if l.base is not None]
    return TextLine(
        text=" ".join(cells),
        x0=min(l.x0 for l in flat), x1=max(l.x1 for l in flat),
        y0=min(l.y0 for l in flat), y1=max(l.y1 for l in flat),
        size=statistics.median([l.size for l in flat]),
        page=flat[0].page,
        base=statistics.median(bases) if bases else None,
        cells=cells,
    )


def _table_regions(groups: list[list[TextLine]]) -> dict[int, TextLine | None]:
    """Which of a column's rows belong to a table, and the row each becomes.

    A table is a run of printed rows that agree on WHERE THEIR COLUMNS STAND —
    not merely rows that have gaps in them. The test is a vertical corridor: the
    empty interval between two cells, intersected down the run, has to stay
    open. That is what separates a grid from three consecutive lines of prose
    that happen to carry a wide space each, and it is the same question
    `detect_columns` asks of a whole page, asked here of a handful of rows.

    Running per column matters and is the caller's doing: `_read_page` splits
    the page into columns of type BEFORE this is reached, so a magazine page
    whose sidebar stands beside its body never arrives here as one grouping. A
    survey of 14 books found the one that reads 61% "tabled" on a naive
    signature is a picture book with sidebars — exactly the class the column
    split already removes.

    A value of ``None`` marks a row that was consumed into the row above it: a
    cell wrapped onto a second printed line. Only the LAST column may do that,
    which is where a book actually wraps — the narrow first columns hold a
    symbol or a number — and widening it is a separate, measured change.
    """
    per_group = [_row_cells(g) for g in groups]
    tabled: dict[int, TextLine | None] = {}
    start = 0
    while start < len(groups):
        width = len(per_group[start])
        if width < _TABLE_MIN_COLUMNS:
            start += 1
            continue
        corridors = _cell_gaps(per_group[start])
        rows = [start]
        carried: dict[int, int] = {}  # consumed row -> the row it belongs to
        index = start + 1
        while index < len(groups):
            runs = per_group[index]
            if len(runs) == width:
                narrowed = [(max(a, c), min(b, d)) for (a, b), (c, d)
                            in zip(corridors, _cell_gaps(runs))]
                if any(high - low <= 0 for low, high in narrowed):
                    break
                corridors = narrowed
                rows.append(index)
                index += 1
                continue
            # A lone run standing inside the last column is the rest of that
            # column's cell — "The immediate" / "successor of". Anywhere else it
            # is the prose the table stopped for.
            if len(runs) == 1 and corridors and \
                    runs[0][0].x0 >= corridors[-1][0]:
                carried[index] = rows[-1]
                index += 1
                continue
            break
        if len(rows) < _TABLE_MIN_ROWS:
            start += 1
            continue
        built = {row: _table_row(per_group[row]) for row in rows}
        for consumed, owner in carried.items():
            row = built[owner]
            tail = " ".join(l.text for l in per_group[consumed][0])
            cells = row.cells[:-1] + (f"{row.cells[-1]} {tail}",)
            built[owner] = replace(row, cells=cells, text=" ".join(cells))
            tabled[consumed] = None
        tabled.update(built)
        start = index
    return tabled


def _merge_baseline_fragments(lines: list[TextLine]) -> list[TextLine]:
    """Join lines that share a baseline back into one visual line.

    pdfminer breaks a justified line at a wide word gap and does not guarantee
    the pieces come back left-to-right, so the fragments are sorted by x0 before
    joining. Without this, "perfect happiness. We won't" reads as "happiness. We
    won't perfect" — and every rule downstream is reading the wrong line ends.

    **Call this per column, never per page.** On a three-column page every
    baseline is shared by three unrelated sentences, and merging across the page
    glues them into one line of nonsense — which is what a magazine came out as
    before ``detect_columns`` existed. ``_read_page`` owns that split.

    A row this join would destroy the meaning of — a table's — is taken out
    first and emitted whole, carrying its own cells. See `_table_regions`.
    """
    if not lines:
        return []
    merged: list[TextLine] = []

    def join(items: list[TextLine]) -> None:
        if len(items) == 1:
            merged.append(items[0])
            return
        bases = [i.base for i in items if i.base is not None]
        # The face is deliberately NOT carried across a join. `font` describes
        # what a line is set in, and two fragments joined here may not agree —
        # a run-in opening in bold and the roman that follows it are one line and
        # two faces. A confident answer taken from one of them would be wrong
        # half the time, and the rules downstream that read `font` are written to
        # treat an empty one as "no evidence".
        merged.append(TextLine(
            text=" ".join(i.text for i in items),
            x0=min(i.x0 for i in items), x1=max(i.x1 for i in items),
            y0=min(i.y0 for i in items), y1=max(i.y1 for i in items),
            size=statistics.median([i.size for i in items]),
            page=items[0].page,
            base=statistics.median(bases) if bases else None,
        ))

    def folio_cuts(items: list[TextLine]) -> int:
        """How many times this baseline sets a page number off by a wide gap."""
        items = sorted(items, key=lambda l: l.x0)
        cuts = 0
        for previous, line in zip(items, items[1:]):
            size = min(previous.size, line.size)
            wide = size > 0 and line.x0 - previous.x1 > size * MAX_FRAGMENT_GAP
            if wide and (_is_folio_token(previous) or _is_folio_token(line)):
                cuts += 1
        return cuts

    def flush(items: list[TextLine], split: bool = True) -> None:
        """Emit one group, split wherever the fragments stand too far apart.

        Sharing a baseline inside a column is necessary for two fragments to be
        one line, and it is not sufficient: a page number and a running head sit
        on one baseline at opposite ends of the page foot. Joined, they became a
        string carrying the page number — unique on every page — and a weekly's
        running head therefore never repeated, so `find_furniture` (which works
        on recurrence) found NOTHING on all 80 pages and every head reached the
        prose. See MAX_FRAGMENT_GAP for the measurement.

        A change of TYPE SIZE across the gap answers the same question where the
        gap alone is too small to — a chart's axis label sharing a baseline with
        the prose narrowed beside it. See `FRAGMENT_SIZE_RATIO`.

        ``split`` is false on a column that is a table of CONTENTS, where the
        very same shape means the opposite thing — see `_CONTENTS_MIN_SHARE`.
        Both cuts are under it, and the contents list is why the size cut cannot
        live in `_baseline_groups` where it would be simpler: nine rows of one
        book's contents are a title at one size and its page number at another,
        and split there they come apart into a chapter called "277 Works Cited".
        """
        items = sorted(items, key=lambda l: l.x0)
        run = [items[0]]
        for previous, line in zip(items, items[1:]):
            size = min(previous.size, line.size)
            wide = size > 0 and line.x0 - previous.x1 > size * MAX_FRAGMENT_GAP
            if split and _sets_apart_by_size(previous, line):
                join(run)
                run = [line]
            elif split and wide and (_is_folio_token(previous)
                                     or _is_folio_token(line)):
                join(run)
                run = [line]
            else:
                run.append(line)
        join(run)

    groups = _baseline_groups(lines)

    # Read the tables BEFORE the contents rule below, not after, and the page
    # that made tables worth reading at all is why: `A Proof of Incompleteness` p. 65 sets a
    # table whose middle column is 1, 2, 3 … 10, so eleven of its rows cut on a
    # folio token and the page qualified as a table of CONTENTS — which is what
    # switched the folio split off and glued every cell of every row into one
    # string. A row that is a table's is explained by the table; leaving it in
    # the count below would let one table on a page decide how the prose around
    # it merges.
    tabled = _table_regions(groups)
    prose = [g for i, g in enumerate(groups) if i not in tabled]

    # A page number set off from the words beside it is a folio — ONCE. A
    # column that does it on a quarter of its baselines is a table of contents,
    # where the number is not furniture at all but the other half of the line:
    # "1. Democracy: Why or Why Not?" and "1" arrived as two paragraphs, eleven
    # of the fourteen rows on the page, and the folio of one row was then glued
    # to the head of the next — a chapter called "277 Works Cited".
    #
    # Both halves of the test are the corpus. Over 24,305 columns, 24,162 cut
    # nothing at all and the running-head case cuts once; requiring three cuts
    # keeps a near-empty page from qualifying on two, and requiring a quarter of
    # the baselines keeps a page of prose with a chart in it from qualifying on
    # five. What is left is 49 columns, and they are tables of contents — the
    # named exceptions are an indicators table and an index, where a number
    # belongs to its row exactly as it does in a contents list.
    cutting = [n for n in (folio_cuts(g) for g in prose) if n]
    split = not (len(cutting) >= _CONTENTS_MIN_ROWS
                 and len(cutting) >= len(prose) * _CONTENTS_MIN_SHARE)
    for index, one in enumerate(groups):
        if index in tabled:
            # `None` is a row that was CONSUMED — a cell continued onto a second
            # printed line, already appended to the row above it.
            row = tabled[index]
            if row is not None:
                merged.append(row)
        else:
            flush(one, split)
    return merged


# One ligature, repeated, and nothing else on the line. That is not a word in any
# orthography — it is a RULE, drawn by repeating a glyph to the width it has to
# span. See `_drop_radicals`.
_VINCULUM_RE = re.compile(r"^(ff|fi|fl|ffi|ffl|st)\1+$")
# How far the hook may stand from the bar it belongs to. They TOUCH: over the 44
# radicals in the corpus book this comes from, the gap between the hook's right
# edge and the bar's left runs -0.19 to +0.01 points, because the two glyphs are
# drawn as one continuous sign. A point of slack on a measured fifth of one.
RADICAL_JOIN_TOLERANCE = 1.0


def _drop_radicals(lines: list[TextLine]) -> list[TextLine]:
    """The lines that are a DRAWN SIGN rather than words, removed.

    One typesetting system sets a square root in two pieces: a hook, and a bar
    made by repeating the ffi ligature to the width of whatever stands under the
    root. Both pieces carry an honest ToUnicode CMap — the hook says it is a "p",
    the bar says it is U+FB03 — so nothing about the characters gives them away,
    and `_fold_ligatures` then spells the bar out. A book of moral philosophy
    with a square-root curve in it came out reading "the sum of the
    square-root p ffiffiffi p ffiffiffi p function of individual well-being (
    ffiffiffi p ffiffiffi 2 = 1.414, 3 = 1.732".

    **Removed, not repaired.** The pieces cannot be put back where they belong:
    they are drawn a couple of points above the digits they cover, so pdfminer
    hands them to the line ABOVE, and fragments are joined in x order after the
    host line's own text. Writing "√" in their place would put the sign in the
    same wrong position the garbage is in now. Struck, the sentence reads
    "the sum of the square-root curve of each lamp's burning (2 = 1.414,
    3 = 1.732" — the roots are gone, and everything the author wrote is there.

    Two conditions, and the second is what makes the first safe. A line that is
    one ligature repeated is already not text; the SINGLE glyph whose right edge
    touches it is the other half of the same sign, which a lone letter standing
    a fraction of a point from a bar of nothing cannot plausibly be anything
    else. Run before columns are detected, so a bar sitting mid-page cannot be
    read as a column of its own.
    """
    bars = [line for line in lines if _VINCULUM_RE.match(line.text)]
    if not bars:
        return lines
    drawn = {id(line) for line in bars}
    for bar in bars:
        for line in lines:
            if id(line) in drawn or len(line.text) != 1:
                continue
            if _shares_band(line.band, bar.band) and \
                    abs(bar.x0 - line.x1) <= RADICAL_JOIN_TOLERANCE:
                drawn.add(id(line))
                break
    return [line for line in lines if id(line) not in drawn]


def read_pages(path: str | Path, page_numbers: list[int] | None = None, *,
               images_out: list[PageImage] | None = None,
               discarded_out: list[str] | None = None,
               defer_footnotes: bool = False,
               dropped: "Counter[str] | None" = None,
               on_page: "Callable[[int], None] | None" = None,
               ) -> list[list[TextLine]]:
    """Lines of each page, in reading order, fragments already remerged.

    ``on_page`` is called with the number of pages read so far, after each one.
    This loop is 90–97% of a conversion's wall clock (measured: 21.7s of 23.1s
    on a 968-page novel, 6.3s of 6.5s on a 215-page one), which is what makes a
    page count an honest progress bar for the whole import rather than for one
    step of it. Purely advisory — the callback is never given a chance to change
    what is read, and a caller that passes none reads exactly as before.

    Pass ``images_out`` to collect the page's pictures in the same pass. They
    are appended there and never mixed into the returned lines — reading the
    PDF twice would double the slowest step in the module for no gain.

    ``dropped`` counts what this step REMOVES, which is the same obligation
    `_strip_furniture` carries and for the same reason: a rule that quietly
    takes text out is the one fault a reader cannot see. Two keys, because the
    two removals answer different questions — ``unmappable_glyph`` for a mark
    pdfminer could not read at all (`_drop_unmappable`) and ``drawn_sign`` for a
    line that is a picture of a symbol rather than words (`_drop_radicals`).
    """
    from pdfminer.high_level import extract_pages
    from pdfminer.layout import LAParams

    # all_texts=True for the reason app/pdf_classify.py documents: without it,
    # text inside a Form XObject is never laid out and the page reads as empty.
    laparams = LAParams(all_texts=True)
    pages: list[list[TextLine]] = []
    # pdfminer yields the pages it is given in DOCUMENT order, not in the order
    # of the list, so an unsorted request would label every page with somebody
    # else's number.
    numbers = sorted(set(page_numbers)) if page_numbers is not None else None
    for offset, layout in enumerate(
        extract_pages(str(path), page_numbers=numbers, laparams=laparams)
    ):
        page = numbers[offset] if numbers else offset
        read = list(_iter_text_lines(
            layout, page, _page_wide_fonts(layout),
            mark_notes=defer_footnotes,
            ornaments=_ornament_fonts(layout),
            unmappable=dropped))
        lines = _drop_radicals(read)
        if dropped is not None:
            dropped["drawn_sign"] += len(read) - len(lines)
        rules: list[tuple[float, float, float]] = []
        _horizontal_rules(layout, rules)
        # Read unconditionally, and only the geometry: a caption is placed by
        # the picture it belongs to, so the line pipeline has to know where the
        # pictures are whether or not the caller is collecting their bytes.
        # `blocks` must not depend on `images_out` — see `extract_book`.
        pictures = _picture_boxes(layout)
        if images_out is not None:
            images_out.extend(read_page_images(layout, page, discarded_out))
        read_lines = _read_page(lines, rules, pictures,
                                defer_footnotes=defer_footnotes)
        # After `_read_page`, not before: the marks are matched against the
        # lines the rest of the module will see, and `_read_page` is where
        # fragments are remerged and columns ordered. Matched against the
        # unmerged fragments a mark would pair with the first scrap of its item
        # rather than the line.
        marks: list[tuple[float, float, float, float]] = []
        _bullet_marks(layout, marks)
        opens = bullet_columns(read_lines, marks)
        if opens:
            read_lines = [replace(line, bullet=True) if id(line) in opens
                          else line for line in read_lines]
        pages.append(read_lines)
        if on_page is not None:
            on_page(len(pages))
    return pages


# ── Pictures ────────────────────────────────────────────────────────────────

def _iter_images(element, out: list) -> None:
    """Collect every ``LTImage`` under ``element``, at any depth.

    Same shape as `_iter_text_lines`, and for the same reason: a picture placed
    through a Form XObject arrives nested inside an ``LTFigure``, and a
    top-level loop never reaches it.
    """
    from pdfminer.layout import LTFigure, LTImage

    for child in element:
        if isinstance(child, LTImage):
            out.append(child)
        elif isinstance(child, LTFigure):
            _iter_images(child, out)


def _jpeg_components(data: bytes) -> int | None:
    """Colour channels declared in a JPEG's own frame header, or None.

    Four channels means CMYK, which every e-reader renders wrong (and Adobe's
    encoder stores inverted besides). Read from the JPEG rather than from the
    PDF's colour-space entry because that entry is frequently an indirect
    reference to an ICC profile, and resolving it tells us less than the file
    itself does.
    """
    i, end = 2, len(data)
    if not data.startswith(b"\xff\xd8"):
        return None
    while i + 9 < end:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        # Start-of-frame, any flavour, except the three FFCx markers that are
        # not frames at all (DHT, JPG, DAC).
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            return data[i + 9]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if i + 3 >= end:
            return None
        i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    return None


def _cluster_sizes(boxes: list[tuple[float, float, float, float]]) -> list[int]:
    """For each box, how many boxes are in the touching group it belongs to.

    An exporter that slices one illustration into a grid leaves the fragments
    edge to edge; nothing else on a page does that.
    """
    parent = list(range(len(boxes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pad = _IMAGE_CLUSTER_PAD
    for i in range(len(boxes)):
        ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            bx0, by0, bx1, by1 = boxes[j]
            if ax0 - pad <= bx1 and bx0 - pad <= ax1 and \
               ay0 - pad <= by1 and by0 - pad <= ay1:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    counts: dict[int, int] = {}
    for i in range(len(boxes)):
        counts[find(i)] = counts.get(find(i), 0) + 1
    return [counts[find(i)] for i in range(len(boxes))]


def _visible_pictures(layout, page: int) -> list[tuple[object, str | None]]:
    """Each image on the page with the reason it is not a picture, or ``None``.

    Split out of `read_page_images` so that "is there a picture here?" and "can
    we carry its bytes?" are answered by two different tests. Only the first
    belongs to the line pipeline, which needs to know where a picture sits in
    order to recognise the caption under it — and must reach the same answer
    whether or not the caller asked for the bytes.
    """
    found: list = []
    _iter_images(layout, found)
    if not found:
        return []
    page_area = float(layout.width) * float(layout.height)
    clusters = _cluster_sizes([(im.x0, im.y0, im.x1, im.y1) for im in found])

    out: list[tuple[object, str | None]] = []
    for im, cluster in zip(found, clusters):
        width, height = im.x1 - im.x0, im.y1 - im.y0
        share = (width * height) / page_area if page_area else 0.0
        where = f"p{page + 1} {width:.0f}x{height:.0f}pt"
        if cluster >= IMAGE_MAX_CLUSTER:
            reason = f"{where}: one of {cluster} tiles of a sliced illustration"
        elif share > IMAGE_MAX_PAGE_SHARE:
            reason = f"{where}: covers {share:.0%} of the page — it IS the page"
        elif share < IMAGE_MIN_PAGE_SHARE:
            reason = f"{where}: {share:.2%} of the page — decoration"
        elif min(width, height) < IMAGE_MIN_EDGE_PT:
            reason = f"{where}: a rule, not a picture"
        else:
            reason = None
        out.append((im, reason))
    return out


def _picture_boxes(layout) -> list[tuple[float, float, float, float]]:
    """``(x0, y0, x1, y1)`` for every picture a reader can see on the page."""
    return [(im.x0, im.y0, im.x1, im.y1)
            for im, reason in _visible_pictures(layout, 0) if reason is None]


def read_page_images(layout, page: int,
                     discarded: list[str] | None = None) -> list[PageImage]:
    """The pictures on one page worth carrying, with their stored bytes.

    **Nothing is re-encoded, and that is the design.** A JPEG inside a PDF is
    already a complete JPEG file; lifting the bytes out is exact, instant, and
    needs no imaging library. Measured on a magazine issue, 21 of 22 pictures
    take that path. The alternative — decoding Flate bitmaps, JPEG2000 and CMYK
    — would make Pillow a hard dependency of the sidecar, and `build_app.sh`
    builds against the SYSTEM interpreter, so a new dependency can go missing
    from the signed .app without failing the build. Paying that for a minority
    of pictures is a bad trade; what cannot be lifted is recorded and skipped.

    Since D-669 the trade is no longer even available without a decision: the
    spec **excludes** `PIL`, because the system interpreter was shipping 17 MB
    of Pillow nobody imported. Adding it back is now a line in
    `libyx-sidecar.spec` as well as in `pyproject.toml` — which is the right
    number of places for a dependency this path does not need.

    Kept out of `read_pages` deliberately: pictures never enter the line
    pipeline, so column detection, typography measurement, furniture removal and
    the paragraph rules see exactly what they saw before this existed. That is
    what makes it provable that carrying images cannot move the M2 numbers.
    """
    from pdfminer.pdftypes import LITERALS_DCT_DECODE

    note = discarded if discarded is not None else []
    images: list[PageImage] = []
    for im, reason in _visible_pictures(layout, page):
        if reason is not None:
            note.append(reason)
            continue
        width, height = im.x1 - im.x0, im.y1 - im.y0
        where = f"p{page + 1} {width:.0f}x{height:.0f}pt"

        try:
            filters = im.stream.get_filters()
            if not filters or filters[-1][0] not in LITERALS_DCT_DECODE:
                note.append(f"{where}: not a JPEG ({filters[-1][0] if filters else 'no filter'})")
                continue
            data = im.stream.get_data()
        except Exception as exc:  # a damaged stream must not stop the book
            note.append(f"{where}: unreadable ({type(exc).__name__})")
            continue

        if not data or not data.startswith(b"\xff\xd8"):
            note.append(f"{where}: JPEG filter but not JPEG bytes")
            continue
        if _jpeg_components(data) == 4:
            note.append(f"{where}: CMYK, which e-readers render wrong")
            continue

        images.append(PageImage(page=page, top=im.y1, x0=im.x0, y0=im.y0,
                                x1=im.x1, y1=im.y1, data=data))
    return images


def _columns_unless_a_table_made_them(lines: list[TextLine],
                                      columns: list[Column]) -> list[Column]:
    """``columns``, unless the only thing dividing the page is a TABLE.

    `detect_columns` already refuses a split whose gutter is too wide to be one
    (`_GUTTER_MAX_SHARE`) — a table's cell spacing measured 0.92 and 2.43 of the
    narrowest column against a real gutter's 0.185. What it cannot see is a
    table whose spacing is NARROW. `A Proof of Incompleteness` p. 66 sets two three-column
    tables whose stub column stands at the body margin, and the corridor beside
    it is 6.0pt — 6.5% of the narrower column, against a limit of 50% — so the
    page passed as a genuine two-column spread. The tables' rows were then cut
    down the middle, each half merged with its own column, and a row that
    reached the reader as `p | 11² | 0 = 0` arrived as two unrelated fragments.
    Its own facing page, whose middle column sits 26pt further right, was read
    as one column and came out right, which is how the fault was found.

    So the page is asked the question directly: **take the grid out, and is it
    still in columns?** A page of prose set in columns is still in columns
    without its tables. A page that stops being divided the moment the table is
    removed was never divided by anything else.

    The collapse is the whole test, and it has to be — finding a table is not
    enough on its own. Measured over the magazine and this book's own genuine
    two-column index: neither the index (40 and 76 lines) nor two magazine
    spreads yield a single table row, so the question is never even asked of
    them; and the magazine's THREE-column page does yield 16 tabled lines and
    stays three columns without them, so the rule declines. Only p. 66 collapses,
    2 → 1.
    """
    groups = _baseline_groups(lines)
    tabled = _table_regions(groups)
    if not tabled:
        return columns
    inside = {id(line) for index, group in enumerate(groups) if index in tabled
              for line in group}
    rest = [line for line in lines if id(line) not in inside]
    if not rest or len(detect_columns(rest)) >= 2:
        return columns
    return _single_column(lines)


def _read_page(lines: list[TextLine],
               rules: list[tuple[float, float, float]] | None = None,
               pictures: list[tuple[float, float, float, float]] | None = None,
               *, defer_footnotes: bool = False) -> list[TextLine]:
    """One page's lines, in reading order, with fragments remerged per column.

    The order of these two steps is the entire fix for multi-column pages: merge
    WITHIN a column, then read the columns in turn. Merging across the page first
    destroys the text — three columns share every baseline — and no later
    ordering can recover it.
    """
    columns = detect_columns(lines)
    if len(columns) >= 2:
        columns = _columns_unless_a_table_made_them(lines, columns)
    if len(columns) < 2:
        single = _merge_baseline_fragments(lines)
        return _defer_footnotes(single, columns) if defer_footnotes else single
    merged: list[TextLine] = []
    claimed: set[int] = set()
    for column in columns:
        owned = [line for line in lines if column.holds(line)]
        claimed.update(id(line) for line in owned)
        merged.extend(_merge_baseline_fragments(owned))
    # A headline spanning the page belongs to no single column, and dropping it
    # would silently delete text.
    merged.extend(line for line in lines if id(line) not in claimed)
    # Order, then defer, THEN align. The deferral matches box geometry against
    # the page's own coordinates, and _align_columns rewrites those — running it
    # first leaves the boxes looking for x-ranges that no longer exist.
    # Worked out once and used twice: `order_by_columns` must not cut a band on
    # a caption, and `_defer_captions` must carry the same lines to the foot.
    adrift = _adrift_lines(merged, columns)
    ordered = order_by_columns(merged, columns,
                               band_rules(rules or [], columns, lines),
                               _page_headers(merged, columns), adrift)
    ordered = _defer_boxed_inserts(ordered, rules or [], columns)
    ordered = _defer_captions(ordered, pictures or [], columns, adrift)
    if defer_footnotes:
        ordered = _defer_footnotes(ordered, columns)
    return _align_columns(ordered, columns)


def _column_pitch(lines: list[TextLine],
                  columns: list[Column]) -> tuple[float, dict[int, float]]:
    """The page's own line pitch, and each line's step to the line below it.

    Read off the PAGE for `_defer_boxed_inserts`' reason: this all runs before
    `measure_typography`, so the book's leading is not known yet. The commonest
    step within a column is exact in set text, which is what lets the caller
    compare against it with a rounding tolerance rather than a threshold.
    """
    steps: Counter[float] = Counter()
    step_below: dict[int, float] = {}
    for column in columns:
        own = sorted((l for l in lines if column.holds(l)), key=lambda l: -l.y1)
        for above, under in zip(own, own[1:]):
            gap = round(above.y1 - under.y1, 1)
            step_below[id(above)] = gap
            steps[gap] += 1
    return (steps.most_common(1)[0][0] if steps else 0.0), step_below


# How far apart two fragments of ONE line may stand, as a multiple of the smaller
# one's type size. Beyond it they are two objects that happen to share a
# baseline, not one line pdfminer took apart.
#
# Measured rather than chosen, and the two populations are cleanly separated. Over
# four books with fragmented lines the widest legitimate gap is **2.90x** and not
# one gap reaches 3.0x — a justified line's stretched word space simply does not
# get that wide. The failure this exists for, a weekly's page number standing
# 30pt from its running head at 6.5pt type, is **5.3-5.7x**. Every gap above 3x
# in the measured magazine is a merge that should not have happened: the folio
# glue, and the interleaving of a page whose columns were read as one.
#
# 3.5 leaves a fifth of headroom over the worst legitimate gap and a third of
# margin under the fault.
MAX_FRAGMENT_GAP = 3.5
#: The same question asked of two fragments set in DIFFERENT type, where the gap
#: alone cannot answer it. A chart drawn across the gutter narrows the columns
#: beside it, and a line of body text then shares a baseline with the chart's own
#: axis label — 9.5pt prose and a 6.0pt tick standing 3.16x apart, under
#: `MAX_FRAGMENT_GAP` and welded into one line. The weld is the expensive kind:
#: `join` takes the MEDIAN size of what it joins, so the joined line comes out
#: smaller than the page's body type and `_unruled_chart_seeds` then reads it as
#: a chart's, deferring the prose inside it to the foot of the page. One weld,
#: three faults the reader sees — see docs/PDF_CHART_WRAP_INVESTIGATION.md §3.
#:
#: Two fragments of one printed line are set in one size; a ratio this far from
#: 1 is two objects. Measured over one 91-page issue and four books: 643 splits
#: on the issue, all of them chart furniture welded into prose, and NOT ONE line
#: of prose split in any book (0 on `The Shadow of the Warden`, 7 on `Gödel's
#: Proof` and 50 on `In Defense of Anarchism`, every one a running head and its
#: folio). The gap multiple is lower than `MAX_FRAGMENT_GAP` because it is not
#: asked alone — it only has to clear a word space, which the change in size
#: has already ruled out being.
FRAGMENT_SIZE_RATIO = 0.9
FRAGMENT_SIZE_GAP = 1.5
#: …and what the two sides have to BE. Size and gap alone cut far more than the
#: chart labels this exists for: over 228 corpus PDFs they moved 49 books, a
#: scanned facsimile hardest of all (3196 blocks to 2126). The shapes they were
#: reaching into are a table's cells, an RPG character sheet's fields, and an
#: OCR layer that arrives as loose characters — all SHORT on both sides of the
#: gap. What the fault looks like instead is one long line of set prose with a
#: label parked beside it, so both halves are required: a run of prose on the
#: larger-type side, and no more than a label's worth of text on the smaller.
FRAGMENT_PROSE_CHARS = 25
FRAGMENT_LABEL_CHARS = 34
#: …and how many of a column's baselines must set a page number off that way
#: before the column is read as a table of CONTENTS instead, where the number
#: belongs to the row it stands against. Both numbers are measured — see
#: `_merge_baseline_fragments` for the 24,305-column distribution behind them.
_CONTENTS_MIN_ROWS = 3
_CONTENTS_MIN_SHARE = 0.25

# Two lines are on the same printed row when their tops are within this share of
# a line's own height. A journal sets its section label and its access badge on
# one baseline at opposite edges of the page — 700.7 against 701.0 — and reading
# them bottom-up would put the right-hand one first.
_SAME_ROW_SHARE = 0.5


def _hoist_masthead(page: list[TextLine]) -> list[TextLine]:
    """Page one's masthead, read in the order it is PRINTED.

    A journal's first page is two layouts in one: a full-width strip at the top
    carrying the journal's name, the section label and an access badge, and a
    columned body under it. Column detection reads the strip as body, so a badge
    at the extreme top of the page is read after the column beneath the one it
    stands over — and in the measured case that put the words "Open Access"
    **inside a sentence of the abstract**, five blocks in, splitting it at
    "...was not associated with ethical principle recognition or / Open Access /
    overall ethical sensitivity scores."

    The title is the anchor because a paper has exactly one and it is the largest
    thing on its first page — the same fact `pdf_epub.page_one_title_block`
    already rests on. Nothing above it is body: that is the strip. Lines above it
    are moved to the front in printed order, top row first and left to right
    within a row.

    **Nothing is dropped and nothing below the title moves.** On two of the three
    measured papers this is a no-op, because their strips were already read in
    printed order; it exists for the third. That is also what bounds it — a rule
    that only ever reorders what is already out of printed order cannot lose text.
    """
    if len(page) < 2:
        return page
    largest = max((l.size for l in page), default=0.0)
    if not largest:
        return page
    # The topmost line set at the page's largest size — the title's first line.
    # Same 0.6pt tolerance `page_one_title_block` uses, for the same reason: a
    # heading's lines are not always recorded at exactly one size.
    title_top = max((l.y1 for l in page if abs(l.size - largest) <= 0.6),
                    default=None)
    if title_top is None:
        return page
    above = [l for l in page if l.y1 > title_top]
    if not above:
        return page
    rest = [l for l in page if l.y1 <= title_top]

    ordered: list[TextLine] = []
    for line in sorted(above, key=lambda l: -l.y1):
        height = max(line.y1 - line.y0, 1.0)
        row = [l for l in above
               if abs(l.y1 - line.y1) < height * _SAME_ROW_SHARE]
        for member in sorted(row, key=lambda l: l.x0):
            if not any(m is member for m in ordered):
                ordered.append(member)
    return ordered + rest


def _defer_captions(lines: list[TextLine],
                    pictures: list[tuple[float, float, float, float]],
                    columns: list[Column],
                    adrift: set[int] | None = None) -> list[TextLine]:
    """Carry a picture's caption to the foot of the page, as `_defer_boxed_inserts` does.

    A caption is a homeless paragraph. It belongs to the picture, not to the
    column the picture happens to sit in, and the column's prose runs straight
    past it — so read in place it lands between two halves of one sentence. On
    one magazine issue that cut 11 sentences in two, one of them mid-word:
    "…allows Congress to 'make or al-" | a photo caption | "ter those
    regulations".

    Deferred rather than dropped, for `_defer_boxed_inserts`' reason: somebody
    wrote it, and the reader must still get it. At the page foot it is marked
    ``aside``, so `extract_book` holds the interrupted paragraph OPEN across it
    and the sentence closes up.

    **Placed by the picture, and measured.** Across one issue's 22 illustrated
    pages, 1,940 lines sit below a picture they overlap. Sixteen of them clear
    its lower edge by 2.6pt, and all sixteen are captions; the next line down is
    7.6pt away, and the first line of ordinary prose set beneath a picture is
    10.9pt away. The threshold is set in that empty stretch. Width is the second
    test and separates the same two populations again: the captions run 34-83%
    of their column, the prose below a picture runs 93-100%.
    """
    if not lines:
        return lines
    # Read off lines that FIT the column, not off every line the column holds.
    # `Column.holds` judges on a line's midpoint, so a headline spanning the
    # page belongs to whichever column its centre lands in — and it is three
    # times the measure of the prose beneath it. On the issue's summary pages
    # that lifted one column's measure from 116pt to 201pt, which put every
    # body line under the 90% limit and left the width test unable to speak at
    # all: the first line of an article — "Iranian-backed Houthi rebels" — was
    # carried off as a caption to a photograph that has none, and magazine mode
    # then discarded it for being a short aside. The sentence opened mid-phrase.
    measure = {id(c): max((l.x1 - l.x0 for l in lines if c.holds(l)
                           and l.x0 >= c.x0 - 1.0 and l.x1 <= c.x1 + 1.0),
                          default=0.0)
               for c in columns}
    # A caption is placed by its PICTURE. Text resuming under a picture is placed
    # by the COLUMN, which keeps its own leading whatever is dropped into it — so
    # a line still standing on the column's baseline grid is prose, however close
    # under the picture it sits. That is the question the vertical gap cannot
    # answer and no constant can be tuned to: this issue's prose sits 8.35pt
    # below a picture, and one corpus book's genuine "Figure 1.6" captions sit
    # 6.94-7.15pt below theirs. Nothing fits in 1.2pt. The grid separates the two
    # populations with room instead — and it costs one caption in seven books.
    pitch, step_below = _column_pitch(lines, columns)
    # …and the captions no picture can place, which `_read_page` has already
    # worked out because `order_by_columns` needed the same answer earlier.
    if adrift is None:
        adrift = _adrift_lines(lines, columns)

    def captions(line: TextLine) -> bool:
        column = next((c for c in columns if c.holds(line)), None)
        width = line.x1 - line.x0
        if width <= 0:
            return False
        limit = measure.get(id(column), 0.0) * BOX_MARGIN_MAX_FILL if column else 0.0
        if limit and width >= limit:
            return False
        # A line at the foot of its column has no step below it and stays a
        # candidate: nothing follows it on the grid to vouch for it.
        if pitch and abs(step_below.get(id(line), 0.0) - pitch) <= CAPTION_GRID_TOLERANCE:
            return False
        for x0, y0, x1, y1 in pictures or ():
            overlap = min(line.x1, x1) - max(line.x0, x0)
            if overlap < width * CAPTION_MIN_OVERLAP:
                continue
            if 0 <= y0 - line.y1 <= CAPTION_MAX_GAP:
                return True
        return False

    def homeless(line: TextLine) -> bool:
        return captions(line) or id(line) in adrift

    body = [l for l in lines if l.aside or not homeless(l)]
    caption = [l for l in lines if not l.aside and homeless(l)]
    if not caption:
        return lines
    return body + [replace(line, aside=True, aside_kind="caption")
                    for line in caption]


def _defer_footnotes(lines: list[TextLine], columns: list[Column]) -> list[TextLine]:
    """Carry a page's foot-notes to the end of it, as a caption or a box is.

    A note at the foot of a page is not the next thing to read; it is an aside
    the eye drops to and returns from. Read in place it lands between the last
    sentence of the page and its own second half on the page after —

        "…because they have both a logical and a"
        10 On the epistemological problems posed by Spinoza…
        11 Melamed (2012a, p. 382 n69) has noted the equivoc…
        12 In Ethics, IV, definition IV, the term possibile…
        13 The beginning of the proof uses "possunt" in the…
        "causal connotation. It is this fundamental amb…"

    — and `extract_book` already knows how to hold that paragraph OPEN across an
    aside, which is the whole reason to mark them rather than merely move them.
    Measured over three journal articles: 11 sentences arrive in two halves this
    way, 3 in one and 8 in another.

    **What a note is, read off the page itself.** It is set smaller than the
    page's own type and it is the LAST thing in its column — apparatus never has
    prose under it. The page's median rather than the book's, for
    `_defer_boxed_inserts`' reason: this runs before `measure_typography`, so
    the book's body size is not known yet.

    Offered only when the caller says the document is a paper. A book's small
    type at the foot of a column is as often a running foot or a caption, and
    moving those has not been measured.
    """
    if not lines:
        return lines
    sizes = [l.size for l in lines if l.size > 0]
    if not sizes:
        return lines
    type_size = statistics.median(sizes)
    claimed: set[int] = set()
    for column in columns or [Column(x0=min(l.x0 for l in lines),
                                     x1=max(l.x1 for l in lines))]:
        own = sorted((l for l in lines if column.holds(l)), key=lambda l: l.y1)
        run: list[TextLine] = []
        # A letterless line is not judged where it is met. It cannot be: walking
        # up from the foot, the page number and the last line of a note are both
        # reached before any note has been seen, so there is nothing yet to
        # compare either of them against. Held here until a note turns up, and
        # then decided on the note's own size.
        pending: list[TextLine] = []
        for line in own:                       # bottom of the column upwards
            # A folio sits BELOW the notes and is set in the body's own size, so
            # walking up from the bottom hit it first and found nothing at all —
            # one journal's 23 notes stayed in the flow because a page number
            # stood under them. (`find_furniture` deals with it later, and
            # cannot help here: it has not run yet.)
            if not any(c.isalpha() for c in line.text):
                pending.append(line)
                continue
            # The journal's own apparatus is apparatus whatever it is set in, and
            # asking about the size first meant the walk never reached the notes
            # at all. One paper prints its contact block at the foot of page one
            # and its DOI on the line UNDER that, in the body's own 11pt: the
            # walk met the DOI, could not call an 11pt line a note, and stopped
            # one line short of two 9pt ones that plainly were. All three then
            # stood in the flow between the last sentence of page one and its
            # own second half on page two — "…involves adversely affecting her /
            # Contact: … / https://doi.org/… / well-being, or (in other words)".
            # This moves the line to the foot of its page; nothing here deletes,
            # so the cost of being wrong is a line read out of place, not gone.
            if is_apparatus_text(line.text):
                run.extend(held for held in pending
                           if held.size
                           and abs(held.size - line.size) <= NOTE_SIZE_TOLERANCE)
                pending = []
                run.append(line)
                continue
            if line.size and line.size < type_size * FOOTNOTE_MAX_SIZE_SHARE:
                # Stepping over a letterless line ENTIRELY was the D-452 rule,
                # and it left "229-243." — the last line of a note, a page range
                # and nothing else — standing in the body between the page's
                # last sentence and its own second half on the page after.
                # Exactly the split this function exists to prevent, produced by
                # the rule that prevents it. A letterless line set in the note's
                # own size is part of the note; the folio is not, because 11.04
                # is not 9.96.
                run.extend(held for held in pending
                           if held.size
                           and abs(held.size - line.size) <= NOTE_SIZE_TOLERANCE)
                pending = []
                run.append(line)
                continue
            break
        # Apparatus with nothing above it is not apparatus — it is the page.
        if run and len(run) < len(own):
            claimed.update(id(l) for l in run)
    body = [l for l in lines if id(l) not in claimed]
    notes = [l for l in lines if id(l) in claimed]
    if not notes or len(body) < len(lines) * 0.4:
        return lines
    return body + [replace(line, aside=True, aside_kind="note")
                    for line in notes]


def _defer_boxed_inserts(lines: list[TextLine],
                         rules: list[tuple[float, float, float]],
                         columns: list[Column]) -> list[TextLine]:
    """Move inserts to the end of the page instead of mid-article.

    An insert is not the next thing to read; it is an aside the eye skips and
    returns to. Left in the column's flow it lands between two halves of one
    sentence — the article ran "…the northern orchards ripen early, Halden is",
    then seven lines of a contents box, then "offering a different example…".

    Two kinds are found, and the second only because the first left nine cut
    sentences behind in one issue. A RULED insert is fenced off by the rules
    `find_ruled_boxes` reads. An UNRULED chart is fenced off by nothing at all,
    and is recognised by its type instead — see `_unruled_chart_seeds`. Both
    hand their seed to the same `_grow_aside`, which is what reaches the
    chart's heading: that is set at the body size and no test here would find it.

    Deferring rather than DROPPING is deliberate. The box is real text somebody
    wrote, and deleting it silently is the one error in this module that cannot
    be seen in the output. At the end of the page it is still there, still
    translated, and no longer cutting a sentence in half.
    """
    boxes = find_ruled_boxes(rules, columns) if rules else []
    # The rules bound the entries; the box's heading sits just above the first,
    # which is what the margin reaches for. But the margin reaches for it
    # BLINDLY, and a body line ending one line above a box falls inside it —
    # "…Institute for Rope-making, Da-" kept its place while "vis, keeper of a
    # museum of kites and" was carried to the foot of the page, breaking a word
    # in half. It missed by less than a point: the box topped out at y=71.7, the
    # margin lifted that to 89.7, and the line's centre was 88.8.
    #
    # Width separates the two, and cleanly. Of the 25 lines the margin alone
    # captured across one magazine issue, 20 ran 3-88% of the column measure —
    # chart labels, axis titles, the box's own heading — and 5 ran 92-99%, which
    # is what a line of set prose does. Nothing landed in between. So inside the
    # margin band a line must also be short; inside the rules themselves it need
    # not be, because everything fenced off there is the aside by definition.
    margin = _BOX_HEADING_MARGIN
    # The page's own median, for the same reason `_readable` uses one: the
    # book's body size is not known until every page has been read.
    type_size = statistics.median([l.size for l in lines if l.size > 0] or [0.0])

    def inside(line: TextLine) -> bool:
        middle = (line.x0 + line.x1) / 2
        centre = (line.y0 + line.y1) / 2
        for x0, x1, y0, y1 in boxes:
            if not (x0 - 2 <= middle <= x1 + 2):
                continue
            if y0 <= centre <= y1:
                return True
            if y0 - margin <= centre <= y1 + margin:
                return (line.x1 - line.x0) < (x1 - x0) * BOX_MARGIN_MAX_FILL or \
                    (bool(type_size) and line.size < type_size * BOX_MARGIN_SMALL_TYPE)
        return False

    claimed = {id(l) for l in lines if inside(l)}
    claimed |= _unruled_chart_seeds(lines, type_size)
    if not claimed:
        return lines
    _grow_aside(lines, claimed, columns, type_size)
    body = [l for l in lines if id(l) not in claimed]
    aside = [l for l in lines if id(l) in claimed]
    if not aside or len(body) < len(lines) * 0.4:
        # If most of the page is "inside a box", the rules were a table or a
        # chart frame and this reading is wrong. Leave the page alone.
        return lines
    # Marked, not just moved. Moving alone left the seam silent, and the block
    # builder read the box's heading as the next words of the paragraph the box
    # had interrupted — "…the third-longest pollen inci- ⏩ → ALSO IN THIS
    # SECTION" — on 12 pages of one issue.
    return body + [replace(line, aside=True, aside_kind="insert")
                    for line in aside]


def _unruled_chart_seeds(lines: list[TextLine], type_size: float) -> set[int]:
    """Lines that can only belong to a chart drawn without a grid.

    `_defer_boxed_inserts` finds an insert by the rules that fence it off, and a
    chart whose plot has no gridlines offers none. It still interrupts the
    paragraph it is dropped into — nine of one issue's seventeen cut sentences
    were that one shape, an unruled chart between a paragraph's two halves:
    "…Most consequentially, the | Cause and effect | committee has dropped
    money for next-season clay ovens."

    What is left to recognise it by is its TYPE. A chart's unit line, key, axis
    labels and source note are all set under the body — 7.5 and 7.0pt against a
    9pt body on the page above. That alone is not enough: a running head naming
    the chapter changes every few pages, never recurs its way into the furniture
    list, and is also small. It comes ALONE, though, and a chart never does, so
    a seed needs `_CHART_SEED_MIN_RUN` companions within `_CHART_SEED_SPAN`.

    Only the seed is decided here. `_grow_aside` takes it outward from there and
    reaches the chart's own heading, which is set at the body size and would
    never be recognised by this test.
    """
    if not type_size:
        return set()
    small = [l for l in lines if l.size and l.size < type_size * BOX_MARGIN_SMALL_TYPE]
    # A small line with NO LETTERS in it is a tick label, an axis year, a panel
    # number. It is not text — it can neither continue a sentence nor begin one
    # — so unlike a heading it needs no company to prove what it is. Of the
    # magazine's 128, all but ONE are already claimed with their own chart; the
    # 128th was a '2' standing 46pt above its chart, in a different column from
    # anything claimed, and it cut a sentence in two: "…in the harvest's first | 2 |
    # dozen of baskets than the spring before." Across eight books the same test
    # finds 13 lines in total, so it costs ordinary prose nothing.
    seeds = {id(l) for l in small if not any(c.isalpha() for c in l.text)}
    if len(small) < _CHART_SEED_MIN_RUN:
        return seeds
    middles = [(l.y0 + l.y1) / 2 for l in small]
    for line, middle in zip(small, middles):
        if sum(1 for other in middles
               if abs(other - middle) <= _CHART_SEED_SPAN) >= _CHART_SEED_MIN_RUN:
            seeds.add(id(line))
    return seeds


def _grow_aside(lines: list[TextLine], claimed: set[int], columns: list[Column],
                type_size: float) -> None:
    """Extend a deferred region to the rest of the chart, in place.

    The rules bound the PLOT, not the chart. A chart's heading, its standfirst
    and its unit line stand above the topmost gridline, and its key and axis
    labels stand between them — 72pt of chart above 34pt of margin, on one page.
    The margin cannot simply be widened to reach them: it is measured from the
    rules, so widening it reaches the same distance into the article on every
    page that has a box at all.

    Measured from the deferred text instead, the distance is small at every
    step: the heading sits 4.8pt above the standfirst, the standfirst 1.3pt
    above the unit line. So the region grows outward one line at a time and each
    step is asked the same question the margin asks — is this line short, or set
    smaller than the page's own type? — which is what stops it. A line of set
    prose is neither, so growth halts at the first one, and on a justified page
    that is the very next line.

    …and each step is asked where it STANDS as well. `short` is measured against
    the column's widest line, which is the right question everywhere except the
    one place this runs: a chart drawn across the gutter narrows the columns
    beside it, so every wrapped line of prose is short too and the test cannot
    tell the chart's heading from the article flowing past it. Three lines of
    one article were carried to the foot of the page that way. A heading stands
    OVER its own chart, so the region's x-span settles it — the three lines
    overlapped it by nothing at all. See docs/PDF_CHART_WRAP_INVESTIGATION.md §4.

    A column can hold TWO unrelated deferred regions at once — a dateline near
    its top and a chart near its foot, say — and a bounding box keyed on the
    column alone reads them as one. That inflates `high` with the dateline's
    own y-position, so the chart's real heading below it can never clear
    `line.y0 >= high` and is never claimed: it stays ordinary prose exactly
    where it stands, welding itself into whatever sentence resumes there —
    "In a country of beekeepers, this has" / "Come home, old friend" (the chart's
    own heading) / "brought about a quiet surprise…". So the region is kept
    per contiguous RUN within a column, not per column: two claimed lines only
    share a region when they are within `_ASIDE_GROW_GAP` of each other, the
    same reach growth itself uses. See docs/MAGAZINE_ARTICLE_BOUNDARY_INVESTIGATION.md §3.
    """
    if not claimed:
        return

    def small(line: TextLine) -> bool:
        return bool(type_size) and line.size < type_size * BOX_MARGIN_SMALL_TYPE

    def column_of(line: TextLine) -> int:
        return next((i for i, c in enumerate(columns) if c.holds(line)), -1)

    while True:
        # One list of [low, high, topped] runs per column, rather than one box —
        # built in y0 order so a run only extends to a claimed line that is
        # actually within reach of it; a claimed line further off starts its
        # own run instead of stretching this one to meet it.
        regions: dict[int, list[list[float]]] = {}
        for line in sorted((l for l in lines if id(l) in claimed), key=lambda l: l.y0):
            column = column_of(line)
            bucket = regions.setdefault(column, [])
            for region in bucket:
                low, high, topped = region
                if max(line.y0 - high, low - line.y1) <= _ASIDE_GROW_GAP:
                    region[0] = min(low, line.y0)
                    if line.y1 >= region[1]:
                        region[2] = small(line)
                    region[1] = max(region[1], line.y1)
                    break
            else:
                bucket.append([line.y0, line.y1, small(line)])
        grown = False
        for line in lines:
            if id(line) in claimed:
                continue
            column = column_of(line)
            # Edge to edge, not centre to edge: the step between two lines is
            # the white space between them, and a chart's own step cleared a
            # centre-measured 18pt window by three quarters of a point. Both
            # distances go negative where the line overlaps the region, which is
            # a step of nothing at all. Nearest run in the column, since a run
            # more than the same gap away is — by construction — a different,
            # unrelated deferred region.
            region = min(
                (r for r in regions.get(column, [])
                 if max(line.y0 - r[1], r[0] - line.y1) <= _ASIDE_GROW_GAP),
                key=lambda r: max(line.y0 - r[1], r[0] - line.y1), default=None)
            if region is None:
                continue
            low, high, topped = region
            width = max((l.x1 - l.x0 for l in lines if columns[column].holds(l)),
                        default=0.0) if column >= 0 else 0.0
            short = bool(width) and (line.x1 - line.x0) < width * BOX_MARGIN_MAX_FILL
            # Small type is chart furniture wherever it sits. Type at the body
            # size is only the chart's HEADING, which sits above its standfirst
            # — so it is taken only upward, and only off a line of small type.
            # Taken in every direction it swallowed the short last line of the
            # paragraph beside the chart, which is a worse error than the one
            # this is fixing: the heading merely interrupts a sentence, while a
            # deferred paragraph tail is carried away from it.
            # …and it must not be as wide as the prose the chart is standing
            # IN. `short` is measured against the column, and a chart drawn
            # across the gutter narrows the column beside it, so every wrapped
            # line is short too — three lines of one article were carried off
            # that way. A chart's heading is set to the CHART's measure and the
            # wrap to the article's, and the wrap is the wider of the two, so
            # the widest line standing beside the region settles it. Where
            # nothing stands beside the region there is nothing to confuse the
            # heading with, and the test is silent.
            beside = max((l.x1 - l.x0 for l in lines
                          if l is not line and id(l) not in claimed
                          and columns[column].holds(l)
                          and l.y1 >= low and l.y0 <= high),
                         default=0.0) if column >= 0 else 0.0
            wraps = bool(beside) and \
                (line.x1 - line.x0) >= beside * ASIDE_WRAP_FILL
            heading = short and not wraps and line.y0 >= high and topped
            if small(line) or heading:
                claimed.add(id(line))
                grown = True
        if not grown:
            return


def _align_columns(lines: list[TextLine], columns: list[Column]) -> list[TextLine]:
    """Slide every column left onto the first one's coordinates.

    Indents and the measure are horizontal facts, and on a columnar page they
    are facts about the COLUMN, not the page. Left alone, the second and third
    columns start hundreds of points right of the page's body margin, so their
    every first line reads as indented — which opened a spurious paragraph at
    each column break, cutting a sentence in half ("…con-" | "cerns about a haze
    episode…").

    Sliding the columns onto a shared origin lets every rule downstream keep
    working in one coordinate system, without any of them learning about
    columns. Reading order is already settled by this point, so moving the
    coordinates cannot disturb it.
    """
    if len(columns) < 2:
        return lines
    # Onto the column's own MARGIN, not onto the boundary the gutter search
    # drew. That boundary is a bucket edge, good to `_COVERAGE_STEP`, and two
    # points of slop is enough to leave the second column's body sitting two
    # points right of the first's — which is a very small indent, and the indent
    # rule is looking for exactly that. The margin is the x that the column's
    # lines most commonly start at; in a set column that is exact.
    def margin(column: Column) -> float:
        owned = Counter(round(l.x0, 1) for l in lines if column.holds(l))
        return owned.most_common(1)[0][0] if owned else column.x0

    margins = {id(c): margin(c) for c in columns}
    origin = margins[id(columns[0])]
    shifts = {id(c): origin - margins[id(c)] for c in columns}
    out: list[TextLine] = []
    for line in lines:
        column = next((c for c in columns if c.holds(line)), None)
        shift = shifts.get(id(column)) if column else None
        if not shift:
            out.append(line)
            continue
        out.append(replace(line, x0=line.x0 + shift, x1=line.x1 + shift))
    return out


# ── Learning the book's conventions ─────────────────────────────────────────

def _leading_gap(above: TextLine, below: TextLine) -> float:
    """White space between two lines, measured between their bounding boxes.

    Measuring between their BANDS instead — baseline-anchored and one type size
    tall, as `TextLine.band` is — is the more principled reading, and it was
    tried for a real fault: a line whose box carries no descender stands further
    from the one below it than its neighbours do, and in a magazine set on a 1pt
    lead two such lines read 1.8 and 2.0pt apart against a `para_gap` of 1.6 and
    cut a sentence in three. It measured WORSE on the issue as a whole — 12
    sentences cut in two became 17, and the paragraph count rose from 813 to
    818 — so the box stays. The band is right about the two lines and wrong
    about more of them: a book's leading is set between lines as SET, ornaments
    and all, which is what the box measures.
    """
    return above.y0 - below.y1


def _dominant_gap(gaps: list[float]) -> float:
    """The book's normal line leading — the most common gap, not the median.

    Leading is the most regular measurement on a page, so its mode is sharp. The
    median is not robust here: it is pulled by the large gaps around running
    heads, folios and paragraph breaks, and on a sparse page those can be half of
    all the gaps there are. An over-estimated leading then widens the furniture
    band until a running head no longer looks separated from the body.

    Rounded to a half point, which is finer than any real leading difference and
    coarser than the jitter from descenders and accents.
    """
    if not gaps:
        return 0.0
    buckets = Counter(round(gap * 2) / 2 for gap in gaps)
    value, count = buckets.most_common(1)[0]
    # A mode of one is not a mode. Fall back rather than trust an accident.
    return float(value) if count > 1 else float(statistics.median(gaps))


def measure_typography(pages: list[list[TextLine]]) -> Typography:
    """Read the book's paragraph conventions off the book.

    Every threshold this returns is derived, not assumed, because the survey
    found no constant that holds: indents run 1–30 pt, leading 0.16–7.05 pt,
    and roughly a fifth of books are ragged-right, where the right margin says
    nothing at all.
    """
    flat = [line for page in pages for line in page]
    if len(flat) < 20:
        return Typography(0.0, 0.0, False, None, 0.0, None, 0.0, ())

    # Body margin: the left edge most lines start at.
    left_counts = Counter(round(line.x0) for line in flat)
    body_left = float(left_counts.most_common(1)[0][0])

    # Indent: the commonest STEP in from a line's own page margin, a sensible
    # distance to the right. A distance rather than an absolute x, because a
    # book is not always printed on one frame — see `page_margin`. Read as an
    # absolute, a journal that alternates its margins verso and recto reports
    # its OTHER hand's margin as the indent (60.0 against a `body_left` of 51.0,
    # where the real indent is 17), which both loses every real indent and opens
    # a paragraph in mid-sentence at the head of every second page.
    margins = page_frames(pages)
    steps = Counter(round(line.x0 - margins.get(line.page, body_left))
                    for line in flat)
    candidates = {
        step: n for step, n in steps.items()
        if INDENT_MIN_DELTA <= step <= INDENT_MAX_DELTA
    }
    indent_x: float | None = None
    if candidates:
        best = max(candidates, key=lambda k: candidates[k])
        if candidates[best] / len(flat) >= INDENT_MIN_SHARE:
            # Stored where it has always been stored — as the x a first line
            # reaches on a page set at the book's own margin. `indent_delta` is
            # the distance, and is what a page with another margin is asked.
            indent_x = body_left + float(best)

    # Measure: where the longest lines end. A high percentile rather than the
    # maximum, so one over-long line does not define the margin.
    ends = sorted(line.x1 for line in flat)
    right_edge = ends[int(len(ends) * 0.95)]
    at_measure = sum(1 for x in ends if x >= right_edge - JUSTIFIED_TOLERANCE)
    justified = (at_measure / len(ends)) >= JUSTIFIED_MIN_SHARE

    # Leading, and whether the book separates paragraphs with extra space.
    gaps: list[float] = []
    for page in pages:
        for above, below in zip(page, page[1:]):
            gap = _leading_gap(above, below)
            if 0.0 <= gap < 60.0:
                gaps.append(gap)
    leading = _dominant_gap(gaps)
    para_gap: float | None = None
    if gaps and leading > 0:
        threshold = max(leading * PARA_GAP_FACTOR,
                        leading + PARA_GAP_MIN_HEADROOM)
        share = sum(1 for g in gaps if g > threshold) / len(gaps)
        # A gap rule is only information if clearing it is the exception.
        if 0.0 < share <= PARA_GAP_MAX_SHARE:
            para_gap = threshold

    sizes = Counter(round(line.size, 1) for line in flat if line.size)
    body_size = float(sizes.most_common(1)[0][0]) if sizes else 0.0
    # The commonest face among the lines set at the body SIZE. Taking the
    # commonest face overall lets a book whose notes outnumber its prose name
    # the wrong one, and the body size is already known by here.
    faces = Counter(line.font for line in flat
                    if line.font and abs(line.size - body_size) < 0.6)
    body_font = faces.most_common(1)[0][0] if faces else ""

    signals: list[str] = []
    if indent_x is not None:
        signals.append("indent")
    if para_gap is not None:
        signals.append("gap")
    if justified:
        signals.append("measure")

    return Typography(
        body_left=body_left, right_edge=right_edge, justified=justified,
        indent_x=indent_x, leading=leading, para_gap=para_gap,
        body_font=body_font,
        body_size=body_size, signals=tuple(signals),
    )


# ── Furniture ───────────────────────────────────────────────────────────────

def _normalise_furniture(text: str) -> str:
    """Digits become ``#`` so a folio is one recurring line, not one per page."""
    return _WS_RE.sub(" ", _DIGITS_RE.sub("#", text)).strip().lower()


def _margin_rows(page: list[TextLine], typo: Typography) -> list[list[TextLine]]:
    """The margin lines of a page, grouped into the objects they belong to.

    Whether a piece is furniture cannot be decided piece by piece, so this is
    the grouping `_strip_furniture` strikes by, while `find_furniture` counts by
    the line. Both read the same bands.

    A magazine sets its head as ``[The Weekly Review August 15th 2026][Leaders 7]``.
    The first half is on every page and so recurs its way into the furniture
    list; the second half changes with the section — ``Leaders 7``,
    ``76 Culture``, ``Britain 45`` — and each variant appears on a handful of
    pages, far under any recurrence threshold. Struck individually, the title
    goes and the section stays, and the leftover is then joined onto the running
    paragraph beneath it: "…Democracies should engage with it anyway 8 Leaders".
    """
    return _margin_bands(page, typo)


def _margin_lines(page: list[TextLine], typo: Typography) -> list[TextLine]:
    """The lines that stand OUTSIDE this page's text block."""
    return [line for band in _margin_bands(page, typo) for line in band]


def _margin_bands(page: list[TextLine], typo: Typography) -> list[list[TextLine]]:
    """The head and foot bands of a page: what is set outside its text block.

    Geometric, not positional, and the distinction matters twice over.

    First, picking "the first and last two lines" deletes body text from any
    short page, and this function decides what gets thrown away.

    Second — and this is why the sort below exists — the page arrives in READING
    order, which on a columnar page is not top-to-bottom: the last line of the
    list is the foot of the last column, and the folio underneath it is somewhere
    in the middle. Reading the list positionally therefore stopped finding
    folios the moment column detection landed, and the magazine's page numbers
    started appearing as blocks of their own.

    A running head and a folio are set clear of the text block by a gap larger
    than the leading; that gap is what identifies them, and a page whose lines
    run evenly from top to bottom has no furniture on it at all.

    A BAND, not a baseline, and that distinction is what one page of the
    magazine cost. The head is normally one line with its pieces side by side —
    ``[The Weekly Review August 15th 2026][48 Britain]`` — and taking the anchor's
    baseline takes all of it. On that page the two pieces are set ten points
    apart, one above the other. The baseline test then took the upper piece and
    left the lower among the body lines, where it stood 1.98pt clear of the text
    against a band of 2.00, was never offered to the furniture list, and joined
    the paragraph running over from the page before — putting a section head in
    the middle of a sentence: "…had a significant 48 Britain | business career."
    So the band grows a baseline at a time until it stands clear of what is left,
    up to `MARGIN_BAND_MAX_ROWS`.

    Growing only ever nominates CANDIDATES. Nothing is removed unless
    `find_furniture` also finds the same normalised text on half the book's
    pages, and prose does not recur that way — which is what makes it safe for
    the band to reach one baseline further than it needs to on some page.
    """
    if len(page) < 3:
        return []
    ordered = sorted(page, key=lambda l: -l.y1)
    band = max(typo.leading * 2.0, 1.0) if typo.leading else None
    if band is None:
        return []

    def grow(start: int, step: int) -> list[TextLine]:
        """Baselines from ``start``, until the band stands clear of the rest.

        A running head is often SEVERAL pieces — a folio, the publication's
        name and the section, all set on one line. Taking a single line finds
        one of them and leaves the others to be translated as body text, which
        is how a magazine's page numbers survived into the prose.
        """
        taken: list[TextLine] = []
        index = start
        for _ in range(MARGIN_BAND_MAX_ROWS):
            if not 0 <= index < len(ordered):
                break
            anchor = ordered[index]
            height = max(anchor.y1 - anchor.y0, 1.0)
            taken.append(anchor)
            index += step
            while 0 <= index < len(ordered) and \
                    abs(ordered[index].y1 - anchor.y1) < height * 0.5:
                taken.append(ordered[index])
                index += step
            # Identity, not equality: TextLine is a frozen dataclass, so two
            # lines with the same text and geometry compare equal, and a value
            # test would count a body line as already taken.
            held = {id(l) for l in taken}
            rest = [l for l in ordered if id(l) not in held]
            if not rest:
                return []
            gap = (min(t.y0 for t in taken) - max(r.y1 for r in rest) if step > 0
                   else min(r.y0 for r in rest) - max(t.y1 for t in taken))
            if gap > band:
                return taken
        return []

    head = grow(0, 1)
    foot = grow(len(ordered) - 1, -1)
    # On a page short enough for the two to meet there is no text block left for
    # them to be outside of, and the foot would strike lines the head has
    # already claimed.
    if head and foot and {id(l) for l in head} & {id(l) for l in foot}:
        foot = []
    return [b for b in (head, foot) if b]


def find_furniture(pages: list[list[TextLine]], typo: Typography,
                   stamps: set[str] | None = None) -> set[str]:
    """Normalised lines that recur across pages: running heads, folios, stamps.

    Same mechanism as ``app/pdf_classify._content_profile`` — the classifier
    already had to find these to tell a watermark from a book, and step 2 has to
    remove them, so it is the same question asked over the whole book rather
    than a sample.

    Only lines standing clear of the text block are eligible. A sentence that
    genuinely repeats inside the block ("He said nothing.") is the author's, and
    dropping it would silently delete text the reader is paying to have
    translated — the one error here that cannot be seen in the output.

    **Half the book's pages is the wrong bar for a head that alternates**, and
    a printer's convention makes that the common case rather than the exception:
    the verso carries the author and the recto the title, so each of the two
    strings can only ever reach about half — and which of them clears a bar set
    at exactly half is decided by rounding. Measured on the paper that prompted
    this: 28 pages, the verso head on 14 and the recto head on 13, threshold 14.
    The verso head went and the recto head stayed, on 13 pages, six times landing
    inside a sentence that ran over the page turn ("…of the following kind, A
    Simple Analysis of Harm • 519").

    So a line that appears on ONE side of the opening only is counted against
    the pages of that side. A running head is set on every page, or on every
    verso, or on every recto — there is no fourth pattern — and prose cannot
    reach the bar by alternating, because prose is not in the margin band at all.
    """
    if len(pages) < 3:
        return set()
    seen_on: dict[str, set[int]] = {}
    # …and one line of the raw text behind each normalised key. The apparatus
    # patterns are written against what the page SAYS — "copyright 1943 by …" —
    # and `_normalise_furniture` has already turned the year into a "#".
    spelled: dict[str, str] = {}
    # Non-empty pages per side of the opening. Parity of the INDEX, which is what
    # "every other page" means; whether index 0 was printed on a recto is not
    # knowable and does not matter.
    sides: Counter[int] = Counter()
    for index, page in enumerate(pages):
        if not page:
            continue
        sides[index % 2] += 1
        for line in _margin_lines(page, typo):
            text = _normalise_furniture(line.text) if line.text else ""
            if text:
                seen_on.setdefault(text, set()).add(index)
                spelled.setdefault(text, line.text)
    threshold = max(int(sum(sides.values()) * 0.5), 2)
    furniture: set[str] = set()
    for text, appearances in seen_on.items():
        if len(appearances) >= threshold:
            furniture.add(text)
            continue
        parities = {index % 2 for index in appearances}
        if len(parities) == 1:
            side = parities.pop()
            if len(appearances) >= max(int(sides[side] * 0.5), 2):
                furniture.add(text)
                continue
        if len(appearances) >= FURNITURE_STAMP_MIN_PAGES \
                and _is_publisher_mark(spelled[text]):
            furniture.add(text)
            # Named separately for the receipt. This path DELETES text on
            # evidence far short of what the rest of this function demands, and
            # a deletion the reader cannot see has to be counted — the argument
            # `pdf_epub._is_folio` makes about page numbers.
            if stamps is not None:
                stamps.add(text)
    return furniture


# A line in the margin that says something no author's prose says. Deliberately
# WIDER than `is_apparatus_text`, which anchors its copyright test at the start
# of the line: a publisher's chapter stamp reads "Democracy. Jason Marlow,
# Oxford University Press. © Oxford University Press 2023." and puts the symbol
# in the middle. See `_is_publisher_mark` for why the widening is safe here and
# is not safe one stage later.
_COPYRIGHT_ANYWHERE_RE = re.compile(r"(©|\(c\)|\bcopyright\b)", re.I)
# How many pages a publisher's mark has to appear on before recurrence counts
# for anything. The corpus leaves the number in a gap rather than on a border:
# its real stamps run 4, 5, 11, 11 and 17 pages, the only two things at 2 pages
# are a two-volume set's copyright page printed once per volume, and NOTHING
# lands on 3. So the bar sits where no book is decided by it.
FURNITURE_STAMP_MIN_PAGES = 3


def _is_publisher_mark(text: str) -> bool:
    """Is this margin line the publisher speaking rather than the author?

    Two weak signals, and neither would do on its own — the same shape
    `_LICENCE_RE` and its corroboration already use. The line has to RECUR
    across pages (`FURNITURE_STAMP_MIN_PAGES`, far under the half-the-book bar
    `find_furniture` otherwise holds), and it has to say something prose does
    not say.

    **The widening is safe here and measurably unsafe one stage later**, which
    is the whole reason it lives in this function and not in
    `APPARATUS_PATTERNS`. Asked of a BLOCK, "carries © anywhere" claims 163
    extra blocks and 13,616 extra words across the corpus — including a
    136-word paragraph of prose in one book, a 733-word paragraph in another, a
    bibliography entry about the death of copyright and an index line reading
    "copyright 654–5, 657, 662, 664". Asked of a MARGIN line it cannot reach
    any of them: prose is not in the margin band, which is the argument this
    whole section rests on.

    Measured over the 57-book corpus at three pages: **3 books, 5 marks, 48
    page instances, and every one of them is the publisher's** — a per-chapter
    DOI, a per-chapter copyright line, an image credit repeated under 17
    figures, and two story-level acknowledgements in a collection.
    """
    return bool(is_apparatus_text(text) or _COPYRIGHT_ANYWHERE_RE.search(text))


def _drop_subvisible(pages: list[list[TextLine]], typo: Typography) -> list[list[TextLine]]:
    """Remove text set too small to be meant for a reader.

    A printer's control mark, a registration code, a colour-bar label. One
    magazine sets 'C002' in 1pt against a 9pt body, and because it sits at the
    top of a column it arrived glued to the front of the article's text. The
    threshold is far below any real footnote or caption, which run at 70-85% of
    the body size.
    """
    if not typo.body_size:
        return pages
    floor = typo.body_size * MIN_READABLE_SIZE_SHARE
    return [[line for line in page if not line.size or line.size >= floor]
            for page in pages]


# The longest an all-digit line may be and still be a page number. Mirrors
# `pdf_epub._FOLIO_MAX_CHARS`, which makes the same call one stage later.
FOLIO_MAX_CHARS = 4


# A number standing ON ITS OWN: not part of a longer number, a decimal, a DOI,
# an ISBN, a version string or a word. Both halves were bought with a corpus
# case. Without the ``.``, "9780197558812.003.0002" offers "003" and "0002" and
# a chapter opener is deleted for being page 2. Without the ``\w``, the marker
# on an epigraph's attribution — "—Rabindranath Tagore, Stray Birds22" — is a
# page number on whichever page is numbered 22, and that line is text a reader
# can see printed. A leading zero is NOT excluded: one book in the corpus prints
# its folios as "010", "011", "012".
_MARGIN_NUMBER_RE = re.compile(r"(?<![\w.])(\d{1,4})(?![\w.])")
# How much of the book one offset has to explain before it is believed to be the
# book's own page numbering. The corpus leaves a canyon rather than a border:
# of 51 readable PDFs the ones that print a folio in the margin land at
# 0.27-1.00 and the ones that do not land at 0.00-0.14, with nothing between.
# The threshold sits in the middle of that gap, so no book is decided by a
# rounding — and the books below it are left exactly as they are today.
FOLIO_SERIES_MIN_SHARE = 0.2
# …and how much of that series one TYPE SIZE has to account for before it is
# believed to be a size this book sets page numbers in. Recurrence again, and
# for the third time in this section it is what separates a rule from a
# coincidence: an epigraph's attribution carries the folio on ONE page, a part
# title on one, and the size a book actually numbers its pages in carries it on
# hundreds. See `folio_series` for the two books that fix the number.
FOLIO_SIZE_MIN_SHARE = 0.1
# A book's front matter is numbered in ROMAN, and it is short — Marlow's preface
# carries exactly two folios, "viii" and "ix". No share threshold can be built
# out of two pages, so this series is believed on different evidence: the pages
# must RUN — page p and page p+1 both printing the numeral for their own
# position — and the line must be set in a size the book already numbers pages
# in. See `folio_series`.
FOLIO_ROMAN_MIN_RUN = 2
# Canonical roman numerals only, in the same free-standing frame as the arabic
# ones. Canonical is what keeps it out of words: "civil", "vivid", "mild" and
# "dim" are all spelled from these letters and none of them parses, while "mix"
# does (1009) and is harmless — it would have to be the number of its own page.
_ROMAN_RE = re.compile(
    r"(?<![\w.])(m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3}))(?![\w.])",
    re.IGNORECASE)
_ROMAN_VALUES = {"m": 1000, "d": 500, "c": 100, "l": 50, "x": 10, "v": 5, "i": 1}


def _roman_value(text: str) -> int:
    """The number a canonical roman numeral spells."""
    total = 0
    previous = 0
    for char in reversed(text.lower()):
        value = _ROMAN_VALUES[char]
        total += -value if value < previous else value
        previous = max(previous, value)
    return total


@dataclass(frozen=True)
class Folios:
    """How this book numbers its pages, read off its own margins.

    ``offset`` is what to add to a PDF page number to get the number printed on
    it. A book normally has TWO sequences, not one — the front matter counts in
    roman from its own start and the body restarts at 1 in arabic — and both are
    the same object to a reader, so ``roman`` carries the second offset when the
    book has one. ``sizes`` are the type sizes the numbers are set in, measured
    rather than assumed and shared by both sequences. See `folio_series`.
    """

    offset: int
    sizes: tuple[float, ...] = ()
    roman: int | None = None

    def on(self, page: int) -> int:
        """The arabic folio printed on PDF page ``page``."""
        return page + self.offset

    def carried_by(self, line: TextLine, page: int) -> bool:
        """Does ``line`` print ``page``'s own folio rather than ordinary text?

        Size is asked as well as text, and the corpus supplied the case. One
        book opens its part one on the page whose own folio is 1 and sets the
        words "Part 1:" across the head band in 30pt against a 10pt body; read
        on digits alone the part title is deleted. `_drop_folios` makes the same
        call one stage later and for the same reason: a number set in type this
        book does not number pages in is a rank or a coincidence, not a place.

        The size test is what the ROMAN sequence leans on hardest. It is only a
        few pages long, so it cannot be believed on how much of the book it
        explains; what it has instead is that it is set in the type the arabic
        sequence has already proved the book numbers pages in.
        """
        if line.size and self.sizes \
                and not any(abs(line.size - size) <= _FOLIO_SIZE_TOLERANCE
                            for size in self.sizes):
            return False
        if page + self.offset in _line_numbers(line):
            return True
        return (self.roman is not None
                and page + self.roman in _line_romans(line))


# A typesetter's 12.96pt and 13pt are one size — the same slack this module
# already uses to decide whether two lines are set in the same type.
_FOLIO_SIZE_TOLERANCE = 0.6


def folio_series(pages: list[list[TextLine]], typo: Typography) -> "Folios | None":
    """How the book numbers its pages, or ``None`` if it does not visibly.

    `find_furniture` cannot see a running head that changes with the chapter,
    and that is not an edge case: the printer's convention is the verso carrying
    the book's title and the recto carrying the chapter's, so half of every
    running head in a book with eleven chapters is eleven strings, each on a
    tenth of the rectos. Measured on Marlow's *Rule by Many*, whose verso head
    ("4 DEMOCRACY") recurs its way onto the furniture list while the recto head
    does not: **140 running heads reached the prose**, every one of them welded
    into the sentence that ran over the page turn — "…hold two harvests. In
    the valleys where the Democracy 3" — and every one of them also ENDING
    that paragraph, so the reader gets the second half as a new one opening in
    lower case.

    What the two heads share is the thing that cannot change: the page number.
    So this asks the whole book one question — is there an offset ``k`` such
    that most pages set the number ``page + k`` outside their text block? — and
    a running head is then identified by carrying its own page's answer,
    whatever else is printed beside it.

    The evidence is overwhelming or absent, which is what makes a threshold
    safe here. On *Rule by Many* the winning offset explains **297 of 317 pages**
    and the runner-up explains **one**. A book with no folios in its margins has
    no second-best either: its numbers are a scatter of years and note markers
    that no single offset can line up twice.

    **The SIZE is read off the winning series too, and as a SET.** Three corpus
    books between them rule out every simpler answer:

      * a ceiling hung on ``typo.body_size`` is wrong, because the body size is
        the book's DOMINANT size and in an illustrated book that is its
        captions. One atlas measures 7.3 and prints its folios at 11.0; the
        ceiling threw away 157 of them.
      * a single median over the carrying lines is wrong, because a book can
        carry its page number in two places. One book prints an InDesign slug —
        "Metz260213OUK.indd 1 … 10/14/2013" — at 6pt on 263 pages beside its
        real running head at 10.5pt on 244. The median lands on the slug and
        the heads survive. (Both are furniture; the slug is not the mistake.)
      * so a size is accepted when it carries the folio OFTEN, on the same
        recurrence argument the rest of this section rests on. A part title
        does it once.
    """
    counts: Counter[int] = Counter()
    seen = 0
    for page in pages:
        if not page:
            continue
        seen += 1
        for number in _margin_numbers(page, typo):
            counts[number - page[0].page] += 1
    if not counts or not seen:
        return None
    offset, hits = counts.most_common(1)[0]
    if hits < seen * FOLIO_SERIES_MIN_SHARE:
        return None
    carried: Counter[float] = Counter()
    for page in pages:
        if not page:
            continue
        folio = page[0].page + offset
        for line in _margin_lines(page, typo):
            if line.size and folio in _line_numbers(line):
                carried[line.size] += 1
    floor = max(hits * FOLIO_SIZE_MIN_SHARE, 2)
    sizes = tuple(sorted(
        size for size in carried
        if sum(n for other, n in carried.items()
               if abs(other - size) <= _FOLIO_SIZE_TOLERANCE) >= floor))
    return Folios(offset=offset, sizes=sizes,
                  roman=_roman_offset(pages, typo, sizes))


def _roman_offset(pages: list[list[TextLine]], typo: Typography,
                  sizes: tuple[float, ...]) -> int | None:
    """The front matter's own sequence, counted in roman.

    Everything about the arabic fit is wrong for this one, because the front
    matter is SHORT. Marlow's preface carries exactly two folios — "viii
    Preface and Acknowledgments" and "Preface and Acknowledgments ix" — and a
    threshold on how much of the book an offset explains cannot be built out of
    two pages. Left unread they are the same fault the arabic rule was written
    for, in the same book: "…the garden is mostly **viii Preface and
    Acknowledgments**" with the rest of the sentence delivered as a new
    paragraph.

    So the evidence is different in kind rather than smaller in degree. Two
    pages must RUN — ``p`` and ``p + 1`` each printing the numeral for its own
    position — and the line must be set in a size the ARABIC sequence has
    already proved this book numbers pages in. A running head reading "Chapter
    IX" cannot reach that bar: a chapter covers many pages, so its numeral
    agrees with the page it stands on at most once and never twice in a row.
    """
    on_page: dict[int, set[int]] = {}
    for page in pages:
        if not page:
            continue
        for line in _margin_lines(page, typo):
            if sizes and line.size and not any(
                    abs(line.size - size) <= _FOLIO_SIZE_TOLERANCE
                    for size in sizes):
                continue
            for number in _line_romans(line):
                on_page.setdefault(number - page[0].page, set()).add(page[0].page)
    for offset, seen in sorted(on_page.items(), key=lambda kv: -len(kv[1])):
        run = 1
        best = 1
        for previous, current in zip(sorted(seen), sorted(seen)[1:]):
            run = run + 1 if current == previous + 1 else 1
            best = max(best, run)
        if best >= FOLIO_ROMAN_MIN_RUN:
            return offset
    return None


def _line_numbers(line: TextLine) -> set[int]:
    """Every free-standing number this line prints."""
    return {int(m.group(1)) for m in _MARGIN_NUMBER_RE.finditer(line.text)}


def _line_romans(line: TextLine) -> set[int]:
    """Every free-standing roman numeral this line prints, as numbers."""
    return {_roman_value(m.group(1))
            for m in _ROMAN_RE.finditer(line.text) if m.group(1)}


def _margin_numbers(page: list[TextLine], typo: Typography) -> set[int]:
    """Every free-standing number set outside this page's text block."""
    return {n for line in _margin_lines(page, typo) for n in _line_numbers(line)}


def _drop_folios(pages: list[list[TextLine]],
                 typo: Typography) -> tuple[list[list[TextLine]], int]:
    """Take the surviving page numbers out of the flow. Papers only.

    `pdf_epub._is_folio` already deletes these — one stage too late to matter.
    A folio is the LAST thing on its page, under the notes, so once the notes
    have been carried to the foot it stands between them and the paragraph they
    interrupted. `extract_book` holds that paragraph open across an aside (D-452)
    and hands it back when the body resumes — but the first body line it meets is
    the page number, which ends the block on its own, so the two halves are
    already in separate blocks before the next page is reached. The folio is then
    deleted downstream and the reader is left with a sentence cut in half and
    nothing between the pieces to explain it.

    Measured on `thesis.pdf`: paragraphs opening mid-sentence directly under
    a run of notes fall from **24 to 2**, and the document loses 71 blocks — the
    43 folios plus the 28 halves that rejoin. On `agatheos` 1 → 0. `jtph` keeps
    its 3, which are the case D-452 already named as beyond this: the note run
    itself ends the page. `bmc`, which has no folios in its flow, is unchanged.

    Size is read as well as shape, so a numbered section heading set large — "4"
    over a chapter — is not swallowed by a rule aimed at 11pt page numbers.

    A line the note deferral has claimed is exempt, whatever it says. A folio
    stands outside the text block and the notes stand inside it, so the two are
    never the same object — but a citation whose page number wraps onto a line
    of its own IS a line of nothing but digits, and deleting it takes the number
    out of somebody's reference: "Res Publica, vol. 18/no. 3, p," with the 243
    gone. It costs a second fault too, because the short line was also what told
    the paragraph builder that the note had ended, so the note BELOW it was then
    swallowed by the one above.
    """
    kept: list[list[TextLine]] = []
    dropped = 0
    ceiling = (typo.body_size or 0.0) + 0.6
    for page in pages:
        out = []
        for line in page:
            text = line.text.strip()
            if (line.aside_kind != "note" and text.isdigit()
                    and len(text) <= FOLIO_MAX_CHARS
                    and (not ceiling or line.size <= ceiling)):
                dropped += 1
                continue
            out.append(line)
        kept.append(out)
    return kept, dropped


def _strip_furniture(pages: list[list[TextLine]], furniture: set[str],
                     typo: Typography, folios: "Folios | None" = None,
                     stamps: "set[str] | None" = None,
                     dropped: "Counter[str] | None" = None) -> list[list[TextLine]]:
    """Take the running heads out of the pages.

    Two independent answers to "is this row furniture", struck by the same
    machinery because they name the same object. ``furniture`` is what RECURS —
    see `find_furniture`. ``folios`` is what a row says about ITSELF: a head
    that changes with every chapter never recurs, and the page number beside it
    is the only part that cannot change. See `folio_series`. Pass
    ``dropped`` to be told what was struck and on which evidence: "running_head"
    for a row the folio rule claimed ON ITS OWN, and "publisher_mark" for one
    `find_furniture` accepted on the stamp path (``stamps``). Both delete text
    on evidence the half-the-book rule would refuse, so both are counted; a
    receipt that lumped them in with the rest would be describing
    `find_furniture` under a second name.
    """
    if not furniture and folios is None:
        return pages
    out: list[list[TextLine]] = []
    for page in pages:
        # Identity, not equality: TextLine is a frozen dataclass, so two lines
        # with the same text and geometry compare equal, and a value test would
        # drop a body line that happens to match the running head.
        #
        # Struck by the ROW, not the line. A running head set in several pieces
        # is one object as far as the reader is concerned, and only one of its
        # pieces has to recur for the row to be identified — see `_margin_rows`
        # for the magazine head that was half-removed for want of this. The row
        # is safe to take whole because `_margin_lines` has already established
        # that it stands clear of the text block.
        #
        # …but a deferred NOTE dragged in by a ROW-MATE is never furniture,
        # however close it stands to the page number. The band grows a baseline
        # at a time until it stands clear of the text block, and on a paper whose
        # last note ends a leading above the folio it grows through the note and
        # takes it with the row. One paper lost notes 9, 14 and 16 whole that way
        # — text the reader can see printed on the page, gone from the book with
        # nothing to say so. Notes exist only under `defer_footnotes`, so this
        # reaches no book.
        #
        # Dragged in by a row-mate is the whole of that exemption, and reading it
        # as "a note is never furniture" cost a second paper 28 blocks. Its
        # running FOOT — the journal, the volume and the year, one line under the
        # text block — is claimed by the note deferral on every page, because it
        # is set small and it is the last thing in its column, which is what a
        # note is. Exempted whole, it recurred 27 times on the furniture list and
        # was struck 0 times, arriving in the book as 28 footnotes saying "Ergo •
        # vol. 9, no. 19 • 2022". A line whose OWN text is on that list is not a
        # note that stood too close to something: an author's note does not print
        # the same sentence on 27 pages.
        doomed: set[int] = set()
        number = page[0].page if page and folios is not None else None
        # The recurrence rule's OWN answer, without the two paths that reach
        # past it. Both receipts are measured against this: a stamp that shares
        # its row with a genuine running head was already being struck, and a
        # number that counts it has described `find_furniture` under a second
        # name. One book in the corpus is exactly that case, and reported nine
        # deletions it did not make until this line existed.
        recurring = furniture - stamps if stamps else furniture
        for row in _margin_rows(page, typo):
            recurs = {id(l) for l in row if l.text and _is_furniture(l.text, recurring)}
            stamped = {id(l) for l in row
                       if l.text and stamps and _is_furniture(l.text, stamps)}
            numbered = {id(l) for l in row
                        if l.text and number is not None
                        and folios.carried_by(l, number)}
            itself = recurs | stamped | numbered
            if not itself:
                continue
            if dropped is not None and not recurs:
                if numbered:
                    dropped["running_head"] += 1
                elif stamped:
                    dropped["publisher_mark"] += 1
            doomed.update(id(l) for l in row
                          if l.aside_kind != "note" or id(l) in itself)
        out.append([line for line in page if id(line) not in doomed])
    return out


def _is_furniture(text: str, furniture: set[str]) -> bool:
    """Whether a margin line is a known running head, folio or stamp.

    Containment, not equality, and that is the whole point. Whether the head's
    pieces reach here as one line or several is decided by column detection
    upstream: on a three-column page the publication's name and the section are
    claimed by different columns and stay apart, while elsewhere they are merged
    into ``'8 Leaders The Weekly Review August 15th 2026'``. Only the bare form
    recurs often enough to make the furniture list — the section half changes
    every few pages — so an equality test struck the head on some pages and left
    it on others, where it was then joined onto the prose beneath:
    "…Democracies should engage with it anyway 8 Leaders".

    `FURNITURE_MATCH_MIN_SHARE` is what stops containment from reaching into
    prose: the recurring string has to be most of the line.
    """
    normalised = _normalise_furniture(text)
    if not normalised:
        return False
    if normalised in furniture:
        return True
    return any(known in normalised
               and len(known) >= len(normalised) * FURNITURE_MATCH_MIN_SHARE
               for known in furniture)


# ── Paragraph assembly ──────────────────────────────────────────────────────

def _inset_measures(page: list[TextLine], typo: Typography,
                    previous: list[TextLine] | None = None,
                    following: list[TextLine] | None = None) -> tuple[float, ...]:
    """The measures this page sets a block to, besides the page's own.

    A right edge that four or more of the page's lines share to within
    `INSET_MEASURE_TOLERANCE`, and that stops short of the page's measure. See
    `INSET_MEASURE_MIN_LINES` for why those two numbers.

    Per page rather than per column: a second column's measure is the page's,
    and if the two genuinely differ they simply produce two entries, which is
    the right answer for both. What this must not do is reach across a page —
    an inset on one page says nothing about the next.
    """
    if not typo.right_edge:
        return ()
    ends = sorted(l.x1 for l in page
                  if l.x1 < typo.right_edge - JUSTIFIED_TOLERANCE)
    found: list[float] = []
    start = 0
    while start < len(ends):
        stop = start
        while stop < len(ends) and ends[stop] - ends[start] <= INSET_MEASURE_TOLERANCE:
            stop += 1
        if stop - start >= INSET_MEASURE_MIN_LINES:
            found.append(statistics.median(ends[start:stop]))
        start = stop
    # The two readings can find the SAME block: an abstract set in from both
    # sides is a right-edge cluster and, now that `inset_margin` sees past a
    # page that is mostly inset, an indented run as well. One measure, once.
    for measure in indented_block_measures(page, previous, following):
        if all(abs(measure - kept) > INSET_MEASURE_TOLERANCE for kept in found):
            found.append(measure)
    return tuple(found)


def ragged_sizes(pages: list[list[TextLine]],
                 body_size: float) -> frozenset[tuple[int, float]]:
    """Which ``(page, type size)`` this document leaves RAGGED.

    Justification is a property of the TYPE, not of the document. One journal
    sets its body justified to 292.9pt and its declarations and reference list
    at 7.5pt RAGGED, ending anywhere between 245 and 292 — and the book-wide
    answer ("justified") was applied to both, so most of the apparatus's lines
    "stopped short" of a measure they were never set to, and four of the paper's
    paragraphs were cut mid-sentence.

    **Per PAGE**, and that is measured twice over. Asked of a whole document,
    one size answers for objects that have nothing to do with each other — a
    book's block quotes are justified at 9pt and its back matter is ragged at
    9pt, and the merged answer is neither.

    **And offered only to a paper**, which is the third measurement and the
    reason this is not a default. On the 26-pair corpus it costs far more than
    it gives, in all three versions built: book-wide took 19/26 within ±25% to
    **15/26** and the median 0.96 to **0.88** (one book −849 blocks of 2,893);
    restricted to sizes below the body, **16/26**; per page, **16/26** again,
    because a reference-list page really is ragged and turning the measure rule
    off there merges one entry into the next. A paper's apparatus is a page or
    two at the end; a book's is a fifth of the volume.
    """
    out: set[tuple[int, float]] = set()
    for page in pages:
        if not page:
            continue
        by_size: dict[float, list[float]] = {}
        for line in page:
            if line.size and line.size < body_size - NOTE_SIZE_TOLERANCE:
                by_size.setdefault(round(line.size, 1), []).append(line.x1)
        for size, ends in by_size.items():
            if len(ends) < RAGGED_SIZE_MIN_LINES:
                continue
            ends.sort()
            edge = ends[int(len(ends) * 0.95)]
            at_measure = sum(1 for x in ends if x >= edge - JUSTIFIED_TOLERANCE)
            if at_measure / len(ends) < JUSTIFIED_MIN_SHARE:
                out.add((page[0].page, size))
    return frozenset(out)


def page_widths(pages: list[list[TextLine]]) -> dict[int, float]:
    """Each page's own measure: the width its lines MOST COMMONLY have.

    Not the widest line on the page — that is a headline spanning every column,
    and measuring against it made ordinary body lines look 30% full, so
    `_crosses_column` fired at every column break on such a page and cut words
    in half instead of repairing them.

    WIDTH, not where the line ends. `_align_columns` moves the second and later
    columns onto a shared origin and leaves the first where it was, so two
    columns of identical width end at different x — and measuring against the
    end made a caption in the first column look full.

    Counted with a POINT of slack, because rounding splits one width across two
    integers and a minority can then win on a page that holds both prose and a
    quotation. One paper's page 9 counts 456 eight times and 457 five times
    against a nine-line quotation's 343 — so 343 became the page's measure, the
    body line that ended the page read as overrunning it by a third, and the
    sentence that ran onto page 10 was cut in two.
    """
    out: dict[int, float] = {}
    for page in pages:
        if not page:
            continue
        widths = Counter(round(line.x1 - line.x0) for line in page)
        out[page[0].page] = float(max(
            widths,
            key=lambda width: (sum(n for other, n in widths.items()
                                   if abs(other - width) <= 1.0),
                               widths[width])))
    return out


def page_margin(page: list[TextLine]) -> float | None:
    """The left edge THIS page sets most of its lines at.

    A book is not always printed on ONE frame, and that is measured: of 30
    documents — the 26-pair corpus and the four papers — **five alternate their
    margin verso and recto**, by 6, 9, 9, 13 and 24 points. Read against the
    book's single `body_left`, every line on one of the two hands is off by that
    distance. The head of each such page then "steps in" from the page before
    and opens a paragraph in the middle of a sentence — 9 of one paper's 10
    remaining mid-sentence openings, every one of them at its odd pages' margin.

    ``None`` where the page holds too few lines to say, and the caller then
    falls back to the book's own margin.

    Deferred asides are ignored: a note carried to the foot of the page arrives
    still wearing the coordinates it had inside the article, and on a paper
    whose notes sit in their own column it is set to its own margin.

    A page that is mostly QUOTATION answers with the quotation's indent, and
    that is a real limit of this reading rather than a bug in it — Marlow's
    page 41 carries 20 lines of Federalist No. 51 set in at 70.5 against 11
    lines of prose at 60, and reports 70. Overriding it with the book's own
    margin was built and FELL on the 57-PDF corpus gate: on a book printed on
    two frames it forces a whole page into one indented run, and `_is_short` is
    then granted `JUSTIFIED_TOLERANCE` on every line of it. One book lost 1,493
    blocks of 3,620, with four separate paragraphs of its preface merged into a
    single 2,115-character block. The page that is mostly a quotation is
    answered at the SEAM instead — see `indented_runs`.
    """
    lines = [l for l in page if not l.aside]
    if len(lines) < INDENTED_BLOCK_MIN_LINES:
        return None
    return float(Counter(round(l.x0) for l in lines).most_common(1)[0][0])


def page_margins(pages: list[list[TextLine]]) -> dict[int, float]:
    """`page_margin` for every page that can answer, by page number."""
    out: dict[int, float] = {}
    for page in pages:
        if not page:
            continue
        margin = page_margin(page)
        if margin is not None:
            out[page[0].page] = margin
    return out


def _edge_of(counts: Counter, edge: int) -> int:
    """The commonest raw edge within a point of ``edge`` — a cluster's own value."""
    return max((x for x in counts if abs(x - edge) <= 1),
               key=lambda x: (counts[x], -x))


def inset_margin(page: list[TextLine]) -> float | None:
    """The margin a QUOTATION is measured against — `page_margin`, corrected twice.

    **Only the inset question asks this.** `page_margin` also feeds
    `page_frames`, which decides whether a whole book is printed on two frames,
    and both corrections below were measured harmful there: applied to every
    caller, each cost one scanned book 970 of its 3,599 paragraphs. Confined to
    `_raw_indented_runs` and `indented_runs` the same corrections moved no book
    by more than four blocks over the 34-pair corpus, changed no word, and found
    328 quotations the rule had missed. See
    docs/PDF_TYPOGRAPHY_INVESTIGATION.md §7.

    1. **Jitter.** `page_margin` counts `round(x0)`, so a margin wandering
       between 61.4 and 62.7 is split over three buckets and a quotation set
       cleanly at 74 can outnumber each of them. Counts within a point are
       pooled — and the pooled answer is taken only when it is a whole
       `INDENT_MIN_DELTA` step from the raw one. A one-point move on a scanned
       page pushes the lines beside the margin past `INSET_MEASURE_TOLERANCE`
       and invents runs.

    2. **A page that is mostly quotation.** The limit `page_margin` documents:
       it answers with the quotation's edge. Nothing is set left of a page's
       margin but an outdent, so the leftmost edge at least
       `INDENTED_BLOCK_MIN_LINES` lines share is the prose — when it is a whole
       step left, and when three guards hold, each found on a real page:
       lines at that edge run the page's full measure (not the left column of
       a two-column index); the lines at the commonest edge mostly stop short
       of it (not a page of notes set with hanging indents, whose turnovers are
       full); and those lines stand in at most `INSET_MAX_RUNS` unbroken runs
       (not an index, where entry and turnover alternate down the page).
    """
    raw = page_margin(page)
    if raw is None:
        return None
    lines = [l for l in page if not l.aside]
    counts = Counter(round(l.x0) for l in lines)

    def pooled(edge: int) -> int:
        return sum(n for x, n in counts.items() if abs(x - edge) <= 1)

    best = _edge_of(counts, max(counts, key=lambda e: (pooled(e), counts[e], -e)))
    mode = float(best) if abs(best - raw) >= INDENT_MIN_DELTA else raw

    left = next((e for e in sorted(counts) if pooled(e) >= INDENTED_BLOCK_MIN_LINES), None)
    if left is None:
        return mode
    left = _edge_of(counts, left)
    if left > mode - INDENT_MIN_DELTA:
        return mode
    ends = sorted(l.x1 for l in lines)
    right = ends[int(len(ends) * 0.95)]
    full_at_left = sum(1 for l in lines if abs(round(l.x0) - left) <= 1
                       and right - l.x1 <= JUSTIFIED_TOLERANCE)
    at_mode = [l for l in lines if abs(round(l.x0) - mode) <= 1]
    short = sum(1 for l in at_mode if right - l.x1 > INSET_MEASURE_TOLERANCE)
    runs, inside = 0, False
    for l in lines:
        here = abs(round(l.x0) - mode) <= 1
        runs += here and not inside
        inside = here
    if full_at_left >= 2 and short >= INSET_SHORT_SHARE * len(at_mode) \
            and runs <= INSET_MAX_RUNS:
        return float(left)
    return mode


def page_frames(pages: list[list[TextLine]]) -> dict[int, float]:
    """Which FRAME each page is printed on — **empty unless there are two**.

    A page's own margin is a noisier number than the book's, and the difference
    is not small: handing every page its own margin was built, and it FELL on
    the 26-pair corpus gate — 19/26 within ±25% became 18/26 and the median
    0.96 became 0.95, because a scanned book's left edge jitters by a point or
    two per page and the indent test then reaches past its own indent. One book
    lost 502 blocks of 2,575, another 1,036 of 4,800.

    What a book has is not a margin per page; it is one frame, or two. So the
    page margins are clustered, and a frame is a cluster holding at least
    `FRAME_MIN_SHARE` of the pages — which averages the jitter out exactly as
    the book-wide margin does, and separates the two hands of a sheet exactly as
    the page-wise reading did. Where only one cluster survives, this returns
    NOTHING and every caller falls back to `body_left`: a book printed on one
    frame is then read byte for byte as it was before this existed.

    `INDENT_MIN_DELTA` separates the clusters, because it is already the book's
    answer to what counts as a step in from the margin rather than jitter.
    """
    margins = page_margins(pages)
    if not margins:
        return {}
    tally = Counter(margins.values())
    frames: list[float] = []
    for edge, _n in tally.most_common():
        if any(abs(edge - kept) < INDENT_MIN_DELTA for kept in frames):
            continue
        share = sum(n for other, n in tally.items()
                    if abs(other - edge) < INDENT_MIN_DELTA) / len(margins)
        if share >= FRAME_MIN_SHARE:
            frames.append(edge)
    if len(frames) < 2:
        return {}
    return {page: min(frames, key=lambda frame: abs(frame - margin))
            for page, margin in margins.items()}


def _raw_indented_runs(page: list[TextLine],
                       margin: float | None = None) -> list[list[TextLine]]:
    """Every run of consecutive pulled-in lines on this page, however short.

    Read against the page's OWN margin rather than the book's — see
    `page_margin` — because one paper's book-wide `body_left` is off by 9pt on
    the pages that matter and would have called 454 of its lines indented.

    Deferred asides are skipped rather than ending a run: a note carried to the
    foot of the page arrives still wearing the coordinates it had inside the
    article, so it would otherwise cut a quotation in half from a page away.
    """
    lines = [l for l in page if not l.aside]
    margin = inset_margin(page) if margin is None else margin
    if margin is None:
        return []
    runs: list[list[TextLine]] = []
    run: list[TextLine] = []
    for line in [*lines, None]:
        pulled = line is not None and line.x0 > margin + INSET_MEASURE_TOLERANCE
        same = pulled and (not run
                           or abs(line.x0 - run[0].x0) <= INSET_MEASURE_TOLERANCE)
        if same:
            run.append(line)
            continue
        if run:
            runs.append(run)
        run = [line] if pulled else []
    return runs


def indented_runs(page: list[TextLine],
                  previous: list[TextLine] | None = None,
                  following: list[TextLine] | None = None) -> list[list[TextLine]]:
    """Runs of lines that are ALL pulled in from the page's margin.

    A paragraph indents its first line and returns to the margin; a quotation
    stays in for its whole length. Three lines are what make that distinction —
    see `INDENTED_BLOCK_MIN_LINES`.

    ``previous`` and ``following`` are the neighbouring pages, and they exist
    because **a page boundary cuts a run in half without ending it**. One
    paper's six-line quotation is set four lines at the foot of one page and two
    at the head of the next; the two-line half is under the minimum, offers no
    measure, and its first line — full to the quotation's measure and stopping
    130pt short of the page's — was therefore read as the end of a paragraph.
    The quotation arrived in two blocks, split between "…let's simply hand the
    cup to the" and "second one."

    The two halves are joined when the run that ends one page and the run that
    opens the next share a left edge. Position is not consulted beyond that: a
    run at the same indent on both sides of the seam is the same object set to
    the same measure whether or not prose stands between them, and the only two
    things a run is asked for — its length and its right edge — are the same
    answer either way.
    """
    runs = _raw_indented_runs(page)
    if not runs:
        return []
    # The NEIGHBOUR is read in this page's frame, not its own. A page that is
    # mostly quotation reports the quotation's indent as its margin, so nothing
    # on it is pulled in and it offers no run to join to — see `page_margin`.
    # Marlow sets the Federalist quotation eleven lines at the foot of page 41,
    # a page whose other eleven lines are prose, and two at the head of page 42;
    # asked in its own frame page 41 has no runs at all, and the two-line half
    # was left to be read against the page's measure rather than the
    # quotation's. Its first line stops 10 points short of one and full to the
    # other, so the word "itself.18" arrived as a paragraph of its own.
    #
    # This is the narrow half of a fix whose wide half FELL on the corpus: see
    # `page_margin` for the 1,493 blocks that cost. Here the borrowed frame
    # reaches nothing but the seam — the neighbour's runs are used only to
    # lengthen a run THIS page already has, at THIS page's own left edge.
    margin = inset_margin(page)
    if margin is None:
        return [run for run in runs if len(run) >= INDENTED_BLOCK_MIN_LINES]
    if previous:
        before = _raw_indented_runs(previous, margin)
        if before and abs(before[-1][0].x0 - runs[0][0].x0) <= INSET_MEASURE_TOLERANCE:
            runs[0] = [*before[-1], *runs[0]]
        else:
            joined = _seam_by_depth(page, previous, runs[0], margin, previous_side=True)
            if joined is not None:
                runs[0] = [*joined, *runs[0]]
    if following:
        after = _raw_indented_runs(following, margin)
        if after and abs(after[0][0].x0 - runs[-1][0].x0) <= INSET_MEASURE_TOLERANCE:
            runs[-1] = [*runs[-1], *after[0]]
        else:
            joined = _seam_by_depth(page, following, runs[-1], margin, previous_side=False)
            if joined is not None:
                runs[-1] = [*runs[-1], *joined]
    return [run for run in runs if len(run) >= INDENTED_BLOCK_MIN_LINES]


def _seam_by_depth(page: list[TextLine], neighbour: list[TextLine],
                   run: list[TextLine], margin: float,
                   *, previous_side: bool) -> list[TextLine] | None:
    """The neighbour's half of ``run``, matched by INDENT DEPTH, or None.

    The fallback for a book printed on two frames. One sets the same quotation
    74pt in on one page and 70.8 on the next, against margins of 62 and 58, so
    the edges differ by 3.2pt and the rule above refuses them; measured from
    each page's own margin the depths are 12.0 and 12.8. Because this reads the
    neighbour in its OWN frame, it also asks what the rule above deliberately
    does not — position: the neighbour's run must hold its page's last line (or
    first), and ``run`` must hold this page's first (or last).
    """
    own = inset_margin(neighbour)
    if own is None:
        return None
    theirs = _raw_indented_runs(neighbour, own)
    if not theirs:
        return None
    body = [l for l in neighbour if not l.aside]
    here = [l for l in page if not l.aside]
    if previous_side:
        half = theirs[-1]
        at_seam = half[-1] is body[-1] and run[0] is here[0]
    else:
        half = theirs[0]
        at_seam = half[0] is body[0] and run[-1] is here[-1]
    if not at_seam:
        return None
    if abs(half[0].x0 - run[0].x0) <= INSET_MEASURE_TOLERANCE:
        return None
    if abs((half[0].x0 - own) - (run[0].x0 - margin)) > INSET_MEASURE_TOLERANCE:
        return None
    return half


def per_line_runs(page: list[TextLine],
                  previous: list[TextLine] | None = None,
                  following: list[TextLine] | None = None) -> set[int]:
    """Ids of lines in an indented run that is set ONE ITEM PER LINE.

    `indented_runs` finds a block pulled in from the margin and
    `_starts_paragraph` then holds it together, because the ordinary such block
    is a quotation whose lines wrap and shredding it is the fault that rule
    exists to prevent. But some indented blocks are not prose at all: a list, a
    numbered series, an epigraph of one-clause lines. Held together they arrive
    as running prose with every item's full stop still in it — "Patient as
    somebody mending a fishing net. Quick as a swallow over open
    water. Heavy as a bell." — and the shape the typesetter set is
    gone while every word is still present, which reads as text missing.

    **The book's own published EPUB is what says this is wrong.** Against the
    26-pair corpus the reported book runs 1190 blocks to the real book's 1879,
    and the passage above is seven `<p>` elements there, one per clause.

    Two conditions, and the second is what keeps it off a quotation:

    1. EVERY line ends on sentence-terminal punctuation. A wrapped quotation's
       lines end where the measure ran out, which is mid-clause; for three or
       more consecutive lines to end on a full stop by accident is not a thing
       prose does.
    2. The run has NO measure — at most one line reaches its own right edge.
       This is `indented_block_measures`' rule read backwards and it is the
       same rule: two lines agreeing on an edge means the block was set to a
       measure and is full to it, which is wrapped prose that happens to end
       sentences. Nothing agreeing means the block is ragged, and a ragged
       block whose every line is a finished sentence is a list.

    Measured over 146 indented runs in five corpus books: it fires on 5. One
    book offers 99 runs and is untouched by all of them; the hits are the
    reported book's epigraph and its bullet list, and a numbered list of a
    reader's seven duties in a book of lectures. `_starts_paragraph`'s own
    docstring warns that a refinement consulting run LENGTH was measured worse —
    this consults neither length nor indent depth, but what the lines say.
    """
    out: set[int] = set()
    for run in indented_runs(page, previous, following):
        if not all(_TERMINAL_PUNCTUATION_RE.search(line.text) for line in run):
            continue
        edge = max(line.x1 for line in run)
        if sum(1 for line in run
               if edge - line.x1 <= INSET_MEASURE_TOLERANCE) > 1:
            continue
        out.update(id(line) for line in run)
    return out


#: A numbered item opens with its ordinal and a space: "1. Any two members…".
#: Bounded at three digits for `_is_folio_token`'s reason — so it cannot reach a
#: year or a page reference standing at the head of a line.
_ORDINAL_OPENS = re.compile(r"^(\d{1,3})\s*[.)]\s+\S")
#: How near the margin the ordinal has to stand to be the item's own.
_ORDINAL_MARGIN_SLACK = 2.0
#: …and how many items in a row make a LIST. Two consecutive numbers is the
#: whole evidence: one numeral at a margin is a sentence that opens on a figure.
_ORDINAL_MIN_ITEMS = 2


def numbered_item_continuations(pages: list[list[TextLine]], typo: Typography,
                                margins: dict[int, float] | None = None) -> set[int]:
    """Lines that continue a NUMBERED ITEM rather than opening a paragraph.

    A numbered list sets its ordinal at the margin and the item's text stepped
    in, so the item's second line stands at an indent — and the indent rule,
    which is the strongest one `_starts_paragraph` has, reads it as a paragraph
    opening. "1. Each pair of knots in K is tied to exactly one strand" and
    "of L." arrived as two blocks, the second of them a fragment.

    `hanging_indent_pages` answers the same shape and cannot answer this one: it
    is a verdict about a whole PAGE, and it needs every unit on the page to open
    at the margin. A page that carries ordinary prose as well — which is where
    a book's numbered lists usually live — refuses it, and rightly, because the
    prose opens on an indent of its own. The line-wise rule that would settle it
    geometrically was built and MEASURED WORSE (see `_starts_paragraph`): it
    merged 46 paragraphs of one book's body.

    **So the evidence here is not geometry but the NUMBERS.** Two ordinals that
    follow each other at the margin are a list saying so in the only way a list
    can; the lines standing at the items' own text edge are those items
    continuing. Nothing is asked about a page that has no such run.

    Measured against the publishers' own EPUBs of the same 32 books, wired in
    and run through the whole chain: it fires on five of them and **398 of 398
    decisions in body text are right, with no counter-example**. The only
    disagreements are 183 in one book's endnotes and list of illustrations,
    where the publisher's own markup is one paragraph per printed line and the
    join is the better answer — the same answer `hanging_indent_pages` is built
    to give a bibliography.
    """
    margins = margins or {}
    out: set[int] = set()
    for page in pages:
        if not page:
            continue
        margin = margins.get(page[0].page, typo.body_left)
        marks: list[tuple[int, int]] = []
        for index, line in enumerate(page):
            found = _ORDINAL_OPENS.match(line.text)
            if found and abs(line.x0 - margin) <= _ORDINAL_MARGIN_SLACK:
                marks.append((index, int(found.group(1))))
        runs: list[list[tuple[int, int]]] = []
        current: list[tuple[int, int]] = []
        for item in marks:
            if current and item[1] == current[-1][1] + 1:
                current.append(item)
            else:
                if len(current) >= _ORDINAL_MIN_ITEMS:
                    runs.append(current)
                current = [item]
        if len(current) >= _ORDINAL_MIN_ITEMS:
            runs.append(current)
        for run in runs:
            # The items' own text edge, read off the lines standing BETWEEN two
            # of them — the one place a continuation is certain, because an item
            # is bounded by the next item's number.
            inner = [page[i] for a, b in zip(run, run[1:])
                     for i in range(a[0] + 1, b[0])]
            stepped = [l.x0 for l in inner
                       if l.x0 > margin + INDENT_MIN_DELTA]
            if not stepped:
                continue
            edge = Counter(round(x, 1) for x in stepped).most_common(1)[0][0]
            last = run[-1][0]
            for index in range(run[0][0] + 1, len(page)):
                line = page[index]
                # Past the last ordinal there is no next number to bound the
                # item, so the first line that leaves the edge ends the list.
                if index > last and abs(line.x0 - edge) > 1.0:
                    break
                if abs(line.x0 - edge) <= 1.0:
                    out.add(id(line))
    return out


def hanging_indent_pages(pages: list[list[TextLine]], typo: Typography,
                         margins: dict[int, float]) -> frozenset[int]:
    """Pages whose two left edges are a FIRST-LINE INDENT READ BACKWARDS.

    A glossary, a bibliography, a list of notes and an index all set the entry
    flush left and its continuation stepped in. Geometrically that is the same
    pair of edges prose uses, so the indent rule — which is the strongest one
    `_starts_paragraph` has — reads every entry's second line as a new
    paragraph. Every multi-line entry in the book arrives as exactly two blocks,
    the second of them opening mid-sentence: "allotment objection An objection
    to shared greenhouses, according to which" | "it is remarkably draughty
    that…".

    **What separates the two is which edge a unit OPENS on.** Prose opens
    stepped in and continues at the margin; a hanging indent does the opposite.
    So the page is asked about the lines that follow a SHORT one — the line
    after a unit has ended — and the verdict needs every one of them to open at
    the margin and not one to open stepped in.

    That conjunction is the whole of its safety, and it is why this is asked of
    a PAGE rather than of a line pair. The obvious line-wise rule — refuse an
    indent where the line above filled its measure and stopped mid-sentence — was
    built and MEASURED WORSE (see `_starts_paragraph`): it merged Marlow's notes
    and reference entries and 46 paragraphs of its body along with them, because
    roughly one prose paragraph in a hundred happens to end flush to the measure.
    Here that same paragraph is protected by its neighbours: a page of prose
    carries paragraph openings, every one of them a unit opening on a step in,
    and one of those is enough to refuse the verdict for the whole page.

    **Asked only of a book whose line ends mean something.** Where a unit ends is
    read off which lines stop short of the measure, and `measure_typography`
    already decides whether that is knowable — a book under `JUSTIFIED_MIN_SHARE`
    has the short-line rule switched off for exactly this reason, and reading the
    verdict off its noise is worse than not asking. Ungated it was measured on
    the 26-pair corpus and WELDED 54 PROSE PARAGRAPHS in `Crimson Queen` alone, a
    ragged-set book where nearly every line is short and a page can therefore
    show five unit openings at the margin without one of them being a unit.

    …and it has to be the page's CONVENTION rather than a handful of events, which
    is `HANGING_MIN_OPENING_SHARE`. A three-column magazine page read in book
    mode interleaves its columns, and six openings in 135 lines was enough to
    flag one — welding two paragraphs of a profile together.

    A page with no step-ins at all — a copyright page, an all-flush list — may be
    flagged freely: there is nothing on it for the verdict to suppress.

    **Both sides of the pair must be flagged**, and the caller is where that is
    enforced, because the rule this suppresses compares TWO LINES and they are
    not always on the same page. A handbook whose list items open with a bullet
    sets those items at five different left edges, so one page of them answers
    "hanging" and the page before it does not — and the item that opened the
    second page was welded onto the one that ended the first. The cost of the
    stricter reading is one entry per REGION, at the seam where it begins.
    """
    if "indent" not in typo.signals or typo.indent_delta is None or \
            "measure" not in typo.signals:
        return frozenset()
    out: set[int] = set()
    for page in pages:
        if not page:
            continue
        margin = margins.get(page[0].page, typo.body_left)
        at_margin = stepped_in = 0
        for previous, line in zip(page, page[1:]):
            # Asked WITHOUT the page's inset measures, unlike the short-line rule
            # itself. Granting them would call fewer lines short, and every line
            # this misses is a chance for a stepped-in opening to refuse the
            # verdict — so the plain question is the cautious one here.
            if not _is_short(previous, typo):
                continue
            if margin + INDENT_MIN_DELTA <= line.x0 <= margin + INDENT_MAX_DELTA:
                stepped_in += 1
            elif line.x0 < margin + INDENT_MIN_DELTA:
                at_margin += 1
        if not stepped_in and at_margin >= HANGING_MIN_OPENINGS \
                and at_margin >= len(page) * HANGING_MIN_OPENING_SHARE:
            out.add(page[0].page)
    return frozenset(out)


def indented_block_measures(page: list[TextLine],
                            previous: list[TextLine] | None = None,
                            following: list[TextLine] | None = None) -> tuple[float, ...]:
    """The measure each indented run was set to — its full lines' right edge.

    The MAXIMUM rather than the median: a run's last line stops where its
    sentence stopped, and averaging it in would put the measure short of where
    the full lines actually reach, which is the number `_is_short` compares
    against.

    **A run only yields a measure when its full lines AGREE on one**, and that
    is the same rule `_inset_measures` applies from the right, kept for the same
    reason: a ragged-set block has no measure to be full to, so calling its
    longest line's edge one would tell every OTHER line on the page that
    happened to reach it that it was full, and tell the run's own lines nothing.
    What is added here is not a looser test — it is a second, stronger piece of
    evidence for which lines to apply the test TO.
    """
    out = []
    for run in indented_runs(page, previous, following):
        edge = max(l.x1 for l in run)
        if sum(1 for l in run if edge - l.x1 <= INSET_MEASURE_TOLERANCE) >= 2:
            out.append(edge)
    return tuple(out)


def note_measures(pages: list[list[TextLine]]) -> dict[int, float]:
    """The measure each of the book's NOTE margins is set to, keyed by that
    margin's left edge, rounded.

    The apparatus has a measure of its own and the book-wide one is no use for
    reading it. `measure_typography` returns ONE right edge for the whole book,
    and a journal that alternates its margins verso and recto has two: the
    measured paper's note lines end at 383.9 on its even pages and 392.4 on its
    odd, the 95th percentile lands on the second, and only 40% of the book's
    lines then reach it — under `JUSTIFIED_MIN_SHARE`, so the book is read as
    unjustified and the "measure" signal is dropped entirely. That is why its
    notes merged: inside the note area no signal fires at all — the notes are
    flush left, set on one even leading, and the only thing that separates one
    from the next is that the one above stopped short.

    Per left edge rather than per page, because a page carrying a single
    three-line note cannot say what its own measure is and does not have to: the
    margin is a property of the frame, not of the page. Two of the measured
    paper's notes are lost when the question is asked per page — the pages they
    stand on hold one full line each, and one line agrees with nothing.

    The MAXIMUM, and only where a second line agrees with it to within
    `INSET_MEASURE_TOLERANCE` — the same rule and the same reason as
    `indented_block_measures`: a note's last line stops where its sentence
    stopped, so an average would put the measure short of where the full lines
    actually reach, and a margin whose lines agree on nothing has no measure to
    be full to.
    """
    ends: dict[int, list[float]] = {}
    for page in pages:
        for line in page:
            if line.aside_kind == "note":
                ends.setdefault(round(line.x0), []).append(line.x1)
    out: dict[int, float] = {}
    for left, edges in ends.items():
        edge = max(edges)
        if sum(1 for x in edges if edge - x <= INSET_MEASURE_TOLERANCE) >= 2:
            out[left] = edge
    return out


def _is_short(line: TextLine, typo: Typography,
              insets: tuple[float, ...] = (), in_run: bool = False) -> bool:
    """Does this line stop before the measure it was set to?

    ``insets`` are the block measures `_inset_measures` found on this page. A
    line that reaches one of them is full to its own block's measure and is not
    the end of a paragraph — which is the whole of §7 of
    docs/SCIENTIFIC_ARTICLE_INVESTIGATION.md.

    A block's last line still ends short of the inset measure, so the block
    still closes where it should: one paper's abstract and the keyword list
    under it, set to the same measure, stay two blocks rather than becoming one.

    ``in_run`` says the line is one of an indented RUN — `indented_runs` has
    seen three or more consecutive lines sharing its left edge, so the line is
    INSIDE a set block rather than merely near one of the page's measures by
    accident. Reaching the measure is then allowed `JUSTIFIED_TOLERANCE`, the
    same allowance the page's own measure gets on the line above, instead of the
    two points that FIND a measure. Those are two different questions: two
    points is what stops three unrelated sentence endings from inventing a
    measure, and once one exists, whether a line reaches it is the question the
    page is asked — asked there with eight. Held to two, a paper's three-item
    definition block lost its first item: "The Gardener Rule: Ordinary
    garden walls (at least often)" ends at 470.6 against the block's 475.7,
    five points short of a measure the other three lines set, and "are dry or
    damp." became a paragraph of its own.

    **Refused to a line outside a run**, and that restriction is the whole of
    its safety. Eight points is a wide net on a 527pt measure and ordinary body
    lines land in it by chance; granted to every line it cost the 26-book corpus
    a title off the ±25% count and 327 blocks from one book alone.
    """
    if line.x1 >= typo.right_edge - JUSTIFIED_TOLERANCE:
        return False
    reach = JUSTIFIED_TOLERANCE if in_run else INSET_MEASURE_TOLERANCE
    return not any(abs(line.x1 - measure) <= reach for measure in insets)


def _is_centred(line: TextLine, typo: Typography) -> bool:
    """Does this line stand clear of BOTH margins by comparable amounts?

    The question `_looks_like_heading` asks of a finished block, asked of one
    line — because a run has to be held together line by line, before there is a
    block to ask about. Set flush left, the left gap is zero and this is false;
    set to the measure, the right gap is zero and this is false. Only type the
    typesetter placed on an axis of its own can pass.
    """
    if not typo.right_edge:
        return False
    left = line.x0 - typo.body_left
    right = typo.right_edge - line.x1
    return (left > INDENT_MIN_DELTA and right > INDENT_MIN_DELTA
            and abs(left - right) <= max(left, right) * CENTRED_MAX_SKEW)


def _shares_axis(prev: TextLine, line: TextLine) -> bool:
    """Are these two lines centred on the SAME axis?"""
    return abs((prev.x0 + prev.x1) / 2 - (line.x0 + line.x1) / 2) \
        <= CENTRED_AXIS_TOLERANCE


def _is_centred_run(lines: list[TextLine], typo: Typography) -> bool:
    """Every line of this block centred, and all of them on one axis."""
    return len(lines) > 1 and all(_is_centred(l, typo) for l in lines) \
        and all(_shares_axis(lines[0], l) for l in lines[1:])


def _continues_display_run(current: list[TextLine], prev: TextLine | None,
                           line: TextLine, typo: Typography,
                           require_centred: bool = False) -> bool:
    """Is ``line`` the next line of the same run of DISPLAY type as ``current``?

    Display type is centred, or ragged, or both — a title is set to look like a
    title, not to fill the measure. Every paragraph signal the body carries
    therefore fires on every line of it: each line is "indented" because it is
    centred, and each line "ends short" because it is not justified. A
    three-line title came out as three paragraphs, of which the third was the
    single word "QUATENUS", and the two-line section headings of another journal
    came out as two headings each with half a sentence in them.

    What holds such a run together is that it is set in ONE face that is not the
    body's, at one size, on its own leading. The leading is read off the run's
    own first two lines rather than assumed: that is what stops it at the byline
    below the title, which shares the face and the size and steps twice as far
    (31.11pt against the title's 15.60).

    Only `_starts_paragraph` is vetoed by this. A run really does end at a page
    or column boundary, and `_crosshead_ends` cannot fire inside one anyway —
    its whole test is that the NEXT line returns to the body face.

    **The rule as stated is a paper's**, because the corpus says it is too broad
    for a book. Measured over the first ten corpus books with it on
    unconditionally, eight changed — "A New World" lost 101 blocks of 1,164 and
    "Evolution: The Human Story" 394 of 6,326 — because a novel's italic
    passages and a popular-science book's captions are also one face at one size
    on one leading, and merging them is not an improvement anybody asked for.

    ``require_centred`` is what a BOOK is offered instead, and it is the one
    piece of evidence those false positives do not have: an italic passage is
    set to the measure and a caption is set flush left, while a heading stands
    on an axis of its own. A book needs the rule as badly as a paper does —
    Marlow's *Rule by Many* sets 22 of its section headings over two lines, and
    every one of them arrived as two blocks, the second opening "of Liberal
    Capitalist Democracy" with a lowercase word and no sentence in front of it.
    Read `_is_centred` and `CENTRED_AXIS_TOLERANCE` for the two tests and the
    gap they sit in.

    ``require_centred`` also lifts the "not the body face" requirement, because
    with an axis to stand on it is no longer the only evidence that the type is
    display type: being set clearly LARGER than the body says the same thing,
    and a book's chapter subtitle is commonly set in the body's own roman at
    1.3x. Together — centred, on one axis, one size, above the body's — that is
    a title and nothing else. Neither relaxation reaches a paper, which is read
    exactly as it was.
    """
    if not current or prev is None or not (line.font and prev.font):
        return False
    if line.page != prev.page:
        return False
    if line.font != prev.font:
        return False
    if abs(line.size - prev.size) > 0.6:
        return False
    if require_centred:
        if not _is_centred(prev, typo) or not _is_centred(line, typo) \
                or not _shares_axis(prev, line):
            return False
        # With an axis to stand on, the FACE is no longer the only evidence that
        # this is not prose — a size clearly away from the body's says the same
        # thing, and it says it in BOTH directions. Above the body it is a
        # title; below it is the small print, and the page that needed that is
        # the publisher's copyright page: 29 lines of 7pt set centred, which
        # arrived as 29 paragraphs, one per printed line, three of them halves
        # of the same sentence. Only a line at the body's own size in the body's
        # own face is refused, because that is what prose is.
        if line.font == typo.body_font and typo.body_size and \
                abs(line.size - typo.body_size) \
                < typo.body_size * (HEADING_SIZE_FACTOR - 1.0):
            return False
        # …and SMALL print is set tight. Without this the FIRST pair of a run
        # sets whatever step it likes, and two objects that merely look alike
        # are joined across the white space between them — see
        # `CENTRED_MAX_LEADING`. Asked of small type only: display type above
        # the body is leaded generously on purpose, and a part title reading
        # "PART I" over "MIND ♦ SPIRIT ♦ BODY" came apart when it was asked of
        # everything.
        if typo.body_size and line.size and line.size < typo.body_size \
                and _leading_between(prev, line) \
                > line.size * CENTRED_MAX_LEADING:
            return False
    elif line.font == typo.body_font:
        return False
    # Display type is never set SMALLER than the body. Apparatus is: one
    # article's reference list runs 7.5pt against a 9.8pt body, in a face of its
    # own and on a perfectly even leading, so without this the whole
    # bibliography merged into runs — 98 blocks became 36, one of them 2,945
    # characters holding four separate references.
    #
    # Asked of a PAPER only. A book's small print is asked for an axis instead,
    # which is the thing a bibliography does not have: it is set flush left with
    # a hanging indent, so `_is_centred` refuses its every line.
    if not require_centred and typo.body_size and line.size < typo.body_size - 0.6:
        return False
    if len(current) < 2:
        # Two lines are the smallest run there is, and they set its leading.
        return True
    step = _leading_between(prev, line)
    established = _leading_between(current[0], current[1])
    return abs(step - established) <= DISPLAY_RUN_LEADING_TOLERANCE


def _leading_between(upper: TextLine, lower: TextLine) -> float:
    """The step from one line to the next, measured where the TEXT sits.

    The baseline, not the box top, and one journal's section headings are the
    whole argument. A line's box top follows its tallest glyph, so it moves with
    the words: "…the Primacy | of the Object and the Criticism of the Idealistic
    | Subject" steps 19.40 then **22.84** by the box, because the middle line
    carries ascenders and quote marks that the word "Subject" does not. Against
    a rounding tolerance of 1.0 the run broke at its own last line, and the
    orphan — one word, set at 14.9pt against a 9.5pt body — then passed the size
    test alone and reached the reader as a section heading reading "Subject".

    By the baseline the same run steps 19.39 then 19.45. Set text is exact; it
    was the ruler that was not. `TextLine.base` is recorded for precisely this
    ("where the line's TEXT sits, which is not always where its box sits") and
    falls back to the box for lines built without characters to measure.
    """
    if upper.base is not None and lower.base is not None:
        return upper.base - lower.base
    return upper.y1 - lower.y1


def _starts_paragraph(prev: TextLine | None, line: TextLine, typo: Typography,
                      insets: tuple[float, ...] = (),
                      in_run: bool = False,
                      margins: dict[int, float] | None = None,
                      ragged: frozenset[tuple[int, float]] = frozenset(),
                      hanging: bool = False) -> bool:
    """Does ``line`` begin a new paragraph rather than continue ``prev``?

    Only the rules this book actually carries are consulted. Order matters: an
    indent is a positive statement by the typesetter and outranks the others,
    while the short-line rule is a statement about the PREVIOUS line and is the
    weakest, because a paragraph's last line is short for the same reason a
    heading is.
    """
    if prev is None:
        return True
    # A line that ends on a hyphen has not finished its WORD, so it cannot have
    # finished its paragraph — no typesetter breaks off mid-word and starts
    # again. This outranks every rule below because it is not evidence about
    # the layout, it is the word itself: found while measuring something else,
    # 299 paragraphs across eleven books opened inside one. "an awkward corner
    # of the col-" | "lective potato patch", "this defini-" | "tion means to
    # cover". Both halves reach the reader, split between two paragraphs.
    if _TRAILING_HYPHEN_RE.search(prev.text):
        return False
    # A cross-reference marker opens apparatus, and apparatus is never the next
    # words of the sentence above it.
    if line.text.lstrip().startswith(REFERENCE_MARK):
        return True
    # Size first, because it is the one signal that does not depend on a
    # convention this particular book happens to use, and the only one that
    # survives a page break — where the gap rule is silent by construction and
    # an 18pt section headline at the top of a page was therefore read as
    # continuing the sentence that ended the page before: "…and Port Amsel.
    # The world this week Business".
    if prev.size > 0 and line.size > 0 and \
            max(prev.size, line.size) / min(prev.size, line.size) > SIZE_CHANGE_FACTOR:
        return True
    # Any one signal is enough. An earlier draft let the indent rule VETO the
    # others — "this line is not indented, so it continues" — which breaks on a
    # convention every typesetter uses: the first paragraph after a heading or a
    # scene break is set flush left. Under the veto it merged into the heading.
    # As a plain disjunction the short heading line trips the measure rule and
    # the paragraph opens correctly.
    # …and ``hanging`` says this page sets its entries the other way round —
    # flush left, continuing stepped in — so a step in is the middle of an entry
    # rather than the start of one. See `hanging_indent_pages`.
    if "indent" in typo.signals and typo.indent_delta is not None and not hanging:
        # Each line against ITS OWN page's margin, and the indent as a distance
        # from it. A book printed on one frame answers exactly as it did — the
        # page margin IS `body_left` on every page — and a book printed on two
        # stops reading the second hand's margin as an indent. See `page_margin`.
        margins = margins or {}
        margin = margins.get(line.page, typo.body_left)
        prev_margin = margins.get(prev.page, typo.body_left)
        threshold = margin + typo.indent_delta - INDENT_MIN_DELTA / 2
        # An indent opens a paragraph only where it STEPS IN from the body
        # margin. A run of lines all set at the same indent is an indented
        # region — a block quote, a deposition, a list — and reading each of its
        # lines as a paragraph is the shredding this module exists to prevent.
        #
        # A refinement that consulted the run length at the indent level (to
        # tell a paragraph indent from a region) was built and MEASURED WORSE:
        # it reads a maths book's displayed formulas as paragraph openings, and
        # scored 20/31 books within ±25% of their real block count against this
        # rule's 22/31, with one book shredded against none. Do not restore it
        # without measuring again — scripts/measure_pdf_paragraphs.py.
        #
        # …and an indent has to be the TYPESETTER'S. A line set beside an
        # outsized opening capital is pushed right by the capital, which is not
        # a paragraph opening but the same paragraph continuing around an
        # ornament. Only the first such line can be caught here, and only the
        # first needs to be: the second is compared against the first, which is
        # indented too, so the rule stays silent on its own.
        #
        # …and it has an OUTER edge too. Text set around a picture is stepped in
        # far further than a paragraph is — 64pt where the paragraph indent is
        # 12 — and read as an opening it cut a sentence in half at the top of
        # every wrap ("…must report how much rope and tar it" | "has ordered,
        # how much has been carried…"). The edge is `INDENT_MAX_DELTA`, the
        # same distance `measure_typography` already refuses to call an indent
        # when it learns one. A tighter band around `indent_x` itself was
        # measured and is WORSE: books whose first-line indent varies lose real
        # paragraph openings by it, and `Crimson Queen` fell from 0.77 of its real
        # block count to 0.57.
        #
        # …and the line it steps in FROM has to be at the margin. A hanging
        # indent is the same step read backwards — the item's first line stands
        # out at 109.5 and its continuation in at 127.5 — so every continuation
        # line in a numbered list opened a paragraph of its own, and the list
        # arrived as one paragraph per line with three of them beginning
        # mid-sentence. `INDENT_MIN_DELTA` is the book's own answer to what
        # counts as at the margin: below it a step is optical jitter and not an
        # indent at all. Strictly tighter than the `prev.x0 < threshold` it
        # replaces, so it can only ever join a block, never split one.
        #
        # That leaves the FIRST step of a hanging indent — the item's flush-left
        # opening line to its indented continuation — still read as an opening,
        # so a note arrives as two blocks instead of one. Closing that gap was
        # built and MEASURED WORSE, on the obvious rule: refuse the indent where
        # the line above filled its measure AND stopped mid-sentence, which a
        # paragraph's last line never does. Against the 26 dual-format books it
        # moves 19/26 within ±25% of the real book down to 18/26 and every
        # affected book further from 1 — A Proof of Incompleteness from an exact 1.00 to
        # 0.94. Marlow's *Rule by Many* says why: it merges 13 notes and 59
        # reference entries, and **46 paragraphs of the body along with them**.
        # The prose is what the reader pays to have translated; a note printed
        # as two paragraphs is not worth one merged sentence of it. Do not
        # restore without measuring again — scripts/measure_pdf_paragraphs.py,
        # and see docs/PDF_RUNNING_HEADS_INVESTIGATION.md §5.
        if threshold <= line.x0 <= margin + INDENT_MAX_DELTA and \
                prev.x0 < prev_margin + INDENT_MIN_DELTA and \
                not prev.has_initial:
            return True
    # A page break is not a paragraph break, and across one the vertical gap is a
    # jump between coordinate frames rather than white space on the page.
    if "gap" in typo.signals and typo.para_gap is not None and line.page == prev.page:
        if _leading_gap(prev, line) > typo.para_gap:
            return True
    # Weakest, and last: this one is a statement about the PREVIOUS line — and
    # on a paper, only about a line set in type that page actually justifies.
    # See `ragged_sizes`.
    if "measure" in typo.signals \
            and (prev.page, round(prev.size, 1)) not in ragged \
            and _is_short(prev, typo, insets, in_run):
        return True
    return False


def _changes_frame(prev: TextLine, line: TextLine, typo: Typography) -> bool:
    """Does the reader leave one column or page for the next here?

    Reading order goes down a column and back to the top of the next, so the
    vertical gap across the seam is a jump between coordinate frames rather than
    white space — negative, usually by most of a page.
    """
    return line.page != prev.page or \
        line.y1 > prev.y1 + max(typo.leading, 1.0) * 3


def _apparatus_ends(current: list[TextLine], prev: TextLine | None,
                    line: TextLine, typo: Typography) -> bool:
    """Does a cross-reference note stop here, at the foot of its column?

    Apparatus never runs into the next column. A note is set in whatever space
    is left at the bottom of one, and the text at the top of the next is the
    article resuming, not the note continuing. Geometry cannot tell them apart:
    the note's last line fills 74% of the measure, exactly what a paragraph's
    last line does, so `_crosses_column` reads it as prose flowing on. The mark
    that OPENED the block is what says otherwise.

    Without this the magazine's postal address — "→ Postcards may be addressed
    to the Editor at:" — kept reading into the reader's letter at the top of the
    next column, and discarding the note then discarded 637 characters of the
    letter along with it.
    """
    return bool(current) and prev is not None \
        and current[0].text.lstrip().startswith(REFERENCE_MARK) \
        and _changes_frame(prev, line, typo)


def _note_label_opens(prev: TextLine | None, line: TextLine,
                      measure: float | None = None) -> bool:
    """Does a NEW numbered note begin here, inside the run of notes?

    A note never continues the note above it. Geometry cannot say so where the
    note above filled its measure: it looks exactly like a paragraph running on,
    and `_is_short` then hands the next note's first line to it. One paper lost
    note 28 into note 27 and note 56 into note 55 that way — both still printed
    at the foot of the chapter, neither with a number of its own, so the marker
    in the prose had nothing to link to and stayed a bare digit.

    A RAISED label needs nothing else: the typesetter raised it, which is done
    for a note's own number and not for a year or a page.

    An UNRAISED one is read only where the line above STOPPED SHORT of the
    measure its margin was set to — `measure`, from `note_measures`. The paper
    that needs this sets every one of its 33 labels at the note's own size and
    raises none of them, and it merged five notes into one block at a time
    because the raised rule found nothing and no other signal reaches inside a
    note area: the notes are flush left, on one even leading, and the only thing
    that separates one from the next is where the one above ended. Asking the
    two questions in that order is what keeps "24 December 1911" out — it opens
    a line whose predecessor was still full, so it continues note 18 rather than
    opening note 24.

    Both fences and `aside_kind` exist only under `defer_footnotes`, so this
    reaches no book.
    """
    if prev is None or prev.aside_kind != "note" or line.aside_kind != "note":
        return False
    text = line.text.lstrip()
    if _RAISED_LABEL_RE.match(text):
        return True
    if measure is None or prev.x1 >= measure - JUSTIFIED_TOLERANCE:
        return False
    return bool(_NOTE_LABEL_RE.match(text))


def _sets_apart_by_colour(candidate: TextLine, line: TextLine) -> bool:
    """Is ``candidate`` printed in a different colour from the line under it?

    The second way a magazine says "this is not the paragraph below". Both lines
    have to name a colour — a PDF that sets none leaves the tuple empty, and two
    empties are not a difference — and the candidate has to be wholly in its own,
    by the share `_crosshead_ends` already uses for the face. A line that merely
    carries a coloured word is not a heading, for the same reason a line that
    merely opens in bold is not one.
    """
    return bool(candidate.colour) and bool(line.colour) \
        and candidate.colour != line.colour \
        and candidate.colour_share >= CROSSHEAD_MIN_FACE_SHARE


def _crosshead_opens(previous: TextLine | None, line: TextLine, typo: Typography,
                     page_edge: dict[int, float]) -> bool:
    """Does `line` itself look like a crosshead landing mid-flow?

    `_crosshead_ends` can only close a crosshead already isolated in
    `current` — nothing asks whether the line about to be appended IS one, so
    a crosshead the typesetter dropped with no paragraph gap before it (right
    where a column happened to end) reads as an ordinary continuation:
    "…for several national-" / "Ruled out" / "ities. Through the second
    administration…" came out as one welded block, and `_join_hyphenated`
    never got a chance at `nationalities` because the two halves were never
    adjacent lines of the same block. See
    docs/PDF_CROSSHEAD_MIDSENTENCE_INVESTIGATION.md.

    Gated on `prev` ending on a broken word — `_TRAILING_HYPHEN_RE`, the same
    test `_starts_paragraph` asks first and for the same reason: no
    typesetter breaks off mid-word and starts a new paragraph, so THIS
    line cannot be one either, whatever else about it looks heading-shaped.
    Read broadly (any heavier, differently-faced, short line following body
    text) the first version of this rule fired 25 times an issue — on every
    article's own kicker-and-headline pair, which a different, working rule
    already separates correctly, just not through `_starts_paragraph`. The
    hyphen is what tells the two apart: a kicker follows the END of the
    PREVIOUS article, never a broken word. Measured over two Weekly Review issues
    plus two The Metropolitan issues and three books with the hyphen requirement in
    place: 3 hits, all genuine, zero elsewhere.

    The other signals are `_crosshead_ends`'s own — wholly in a heavier face,
    short — asked of the incoming line instead of the block already built.
    `previous` has to be plain body text: a crosshead following a heading or
    another crosshead is `_crosshead_ends`'s question, not this one's, and
    asking it here too would fire on a paragraph's own bold run-in or
    small-caps opening — both leave the rest of THEIR line in the body face,
    which is what `font_share` below is for.
    """
    if previous is None or not previous.font or not line.font:
        return False
    if not _TRAILING_HYPHEN_RE.search(previous.text):
        return False
    if previous.font != typo.body_font or line.font == previous.font:
        return False
    if not _heavier_than_body(line.font, typo):
        return False
    if line.font_share < CROSSHEAD_MIN_FACE_SHARE:
        return False
    edge = page_edge.get(line.page, 0.0)
    return bool(edge) and (line.x1 - line.x0) < edge * CROSSHEAD_MAX_FILL


def _crosshead_ends(current: list[TextLine], line: TextLine, typo: Typography,
                    page_edge: dict[int, float],
                    apparatus: bool = False) -> bool:
    """Was the block so far a single line set in another face — a crosshead?

    The magazine breaks a long piece with a subheading — "You have no power
    here!", "Behind the moon, beyond the rain" — set in ReviewSerif-SemiBold
    against a body of ReviewSerif-Light. It is the same SIZE as the paragraph
    beneath it, the same measure, and one normal leading away, so every
    geometric rule reads it as that paragraph's first line and the subheading
    introduces the paragraph from inside it.

    Breaking on ANY change of face was tried first and measured far worse: the
    issue went from 6 cut sentences to 34 and from 804 blocks to 900, because a
    line whose italics or bold outweigh its roman flips its dominant face in the
    middle of a sentence — "…signed a lighthouse | co-operation agreement, | which
    was considered as binding as any handshake". What makes a crosshead is not
    the change but its EXTENT: one line, alone, before the body resumes.

    **Or two lines centred on one axis**, which is the same object set over a
    turn of the line and had to be admitted once `_continues_display_run` began
    joining those for a book: without it Marlow's "Ferrand on the 'Hidden
    Staircases' | of Provincial Railway Stations" became one block and then
    lost the only thing that had ever made it a subheading. The widening is
    fenced by the axis and cannot reach the two-line STANDFIRSTS this was
    measured against — 29 of one magazine issue's 31 refusals are that shape,
    and a standfirst is set to the measure, not centred.
    """
    if not current or not (current[0].font and line.font):
        return False
    if len(current) > 1 and not _is_centred_run(current, typo):
        return False
    if current[0].font == line.font:
        # The same face, so the face has nothing left to say — and a magazine
        # has a second way of setting a subheading apart. Two shapes in one
        # issue, and no reading of the FACE can reach either:
        #
        #   "Housewarming"        the paragraph under it opens on a bold run-in
        #                        in the crosshead's own semibold, so the line
        #                        below reports that face as its dominant one
        #   "The ponds in winter" the boxed letter it heads is set WHOLLY in
        #                        semibold, all 32 lines of it
        #
        # Both are red against a grey body, and colour is what the typesetter
        # actually used. Consulted only HERE, never as a heading signal of its
        # own: 83 lines of the issue are red at the body size and most of them
        # are the subject labels above headlines, which `pdf_magazine.is_kicker`
        # discards — while 41 of the crossheads that are found today are not red
        # at all. What is tested is the DIFFERENCE, not the hue.
        #
        # Measured over the whole issue: of the 31 candidates refused for being
        # the same face, exactly these 2 differ in colour. The other 29 are
        # standfirsts set over two lines, and they stay refused.
        #
        # …and here, unlike the face branch, the WEIGHT is asked as part of
        # ending the block rather than left to `_block_kind`. A change of face
        # is the typesetter naming a different object; a change of colour on its
        # own is not, because the commonest coloured text in a book is a LINK.
        # Without this, a book of endnotes broke before all 24 of its URLs and
        # cut each citation in two — "Wood, 'Habits Across the Lifespan,' 2006,"
        # | "https://www.researchgate.net/…". Colour plus a heavier face is what
        # a crosshead is; colour alone is what a hyperlink is.
        if not _sets_apart_by_colour(current[0], line) or \
                not _heavier_than_body(current[0].font, typo):
            return False
    elif line.font != typo.body_font:
        # A journal's apparatus has a body of ITS OWN. One article sets its
        # declarations at 7.5pt in myriadpro-light with the subheadings
        # ("Authors' contributions", "Funding", "Data availability") in
        # myriadpro-semibold, against a body in warnockpro-regular — so nothing
        # here could fire, and the moment `ragged_sizes` stopped the measure
        # rule cutting that apparatus into lines, eight subheadings welded
        # themselves onto the paragraph beneath them.
        #
        # Same family, and the heading the HEAVIER of the two. Both halves are
        # measured: without the family test this is "any change of face", which
        # was tried first and measured far worse; without the WEIGHT test a
        # wholly italic line inside a paragraph is a heading, and one paper's
        # Latin quotations — "(Dei potentia est ipsa ipsius essentia)" — opened
        # two paragraphs mid-sentence. An italic names no weight, so it compares
        # equal to its own roman and cannot pass.
        #
        # Offered on the same flag as `ragged_sizes`, because it exists for the
        # same apparatus and has not been measured on a book.
        if not apparatus:
            return False
        if _font_family(line.font) != _font_family(current[0].font):
            return False
        if _font_weight(current[0].font) <= _font_weight(line.font):
            return False
    # Note what this function does NOT ask: whether the line is heavy enough to
    # be a SUBHEADING. It answers where the block ends, and a line set apart
    # from the body ends one whether it is a subheading, a figure caption or a
    # letter-writer's city. `_block_kind` asks the second question. Asking both
    # here cost a book of software documentation 20 blocks, because refusing the
    # title welded every figure caption to the paragraph under it.
    # WHOLLY in the other face, not merely dominantly. The magazine opens every
    # article with a few words in small caps and opens some paragraphs on a bold
    # run-in, and both leave the rest of their line in the body face. Reading
    # only the dominant face broke the sentence each of them opens: "WHEN
    # OLD CAPTAIN HALVORSEN hired three spe- | cial carpenters to raise
    # the harbour's bell", "The first weekend. You surely | want a ladder".
    if any(l.font_share < CROSSHEAD_MIN_FACE_SHARE for l in current):
        return False
    edge = page_edge.get(current[0].page, 0.0)
    return bool(edge) and \
        max(l.x1 - l.x0 for l in current) < edge * CROSSHEAD_MAX_FILL


def _crosses_column(prev: TextLine | None, line: TextLine, typo: Typography,
                    page_edge: dict[int, float]) -> bool:
    """Is this a column or page boundary that ends the previous paragraph?

    `_starts_paragraph` deliberately refuses to read the vertical gap across a
    page break, because there the gap is a jump between coordinate frames rather
    than white space. The same is true of a COLUMN break — reading order leaves
    the foot of one column for the head of the next, so the gap goes negative —
    and there no rule spoke at all. Most of the time joining is right, because
    prose really does flow from one column into the next mid-sentence. It is
    wrong exactly when the outgoing line stopped early — or ran long. A line
    that overruns the measure was set to a width of its own: a headline, a
    standfirst, a chart label. It was read as a continuation because the rule
    only knew how to notice a line stopping SHORT, and that is how a section's
    standfirst came to introduce the middle of somebody else's paragraph:
    "The village choir has refused to set its piano straight | painting the tram
    shelters, one of her stated aims".
    """
    if prev is None or not _changes_frame(prev, line, typo):
        return False
    edge = page_edge.get(prev.page, 0.0)
    if not edge:
        return False
    fill = (prev.x1 - prev.x0) / edge
    return fill < COLUMN_BREAK_MAX_FILL or fill > COLUMN_BREAK_MIN_OVERRUN


def _changes_flow(prev: TextLine | None, line: TextLine) -> bool:
    """Does the reader step between the article and a deferred aside here?

    `_defer_boxed_inserts` carries a ruled-off box to the foot of the page, which
    keeps it out of the middle of a sentence — but the seam it leaves behind is
    invisible to every geometric rule, because the aside arrives still wearing
    the coordinates it had inside the article. So the flag is read directly.
    """
    return prev is not None and line.aside != prev.aside


def _block_kind(lines: list[TextLine], typo: Typography, crosshead: bool,
                display_is_display: bool = False) -> str:
    """``"heading"``, ``"crosshead"`` or ``"paragraph"`` for one finished block.

    ``crosshead`` is `_crosshead_ends`' answer, carried here because it is the
    only reader in the module that can see a subheading: what makes one is the
    FACE, and `_looks_like_heading` judges on size and centring.

    A block with no letters in it is neither. It is a folio, a page number, a
    rule of dots — and it meets every test a crosshead has, being alone on its
    line, in another face and short. `_looks_like_heading` already refuses that
    shape for exactly this reason; without the same refusal here, five page
    numbers in one journal article came out of article mode as subheadings
    reading "61".

    …and neither is a block set apart in a face no HEAVIER than the body's. That
    is what a subheading is; a line merely set apart is a standfirst, an
    epigraph, a figure caption, or a letter-writer's city. `Houston`, printed
    under a reader's signature in `reviewserif-lightitalic`, was published as
    a heading of a magazine's letters page — alone, wholly in its face, short,
    and passing every geometric test there is. An italic names no weight, so it
    compares equal to its own roman and cannot pass.

    Asked HERE and not in `_crosshead_ends`, which answers the different
    question of where the block ends: a caption set apart from the body is still
    its own block, and refusing it there welded 19 figure captions onto the
    paragraphs under them in one book. Cost on the measured magazine issue,
    counted rather than asserted: 5 of 63 crossheads lost, all of them italic
    STANDFIRSTS — "Night trains creak, stall and leak. That is driving away users" —
    which are sentences under a headline, not subheadings inside a piece.
    """
    if _looks_like_heading(lines, typo, display_is_display):
        return "heading"
    if crosshead and any(c.isalpha() for line in lines for c in line.text) \
            and _heavier_than_body(lines[0].font, typo):
        return "crosshead"
    return "paragraph"


def _is_display_run(lines: list[TextLine], typo: Typography) -> bool:
    """Is this whole block set in display type rather than in the body face?

    The same three questions `_continues_display_run` holds a run together with,
    asked of a block that is already assembled: one face, that face not the
    body's, one size, and not smaller than the body. A typesetter who sets a
    block this way has already said it is not a paragraph.
    """
    if len(lines) < 2 or not lines[0].font or lines[0].font == typo.body_font:
        return False
    if typo.body_size and lines[0].size < typo.body_size - 0.6:
        return False
    return all(l.font == lines[0].font and abs(l.size - lines[0].size) <= 0.6
               for l in lines)


#: What a printed caption calls the thing above it. Anchored at the start and
#: followed by a figure, so "Table 3 shows that…" in running prose cannot match
#: — that block is at the body size anyway, which is the other half of the test.
_CAPTION_RE = re.compile(
    r"(figure|fig\.|table|chart|plate|map|diagram|graph)\s*\d",
    re.IGNORECASE)
#: The longest a caption is. Marlow's three run 40, 41 and 45 characters;
#: "Figure 2.1 sorts these kettles into a grid. Note that…" is 200 and is a
#: paragraph about the figure, not the caption of one.
_CAPTION_MAX_CHARS = 160


def _join_figure_labels(blocks: list[Block], typo: Typography) -> list[Block]:
    """One block per figure, instead of one per label inside it.

    A chart or a table is not text and does not read as text. Its cells and its
    axis are set at 7pt against a 10.5pt body, they share baselines across
    columns, and reading order takes them in whatever order the typesetter
    emitted them — so Marlow's *Rule by Many* delivered Aristotle's forms of
    government as ten paragraphs, of which one was "Rulers" and another
    "Government", and a scatter plot as fourteen, of which nine were the numbers
    up its own axis. Nothing here can put those back in their cells: the columns
    were merged a stage earlier, where `_merge_baseline_fragments` joins every
    fragment that shares a baseline, and that join is what makes ordinary prose
    readable at all.

    What CAN be done is stop the figure from being read as a dozen stray
    paragraphs of the book. The evidence is the caption printed under it: a run
    of consecutive blocks, all on the caption's own page and all set smaller
    than the body, standing directly above a block that names a figure, is that
    figure's own labels. The run stops at the first block set at the body size,
    which is where the prose resumes — so this cannot reach a sentence.

    The caption is left alone. It is the one part of a figure a reader reads and
    a translator should translate as a sentence.
    """
    if not typo.body_size:
        return blocks

    def small(block: Block) -> bool:
        # A table is never one of the strays this gathers, however small it is
        # set: it is a figure that HAS been put back into its cells, and folding
        # it into a caption's run would flatten it to the run-on line the
        # docstring above describes as unrecoverable. Excluded here rather than
        # in `caption`, because a table standing above a caption is the ordinary
        # arrangement — the caption is often the table's own.
        return (bool(block.size) and block.kind != "table"
                and block.size < typo.body_size - NOTE_SIZE_TOLERANCE)

    def caption(block: Block) -> bool:
        text = block.text.strip()
        return (len(text) <= _CAPTION_MAX_CHARS
                and bool(_CAPTION_RE.match(text)))

    out: list[Block] = []
    for block in blocks:
        if caption(block):
            run = 0
            while run < len(out) and small(out[-1 - run]) \
                    and out[-1 - run].page == block.page:
                run += 1
            if run > 1:
                members, out = out[-run:], out[:-run]
                out.append(replace(
                    members[0],
                    text=" ".join(m.text for m in members),
                    size=statistics.median([m.size for m in members])))
        out.append(block)
    return out


def _looks_like_heading(lines: list[TextLine], typo: Typography,
                        display_is_display: bool = False) -> bool:
    """Short, set apart, and either centred or set larger than the body.

    Both caps below guard against the same thing: a PARAGRAPH being read as a
    heading. ``display_is_display`` says the caller has established that this
    document's display type means what it says — see `extract_book` — and a
    block set wholly in a non-body face at or above the body size is then not a
    paragraph, whatever its length.

    That matters because a paper's section headings are sentences.
    "3 Kracauer's Detective Novel: From the Criticism of Judgment to the
    Criticism of 'Ratio'" is 87 characters over two lines and
    "2 Lask's 'Heretical' Neo-Kantianism: The Primacy of the Object and the
    Criticism of the Idealistic Subject" is 105 over three — both refused, both
    delivered to the reader as ordinary paragraphs, while the orphaned tail of
    the second was the only part of it that ever looked like a heading.

    The cap is RAISED rather than removed — `HEADING_MAX_CHARS_DISPLAY`, whose
    number is a gap between two measured populations rather than a preference.

    **The exemption is spent on SIZE alone, never on centring**, and that was
    measured rather than chosen. Being set larger than the body is a positive
    statement of rank; being centred is also what a byline, an affiliation and an
    epigraph get. With the exemption reaching the centred test as well, one
    paper's "Centre National de la Recherche Scientifique, France |
    Correspondence email address: …" — 95 characters, centred, in the display
    face but at the body's own size — was promoted to a section heading.
    """
    larger = bool(typo.body_size
                  and lines[0].size >= typo.body_size * HEADING_SIZE_FACTOR)
    exempt = larger and display_is_display and _is_display_run(lines, typo)
    if len(lines) > 2 and not exempt:
        return False
    text = " ".join(l.text for l in lines)
    cap = HEADING_MAX_CHARS_DISPLAY if exempt else HEADING_MAX_CHARS
    if not text or len(text) > cap:
        return False
    # A chart's axis is short, set clear of the body and larger than nothing —
    # it meets every geometric test for a heading and is none. A magazine issue
    # produced 250 "headings", most of them the numbers up the side of a graph.
    # Mirrors chapter_detect._heading_like, which rejects the same shape.
    if not any(c.isalpha() for c in text):
        return False
    if larger:
        return True
    # …or a run of lines the typesetter put on an AXIS of its own. Centring is
    # weak evidence on ONE line — a block quotation's last line stands in from
    # the margin and stops short of the measure, which is what the very wide
    # gates below exist to refuse — and it is strong evidence on two, because an
    # axis that two lines agree on to within a point is not an accident of where
    # their words happened to end. Marlow's *Rule by Many* is the book that needed
    # it: its section headings are set 12pt over a 10.5pt body, which is under
    # `HEADING_SIZE_FACTOR`, so the only thing left to read them by is the
    # centring — and the gates below turn that into a WIDTH test in disguise,
    # which classed 64 of them as headings and 25 as crossheads for no reason
    # but how long the words were.
    if _is_centred_run(lines, typo) and (
            not typo.body_size or lines[0].size >= typo.body_size - 0.6):
        return True
    # …and centring alone cannot promote type set SMALLER than the body. A
    # publisher's copyright page is centred from top to bottom and set at
    # two-thirds the body size, and twelve of its lines came out of Marlow's
    # *Rule by Many* as chapter-rank headings: "© Oxford University Press 2023",
    # "Names: Marlow, Jason, 1979– author.", "Title: Democracy : a guided tour",
    # the two ISBN lines, the DOI, the Library of Congress block. Being set
    # larger than the body is a positive statement of rank — which is why
    # `larger` returns above without asking anything else. Being set smaller is
    # the opposite statement, and no amount of centring converts one into the
    # other. Small print is centred because the page is; it is not a heading.
    if typo.body_size and lines[0].size < typo.body_size - 0.6:
        return False
    # Centred: clear of the body margin on the left and of the measure on the
    # right, by comparable amounts.
    left_gap = lines[0].x0 - typo.body_left
    right_gap = typo.right_edge - max(l.x1 for l in lines)
    if left_gap > INDENT_MAX_DELTA and right_gap > INDENT_MAX_DELTA:
        return abs(left_gap - right_gap) < max(left_gap, right_gap) * 0.6
    return False


# ── Hyphenation ─────────────────────────────────────────────────────────────

def build_vocabulary(pages: list[list[TextLine]]) -> tuple[set[str], set[str]]:
    """``(words, hyphenated_forms)`` seen anywhere in the book, lowercased.

    The evidence Calibre's trick is decided on. Built from the whole book, since
    the answer for one broken word may only be attested a hundred pages away.
    """
    words: set[str] = set()
    hyphenated: set[str] = set()
    for page in pages:
        for line in page:
            for token in line.text.split():
                token = token.strip(".,;:!?\"'()[]{}«»„“”‘’").lower()
                if "-" in token:
                    parts = token.split("-")
                    if all(_WORD_RE.fullmatch(p) for p in parts if p):
                        hyphenated.add(token)
                elif _WORD_RE.fullmatch(token):
                    words.add(token)
    return words, hyphenated


# A standing cross-reference or editorial note. Distinct from FLOW_MARKS, which
# are the typesetter's instructions about where an article continues: this one
# introduces apparatus that is not the article at all — "→ ALSO IN THIS
# SECTION", "→ Read more at: weeklyreview.com/Britain", "→ Postcards may be
# addressed to the Editor at:". All 16 in one issue are apparatus and 14 are
# already carried off with the box they sit in; the two that are not were
# joined onto the prose beside them, one of them 837 characters of the
# magazine's postal address welded to the front of a reader's letter.
REFERENCE_MARK = "\u2192"
# A line that BEGINS on a hyphen carries the second element of a compound the
# typesetter broke after the first — "souped" | "-up". A line never starts on a
# hyphen for any other reason: a bullet is a hyphen and a SPACE, and a minus
# sign is followed by a digit, so both are excluded by requiring a letter.
_LEADING_HYPHEN_RE = re.compile(r"^-[^\W\d_]")
# …and a hyphen with a space on one side INSIDE a line is a fragment merge that
# split a word: pdfminer hands one visual line back in pieces, and joining them
# put "with- in" and "depart- ment" in the middle of a sentence.
_INLINE_HYPHEN_RE = re.compile(r"([^\W\d_]+)- ([^\W\d_]+)")


def _letters(text: str) -> int:
    """How many LETTERS a string carries, which is not how many codepoints.

    "ﬁ" is U+FB01: one codepoint, two letters. The rule that no hyphenation
    table leaves a single letter behind therefore read "ﬁ-nancial" as a
    one-letter prefix and kept the hyphen, in a magazine that sets every "fi" as
    a ligature. Decomposition alone is not enough either: it turns "à" into a
    letter and a combining accent, and "pied-à-terre" is a genuine one-letter
    element that must keep its hyphens.
    """
    return sum(1 for char in unicodedata.normalize("NFKD", text)
               if not unicodedata.combining(char))


def _repair_inline_hyphens(text: str, words: set[str], hyphenated: set[str]) -> str:
    """Close up a word a fragment merge broke, but only on the book's word.

    The default is the OPPOSITE of `_join_hyphenated`'s. Between two lines a
    hyphen is far more often the typesetter's than the author's, so joining is
    the better guess when nothing is attested. Inside a line it is the other way
    round: most hyphens there are meant, and one of the shapes that lands here
    is the suspended hyphen — "tobacco- or onion-scented", "16- and
    17-year-olds" — where joining produces a word nobody wrote. So this repairs
    only what the book itself confirms: 'within' and 'department' are in its
    vocabulary and are closed up; 'tobaccoor' and 'thothers' are not, and their
    hyphens are left exactly as they were.
    """
    def repair(match: re.Match) -> str:
        prefix, suffix = match.group(1), match.group(2)
        # `_join_hyphenated`'s two guards, and for its reasons. No hyphenation
        # table leaves a single character behind, and a capitalised second
        # element is a compound the author wrote. Without them a book of
        # lecture notes closed "I- A" to "IA" and "L- M" to "LM", both of which
        # its own index had made words.
        if _letters(prefix) == 1 or suffix[:1].isupper():
            return match.group(0)
        joined = f"{prefix}{suffix}"
        return joined if joined.lower() in words else match.group(0)

    return _INLINE_HYPHEN_RE.sub(repair, text)


# The shortest second element of a compound worth trusting. Two letters is not
# evidence of anything: "-to" turns up after a hyphen in ten of one issue's
# compounds and licensed "Ernes-to" and "Al-to", two names broken in half.
# Counting was tried instead and is exactly backwards — "-to" recurs ten times
# while "-powered", "-growing", "-making" and "-product", every one of them a
# real repair, recur once each.
_SECOND_ELEMENT_MIN_CHARS = 3


def second_elements(hyphenated: set[str]) -> set[str]:
    """Every word the book uses AFTER a hyphen, in any compound it writes.

    "seventh-highest" is what tells you "fifth-highest" is a compound and not a
    broken word, even though the book never writes the second one.

    **A form with nothing before its hyphen counts too**, and refusing it was
    built and MEASURED WORSE. The case for refusing: a philosophy book writes
    "φ-ing" for a generic act, φ is a glyph pdfminer cannot read
    (`_drop_unmappable`), and the "-ing" that survives taught that book "ing" is
    a word it puts after a hyphen — so "report-" | "ing" over a line break kept
    its hyphen. Refusing it fixes that ONE word and costs TWO, in two other
    books: a poem sets its dashes as hyphens ("let it season-and often life
    would seem…"), which is where the evidence that "and" follows a dash in that
    book comes from, and refusing it welded "seasonand". Dropping the whole form
    a step earlier, in `build_vocabulary`, is worse again — it also loses "x--y",
    an em dash set as two hyphens, and traded one split word for **fourteen**
    welded ones over the corpus. See
    docs/PDF_GLOSSARY_AND_GLYPHS_INVESTIGATION.md §6.
    """
    return {part for form in hyphenated for part in form.split("-")[1:]
            if len(part) >= _SECOND_ELEMENT_MIN_CHARS}


def undecidable_hyphens(pages: list[list[TextLine]], words: set[str],
                        hyphenated: set[str], seconds: set[str]) -> list:
    """Every line-break hyphen the book's own vocabulary cannot decide.

    The same four questions `_join_hyphenated` asks, in the same order, kept in
    step with it by being written next to it. What comes back is the set where
    all four are silent — where the function guesses — with the words on either
    side, because "mean-" and "time" are undecidable alone and obvious in a
    sentence.
    """
    from app.hyphen_repair import Candidate

    out = []
    for page in pages:
        for above, below in zip(page, page[1:]):
            match = _TRAILING_HYPHEN_RE.search(above.text)
            if not match:
                continue
            tail = re.match(f"[{re.escape(FLOW_MARKS)}\\s]*([^\\W\\d_]+)", below.text)
            if not tail:
                continue
            prefix, suffix = match.group(1), tail.group(1)
            if suffix[:1].isupper() or _letters(prefix) == 1:
                continue
            if f"{prefix}{suffix}".lower() in words:
                continue
            if f"{prefix}-{suffix}".lower() in hyphenated:
                continue
            out.append(Candidate(
                prefix=prefix, suffix=suffix,
                before=" ".join(above.text[: match.start()].split()[-8:]),
                after=" ".join(below.text[tail.end():].split()[:8]),
                rule="keep" if suffix.lower() in seconds else "join",
            ))
    return out


def _join_hyphenated(head: str, tail: str, words: set[str], hyphenated: set[str],
                     seconds: set[str] = frozenset()) -> str:
    """Decide what a line-final hyphen meant, from the book's own vocabulary."""
    match = _TRAILING_HYPHEN_RE.search(head)
    if not match:
        # The hyphen can be on the OTHER side of the break. Nothing here needs
        # deciding — the compound keeps its hyphen either way — but the space
        # this used to insert did not belong: "a patched -up harbour".
        if _LEADING_HYPHEN_RE.match(tail):
            return f"{head}{tail}"
        return f"{head} {tail}"
    tail_word_match = re.match(f"[{re.escape(FLOW_MARKS)}\\s]*([^\\W\\d_]+)", tail)
    if not tail_word_match:
        return f"{head} {tail}"
    prefix = match.group(1)
    suffix = tail_word_match.group(1)
    rest = tail[tail_word_match.end():]
    joined = f"{prefix}{suffix}"
    hyphen_form = f"{prefix}-{suffix}"
    stem = head[: match.start()]

    # A capitalised second element is a compound the author wrote
    # ("Anglo-Saxon"), not a word the typesetter broke — unless the book itself
    # writes the closed form AND the first element is capitalised too, in which
    # case what broke was one capitalised word: "Open-" | "AI" in a magazine
    # that writes OpenAI on every page of the article, "AU-TISM", "FREE-DOM".
    # The first element's case is what keeps this narrow: "post-Medieval" is a
    # lower-case prefix on a capitalised word and stays hyphenated, which is the
    # one case in seven books where the vocabulary alone would have been wrong.
    if suffix[:1].isupper():
        keep = not (prefix[:1].isupper() and joined.lower() in words)
    # Nor does anyone break a word after its first letter — every hyphenation
    # table forbids leaving a single character behind. So a one-letter first
    # element is the author's hyphen too: U-turn, X-ray, e-mail, T-shirt. Left to
    # the vocabulary test this became "Uturned", which no speller will fix
    # because it is not a misspelling of anything.
    elif _letters(prefix) == 1:
        keep = True
    elif joined.lower() in words:
        keep = False
    elif hyphen_form.lower() in hyphenated:
        keep = True
    # This exact compound is unattested, but its SECOND ELEMENT may not be. A
    # book that writes "seventh-highest" tells you "fifth-highest" is a compound
    # without ever writing it. Measured over one issue: of 34 cases the default
    # got 6 right and this gets 28 — "fast-growing", "battery-powered",
    # "suicide-bombing", "by-product", "19th-century" instead of one word each.
    # It is not free: "mean-time", "mid-night" and "Rhine-land" keep a hyphen
    # they should lose, because the book writes other compounds ending in
    # "-time", "-night" and "-land". The trade is 6-for-28 and the same way
    # round on all six books it was checked against.
    elif suffix.lower() in seconds:
        keep = True
    else:
        # Unattested every way. Line-break hyphens vastly outnumber real ones,
        # so joining is the better default — and the alternative leaves a hyphen
        # mid-word, which no language's speller will forgive.
        keep = False
    return f"{stem}{hyphen_form if keep else joined}{rest}"


# ── The pipeline ────────────────────────────────────────────────────────────

def _sample_pages(total: int, count: int) -> list[int]:
    """Page numbers from the middle of the book, where the body text is."""
    if total <= 0:
        return []
    lo, hi = int(total * 0.2), int(total * 0.8)
    if hi <= lo:
        lo, hi = 0, total
    span = max(hi - lo, 1)
    return sorted({lo + int(i * span / max(count - 1, 1)) for i in range(count)}
                  & set(range(total)))


def extract_book(path: str | Path, *, page_numbers: list[int] | None = None,
                 with_images: bool = True,
                 join_display_runs: bool = False,
                 defer_footnotes: bool = False,
                 hoist_masthead: bool = False,
                 on_progress: "Callable[[int, int], None] | None" = None,
                 ) -> ExtractedBook:
    """Read ``path`` into blocks of prose.

    ``on_progress`` is called with ``(pages_read, pages_total)`` as the reading
    loop advances. The denominator is the count this function already takes to
    decide the furniture, so it costs nothing to report; the numerator comes
    from `read_pages`, which is 90–97% of a conversion. Advisory only — an
    exception raised inside a caller's callback would fail an import that has
    nothing wrong with it, so it cannot be allowed to.

    Reads the whole book unless ``page_numbers`` is given, because both the
    hyphenation evidence and the furniture list are properties of the book, not
    of a page.

    ``with_images`` controls only whether pictures are collected alongside;
    ``blocks`` is byte-for-byte the same either way.

    ``join_display_runs`` keeps a centred, multi-line title or heading in ONE
    block — see `_continues_display_run` for why that has to be asked rather
    than assumed, and what it costs on a book. ``defer_footnotes`` carries a
    page's notes to the end of it so they stop cutting the sentence that runs
    across the page turn — see `_defer_footnotes`. ``hoist_masthead`` reads the
    first page's top strip in the order it is printed — see `_hoist_masthead`.

    All three are a paper's flags, and none is a default: each was measured on a
    book and found to cost more than it gave, or to answer a question only a
    paper asks.
    """
    from pdfminer.pdfpage import PDFPage

    path = Path(path)
    with path.open("rb") as handle:
        total_pages = sum(1 for _ in PDFPage.get_pages(handle))

    images: list[PageImage] = []
    discarded: list[str] = []
    dropped: Counter[str] = Counter()
    # A reporting fault must not be an import fault: the callback crosses into
    # the caller's process (a CLI writing a progress line, a test counting
    # calls), and a book that reads perfectly well has no business failing
    # because the thing WATCHING it did.
    tick: Callable[[int], None] | None = None
    if on_progress is not None:
        def tick(done: int) -> None:
            try:
                on_progress(done, total_pages)
            except Exception:  # noqa: BLE001 — advisory channel, never fatal
                logger.debug("extract_book: progress callback failed", exc_info=True)
    pages = read_pages(path, page_numbers,
                       images_out=images if with_images else None,
                       discarded_out=discarded,
                       defer_footnotes=defer_footnotes,
                       dropped=dropped,
                       on_page=tick)
    typo = measure_typography(
        [pages[i] for i in _sample_pages(len(pages), TYPOGRAPHY_SAMPLE_PAGES)] or pages
    )
    pages = _drop_subvisible(pages, typo)
    stamps: set[str] = set()
    furniture = find_furniture(pages, typo, stamps=stamps)
    # …and the head that never recurs, because it changes with the chapter. Not
    # gated on a mode: a page number is a page number in a paper and in a book,
    # and the series is either there in the margins or it is not. See
    # `folio_series` for the book that made this necessary.
    body = _strip_furniture(pages, furniture, typo,
                            folios=folio_series(pages, typo),
                            stamps=stamps, dropped=dropped)
    # Papers only, and gated on the same flag as the deferral it exists to
    # protect — a book's stray digits have not been measured, and `_is_folio`
    # downstream is article-only for the same reason.
    folios_dropped = 0
    if defer_footnotes:
        body, folios_dropped = _drop_folios(body, typo)
    # After the furniture has gone, so the strip that is left is the part no
    # recurrence rule could claim — on the measured paper the journal's own
    # running head and DOI are already struck here, and what remains above the
    # title is the section label and the access badge.
    if hoist_masthead and body:
        body = [_hoist_masthead(body[0]), *body[1:]]
    words, hyphenated = build_vocabulary(body)
    seconds = second_elements(hyphenated)

    blocks: list[Block] = []
    current: list[TextLine] = []
    previous: TextLine | None = None

    def flush(crosshead: bool = False) -> None:
        if not current:
            return
        # `_crosshead_ends` is the only reader in this module that can see a
        # subheading, because what makes one is the FACE and `_looks_like_heading`
        # judges on size and centring alone. Without carrying its answer here the
        # finding was thrown away one line after it was made, and 43 subheadings
        # in one issue came out as ordinary paragraphs.
        # A table is settled before any of the prose rules are asked. Its rows
        # are not sentences: `_block_kind` would grade them on size and centring,
        # and `_join_hyphenated` would read a cell ending in a dash as a word
        # broken over a line end and weld it to the first cell of the next row.
        rows = tuple(line.cells for line in current if line.cells)
        if rows and len(rows) == len(current):
            blocks.append(Block(
                kind="table", cells=rows,
                # The same string the rows carried before they were read as a
                # table, so every counter downstream counts what it always did.
                text=" ".join(line.text for line in current).strip(),
                page=current[0].page,
                size=statistics.median([l.size for l in current]),
                top=current[0].y1, left=current[0].x0))
            current.clear()
            return
        kind = _block_kind(current, typo, crosshead, join_display_runs)
        text = current[0].text
        for line in current[1:]:
            text = _join_hyphenated(text, line.text, words, hyphenated, seconds)
        text = _repair_inline_hyphens(text, words, hyphenated)
        # Did the last line reach its margin's measure — did the note stop here?
        # Asked of the LAST line and of the margin that line stands at, both of
        # which are gone the moment the lines become text. Notes only; see
        # `Block.ends_full`.
        last = current[-1]
        edge = note_edges.get(round(last.x0)) if last.aside_kind == "note" else None
        blocks.append(Block(kind=kind, text=text.strip(), page=current[0].page,
                            size=statistics.median([l.size for l in current]),
                            aside=any(l.aside for l in current),
                            aside_kind=next((l.aside_kind for l in current
                                             if l.aside_kind), ""),
                            inset=all(id(l) in indented_lines for l in current),
                            bullet=current[0].bullet,
                            top=current[0].y1, left=current[0].x0,
                            ends_full=edge is not None
                            and last.x1 >= edge - JUSTIFIED_TOLERANCE))
        current.clear()

    # Each page's own measure — see `page_widths`.
    page_edge = page_widths(body)

    # …and each page's INSET measures: the right edges a block on it was set to
    # that are not the page's own. Per page, because an inset on one page says
    # nothing about the next. See `_inset_measures`.
    page_insets: dict[int, tuple[float, ...]] = {}
    # …and the measure the NOTES are set to, which is neither the page's nor the
    # book's. Per margin and read off the whole book — see `note_measures`.
    note_edges = note_measures(body)
    # …and which FRAME each page is printed on, because a book is not always
    # printed on one. Empty for a book that is — see `page_frames`.
    margins = page_frames(body)
    # …and which pages set their entries flush left and continue them stepped in,
    # where the indent rule reads the middle of an entry as the start of one.
    # See `hanging_indent_pages`.
    hanging = hanging_indent_pages(body, typo, margins)
    # …and the lines a NUMBERED list continues, which that page verdict cannot
    # reach: it needs the whole page to be hanging, and a book's numbered lists
    # sit among its prose. Identity, for `indented_lines`' reason.
    numbered = numbered_item_continuations(body, typo, margins)
    # …and, on a paper only, which type sizes each page leaves RAGGED. The
    # measure rule is a question about text that was set to a measure, and a
    # journal's apparatus is not — see `ragged_sizes` for the corpus numbers
    # that keep this off a book.
    ragged = ragged_sizes(body, typo.body_size) if defer_footnotes else frozenset()
    # …and which LINES those runs are made of, so a finished block can be asked
    # whether all of it was pulled in. Identity, because two lines of a
    # quotation can be equal as values.
    indented_lines: set[int] = set()
    # …and which of those lines is its own item rather than the next line of a
    # wrapped block. Identity for the same reason `indented_lines` uses it.
    per_line: set[int] = set()
    for index, page in enumerate(body):
        if page:
            # …except across the page turn, where a run continues rather than
            # ends. `indented_runs` is what decides that; the neighbours are
            # handed over so it can.
            before = body[index - 1] if index else None
            after = body[index + 1] if index + 1 < len(body) else None
            page_insets[page[0].page] = _inset_measures(page, typo, before, after)
            for run in indented_runs(page, before, after):
                indented_lines.update(id(line) for line in run)
            # …and which of those runs is set one item per line rather than
            # wrapped, which is the one case where the run must NOT be held
            # together. See `per_line_runs`.
            per_line.update(per_line_runs(page, before, after))

    # An aside is a PARENTHESIS in the article, not a place in it. The box a page
    # defers to its foot lands between that page's last line and the next page's
    # first, and left to itself it broke the sentence that ran across the page
    # turn — "…the third-longest pollen inci-" | box | "dence in the country".
    # So the article's place is kept while the aside is read, and restored after.
    # Held OPEN, not merely remembered: closing the paragraph and reopening a new
    # one would leave the two halves in different blocks however the geometry is
    # read, and the word broken across them unrepaired.
    stalled: list[TextLine] = []
    resume: TextLine | None = None
    # A crosshead with no paragraph gap before it is the same shape as a
    # boxed aside — furniture dropped mid-sentence, wherever the column ran
    # out — but it is not one: it carries no `aside_kind`, and it must still
    # flush as `kind="crosshead"` rather than whatever `_block_kind` would
    # call a bare aside. So it gets its own hold-open state, `crosshead_*`,
    # entirely separate from `stalled`/`resume` — an aside can start or end
    # mid-page on `line.aside` regardless of what this is doing, and sharing
    # the variables let a box's own stall/resume silently overwrite a
    # crosshead's stashed paragraph with the box's, losing the paragraph
    # for good. `mid_crosshead` is therefore checked BEFORE `_changes_flow`,
    # not beside it: while it holds, an aside transition on the lines inside
    # the crosshead is not read at all, the same way a table's rows already
    # get no say from the rules below. Once opened, `_crosshead_ends` —
    # unchanged — recognises the close on its own: with `current` isolated to
    # just the crosshead, the resuming body line falls through both its
    # face-comparison branches to the shared face-share and width checks that
    # already close a settled crosshead correctly, one line or a centred two.
    crosshead_stalled: list[TextLine] = []
    crosshead_resume: TextLine | None = None
    mid_crosshead = False
    for page in body:
        for line in page:
            if mid_crosshead:
                # A real crosshead is one line, or two centred on an axis —
                # never more. Capped at 2 so a run of furniture this was
                # never meant to catch (a magazine's "→ ALSO IN THIS
                # SECTION" cross-reference box, which also opens on a
                # heavier, different, short-lined face but never resolves
                # via `_crosshead_ends`) cannot leave `mid_crosshead` stuck
                # for the rest of the book — see
                # docs/PDF_CROSSHEAD_MIDSENTENCE_INVESTIGATION.md.
                if _crosshead_ends(current, line, typo, page_edge,
                                   defer_footnotes) or len(current) >= 2:
                    flush(True)
                    current.extend(crosshead_stalled)
                    previous, crosshead_stalled, crosshead_resume, mid_crosshead = \
                        crosshead_resume, [], None, False
                    # Falls through to ordinary processing below for the
                    # resuming line, exactly as `_changes_flow`'s own resume
                    # does for an aside.
                else:
                    current.append(line)
                    previous = line
                    continue
            elif _changes_flow(previous, line):
                if line.aside:
                    stalled, resume = current[:], previous
                    current.clear()
                else:
                    flush()
                    current.extend(stalled)
                    previous, stalled, resume = resume, [], None
            elif _crosshead_opens(previous, line, typo, page_edge):
                # `_crosshead_opens` already requires `previous` to end on a
                # broken word, the same test that makes `_starts_paragraph`
                # refuse this transition too — so this only fires where
                # nothing else would already have separated the block.
                crosshead_stalled, crosshead_resume = current[:], previous
                current.clear()
                mid_crosshead = True
                current.append(line)
                previous = line
                continue
            # A table opens and closes a block by itself, and none of the prose
            # rules below get a say inside one. Two rows of one grid must not be
            # cut apart by an indent rule that reads a narrow first cell as a
            # paragraph opening, and the prose either side must not be welded to
            # the grid because no rule happened to fire at the seam.
            if bool(line.cells) != bool(previous.cells
                                        if previous is not None else False):
                flush()
            elif line.cells and previous is not None and previous.cells:
                current.append(line)
                previous = line
                continue
            # Asked before the `or` chain rather than inside it: short-circuiting
            # would leave the answer unasked whenever an earlier rule already
            # said yes, and `flush` needs to know which rule ended the block.
            crosshead = _crosshead_ends(current, line, typo, page_edge,
                                        defer_footnotes)
            # A drawn bullet OUTRANKS the display-run veto below, and that is
            # the whole point of reading it: the lines of a bullet list are
            # short, indented and set in the body face, which is the shape
            # `_starts_paragraph` deliberately joins into one block. The mark is
            # the typesetter saying "new item" in the only way this list says
            # it, and nothing in the words repeats it — so it is asked here,
            # beside `crosshead`, rather than inside `_starts_paragraph` where
            # `_continues_display_run` could still veto it.
            if line.bullet or id(line) in per_line or \
                    _apparatus_ends(current, previous, line, typo) or crosshead or \
                    _note_label_opens(previous, line,
                                      note_edges.get(round(previous.x0))
                                      if previous is not None else None) or \
                    (_starts_paragraph(previous, line, typo,
                                       page_insets.get(previous.page, ())
                                       if previous is not None else (),
                                       previous is not None
                                       and id(previous) in indented_lines,
                                       margins, ragged,
                                       previous is not None
                                       and previous.page in hanging
                                       and line.page in hanging
                                       or id(line) in numbered)
                     and not _continues_display_run(
                         current, previous, line, typo,
                         require_centred=not join_display_runs)) or \
                    _crosses_column(previous, line, typo, page_edge):
                flush(crosshead)
            current.append(line)
            previous = line
    flush()
    # A book that ends inside an aside still owes the paragraph it interrupted.
    if stalled:
        current.extend(stalled)
        flush()
    # …and the same debt if it ends inside a crosshead's own stall instead.
    if crosshead_stalled:
        current.extend(crosshead_stalled)
        flush()

    blocks = _join_figure_labels([b for b in blocks if b.text], typo)
    body_lines = {
        page[0].page: sum(1 for l in page
                          if typo.body_size and abs(l.size - typo.body_size) < 0.6)
        for page in body if page
    }
    line_count = sum(len(p) for p in body)
    stats = {
        "lines": line_count,
        "blocks": len(blocks),
        "headings": sum(1 for b in blocks if b.kind == "heading"),
        "lines_per_block": round(line_count / len(blocks), 2) if blocks else 0.0,
        "furniture_lines": len(furniture),
        "signals": list(typo.signals),
        "images": len(images),
        "images_discarded": len(discarded),
        "image_bytes": sum(len(i.data) for i in images),
        # Reported rather than silent, for `_is_folio`'s reason: this is a
        # DELETION, and the receipt is the only place a reader can see it.
        "folios_dropped": folios_dropped,
        # …and the same argument, for the rows the recurrence rule could not
        # reach. Counted separately because they are a different deletion: not a
        # stray page number but a running head, taken out with the number that
        # identified it. See `folio_series`.
        "running_heads_dropped": dropped["running_head"],
        # …and the publisher's own mark, struck on the stamp path — a
        # per-chapter DOI, a copyright line, an image credit. Counted apart
        # from the running heads because the evidence is different: those are
        # identified by the page number they carry, these by recurring while
        # saying something prose does not say. See `_is_publisher_mark`.
        "publisher_marks_dropped": dropped["publisher_mark"],
        # …and the two removals that happen while the page is still being READ,
        # before any of the above has a page to work on. Counted here rather
        # than put on the import receipt, and that is a judgement about reach
        # rather than about importance: across the 57-book corpus the first
        # fires on 8 books and the second on 1, and a book where either is more
        # than a trace is refused outright by `app/pdf_classify.py` before it is
        # registered. The log line below is where a conversion that surprises
        # somebody can be asked what it took out.
        "unmappable_glyphs_dropped": dropped["unmappable_glyph"],
        "drawn_signs_dropped": dropped["drawn_sign"],
    }
    logger.info(
        "pdf_extract: %s — %d lines → %d blocks (%.2f lines/block) via %s; "
        "%d picture(s) kept, %d discarded; %d unreadable glyph(s) and "
        "%d drawn sign(s) removed",
        path.name, line_count, len(blocks), stats["lines_per_block"],
        ",".join(typo.signals) or "NO SIGNALS", len(images), len(discarded),
        stats["unmappable_glyphs_dropped"], stats["drawn_signs_dropped"],
    )
    return ExtractedBook(blocks=blocks, typography=typo, furniture=sorted(furniture),
                         hyphen_candidates=undecidable_hyphens(
                             body, words, hyphenated, seconds),
                         pages=total_pages, stats=stats, images=images,
                         discarded_images=discarded, body_lines=body_lines)
