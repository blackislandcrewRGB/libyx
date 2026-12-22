"""The chunked term pass — ask for terms alone, over the whole book, in slices.

Three measurements from session 209 shape every choice here
(docs/LONG_SERIES_SCALE_INVESTIGATION.md §8, §9, §11):

1. **Pass 1a is output-starved on terms, not on names.** Asked for names, terms,
   idiomatic phrases and name forms at once, `claude-haiku-4-5` returned 38 terms
   on *Orchards of the Moon*. Asked for terms ALONE, with the known names listed
   as already covered, the same model on the same 128 722 characters returned
   **73, of which 71 carried a target rendering** — against 21 of 38. Nearly
   double the entries and the working channel filled almost completely.

2. **Narrowing the question does not rescue the input scaling.** The same narrow
   ask over 3.4× the text collapsed to 21 terms. The broad ask degrades the same
   way (58 → 19). Whatever this is, it is a property of how much text is in the
   prompt, not of how broad the question is — so the answer is more calls over
   smaller slices, never a bigger slice. That is the whole reason this module
   chunks.

3. **The scanner cannot do this job.** It reads 100 % of the prose but only sees
   capitalised tokens, and half of all glossary terms are lowercase; 63.6 % of
   those are ordinary English words used as terms of art (`bench`, `chisel`,
   `finish`). No dictionary or frequency rule separates them from prose. Terms
   need semantics, which means a model.

**The exclusion list is strings, never a category.** Telling a model to "ignore
proper nouns" would lose exactly the class that belongs in TERMS — `Moon's
Spawn`, `The Bridgeburners`, an inn called `The Black Swan` — which is D-248
Exp 3's routing behaviour and the most valuable thing Pass 1a produces. The
prompt lists the actual strings already held and says so explicitly.

Not wired on by default when this was written: it is one call per ~130 k
characters, so a doorstopper costs ten. D-285 made it unconditional — the books
where it is not worth the money are the books where the glossary itself is not.

**It reads the whole book, and that is new (session 217).** An entry ceiling used
to stop the pass part-way; see the note by `_MAX_CHUNKS` for what it cost and
what bounds this instead.

**It also SORTS now, and that is newer still (session 221, variant D of
docs/PASS1A_TERM_SCOPE_INVESTIGATION.md).** Pass 1a no longer decides NAME vs
TERM — it returns every proper noun as a name and this pass, reading 100 % of the
prose rather than a 5.7–30 % head-biased sample, hands the sense-bearing ones
back with a target form. Those used to be dropped on the floor: a name coming
back matched `blocked` and was counted as a duplicate, rendering and all. D-302
measured that bucket at **305 of 545 proposals** on *Orchards of the Moon*, so the
verdict was already bought and paid for. Promotion costs no extra call.

That the routing decision MOVED rather than appeared is the whole safety
argument. Under `name_policy="auto"` Pass 1a used to route `The Black Swan` into
TERMS with a prompt clause and no code guard at all; this does the same thing
with four (`_promotion_verdict`, `_apply_promotions`). Declining to promote would
be the behaviour change — which is why the D-255 objection that gates
`name_routing.route_sense_bearing_names` to `domesticate` does not reach here:
that pass MANUFACTURES the keep-vs-translate question by asking it, and this one
does not ask.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Slice size, in source characters. 128 722 is the size the measurement above
# used, and 436 301 is the size at which the same ask collapsed; this sits at the
# measured-good end rather than between them, because the failure is silent —
# a slice that is too large returns fewer entries, not an error.
_CHUNK_CHARS = 130_000
# A monster book must not quietly run fifty calls. Overflow is logged, never
# dropped in silence. MEASURED inert: 0 of 90 books in the reference library
# exceed it (median 4 slices, the two largest land on exactly 12), so it is a
# guard against a pathological input rather than a limit on real books.
_MAX_CHUNKS = 12

# There was a third bound here — `_MAX_ADDED = 400`, a ceiling on entries this
# pass may add — and it is gone. It is worth saying why, because the shape it
# had is one to avoid rebuilding.
#
# It was not a trim. It was a `break` out of the slice loop, so it stopped the
# pass from READING rather than bounding what it KEPT — and slices run front to
# back, so it always dropped the END of the book. On *Orchards of the Moon*, the
# book this module was built and measured on, a real run logged "stopping at
# slice 10 of 11 — 400 entries added". The final eleventh was never proposed.
# Late-introduced invented vocabulary is the class D-285 justifies this pass
# with, and it is the class that cap deleted first. It also could not tell a
# good entry from a bad one: first-come-first-served by position, so the ~10 %
# noise from the opening chapters was kept at full price while a genuine coinage
# in the last chapter was not. Reading that last slice would have cost one call.
#
# Its stated justification rested three times on a 40-entry render cap ("so most
# of the gain is storage"). D-279 raised that to 120 and D-285 to 400, so every
# entry this pass adds is now a candidate for the prompt and every one it fails
# to add is one the model will never see.
#
# What bounds the pass now, measured rather than asserted
# (docs/TERM_PASS_BOUNDS_INVESTIGATION.md):
#   - the slice cap above — at most 12 calls;
#   - each call's own 16 000-token answer;
#   - downstream, the occurrence floor (67 % of stored terms survive it, median)
#     and `_RENDER_MAX_TERMS = 400`, which trims 0 of 69 glossaries in the
#     library — the largest survivor count is 292.
# Observed yield is ~44 entries per slice at the richest end of the library, so
# 12 slices lands around the 534 that book already stores today.


class _TermPassEntry(BaseModel):
    """Mirrors `glossary.TermEntry`, declared locally for the same reason
    `glossary_candidates.CandidateEntry` is: importing it at module level would
    close a cycle, and the schema has to exist before the call is built."""
    term: str
    description: Optional[str] = None
    suggested_translation: Optional[str] = None


class _TermPassResult(BaseModel):
    terms: list[_TermPassEntry] = Field(default_factory=list)


_SYSTEM = """\
You are a senior literary analyst preparing a translator's brief for a novel.
Your output is a JSON object listing ONLY the book's TERMS.

TERMS — anything that must read the same way every time AND carries a meaning
the reader is supposed to receive. Two kinds: (a) recurring domain-specific or
stylistically important words, especially invented or author-coined terms (a
fantasy/sci-fi neologism, a concept unique to the book); (b) proper nouns built
from ordinary words whose sense matters — an inn called "The Black Swan", a
place called "Bear Tower", a group called "the Silent Order". For each: the
term, a brief description, and the target-language rendering the translation
should use consistently.

Include lowercase coinages, and ordinary words the book uses as terms of art —
those are the entries most often missed. Give the singular form; do not return
a separate entry for the plural.

Do NOT return plain character, place or organisation names that carry no meaning
for the reader to receive.{names_note}
"""

# The clause that stops being true when the user turns names off. "Handled
# separately" describes a pass that then does not run, and a prompt asserting
# something untrue about the rest of the pipeline is the shape this repo keeps
# finding in its UI. The instruction itself is unchanged either way — a user who
# asked for terms only does not want plain names in their glossary — so only the
# justification moves.
_NAMES_HANDLED_ELSEWHERE = " Those are handled separately."
_NAMES_NOT_COLLECTED = " This book's glossary does not collect them at all."

_EXCLUSION_HEADER = (
    "\n\nALREADY COVERED — these exact strings are already in the glossary. "
    "This is a list of strings, not a category: a name built from ordinary "
    "words that is NOT listed below still belongs in your answer.\n"
)
# TWO lists under that header, because the two are no longer the same question.
#
# Terms keep the old instruction: we hold them, do not say them again.
#
# Names get a DOOR instead of a wall, and that is the whole of D's design. Pass
# 1a no longer sorts NAME from TERM (`glossary.build_fast_system_prompt`), so
# every sense-bearing proper noun arrives here filed as a name. Telling the model
# to suppress those would suppress exactly the verdict this pass now exists to
# collect.
#
# **The prompt half is a bonus, never the mechanism.** D-276 measured an
# exclusion clause inert 13/13 across twelve runs including three rewrites, so
# the promotion below is enforced in code over whatever comes back — the model
# returning a name it was told about is the SIGNAL, not a failure to obey.
_EXCLUSION_TERMS_HEADER = "\nTerms already recorded — do not return these:\n"
_EXCLUSION_NAMES_HEADER = (
    "\nNames already recorded as plain labels. Return one of these ONLY if it is "
    "built from ordinary words whose sense the reader is supposed to receive — an "
    "inn called \"The Black Swan\", a group called \"the Silent Order\" — and give "
    "its target-language form. A person's name is a label even when it is built "
    "from ordinary words; leave those out.\n"
)
# Bound the exclusion list itself — it is prompt input like anything else, and
# the tail of a long list is the least likely to be re-proposed anyway.
_MAX_EXCLUSIONS = 400

# The term pass's output ceiling. Named for the same reason PASS1B_MAX_TOKENS
# is: the batch request and the realtime call must quote the same room, or a
# batch that truncates where realtime did not reads as batching having changed
# the answer.
TERM_PASS_MAX_TOKENS = 16000


def chunk_prose(chapters: list[str], chunk_chars: int = _CHUNK_CHARS) -> list[str]:
    """Group whole chapters into slices of at most `chunk_chars`.

    Chapter boundaries, not character offsets: a slice that starts mid-sentence
    asks the model to judge terminology it has no context for, and chapters are
    the unit the rest of the pipeline already thinks in. A single chapter longer
    than the budget becomes its own slice rather than being split — over-long is
    the failure mode measured as *silent*, so it is logged.
    """
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for chapter in chapters:
        if not chapter.strip():
            continue
        if current and size + len(chapter) > chunk_chars:
            chunks.append("\n\n".join(current))
            current, size = [], 0
        current.append(chapter)
        size += len(chapter)
        if size > chunk_chars:
            logger.info(
                "Term pass: a single chapter of %d chars exceeds the %d-char "
                "slice budget on its own", size, chunk_chars,
            )
            chunks.append("\n\n".join(current))
            current, size = [], 0
    if current:
        chunks.append("\n\n".join(current))
    return chunks


# Leading articles the same entity is returned with and without. MEASURED on the
# end-to-end run: 6 of 288 terms were an article apart from another entry — `the
# Rope` beside `Rope`, `the Imperial Warren` beside `Imperial Warren`. Source-side
# only, so English; a term is always in the source language here.
_LEADING_ARTICLES = ("the ", "a ", "an ")


def _bare(key: str) -> str:
    """`key` without a leading article. `the rope` and `rope` are one entity."""
    for article in _LEADING_ARTICLES:
        if key.startswith(article):
            return key[len(article):].strip()
    return key


def _dedupe_keys(term: str) -> set[str]:
    """Every lowercased form that should count as "already have this".

    Article and plural folded together: the measured collisions were one of each
    (`the Rope`/`Rope`, `Warren`/`Warrens`), and both cost a slot at the prompt's
    40-term cap to say one thing twice.
    """
    key = term.strip().lower()
    out: set[str] = set()
    for variant in (key, _bare(key)):
        if variant:
            out |= _plural_twins(variant)
    return out


def _plural_twins(key: str) -> set[str]:
    """Crude singular/plural variants of a lowercased key.

    MEASURED on the run that motivated this module: 73 returned terms included
    `Warren`/`Warrens`, `Hound`/`Hounds`, `Ascendant`/`Ascendants` — three pairs
    in the visible sample alone. Each pair spends two of the prompt's 40 term
    slots saying one thing. English-shaped and deliberately so; the source
    language is English in every measured case, and a wrong guess here costs one
    duplicate rather than a missing entry.
    """
    out = {key}
    if key.endswith("ies") and len(key) > 4:
        out.add(key[:-3] + "y")
    if key.endswith("es") and len(key) > 3:
        out.add(key[:-2])
    if key.endswith("s") and len(key) > 2:
        out.add(key[:-1])
    else:
        out.update({key + "s", key + "es"})
    return out


def _display_exclusions(glossary) -> tuple[list[str], list[str]]:
    """The already-held strings AS THE GLOSSARY SPELLS THEM, deduped, in order.

    Returns (names, terms) APART, because the prompt now asks a different
    question of each — a wall for terms, a door for names. Returned as two lists
    rather than one flat one so the caller cannot reassemble them in the wrong
    order by accident: the cap below still spends its budget on names first.

    Names first, unchanged from when this returned one list: they are the bulk of
    what the model would otherwise re-propose, and if the list has to be
    truncated the terms are the ones already carrying a rendering — so losing
    them from the exclusion costs a duplicate, while losing a name now costs a
    routing verdict this pass cannot get any other way.
    """
    names: list[str] = []
    terms: list[str] = []
    seen: set[str] = set()
    for value in list(getattr(glossary, "names", None) or []):
        text = (value or "").strip() if isinstance(value, str) else ""
        if text and text.lower() not in seen:
            seen.add(text.lower())
            names.append(text)
    for entry in list(getattr(glossary, "terms", None) or []):
        text = (getattr(entry, "term", "") or "").strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            terms.append(text)
    return names, terms


def _promotion_verdict(rendering: str, key: str) -> str:
    """"promote" | "no_form" | "essay", for a name the model returned as a term.

    The three rules are `name_routing.route_sense_bearing_names`' verbatim, and
    deliberately so — that function performs this exact mutation, and two copies
    of a safety rule is how one of them stops matching the measurement it came
    from. Each rule has one:

    * **essay** — the cheap tier returned 190 characters of justification for
      `Matachin Tower`. Unusable as a frozen form, and unusable is worse than
      absent, because it displaces the name from NAMES.
    * **no_form** — a rendering identical to the source is a keep-as-is answer,
      and D-256 measured manufactured keep-instructions as harmful rather than
      neutral. A name with nothing to say stays a name; promotion buys exactly
      the rendering channel, so an entry with no rendering buys nothing.
    """
    from app.name_routing import _MAX_RENDERING_CHARS

    if len(rendering) > _MAX_RENDERING_CHARS:
        return "essay"
    if not rendering or rendering.casefold() == key:
        return "no_form"
    return "promote"


def _apply_promotions(glossary, promotions: list, promoted_keys: set[str]) -> list:
    """Move promoted names out of `names` and hand them back for `terms`.

    AT THE END, not per slice, for two reasons that both bite. The share
    backstop is a whole-run property — applying it per slice would let twelve
    slices move six times the cap between them. And a name promoted in slice 3
    is still in the `blocked` set slice 7 matches against, so the loop must be
    able to see the old shape while it runs.

    Returns the promotions to store, or [] if the backstop refused them all.
    """
    from app.name_routing import _MAX_MOVED_SHARE

    if not promotions:
        return []
    names = [n for n in (getattr(glossary, "names", None) or [])
             if isinstance(n, str) and n.strip()]
    if len(promotions) > len(names) * _MAX_MOVED_SHARE:
        logger.warning(
            "Term pass: %d of %d name(s) would be routed into TERMS — above the "
            "%.0f %% backstop, so none are. This is not a normal result.",
            len(promotions), len(names), _MAX_MOVED_SHARE * 100,
        )
        return []
    glossary.names = [n for n in (getattr(glossary, "names", None) or [])
                      if not (isinstance(n, str)
                              and n.strip().lower() in promoted_keys)]
    # The name's FORM has to follow it. This pass runs BEFORE
    # `top_up_name_renderings`, so nothing will create one for a promoted entry —
    # but Pass 1a may already have, and on a non-Latin target that leaves one
    # entity carrying two instructions that can disagree. D-280 is the same
    # lesson from the other direction: an audited-away name stayed in the prompt
    # through exactly this channel.
    renderings = list(getattr(glossary, "name_renderings", None) or [])
    if renderings:
        kept = [r for r in renderings
                if (getattr(r, "source", "") or "").strip().lower()
                not in promoted_keys]
        if len(kept) != len(renderings):
            logger.info(
                "Term pass: dropped %d name rendering(s) whose name moved into "
                "TERMS — the term's own form governs it now",
                len(renderings) - len(kept),
            )
            glossary.name_renderings = kept
    return promotions


@dataclass
class TermPassPlan:
    """Everything decided BEFORE the first slice is sent.

    Split out of `run_term_pass` so the realtime loop and the batch submitter
    build the identical request from the identical state. The alternative — a
    second copy of the exclusion list, the cap, the prompt assembly and the
    dedupe keys — is four measured decisions (D-300, D-302, D-311 and the
    render floor) duplicated into a path nobody re-measures.

    `system_prompt` is built once and never changes across slices; that is not
    an implementation detail but the property D-300 measured (the ALREADY
    COVERED list never learns what this pass itself finds) and the reason the
    slices can be sent in parallel at all.
    """

    chunks: list[str]
    system_prompt: str
    blocked: set[str]
    listed: set[str]
    held_unsent: set[str]
    name_by_key: dict[str, str]
    known_count: int
    sent_count: int
    held_count: int
    book_title: str = ""

    def user_content(self, index: int) -> str:
        """The user message for slice `index` (1-based), as both paths send it."""
        return ((f"Book: {self.book_title}\n\n" if self.book_title else "")
                + f"Part {index} of {len(self.chunks)}:\n\n"
                + self.chunks[index - 1])


def term_pass_slices(chapters: list[str]) -> list[str]:
    """The slices this pass will actually send, for a book's chapters.

    Extracted from `prepare_term_pass` so the COST ESTIMATE can ask the same
    question the pass answers, instead of dividing a character total by
    `_CHUNK_CHARS` and hoping.

    The two are not the same number, and the gap is not a rounding error:
    `chunk_prose` packs WHOLE CHAPTERS, so a slice closes early whenever the
    next chapter will not fit — measured over 90 library books, 18 of them need
    more slices than `ceil(chars / _CHUNK_CHARS)` says. And the estimate was
    dividing the wrong total anyway (see `termPassChunks` in src/main.ts): the
    XHTML byte size including markup, which runs 1.4x–2.3x the prose it
    contains. Together those over-quoted 50 of 90 books and under-quoted 5.

    `_is_prose_chapter` and the `_MAX_CHUNKS` cap are part of the answer, not
    decoration — a book is not sliced on its front matter, and a monster book
    does not run fifty calls. An estimate that skipped either would be a
    different question with the same name.
    """
    from app.glossary import _is_prose_chapter

    prose = [c for c in chapters if _is_prose_chapter(c)] or list(chapters)
    if not prose:
        return []

    chunks = chunk_prose(prose)
    if len(chunks) > _MAX_CHUNKS:
        logger.info(
            "Term pass: %d slices needed, running the first %d "
            "(%d slice(s) of the book not read by this pass)",
            len(chunks), _MAX_CHUNKS, len(chunks) - _MAX_CHUNKS,
        )
        chunks = chunks[:_MAX_CHUNKS]
    return chunks


def prepare_term_pass(
    chapters: list[str],
    glossary,
    target_language: str,
    *,
    name_policy: Optional[str] = None,
    book_title: str = "",
    collects_names: bool = True,
) -> "TermPassPlan | None":
    """Slice the book and build the one prompt every slice shares.

    Returns None when there is nothing to read, which both callers treat as
    "this pass adds nothing" rather than as an error.
    """
    from app.glossary import _name_policy_extraction_instruction
    from app.glossary_candidates import known_entries

    chunks = term_pass_slices(chapters)
    if not chunks:
        return None

    known = known_entries(glossary)          # lowercased — for matching
    # Two sets, and the difference between them is the whole measurement below.
    # `listed` is what the model WAS TOLD about; `blocked` is everything we hold
    # and grows with what this pass finds. A drop in both means the model ignored
    # a list it was handed. A drop only in `blocked` means it re-found something
    # it was never told about — either an earlier slice's find (the list never
    # learns) or an entry that was held but not sent.
    #
    # `listed` used to be built from `known`, which made it a superset of the
    # listing rather than a copy of it, in two ways that both inflate
    # `dupes_listed` — the number this instrument exists to weigh against
    # `dupes_found`. Entries past the cut-off below were counted as
    # prompt-disregard although the model never saw them, and so were
    # `name_renderings` sources, which `known_entries` holds and
    # `_display_exclusions` does not send at all.
    blocked: set[str] = set()
    for key in known:
        blocked |= _dedupe_keys(key)

    # The LIST SENT TO THE MODEL uses the original spellings. `known_entries`
    # lowercases for matching, and sending `whiskeyjack` back would both read as
    # a different entity and quietly suggest the glossary holds it in that form.
    held_names, held_terms = _display_exclusions(glossary)
    # Names first, terms truncated first — the budget is shared, and the cap is
    # spent on the list that now carries the routing question.
    sent_names = held_names[:_MAX_EXCLUSIONS]
    sent_terms = held_terms[:max(0, _MAX_EXCLUSIONS - len(sent_names))]
    held, sent = held_names + held_terms, sent_names + sent_terms
    if len(held) > len(sent):
        # The chunk cap above logs when it bites; this one did not, and a cap
        # that trims in silence reads downstream as "everything was covered".
        logger.info(
            "Term pass: exclusion list capped at %d of %d held entr(ies) — "
            "%d not sent, so a re-proposal of those counts as unseen, not as "
            "the model disregarding the list",
            len(sent), len(held), len(held) - len(sent),
        )
    listed: set[str] = set()
    for text in sent:
        listed |= _dedupe_keys(text.lower())
    listing = ""
    if sent_names:
        listing += _EXCLUSION_NAMES_HEADER + ", ".join(sent_names) + "\n"
    if sent_terms:
        listing += _EXCLUSION_TERMS_HEADER + ", ".join(sent_terms) + "\n"
    system_prompt = (
        _SYSTEM.format(names_note=(_NAMES_HANDLED_ELSEWHERE if collects_names
                                   else _NAMES_NOT_COLLECTED))
        + f"\n\nTarget language: {target_language}"
        + _name_policy_extraction_instruction(name_policy)
        + (_EXCLUSION_HEADER + listing if listing else "")
    )

    # The names this pass may re-sort, keyed by EXACT lowercased spelling.
    # `_dedupe_keys`' article/plural fold is deliberately NOT reused here: it
    # decides whether something is a duplicate, where a wrong guess costs one
    # repeated entry, while this decides whether to MOVE an entry, where a wrong
    # guess gets a character's name translated in every chapter of the book.
    name_by_key: dict[str, str] = {}
    for value in (getattr(glossary, "names", None) or []):
        text = (value or "").strip() if isinstance(value, str) else ""
        if text:
            name_by_key.setdefault(text.lower(), text)

    return TermPassPlan(
        chunks=chunks, system_prompt=system_prompt, blocked=blocked,
        listed=listed, held_unsent=blocked - listed, name_by_key=name_by_key,
        known_count=len(known), sent_count=len(sent), held_count=len(held),
        book_title=book_title,
    )


class TermPassResults:
    """Accumulates slice answers, then mutates the glossary once.

    Holds the counters the log line reports, which are not bookkeeping: D-302
    used them to reject P3, and D-311 fixed two skews in them. A second
    implementation of this accounting in the batch path would be a second set of
    numbers to trust.

    Order matters and is preserved by the caller: `blocked` grows as slices are
    absorbed, so a term found in slice 1 blocks a repeat in slice 5. Absorbing
    the batch's answers in slice order therefore gives the identical result to
    the realtime loop — which is what makes the two paths comparable at all.
    """

    def __init__(self, plan: TermPassPlan):
        from app.glossary import TermEntry  # noqa: F401  (used in absorb)

        self.plan = plan
        self.blocked = set(plan.blocked)
        self.added: list = []
        self.promotions: list = []
        self.promoted_keys: set[str] = set()
        self.proposed = 0
        self.dupes_listed = 0
        self.dupes_unsent = 0
        self.dupes_found = 0
        self.blanks = 0
        self.declined_no_form = 0
        self.declined_essay = 0

    def absorb(self, out) -> None:
        """One slice's answer."""
        from app.glossary import TermEntry, split_single_answer

        plan = self.plan
        self.proposed += len(out.terms or [])
        for entry in (out.terms or []):
            term = (entry.term or "").strip()
            key = term.lower()
            if not term:
                self.blanks += 1
                continue
            keys = _dedupe_keys(term)
            if self.blocked & keys:
                # A name coming back is a ROUTING VERDICT before it is a
                # duplicate — but only if it earns one. A declined promotion
                # falls through to the accounting below, because a name returned
                # with nothing usable on it IS the model disregarding the list.
                source_name = plan.name_by_key.get(key)
                if source_name is not None and key not in self.promoted_keys:
                    rendering, extra = split_single_answer(
                        entry.suggested_translation)
                    rendering = (rendering or "").strip()
                    verdict = _promotion_verdict(rendering, key)
                    if verdict == "promote":
                        description = (entry.description or "").strip() \
                            or "routed from names"
                        if extra:
                            description = f"{description}. {extra}".strip(". ")
                        self.promoted_keys.add(key)
                        self.promotions.append(TermEntry(
                            term=source_name,
                            description=description,
                            suggested_translation=rendering,
                        ))
                        continue
                    if verdict == "essay":
                        self.declined_essay += 1
                    else:
                        self.declined_no_form += 1
                # Order matters: `listed` ⊆ `held_unsent`'s complement by
                # construction, and both are subsets of the starting `blocked`.
                # Anything left is something a previous slice of THIS pass added.
                if plan.listed & keys:
                    self.dupes_listed += 1
                elif plan.held_unsent & keys:
                    self.dupes_unsent += 1
                else:
                    self.dupes_found += 1
                continue
            rendering, extra = split_single_answer(entry.suggested_translation)
            rendering = (rendering or "").strip()
            description = (entry.description or "").strip() or "term pass"
            if extra:
                description = f"{description}. {extra}".strip(". ")
            # An answer identical to the source is a keep-vs-translate decision,
            # and D-249/D-256 put that with name_policy and the user. Stored as a
            # blank it reads downstream as "preserve exactly", which is the
            # behaviour that stayed consistent in §9.14's OFF arm.
            if rendering.casefold() == key:
                rendering = ""
            self.blocked |= keys
            self.added.append(TermEntry(
                term=term,
                description=description,
                suggested_translation=rendering or None,
            ))

    def finish(self, glossary) -> int:
        """Mutate the glossary and log. Returns how many terms were ADDED."""
        plan = self.plan
        # One sentence for both exits, so the two cases cannot drift apart. Reads:
        #   … 1240 proposed → 402 new, 20 already on the list we sent,
        #     0 already held but not sent, 818 already found by an earlier slice
        # and the last number is P3's answer — how much of the answer budget went on
        # restating what this pass had already produced but never told the model.
        # The third is printed even at zero: it is the term this instrument was
        # silently folding into the first, and a term that only appears when it is
        # non-zero is a term nobody checks for.
        promoted = _apply_promotions(glossary, self.promotions,
                                     self.promoted_keys)
        waste = (
            f"{self.proposed} proposed → {len(self.added)} new, "
            f"{len(promoted)} routed from names, "
            f"{self.dupes_listed} already on the list we sent, "
            f"{self.dupes_unsent} already held but not sent, "
            f"{self.dupes_found} already found by an earlier slice"
            + (f", {self.blanks} blank" if self.blanks else "")
        )
        # The two declines are printed together and only when one of them fired.
        # They are not a fifth cause — those proposals are already counted in the
        # three buckets above — but they are the reading that says whether the
        # routing channel is quiet because the model has nothing to route or because
        # it is answering in a shape the guards reject.
        if self.declined_no_form or self.declined_essay:
            waste += (f"; {self.declined_no_form} name(s) offered no form, "
                      f"{self.declined_essay} answered with commentary")

        if not self.added and not promoted:
            logger.info("Term pass: %d slice(s) read, nothing new (%s)",
                        len(plan.chunks), waste)
            return 0

        # Found first, re-sorted second — the order is cosmetic (`_rank_glossary`
        # sorts by occurrence downstream) but stable, so a diff of two runs reads.
        glossary.terms = list(getattr(glossary, "terms", None) or []) \
            + self.added + promoted
        with_form = sum(1 for t in self.added
                        if (t.suggested_translation or "").strip())
        logger.info(
            "Term pass: %d slice(s) → +%d term(s), %d carrying a rendering, "
            "%d name(s) routed into TERMS "
            "(%d already known, %d of them sent as exclusions; %s)",
            len(plan.chunks), len(self.added), with_form, len(promoted),
            plan.known_count, plan.sent_count, waste,
        )
        return len(self.added)


async def run_term_pass(
    chapters: list[str],
    glossary,
    model: str,
    target_language: str,
    *,
    name_policy: Optional[str] = None,
    book_title: str = "",
    failure_log_path: Optional[Path] = None,
    collects_names: bool = True,
    should_stop=None,
) -> int:
    """Find the terms Pass 1a's sample and breadth missed. Mutates `glossary`.

    Two mutations, not one: it APPENDS terms it found, and it MOVES names the
    model hands back with a usable target form into `terms` (see the module
    docstring). Returns how many terms were **added** — promotions are not
    additions, they are a re-sort of entries the glossary already had, and
    folding them into one number would report a glossary that grew when it did
    not. The log line carries both.

    Best-effort throughout: a book whose extraction succeeded must never fail
    because this did, so a chunk that raises is logged and the remaining chunks
    still run.

    The preparation and the accounting live in `prepare_term_pass` and
    `TermPassResults` so the batch path can send the identical requests and
    absorb them through the identical rules; this function is now the realtime
    loop between the two.
    """
    from app.glossary import _call_json_schema

    plan = prepare_term_pass(
        chapters, glossary, target_language, name_policy=name_policy,
        book_title=book_title, collects_names=collects_names)
    if plan is None:
        return 0

    results = TermPassResults(plan)
    for index in range(1, len(plan.chunks) + 1):
        # G1 — the widest fan-out in the extraction, and the reason a cancel
        # during the glossary phase could cost so much: one call per 130 k
        # characters, a median of 4 and a measured maximum of 11 over 40 real
        # books. Checked between slices, so a cancel stops at the next
        # boundary and `finish` still folds in whatever already came back.
        if should_stop is not None:
            try:
                stop = await should_stop()
            except Exception:  # noqa: BLE001 — a broken flag must not sink it
                stop = False
            if stop:
                logger.info(
                    "Term pass: cancelled after %d/%d slice(s) — keeping what "
                    "they returned", index - 1, len(plan.chunks),
                )
                break
        try:
            out = await _call_json_schema(
                model=model,
                system_prompt=plan.system_prompt,
                user_content=plan.user_content(index),
                schema=_TermPassResult.model_json_schema(),
                schema_name="TermPassResult",
                max_tokens=TERM_PASS_MAX_TOKENS,
                caller="run_term_pass",
                validate_with=_TermPassResult,
                max_validation_retries=1,
                failure_log_path=failure_log_path,
            )
        except Exception as exc:
            logger.warning(
                "Term pass: slice %d/%d failed (%s) — continuing with the rest",
                index, len(plan.chunks), exc,
            )
            continue
        results.absorb(out)

    return results.finish(glossary)
