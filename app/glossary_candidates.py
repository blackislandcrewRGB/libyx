"""Option I — the deterministic candidate pass.

Pass 1a reads a 30 % sample of the book and skips recurring entities even inside
what it read: measured across the library, 34 of 64 books have at least one
capitalised multi-word entity occurring 10+ times with no token anywhere in the
glossary, and **76 % of those were present in the text the extractor did read**
(docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §4.1). Raising the input cap therefore
recovers at most a quarter of the misses.

This closes the rest from the other side. A pure-code generator ranks capitalised
n-grams over **100 % of the prose**, everything Pass 1a already returned is
subtracted, and the survivors go to the model as a *classification* task — name,
term, or discard. Measured: **100 % recall on the recurring entities the model
misses at top-300**, for ~870 input tokens against Pass 1a's ~30 000 (§9.7).

It is additive, not a replacement: the generator only sees capitalised tokens and
a large share of TERMS are lowercase coinages (`atramen`, `averil`, `skin in the
game`), so it recovers just 78 % of the frequent entries Pass 1a already finds.

Two things that look like missing pieces and are not:

* **No deterministic pre-filters.** An earlier design had four (calendar words,
  all-caps headings, repeated tokens, maximal-phrase). Measured, the classifier
  discarded **307/307 and 197/197** junk probes on two model tiers unaided
  (§9.7), so they would be code earning nothing.
* **Sentence-initial occurrences are discarded** *unless the token is proven a
  proper noun by its mid-sentence behaviour*, because every ordinary word is
  capitalised there — and the abbreviation guard below is load-bearing, not
  defensive: without it the period in `Mr. Polly` makes `Polly` look
  sentence-initial and *The History of Mr Pardew* loses its title character.
  Discarding them unconditionally cost 45 % of this function's misses on the
  67-book library; the rescue took name recall **88.5 % → 93.5 %**
  (docs/LONG_SERIES_SCALE_INVESTIGATION.md §9).
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Word-like token: letters plus internal apostrophes/hyphens. No digits, so
# "Chapter 12" and years never become candidates.
_TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*", re.UNICODE)

# Lowercase words that may sit *inside* a multi-word proper noun.
_CONNECTORS = frozenset({
    "of", "the", "and", "de", "del", "della", "di", "da", "van", "von",
    "la", "le", "les", "du", "des", "el", "al", "bin", "ibn", "op", "ten",
    "ter", "on", "in", "for", "at", "a",
})

# Abbreviations whose trailing period does NOT end a sentence.
_ABBREV = frozenset({
    "mr", "mrs", "ms", "dr", "st", "jr", "sr", "prof", "capt", "lt", "col",
    "gen", "sgt", "rev", "hon", "esq", "vs", "etc", "no", "fig", "vol", "pp",
    "ed", "dept", "co", "inc", "ltd", "mt", "ft", "ave", "blvd", "approx",
    "cf", "al", "viz", "sen", "gov", "pres", "supt", "adm", "maj", "cpl",
})

# Single words that are never entities however often they recur mid-sentence.
_SINGLE_STOP = frozenset({
    "i", "o", "oh", "ah", "ay", "aye", "yes", "no", "well", "but", "and",
    "the", "a", "an", "he", "she", "it", "they", "we", "you", "his", "her",
    "him", "their", "that", "this", "there", "then", "so", "why", "what",
    "who", "when", "how", "now", "god", "lord", "sir", "madam", "ma'am",
    "mr", "mrs", "ms", "dr", "st", "mister", "miss",
})

_TERMINATOR_RE = re.compile(r"[.!?…]")
_POSSESSIVE_RE = re.compile(r"['’]s$", re.IGNORECASE)
_CONTRACTION_RE = re.compile(r"['’](m|ll|ve|d|re|t)$", re.IGNORECASE)

# Longest phrase built. 4 covers "The River of Salt"-shaped names without the
# combinatorial blow-up of going wider.
_MAX_NGRAM = 4
# A candidate must recur to be worth a classification slot at all.
_MIN_COUNT = 2
# A single word must be *predominantly* capitalised mid-sentence to count as a
# proper noun — this is what separates "Fawcett" from "march" the verb.
_MIN_CAP_RATIO = 0.75


def _normalise(phrase: str) -> Optional[str]:
    """Fold a trailing possessive onto the base form; reject contractions.

    Without this, `Colette's` and `I'm` between them waste roughly a fifth of the
    top-20 slots on a dialogue-heavy novel.
    """
    tokens = phrase.split()
    out = []
    for i, tok in enumerate(tokens):
        if _CONTRACTION_RE.search(tok) and not _POSSESSIVE_RE.search(tok):
            return None
        out.append(_POSSESSIVE_RE.sub("", tok) if i == len(tokens) - 1 else tok)
    folded = " ".join(out).strip()
    return folded if len(folded) > 1 else None


def candidate_entities(text: str) -> list[tuple[str, int]]:
    """Frequency-ranked capitalised n-grams over `text`, most frequent first."""
    matches = list(_TOKEN_RE.finditer(text))
    if not matches:
        return []

    words = [m.group(0) for m in matches]
    starts = [m.start() for m in matches]
    ends = [m.end() for m in matches]
    n = len(words)

    is_cap = [w[0].isupper() for w in words]
    is_conn = [w.lower() in _CONNECTORS for w in words]

    sentence_initial = [False] * n
    sentence_initial[0] = True
    for i in range(1, n):
        gap = text[ends[i - 1]:starts[i]]
        if "\n" in gap or "\r" in gap:
            sentence_initial[i] = True
        elif _TERMINATOR_RE.search(gap):
            previous = words[i - 1]
            # A one-letter previous token is an initial ("J. R. R. Tolkien").
            if not (len(previous) == 1 or previous.lower() in _ABBREV):
                sentence_initial[i] = True

    mid_cap: dict[str, int] = {}
    mid_lower: dict[str, int] = {}
    for i in range(n):
        if sentence_initial[i]:
            continue
        key = words[i].lower()
        bucket = mid_cap if is_cap[i] else mid_lower
        bucket[key] = bucket.get(key, 0) + 1

    # A sentence start capitalises every word, so those positions are discarded —
    # right for `Suddenly`, wrong for `Bobby`. In fiction names open sentences
    # constantly, and the cost is measurable: over the 67 library books, 45 % of
    # the recurring entities this function missed were real names lost here
    # (docs/LONG_SERIES_SCALE_INVESTIGATION.md §9), `The Reform Club` and
    # `Bobby Martin` among them.
    #
    # The evidence to tell the two apart is already computed above. `mid_cap` /
    # `mid_lower` count how a token behaves in the positions where a capital
    # carries information, and a token predominantly capitalised THERE is a
    # proper noun wherever else it appears. `Suddenly` never occurs mid-sentence
    # capitalised, so it stays out; `march` fails the same ratio the single-word
    # rule uses, so the verb stays out too.
    #
    # Deliberately NOT fed back into `mid_cap`: the evidence base has to stay the
    # unambiguous positions, or the rule ends up citing itself.
    def _proven_proper(index: int) -> bool:
        if not is_cap[index]:
            return False
        key = words[index].lower()
        if key in _SINGLE_STOP or key in _CONNECTORS:
            return False
        cap, low = mid_cap.get(key, 0), mid_lower.get(key, 0)
        return cap > 0 and cap / (cap + low) >= _MIN_CAP_RATIO

    blocked = [si and not _proven_proper(i)
               for i, si in enumerate(sentence_initial)]

    counts: dict[str, int] = {}
    for i in range(n):
        if not is_cap[i] or blocked[i]:
            continue
        parts = [words[i]]
        j = i + 1
        while j < n and len(parts) < _MAX_NGRAM:
            if is_cap[j] and not blocked[j]:
                parts.append(words[j])
                j += 1
            elif (is_conn[j] and j + 1 < n and is_cap[j + 1]
                  and not blocked[j + 1] and len(parts) + 2 <= _MAX_NGRAM):
                parts.extend((words[j], words[j + 1]))
                j += 2
            else:
                break
        for k in range(1, len(parts) + 1):
            if parts[k - 1].lower() in _CONNECTORS:
                continue                      # never end on a connector
            if k == 1:
                key = parts[0].lower()
                if key in _SINGLE_STOP:
                    continue
                cap, low = mid_cap.get(key, 0), mid_lower.get(key, 0)
                if cap + low and cap / (cap + low) < _MIN_CAP_RATIO:
                    continue
                if len(parts[0]) < 2:
                    continue
            phrase = " ".join(parts[:k])
            counts[phrase] = counts.get(phrase, 0) + 1

    folded: dict[str, int] = {}
    for phrase, count in counts.items():
        key = _normalise(phrase)
        if key:
            folded[key] = folded.get(key, 0) + count

    return sorted(
        ((p, c) for p, c in folded.items() if c >= _MIN_COUNT),
        key=lambda pair: (-pair[1], pair[0]),
    )


def known_entries(glossary) -> set[str]:
    """Every source string Pass 1a already returned, lowercased.

    Exact-string subtraction on purpose. The looser "shares a token with an
    existing entry" rule is what §4.1 uses to *define* a miss, so subtracting
    with it would make recall 100 % by construction rather than by measurement.
    """
    out: set[str] = set()
    for name in (getattr(glossary, "names", None) or []):
        if isinstance(name, str) and name.strip():
            out.add(name.strip().lower())
    for term in (getattr(glossary, "terms", None) or []):
        value = (getattr(term, "term", "") or "").strip()
        if value:
            out.add(value.lower())
    for rendering in (getattr(glossary, "name_renderings", None) or []):
        value = (getattr(rendering, "source", "") or "").strip()
        if value:
            out.add(value.lower())
    return out


def survivors(chapters: list[str], glossary, limit: int) -> list[tuple[str, int]]:
    """Candidates from the prose, minus what Pass 1a already returned.

    Prose-only: `_is_prose_chapter` is the same filter `select_pass1a_samples`
    applies, and measured it halves the candidate pool for books whose apparatus
    is its own chapter (*The River of Salt* 2 301 → 1 246, losing `Ibid`×140 and
    `Papers`×81) at no cost in recall. It does nothing for a book whose notes are
    interleaved, which is why the classifier still has to do the real work.
    """
    from app.glossary import _is_prose_chapter        # local: avoids a cycle

    prose = [c for c in chapters if _is_prose_chapter(c)] or list(chapters)
    known = known_entries(glossary)
    found = candidate_entities("\n\n".join(prose))
    return [(p, c) for p, c in found if p.lower() not in known][:limit]


# ─── The classification call ────────────────────────────────────────────────

class CandidateEntry(BaseModel):
    source: str
    kind: str                                  # "name" | "term"
    target_rendering: Optional[str] = None
    description: Optional[str] = None


class CandidateClassification(BaseModel):
    entries: list[CandidateEntry] = Field(default_factory=list)


# Recall saturates at top-300 (100 %, 64 books); the mean survivor list is 203,
# so for most books this is simply "all of them".
_MAX_CANDIDATES = 300
# Below this, whatever Pass 1a missed is not worth a second call.
_MIN_CANDIDATES = 10

# How many classified candidates may actually be merged.
#
# MEASURED and NOT anticipated (§9.12): unbounded, the pass takes over most of
# the prompt. On *Casework* it added 81 names to an extraction of 44 and then
# held **41 of the 60 slots** `_format_glossary` renders, displacing the
# author and two of the book's people — genuine characters the extraction
# had found. The displacement is not a bug: the render cap sorts by occurrence
# (D-235) and the candidates really are more frequent. But it means raw frequency
# silently overrules the extraction's judgement about what a glossary is *for*,
# and nobody has measured which prompt translates better.
#
# So the merge is bounded until that is measured: never more than half of what
# the extraction itself produced, and never more than 40 outright. Both numbers
# are conservative defaults chosen after seeing the displacement, not a measured
# optimum — the honest description is "keep the change proportionate".
#
# The floor exists because the first version of this bound had none, and the
# tests caught what that cost: a book whose extraction came back nearly empty —
# which is precisely where coverage matters most — was throttled to a single
# added entry. Proportionality is the right rule when there is something to be
# proportionate to.
_MAX_MERGED = 40
_MAX_MERGED_RATIO = 0.5
_MIN_MERGE_BUDGET = 15

_SYSTEM = """\
You are a literary analyst screening candidate entries for a book's translation
glossary. Each candidate below is a capitalised phrase found in the book, with
how many times it occurs.

Decide for each candidate:
  NAME — a proper noun that works as a LABEL: characters, story places and
         organisations, nicknames, trademarks. The reader does not need to
         understand what the words mean.
  TERM — needs ONE fixed rendering every time AND carries a meaning the reader
         is supposed to receive: invented or author-coined words, or proper
         nouns built from ordinary words whose sense matters. Give a
         target_rendering in {target_language} when you are confident, and a
         short description.
  DISCARD — everything else. Be strict. Discard: ordinary vocabulary that
         happens to be capitalised, calendar words (months, weekdays),
         nationality and language adjectives, headings, sentence fragments,
         bibliography and citation vocabulary (publishers, journals, "Ibid"),
         and partial phrases when a longer form of the same thing is present.

Return ONLY the candidates you keep, as JSON. Omit every discard entirely.
Returning fewer, higher-quality entries is better than returning many.
"""


CANDIDATES_MAX_TOKENS = 8000

# The custom_id the candidate pass's batch request carries. One request, and a
# named constant for the same reason `PASS1B_CUSTOM_ID` is: a mismatch between
# submit and fetch loses a paid answer silently, because the fetch simply does
# not find the id it looked for.
CANDIDATES_CUSTOM_ID = "candidates_classify"


class CandidatePlan:
    """Everything the candidate pass needs to ASK, with nothing sent yet.

    Split out of `classify_candidates` for the same reason `prepare_term_pass`
    was split out of `run_term_pass` (D-322): the batch path needs the question
    without the answer, because the answer arrives in another process hours
    later. `absorb_candidate_pass` is the other half, and the two must be built
    from the same plan — `asked` is the list the reply is filtered against, and
    a plan rebuilt against a changed glossary would filter against a different
    one than the model was given.
    """

    __slots__ = ("found", "system_prompt", "user_content")

    def __init__(self, found, system_prompt: str, user_content: str):
        self.found = found
        self.system_prompt = system_prompt
        self.user_content = user_content


def prepare_candidate_pass(
    chapters: list[str],
    glossary,
    target_language: str,
    book_title: str = "",
    name_policy: Optional[str] = None,
) -> "CandidatePlan | None":
    """The candidate pass's question, or None when there is nothing to ask.

    None on two conditions, both of which are the shipped behaviour rather than
    a new gate: no chapters, and fewer survivors than `_MIN_CANDIDATES`. Both
    made `classify_candidates` return 0 without a call, and both must keep doing
    so — this is a free generator in front of a paid classifier, and a book whose
    generator found nothing must not pay to be told so.
    """
    from app.glossary import _name_policy_extraction_instruction

    if not chapters:
        return None
    found = survivors(chapters, glossary, _MAX_CANDIDATES)
    if len(found) < _MIN_CANDIDATES:
        return None

    listing = "\n".join(f"{phrase} ({count})" for phrase, count in found)
    return CandidatePlan(
        found=found,
        # Same instruction Pass 1a gets, so the two agree on which side of the
        # argument this book is on. Empty for "auto", which reproduces the
        # pre-policy prompt exactly.
        system_prompt=(_SYSTEM.replace("{target_language}", target_language)
                       + _name_policy_extraction_instruction(name_policy)),
        user_content=((f"Book: {book_title}\n\n" if book_title else "")
                      + f"Candidates:\n{listing}"),
    )


def absorb_candidate_pass(plan: "CandidatePlan", result, glossary) -> int:
    """Merge a classification into `glossary` in place. Returns how many landed.

    The second half of the split, and it holds every rule that decides what
    SURVIVES: only what we asked about is accepted (the extractor invents
    entities elsewhere in this pipeline), and the merge is bounded against the
    size of the extraction it is supplementing. Shared by the realtime path and
    the batch collector rather than copied, because two implementations of a
    merge budget is how the two paths start producing different glossaries from
    the same answer.
    """
    from app.glossary import TermEntry, split_single_answer

    found = plan.found
    asked = {phrase.lower(): phrase for phrase, _ in found}
    known = known_entries(glossary)
    added_names, added_terms, seen = [], [], set()

    for entry in (result.entries or []):
        key = (entry.source or "").strip().lower()
        if key not in asked or key in known or key in seen:
            continue
        seen.add(key)
        source = asked[key]
        if entry.kind == "term":
            rendering, extra = split_single_answer(entry.target_rendering)
            description = (entry.description or "").strip() or "candidate pass"
            if extra:
                description = f"{description}. {extra}".strip(". ")
            added_terms.append(TermEntry(
                term=source,
                description=description,
                suggested_translation=rendering or None,
            ))
        else:
            added_names.append(source)

    if not (added_names or added_terms):
        logger.info("Candidate pass: %d candidates, nothing kept", len(found))
        return 0

    # Bound the merge — see _MAX_MERGED. The classifier answers in the order it
    # was asked, which is frequency-ranked, so truncating keeps the strongest.
    extracted = len(glossary.names or []) + len(glossary.terms or [])
    budget = min(_MAX_MERGED,
                 max(_MIN_MERGE_BUDGET, int(extracted * _MAX_MERGED_RATIO)))
    offered = len(added_names) + len(added_terms)
    if offered > budget:
        # Terms first: an entry that carries a target rendering does more for
        # consistency than a bare name (D-248, D-249).
        added_terms = added_terms[:budget]
        added_names = added_names[:max(0, budget - len(added_terms))]
        logger.info(
            "Candidate pass: keeping %d of %d classified entries "
            "(cap %d against an extraction of %d)",
            len(added_names) + len(added_terms), offered, budget, extracted,
        )

    glossary.names = list(glossary.names or []) + added_names
    glossary.terms = list(glossary.terms or []) + added_terms
    logger.info(
        "Candidate pass: %d candidates → +%d names, +%d terms",
        len(found), len(added_names), len(added_terms),
    )
    return len(added_names) + len(added_terms)


async def classify_candidates(
    chapters: list[str],
    glossary,
    model: str,
    target_language: str,
    book_title: str = "",
    failure_log_path: Optional[Path] = None,
    name_policy: Optional[str] = None,
) -> int:
    """Find what Pass 1a missed, have the model sort it, and merge what survives.

    Mutates `glossary` in place; returns how many entries were added.

    Best-effort, exactly like the name-form top-up: a book whose extraction
    succeeded must never fail because this did, so every error path returns 0.
    This is a supplement the user never asked for by name — D-209's abort rule
    governs a glossary that was requested and not delivered, which is not this.

    `name_policy` is not optional in spirit. The NAME/TERM split below IS the
    keep-vs-translate decision: a candidate sorted into TERMS carries a target
    rendering, `_format_glossary` renders it as `term → rendering`, and
    `_format_name_policy` states that where the glossary gives a form the
    glossary wins. So a classifier that has not been told the policy answers
    the one naming question D-249 built `name_policy` to hand to the user —
    silently, for up to `_MAX_MERGED` names per book. That is the defect
    D-255/D-256 measured on the name-form top-up (mixed renderings 0.068 →
    0.153 with the policy left at auto); the fix there was to stop the step
    deciding, and the fix here is the same rule applied one function over.
    """
    from app.glossary import _call_json_schema

    plan = prepare_candidate_pass(chapters, glossary, target_language,
                                  book_title=book_title,
                                  name_policy=name_policy)
    if plan is None:
        return 0

    try:
        result = await _call_json_schema(
            model=model,
            system_prompt=plan.system_prompt,
            user_content=plan.user_content,
            schema=CandidateClassification.model_json_schema(),
            schema_name="CandidateClassification",
            max_tokens=CANDIDATES_MAX_TOKENS,
            caller="classify_candidates",
            validate_with=CandidateClassification,
            max_validation_retries=1,
            failure_log_path=failure_log_path,
        )
    except Exception as exc:
        logger.warning(
            "Candidate classification failed (%s) — keeping Pass 1a's glossary as-is",
            exc,
        )
        return 0

    return absorb_candidate_pass(plan, result, glossary)
