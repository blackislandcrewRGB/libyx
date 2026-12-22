"""Enforce the exclusion rule by asking about it separately.

The extraction prompt has said `EXCLUDE titles of published works and names of
real public figures/authors` since Epyx. It does not work, and session 209
measured how thoroughly: on one short essay, thirteen forbidden entries — `Anne Frank`,
`Truman Capstone`, `Anna Karenina`, `Othello`, and the book's own
author — came back in **six archived runs, three fresh control runs, and three
runs with the clause rewritten to be concrete, example-led and operational.**
13/13, twelve times out of twelve. Rewriting the clause moved nothing.

§9.4 of GLOSSARY_EXTRACTION_INVESTIGATION.md rated "changing the clause changes
behaviour" as *Inferred*. It is now measured, and the inference was wrong.

What works is the shape the term pass found: **an instruction buried in a broad
task is ignored; the same question asked alone is answered.** Handed the finished
names list and nothing else, the same model on the same tier catches 13/13 every
time — and more besides, including the paratext class D-250 named (`Four
Elephants Press`, `Robert Slimbach` the typeface designer, `ABOUT THE AUTHOR`).

**Unanimity across independent audits is what makes it safe to delete with.**
A single audit leaks on fiction: it dropped `Finis Est` and `Claw of the
Peacemaker` — Mourn's sword and the previous volume's title-object — which is
precisely the catastrophic direction. Those leaks are unstable and the true
positives are not, so requiring all N audits to agree separates them:

| book | names | one audit | unanimous | false positives |
|---|---|---|---|---|
| *Lying* (nonfiction) | 103 | 67 | 51 | 0 |
| *The Watcher* (Serenin) | 131 | 51 | 46 | 0 |
| *A Face in the Throng* (King) | 171 | 59 | 37 | 0 |
| *Crows Discover Fire* (Bergen) | 184 | 27 | 16 | 0 |
| *Citadel of the Sovereign* (Mourn) | 119 | 4 | **0** | 0 |
| *Shadow of the Warden* (Mourn) | 62 | 4 | **0** | 0 |

Five works of fiction, 667 names, zero invented entries lost. The two Mourn
volumes — whose Latinate inventions look exactly like real history — lose
nothing at all, while the Serenin volume loses 46 of his own titles.

The cost of unanimity is three of the thirteen: `Anna Karenina`, `Madame Bovary`
and `Othello` are dropped by some audits and not others. That trade is taken
deliberately. Losing a novel title from a glossary is a rounding error; losing
`Finis Est` from *The Book of the Pale Sun* is the kind of damage this codebase
has spent three sessions measuring.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Independent audits that must all agree before an entry is removed. Three is
# what was measured; two would admit the fiction leak, and more buys nothing
# against a signal already this stable.
_AUDITS = 3
# Below this many names an audit is not worth three calls.
_MIN_NAMES = 12
# Never remove more than this share of the list in one go. Not tuned — a
# backstop. The largest measured removal is 50 % (*Lying*, a book that really is
# half citation), so this only fires on something that has gone wrong.
_MAX_REMOVED_SHARE = 0.75


class _Verdict(BaseModel):
    drop: list[str] = Field(default_factory=list)


@dataclass
class AuditVerdict:
    """What three audits agreed on, and why the answer is empty when it is.

    Separated from the removal so a caller can SHOW the decision before acting
    on it. The editor button does exactly that: this is the only step in the
    glossary chain that deletes, and a user who cannot see what is about to go
    has no way to catch the `Finis Est` case that unanimity exists to
    prevent.
    """

    drop: list[str] = field(default_factory=list)
    checked: int = 0
    #: Flagged by at least one audit — the gap against `drop` is what unanimity
    #: bought, and the number worth showing when `drop` is empty.
    flagged: int = 0
    #: None when `drop` is non-empty. Otherwise which guard produced the empty
    #: answer: "too_few" | "no_agreement" | "runaway" | "failed".
    reason: Optional[str] = None


_SYSTEM = """\
You are auditing a book's translation glossary. Below is its list of proper
names. Return ONLY the entries that should not be there at all.

DROP an entry when it names something that exists OUTSIDE this book and that a
translator already renders by established convention:
  - real people — authors, scientists, politicians, celebrities, historical or
    religious figures. This includes the book's own author and anyone the book
    merely cites, quotes or discusses.
  - titles of published works — novels, plays, poems, films, journals.

KEEP everything else, and when unsure KEEP. Characters, invented places and
organisations, real geography, institutions and companies all stay: they are
what the glossary is for. Returning a real entry by mistake costs the book that
entry, so bias towards keeping.

Return the entries to drop, spelled exactly as given, and nothing else.
"""


async def find_excluded_names(
    names: Sequence[str],
    model: str,
    *,
    book_title: str = "",
    failure_log_path: Optional[Path] = None,
) -> AuditVerdict:
    """Decide which names do not belong, without removing anything.

    The whole rule lives here — three independent audits, only entries we asked
    about, abandon everything if one call fails, and the runaway backstop — so
    that `audit_names` (which deletes) and the editor button (which asks first)
    cannot drift apart. Never raises: a caller that cannot audit keeps its list.
    """
    from app.glossary import _call_json_schema

    names = [n.strip() for n in (names or [])
             if isinstance(n, str) and n.strip()]
    if len(names) < _MIN_NAMES:
        return AuditVerdict(checked=len(names), reason="too_few")

    listing = "\n".join(names)
    by_key = {n.lower(): n for n in names}
    verdicts: list[set[str]] = []

    for attempt in range(_AUDITS):
        try:
            out = await _call_json_schema(
                model=model,
                system_prompt=_SYSTEM,
                user_content=(f"Book: {book_title}\n\n" if book_title else "")
                             + f"Glossary names:\n{listing}",
                schema=_Verdict.model_json_schema(),
                schema_name="Verdict",
                max_tokens=4000,
                caller="audit_names",
                validate_with=_Verdict,
                max_validation_retries=1,
                failure_log_path=failure_log_path,
            )
        except Exception as exc:
            logger.warning(
                "Glossary audit %d/%d failed (%s) — no entry can be removed "
                "without every audit agreeing, so the whole audit is abandoned",
                attempt + 1, _AUDITS, exc,
            )
            return AuditVerdict(checked=len(names), reason="failed")
        # Only entries we asked about: the model has been observed inventing
        # entities elsewhere in this pipeline, and an invented "drop" that
        # happened to match a real entry would delete it.
        verdicts.append({by_key[d.strip().lower()]
                         for d in (out.drop or [])
                         if d.strip().lower() in by_key})

    unanimous = set.intersection(*verdicts) if verdicts else set()
    flagged = len(set().union(*verdicts)) if verdicts else 0
    if not unanimous:
        logger.info(
            "Glossary audit: %d name(s) checked, nothing removed "
            "(%d flagged by at least one audit, none by all %d)",
            len(names), flagged, _AUDITS,
        )
        return AuditVerdict(checked=len(names), flagged=flagged,
                            reason="no_agreement")

    if len(unanimous) > len(names) * _MAX_REMOVED_SHARE:
        logger.warning(
            "Glossary audit: %d of %d names flagged unanimously — above the "
            "%.0f %% backstop, so nothing is removed. This is not a normal "
            "result; the list is kept whole.",
            len(unanimous), len(names), _MAX_REMOVED_SHARE * 100,
        )
        return AuditVerdict(checked=len(names), flagged=flagged,
                            reason="runaway")

    return AuditVerdict(drop=sorted(unanimous), checked=len(names),
                        flagged=flagged)


async def audit_names(
    glossary,
    model: str,
    *,
    book_title: str = "",
    failure_log_path: Optional[Path] = None,
) -> int:
    """Remove the real-world entities the extraction was told not to produce.

    Mutates `glossary.names` AND `glossary.name_renderings`; returns how many
    names were removed. Best-effort — a book whose extraction succeeded must
    never fail because the audit did, and an audit that errors removes nothing.

    **The renderings go with the name.** `_format_name_renderings` reads
    `name_renderings` straight (`translator.py:2510`), with no membership check
    against `names` — so dropping `Anne Frank` from the list while leaving her
    rendering entry keeps the entity in the translate prompt through the ONE
    glossary channel measured to change output (§5c, +12.2 pp). On a Latin
    target `drop_inert_name_renderings` hides that; on a non-Latin target, where
    renderings are the whole point, nothing does.
    """
    verdict = await find_excluded_names(
        getattr(glossary, "names", None) or [], model,
        book_title=book_title, failure_log_path=failure_log_path,
    )
    if not verdict.drop:
        return 0

    unanimous = set(verdict.drop)
    glossary.names = [n for n in (glossary.names or [])
                      if not (isinstance(n, str) and n.strip() in unanimous)]
    renderings = getattr(glossary, "name_renderings", None) or []
    if renderings:
        glossary.name_renderings = [
            r for r in renderings
            if str(getattr(r, "source", "") or "").strip() not in unanimous
        ]
    logger.info(
        "Glossary audit: removed %d of %d name(s) all %d audits agreed on — "
        "real people and published works the extraction was told to omit: %s",
        len(unanimous), verdict.checked, _AUDITS,
        ", ".join(sorted(unanimous)[:12]) + ("…" if len(unanimous) > 12 else ""),
    )
    return len(unanimous)
