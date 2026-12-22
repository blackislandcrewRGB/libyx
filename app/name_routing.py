"""Ask the NAMES/TERMS question separately, over the finished names list.

The measurements this exists to answer (LONG_SERIES_SCALE_INVESTIGATION §15-16):

* `name_policy="domesticate"` is the user's instruction that invented names built
  from ordinary words should carry their meaning across. Delivered as a clause
  inside the extraction prompt, it lands about **35 %** of the time on the
  default Google extraction model — anchor 7 of 20 over two authors.
* The tier above delivers **95 %** (19 of 20) but costs **7.6×** ($0.017 →
  $0.131 a book).
* The term pass cannot help: a misrouted entry is already in `names`, which is
  the exclusion list it is handed, so the step that would re-sort it cannot see
  it (§15).

So the question is whether the third option works: **the same question asked
alone**, which is the shape that worked for the term pass (§11) and the exclusion
audit (§14) after being ignored inside a broad prompt. The input here is a list
of names, not the book — a couple of thousand tokens against the extraction's
thirty thousand.

**It MOVES entries between fields**, which is a mutation with a direction that
matters: a name wrongly moved gets translated in every chapter. Four guards, and
each one is answering a specific way this has gone wrong before:

1. **Only under `name_policy="domesticate"`.** Under "preserve" the user asked
   for the opposite; under "auto" nobody has asked, and D-249/D-255 established
   that a step answering the keep-vs-translate question on the user's behalf is
   how the default configuration was made measurably worse.
2. **Only entries we asked about.** The extractor invents entities elsewhere in
   this pipeline (a 0-occurrence `Nassim Tabet` in a book that never names him).
3. **Only with a rendering, and only a FORM.** An entry moved to TERMS with no
   target form reads as "preserve exactly" to polish (`polish_prompts.py:515`) —
   the opposite of what the move was for. And a rendering that is a paragraph of
   commentary is worse than none: §8.2 measured that shape ("comment box, not a
   value box") producing mixed output on Mourn, and the cheap tier reproduces it
   here, returning 190 characters of justification where a name was asked for.
   `split_single_answer` does not catch it — it splits alternatives and
   parentheticals, not essays — so length is checked separately.
4. **Bounded, and best-effort.** Never more than half the list, and a call that
   fails leaves the glossary exactly as it was.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Below this many names the question is not worth a call.
_MIN_NAMES = 8
# Never move more than this share of the list. Not tuned — a backstop, in the
# spirit of `glossary_audit._MAX_REMOVED_SHARE`. A run that wants to re-sort most
# of a book's names has misunderstood the book.
_MAX_MOVED_SHARE = 0.5
# The names list is prompt input like any other; the tail of a long one is the
# least likely to be a sense-bearing coinage anyway (the render cap sorts by
# occurrence, so the head is what reaches the translation).
_MAX_ASKED = 300
# A rendering is a FORM. Measured on the cheap tier, `Matachin Tower` came back
# as 190 characters of justification and `Bear Tower` as 90 — unusable as a
# frozen spelling, and unusable is worse than absent because it displaces the
# name from NAMES. The longest legitimate rendering in any measured run is
# `Garden of Endless Sleep` at 23 characters.
_MAX_RENDERING_CHARS = 40


class _Routed(BaseModel):
    source: str
    target_rendering: Optional[str] = None
    description: Optional[str] = None


class _RoutingVerdict(BaseModel):
    entries: list[_Routed] = Field(default_factory=list)


_SYSTEM = """\
You are preparing a translator's brief for a novel. Below is the book's list of
proper names.

This book's naming policy is that the reader should receive the MEANING of
invented names. Your job is to find the names that carry a meaning, and to say
what each one becomes in the target language.

RETURN an entry when the name is built from ordinary words whose sense the reader
is supposed to receive — an inn called "The Black Swan", a place called "Bear
Tower", a sect called "the Servants of Wrath", a building called "the Old
Church". For each: the name exactly as given, the target-language rendering the
translation should use every time, and a short description.

DO NOT RETURN:
  - names of people, even when built from ordinary words — "Father Handy",
    "Pete Sands", "Master Gurloes". A character's name is a label.
  - invented words that are not built from ordinary words — "Severian",
    "Whiskeyjack", "Terminus Est". Those carry no meaning to translate.
  - real places, institutions, companies, brands, ship and vessel names,
    product codes, and the names of real people.

When unsure, leave it out. An entry returned by mistake makes the translation
translate a name that should have been left alone, in every chapter.
Give exactly one form per entry — never an alternative, a slash or a gloss.
"""


async def route_sense_bearing_names(
    glossary,
    model: str,
    target_language: str,
    *,
    name_policy: Optional[str] = None,
    book_title: str = "",
    failure_log_path: Optional[Path] = None,
) -> int:
    """Move sense-bearing names from `names` to `terms`. Mutates `glossary`.

    Returns how many moved. Best-effort: a book whose extraction succeeded must
    never fail because this did.
    """
    from app.glossary import TermEntry, _call_json_schema, split_single_answer

    if (name_policy or "").strip().lower() != "domesticate":
        return 0

    names = [n.strip() for n in (getattr(glossary, "names", None) or [])
             if isinstance(n, str) and n.strip()]
    if len(names) < _MIN_NAMES:
        return 0

    asked = names[:_MAX_ASKED]
    by_key = {n.lower(): n for n in asked}
    known_terms = {(getattr(t, "term", "") or "").strip().lower()
                   for t in (getattr(glossary, "terms", None) or [])}

    try:
        out = await _call_json_schema(
            model=model,
            system_prompt=_SYSTEM + f"\n\nTarget language: {target_language}",
            user_content=(f"Book: {book_title}\n\n" if book_title else "")
                         + "Names:\n" + "\n".join(asked),
            schema=_RoutingVerdict.model_json_schema(),
            schema_name="RoutingVerdict",
            max_tokens=8000,
            caller="route_sense_bearing_names",
            validate_with=_RoutingVerdict,
            max_validation_retries=1,
            failure_log_path=failure_log_path,
        )
    except Exception as exc:
        logger.warning(
            "Name routing failed (%s) — the glossary is left exactly as it was",
            exc,
        )
        return 0

    moved: list[TermEntry] = []
    moved_keys: set[str] = set()
    declined_no_form = declined_essay = 0
    for entry in (out.entries or []):
        key = (entry.source or "").strip().lower()
        if key not in by_key or key in moved_keys or key in known_terms:
            continue
        rendering, extra = split_single_answer(entry.target_rendering)
        rendering = (rendering or "").strip()
        if len(rendering) > _MAX_RENDERING_CHARS:
            declined_essay += 1
            continue
        # A rendering identical to the source is a keep-as-is answer, which is
        # the opposite of what this pass was asked for — and D-256 measured that
        # manufacturing keep instructions makes the output worse, not neutral.
        if not rendering or rendering.casefold() == key:
            declined_no_form += 1
            continue
        description = (entry.description or "").strip() or "sense-bearing name"
        if extra:
            description = f"{description}. {extra}".strip(". ")
        moved_keys.add(key)
        moved.append(TermEntry(term=by_key[key], description=description,
                               suggested_translation=rendering))

    if not moved:
        logger.info(
            "Name routing: %d name(s) offered, none moved (%d had no target "
            "form, %d answered with commentary instead of one)",
            len(asked), declined_no_form, declined_essay)
        return 0

    if len(moved) > len(names) * _MAX_MOVED_SHARE:
        logger.warning(
            "Name routing: %d of %d names would move — above the %.0f %% "
            "backstop, so none are. This is not a normal result.",
            len(moved), len(names), _MAX_MOVED_SHARE * 100,
        )
        return 0

    glossary.names = [n for n in (glossary.names or [])
                      if not (isinstance(n, str)
                              and n.strip().lower() in moved_keys)]
    glossary.terms = list(getattr(glossary, "terms", None) or []) + moved
    logger.info(
        "Name routing: moved %d of %d name(s) into TERMS with a target form "
        "(%d had none, %d answered with commentary): %s",
        len(moved), len(names), declined_no_form, declined_essay,
        ", ".join(t.term for t in moved[:12]) + ("…" if len(moved) > 12 else ""),
    )
    return len(moved)
