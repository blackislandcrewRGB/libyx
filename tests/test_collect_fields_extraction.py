"""Step 5: the selection changes what the extraction asks for — and what it pays.

`docs/EXTRACTION_FIELD_SELECTION_INVESTIGATION.md` §6 step 5. Steps 1–4 accepted,
stored and honoured the selection without it reaching the extraction; this is
where the money moves.

**Where the saving actually is.** Deselecting a single field inside Pass 1a
saves ~2 %: the fields share one call, so the sample is sent either way. "Terms
only" is different — it removes every field Pass 1a owns, so the call is not
made at all. Measured across 89 library books, that is a median **26 %** of the
extraction's input tokens, ~50 % on a book under the 150 k-char sample cap
(Pass 1a and the term pass each read the whole text once there), ~10 % on
*Orchards of the Moon*.

**Why the byte-identity tests.** Every measurement this repo has taken of the
glossary was taken against this prompt. A whitespace change would invalidate
them silently, so the two shipped configurations are compared against the exact
strings they rendered before the slots existed.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from app.glossary import (
    PASS1A_FIELD_NAMES,
    FastGlossary,
    build_fast_system_prompt,
    build_glossary_fast,
)

_ROOT = Path(__file__).resolve().parents[1]

# The two prompts as they rendered at the last revision BEFORE the per-field
# slots existed (1da2044), kept as bytes. They used to be rendered out of git
# history on every run, which needed a full clone and could not work at all in
# the public export, whose history starts at the export. Never regenerate this
# file from current code: it would then compare the prompt with itself.
_BEFORE_SLOTS = json.loads(
    (_ROOT / "tests" / "fixtures" / "pass1a_prompt_before_slots.json")
    .read_text(encoding="utf-8"))


@pytest.mark.parametrize("include_terms", [True, False])
def test_the_shipped_prompt_is_unchanged_byte_for_byte(include_terms):
    """Splitting the body into per-field slots must not move a single space.

    Every glossary measurement in this repo — extraction-tier comparisons, the
    name-form coverage sweeps, the term-pass doubling — was taken against this
    exact string.
    """
    before = _BEFORE_SLOTS["with_terms" if include_terms else "without_terms"]
    after = build_fast_system_prompt(include_terms=include_terms)
    assert after == before


def test_each_block_leaves_the_prompt_when_its_field_is_deselected():
    full = build_fast_system_prompt(include_terms=True)
    assert "NAMES —" in full and "TERMS —" in full and "IDIOMATIC PHRASES" in full

    no_names = build_fast_system_prompt(include_terms=True, include_names=False)
    assert "NAMES —" not in no_names
    assert "TERMS —" in no_names and "IDIOMATIC PHRASES" in no_names

    terms_only = build_fast_system_prompt(
        include_terms=True, include_names=False, include_idioms=False)
    assert "NAMES —" not in terms_only and "IDIOMATIC PHRASES" not in terms_only
    assert "TERMS —" in terms_only
    # The envelope survives every combination — without it the model is free to
    # produce the Pass 1b fields this call is not paying for.
    assert "Return ONLY valid JSON." in terms_only
    assert "handled by a second pass" in terms_only


def test_the_schema_accepts_an_answer_with_no_names():
    """A model that answers exactly what it was asked returns no `names` key.

    This is the failure the comment on `terms` predicted when the TERMS block
    became conditional, one field over — a REQUIRED field the prompt does not
    mention is a validation error waiting for the first well-behaved model.
    """
    assert FastGlossary.model_validate({"terms": []}).names == []


# ── The saving ───────────────────────────────────────────────────────────────

def _run_fast(collect_fields, *, chapters=("Chapter one text.",)):
    """Drive build_glossary_fast with every network step stubbed, and report
    which of them were reached."""
    reached: list[str] = []
    prompts: list[str] = []

    async def fake_call(**kw):
        reached.append("pass1a")
        prompts.append(kw.get("system_prompt", ""))
        return FastGlossary()

    async def fake_term_pass(*a, **kw):
        reached.append("term_pass")
        prompts.append(kw.get("collects_names"))
        return 0

    async def fake_candidates(*a, **kw):
        reached.append("candidates")
        return 0

    async def fake_name_topup(*a, **kw):
        reached.append("name_topup")
        return 0

    async def fake_term_topup(*a, **kw):
        reached.append("term_topup")
        return 0

    with (
        patch("app.glossary._call_json_schema", new=fake_call),
        patch("app.glossary.classify_candidates", new=fake_candidates),
        patch("app.glossary.top_up_name_renderings", new=fake_name_topup),
        patch("app.glossary.top_up_term_forms", new=fake_term_topup),
        patch("app.term_pass.run_term_pass", new=fake_term_pass),
    ):
        asyncio.run(build_glossary_fast(
            "Some book text.", "model-x", "Swedish",
            chapters=list(chapters), deep_terms=True,
            collect_fields=collect_fields,
        ))
    return reached, prompts


def test_terms_only_does_not_make_the_pass_1a_call():
    """The whole point: Pass 1a's output was deselected, so it is not bought.

    The term pass still runs — it reads the whole book and is what a terms-only
    user is paying for — and it still has a FastGlossary to mutate, which is why
    the skip constructs an empty one rather than simply not assigning.
    """
    reached, _ = _run_fast(["terms"])
    assert "pass1a" not in reached, (
        "Pass 1a was called for a run that asked for none of its fields — the "
        "saving this feature exists for is the call that did not happen"
    )
    assert "term_pass" in reached
    assert "term_topup" in reached
    # Both name-side steps are off: the candidate pass generates names, and the
    # name-form top-up enumerates names lacking a form.
    assert "candidates" not in reached
    assert "name_topup" not in reached


def test_the_default_still_runs_every_step():
    """None means every field, which is every run before this existed."""
    reached, _ = _run_fast(None)
    for step in ("pass1a", "candidates", "term_pass", "name_topup", "term_topup"):
        assert step in reached, step


def test_deselecting_names_alone_still_makes_the_call():
    """The ~2 % case, and it is worth pinning as distinct from the 26 % one:
    idioms are still Pass 1a's job, so the sample is still sent."""
    reached, prompts = _run_fast(["terms", "idiomatic_phrases"])
    assert "pass1a" in reached
    assert "NAMES —" not in prompts[0]
    assert "IDIOMATIC PHRASES" in prompts[0]


def test_the_term_pass_is_told_when_names_are_not_collected():
    """Its prompt says plain names are "handled separately". With names off
    that sentence describes a pass which does not run — a prompt asserting
    something untrue about the rest of the pipeline."""
    _, sent = _run_fast(["terms"])
    assert False in sent, "run_term_pass was not told that names are off"

    _, sent_default = _run_fast(None)
    assert True in sent_default


def test_the_term_pass_is_off_when_terms_are_not_wanted():
    """`term_pass_will_run` is the single expression Pass 1a's shape and the
    pass itself both read. A names-only run must not pay for a whole-book term
    scan."""
    reached, prompts = _run_fast(["names"])
    assert "term_pass" not in reached
    assert "term_topup" not in reached
    assert "pass1a" in reached
    # With the term pass off, Pass 1a asks for terms itself — the widened NAMES
    # block would otherwise leave sense-bearing proper nouns homeless.
    assert "TERMS —" not in prompts[0], (
        "terms were deselected but Pass 1a still asked for them"
    )


def test_an_unknown_field_cannot_widen_the_run():
    """Defence in depth: the wire parser filters too, but a library caller can
    pass anything, and a field no pass satisfies would be recorded as this
    book's selection and stay outstanding for ever."""
    reached, _ = _run_fast(["terms", "not_a_field"])
    assert "pass1a" not in reached
    assert "term_pass" in reached
