"""The NAMES list must state one rule, in every prompt that renders it.

Before this suite the codebase held four incompatible beliefs about what an
entry in `names` means (docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §2.2):

  * translate body  — no instruction at all, just "Names: A, B, C"
  * translate TOC   — "Names (do not translate)"
  * polish          — "render each consistently … localize per convention",
                      under a header saying "must be preserved EXACTLY"
  * glossary_check  — assumed target == source, and was disabled in session 115
                      precisely because that assumption false-positived

The measured consequence: "Black Swan", absent from the glossary in both runs,
was translated in 102 of 104 places into Swedish and kept in English throughout
a Slovenian run. Nothing in the pipeline had an opinion either way.

These tests pin the parity, not the wording — change NAMES_INSTRUCTION and all
three prompts move together, which is the point.
"""

from __future__ import annotations

from app.polish_prompts import NAMES_INSTRUCTION, _format_glossary_freeze_list
from app.translator import _build_toc_system_prompt, _format_glossary


def _glossary() -> dict:
    return {
        "names": ["Corvian", "Burger King", "Gyoll"],
        "terms": [
            {
                "term": "Black Swan",
                "description": "the inn on the river road",
                "suggested_translation": "Črni labod",
            }
        ],
    }


# ── 1. every prompt that renders names carries the instruction ────────


def test_translate_body_prompt_states_the_names_rule():
    out = _format_glossary(_glossary())
    assert NAMES_INSTRUCTION in out
    # …and the bare form it used to have is gone.
    assert "\nNames: " not in out


def test_toc_prompt_states_the_names_rule():
    out = _build_toc_system_prompt("Slovenian", _glossary())
    assert NAMES_INSTRUCTION in out
    # The old wording actively contradicted the body prompt.
    assert "do not translate" not in out.lower()


def test_polish_prompt_states_the_names_rule():
    out = _format_glossary_freeze_list(_glossary())
    assert NAMES_INSTRUCTION in out


def test_all_three_prompts_agree_verbatim():
    """Parity is the invariant. Any future edit that touches one prompt's
    names wording must touch all three, or this fails."""
    body = _format_glossary(_glossary())
    toc = _build_toc_system_prompt("Slovenian", _glossary())
    polish = _format_glossary_freeze_list(_glossary())
    assert all(NAMES_INSTRUCTION in text for text in (body, toc, polish))


# ── 2. the instruction says both halves of the rule ───────────────────


def test_instruction_covers_localize_and_keep():
    """The rule has to answer both directions or it is not an instruction:
    real-world entities get the target-language convention, invented ones
    stay put. Stated once, so the model is never left to guess (§2.1)."""
    lowered = NAMES_INSTRUCTION.lower()
    assert "localize" in lowered
    assert "keep invented names as-is" in lowered
    assert "one fixed form" in lowered


# ── 3. the polish header no longer contradicts its own list ───────────


def test_polish_frozen_header_does_not_claim_names_are_untouchable():
    """The header used to say the whole block "must be preserved EXACTLY.
    Do not change spelling, inflection, or form." two lines above a names
    line telling the model to localize them. It now defers to each entry."""
    from app.polish_prompts import build_polish_system_prompt

    prompt = build_polish_system_prompt(
        target_language="Swedish",
        glossary=_glossary(),
        intensity="standard",
    )
    text = prompt if isinstance(prompt, str) else prompt[0]
    assert "# FROZEN TERMINOLOGY" in text
    assert "must be preserved EXACTLY" not in text
    assert "Do not change spelling, inflection, or form." not in text
    # The per-entry semantics survive — that is what replaced the blanket claim.
    assert "(preserve exactly)" in text or "→" in text
    assert NAMES_INSTRUCTION in text


# ── 4. terms still out-rank names for anything with a rendering ───────


def test_term_with_rendering_reaches_the_body_prompt_with_its_arrow():
    """Routing sense-bearing compounds to TERMS (option C) is only worth
    anything if the arrow survives into the prompt — that is the channel the
    user's manual "Black Swan → Črni labod" fix travelled through."""
    out = _format_glossary(_glossary())
    assert "Black Swan" in out
    assert "Črni labod" in out
    assert "→" in out


# ── 5. extraction routes sense-bearing compounds to TERMS ─────────────


def test_every_prompt_that_routes_carries_the_routing_rule():
    """`names: list[str]` has nowhere to put a target rendering, so a proper
    noun whose MEANING matters is unfixable once it lands there — which is
    exactly what happened to the user's "Black Swan" (§4.3). Whichever prompt
    makes the NAME/TERM call must state the rule, and must say which side
    trademarks fall on so it does not swallow "Burger King" too.

    REPLACED, not adapted (variant D, session 221). This used to assert the rule
    on `_SYSTEM_FAST` unconditionally, and that constant is gone: Pass 1a only
    routes when the term pass will not run. Loosening the old assertion to
    whichever prompt still happened to contain the string would have kept a
    green test while the rule quietly stopped being stated by the step that
    makes the call — which is the failure mode D-308 found twice."""
    from app.glossary import _SYSTEM, build_fast_system_prompt
    from app.term_pass import _SYSTEM as _SYSTEM_TERM_PASS

    routers = (
        _SYSTEM,                                          # single-pass
        build_fast_system_prompt(include_terms=True),     # Pass 1a, no term pass
        _SYSTEM_TERM_PASS,                                # the term pass — D's router
    )
    # The prompts hard-wrap, so compare against whitespace-collapsed text —
    # otherwise the assertion pins the line breaks rather than the rule.
    for prompt in (" ".join(p.split()) for p in routers):
        assert "Black Swan" in prompt

    # The two that own a NAMES field must also say which side a label falls on,
    # and why. The term pass has no NAMES field to confuse anything with.
    for prompt in (" ".join(p.split()) for p in routers[:2]):
        assert "TERMS, not NAMES" in prompt
        assert "Burger King" in prompt
        assert "labels" in prompt.lower()
        # The reason is stated, not just the rule — a bare rule with no reason
        # is what the previous wording was, and it did not hold.
        assert "only a TERM can carry the target rendering" in prompt


def test_pass1a_stops_routing_when_the_term_pass_will_do_it():
    """The other half of the same rule, and the one that fails against a naive
    deletion of the TERMS block.

    With terms gone, `The Black Swan` is still a proper noun and NAMES is its
    only home — so NAMES has to widen to take it on purpose. A prompt that drops
    TERMS and leaves NAMES defined as "LABELS: the reader does not need to
    understand what the words mean" tells the model to return neither, and the
    entry is simply lost: no term pass promotion can recover a name that was
    never extracted."""
    from app.glossary import build_fast_system_prompt

    prompt = " ".join(build_fast_system_prompt(include_terms=False).split())

    assert "TERMS —" not in prompt, "Pass 1a is still asking for terms"
    assert "TERMS, not NAMES" not in prompt, \
        "Pass 1a is still making a call it no longer owns"
    # NAMES must explicitly claim the sense-bearing case…
    assert "Black Swan" in prompt
    assert "belong here TOO" in prompt
    # …and must not have kept the wording that excludes it.
    assert "the reader does not need to understand what the words mean" \
        not in prompt
    # The exclusions that are still Pass 1a's own survive the narrowing.
    assert "Burger King" in prompt
    assert "titles of published works" in prompt
