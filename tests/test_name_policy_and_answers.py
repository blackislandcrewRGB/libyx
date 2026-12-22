"""The glossary has to hold DECISIONS, not observations.

Three changes, one idea (docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §8):

  L  a suggested rendering is one form, never a gloss or a choice
  K  a book-level name policy the user sets, reaching names the glossary
     never captured
  H  names carry a form for Latin-script targets too, not only for scripts
     that need transliterating

Measured motivation, so a future reader knows why these exist: only 49 % of the
1 731 term entries in a real 64-book library carry an unambiguous answer, 7 of
those books carry none at all, and the book whose suggestions were glosses came
back with 7 terms rendered inconsistently against 6 consistent ones.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.glossary import (
    Glossary,
    NameRendering,
    TermEntry,
    _name_rendering_extraction_instruction,
    merge_series_glossary,
    normalize_rendering_answers,
    normalize_term_answers,
    split_single_answer,
)
from app.translator import _format_glossary, _format_name_policy


# ── L. One answer per entry ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw, form, commentary",
    [
        # The four shapes actually observed in the library, verbatim.
        ("exultant (eller: 'upphöjd' som beskrivande ledord)",
         "exultant", "eller: 'upphöjd' som beskrivande ledord"),
        ("atramen (mörksvart ton)", "atramen", "mörksvart ton"),
        ("karnifex (bödel)", "karnifex", "bödel"),
        ("monomaki (duell/enskamp)", "monomaki", "duell/enskamp"),
        # Explicit choices without parentheses.
        ("Vattnadal eller Riftedal", "Vattnadal", "Riftedal"),
        ("Vattnadal / Riftedal", "Vattnadal", "Riftedal"),
        # A clean answer must survive untouched.
        ("Keramiklagare", "Keramiklagare", ""),
        ("Döda hästens läger", "Döda hästens läger", ""),
        # An unspaced slash can be part of a real form — do not split it.
        ("och/eller-formen", "och/eller-formen", ""),
    ],
)
def test_split_single_answer(raw, form, commentary):
    got_form, got_extra = split_single_answer(raw)
    assert got_form == form
    assert got_extra == commentary


def test_a_value_that_is_only_a_gloss_carries_no_answer():
    """"(mörksvart ton)" states no form. Saying so beats inventing one."""
    form, extra = split_single_answer("(mörksvart ton)")
    assert form == ""
    assert extra == "(mörksvart ton)"


def test_normalize_term_answers_moves_the_gloss_to_description():
    terms = [
        TermEntry(term="atramen", description="the colour of the guild cloak",
                  suggested_translation="atramen (mörksvart ton)"),
        TermEntry(term="Pot-healer", description="mender of ceramics",
                  suggested_translation="Keramiklagare"),
    ]
    assert normalize_term_answers(terms) == 1
    assert terms[0].suggested_translation == "atramen"
    assert "mörksvart ton" in terms[0].description
    # …and the clean entry is untouched, including its description.
    assert terms[1].suggested_translation == "Keramiklagare"
    assert terms[1].description == "mender of ceramics"


def test_normalize_term_answers_keeps_an_empty_answer_empty():
    """A gloss-only suggestion becomes "no answer", not a fabricated one —
    46 % of real entries already have no answer and that must stay legible."""
    terms = [TermEntry(term="averil", description="a plant",
                       suggested_translation="(a carnivorous flower)")]
    assert normalize_term_answers(terms) == 1
    assert terms[0].suggested_translation is None


def test_normalize_rendering_answers_falls_back_to_the_source():
    """A name form that reduces to nothing keeps the source — that is
    keep_latin behaviour, and it is the safe direction to fail in."""
    nrs = [NameRendering(source="Bear Tower", target_rendering="(oklart)")]
    assert normalize_rendering_answers(nrs) == 1
    assert nrs[0].target_rendering == "Bear Tower"
    assert "oklart" in (nrs[0].notes or "")


# ── K. The book-level name policy ─────────────────────────────────────────


def test_auto_policy_emits_nothing():
    """The default must reproduce pre-policy behaviour byte for byte, or every
    existing book's cached prompt prefix changes for no reason."""
    assert _format_name_policy(None) == ""
    assert _format_name_policy("auto") == ""
    assert _format_name_policy("") == ""


def test_domesticate_and_preserve_say_opposite_things_about_the_same_name():
    dom = _format_name_policy("domesticate")
    pre = _format_name_policy("preserve")
    assert "Black Swan" in dom and "Black Swan" in pre
    # Domesticate carries meaning across; preserve keeps the written form.
    assert "carry that meaning across" in dom
    assert "stay as written" in pre
    # Trademarks are exempt under BOTH — that is the Burger King guarantee.
    assert "trademarks" in dom.lower()


def test_policy_states_that_a_glossary_entry_outranks_it():
    """Policy is the general rule, an entry is the specific one. Without the
    precedence clause the two fight and the model picks."""
    for level in ("domesticate", "preserve"):
        out = _format_name_policy(level)
        assert "the glossary wins" in out
        assert "including any not listed in the glossary" in out


def test_policy_reaches_the_translate_prompt():
    out = _format_glossary({"names": ["Bear Tower"], "terms": [],
                            "name_policy": "domesticate"})
    assert "# NAME POLICY" in out
    assert "carry that meaning across" in out


def test_the_earlier_volumes_policy_wins():
    """A saga that switches naming policy at volume three is exactly the drift
    the series merge exists to stop (D-235). The seed's choice is authoritative
    even when this volume's glossary says otherwise."""
    seed = {"names": ["Corvian"], "terms": [], "name_policy": "preserve"}
    fresh = {"names": ["Dorcas"], "terms": [], "name_policy": "domesticate"}
    merged, _ = merge_series_glossary(seed, fresh)
    assert merged["name_policy"] == "preserve"


def test_a_seed_without_a_policy_adopts_this_volumes():
    """The case `dict(seed)` alone does NOT cover: volume one predates the
    setting, volume two has it. Without the single-value carry-over the choice
    is silently dropped."""
    seed = {"names": ["Corvian"], "terms": []}          # no policy at all
    fresh = {"names": ["Dorcas"], "terms": [], "name_policy": "domesticate"}
    merged, _ = merge_series_glossary(seed, fresh)
    assert merged["name_policy"] == "domesticate"


def test_policy_is_a_real_glossary_field_and_defaults_to_unset():
    g = Glossary(names=[], terms=[])
    assert g.name_policy is None
    assert Glossary(names=[], terms=[], name_policy="preserve").name_policy == "preserve"


# ── K, part two: the policy has to REACH the extraction ───────────────────
#
# It was first built as a review-step-only control, which put it after the
# extraction and behind an optional checkbox — so a user who never ticked
# "Review glossary before translating" could not reach it at all, and one who
# did could not make it steer the pass it was meant to steer. These tests pin
# the wiring that fixes both.


def test_extraction_instruction_mirrors_the_translate_directive():
    """Extraction and translation must want the same thing. If the extractor
    fills the list one way and the prompt asks for the other, the user has to
    overrule every row by hand."""
    from app.glossary import _name_policy_extraction_instruction

    dom = _name_policy_extraction_instruction("domesticate")
    pre = _name_policy_extraction_instruction("preserve")
    assert "TERMS with a target-language rendering, not in NAMES" in dom
    assert "invented names keep their source form" in pre
    # Trademarks are exempt on the domesticating side, as in the translate rule.
    assert "Trademarks" in dom
    # And auto stays silent, so the pre-policy prompt is unchanged.
    assert _name_policy_extraction_instruction(None) == ""
    assert _name_policy_extraction_instruction("auto") == ""


@pytest.mark.asyncio
async def test_policy_reaches_build_glossary_fast(monkeypatch):
    """The whole point of moving the control before the run."""
    import app.glossary as G

    seen: dict = {}

    async def fake_call(**kwargs):
        seen["system_prompt"] = kwargs["system_prompt"]
        return G.FastGlossary(names=[], terms=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    await G.build_glossary_fast("text", "m", "Swedish", name_policy="domesticate")
    assert "NAMING POLICY FOR THIS BOOK" in seen["system_prompt"]
    assert "not in NAMES" in seen["system_prompt"]


@pytest.mark.asyncio
async def test_auto_leaves_the_extraction_prompt_untouched(monkeypatch):
    """A default run must send byte-identical text to what it sent before the
    control existed, or every book's cached prefix moves for nothing."""
    import app.glossary as G

    prompts: list[str] = []

    async def fake_call(**kwargs):
        prompts.append(kwargs["system_prompt"])
        return G.FastGlossary(names=[], terms=[])

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    await G.build_glossary_fast("text", "m", "Swedish")
    await G.build_glossary_fast("text", "m", "Swedish", name_policy="auto")
    assert prompts[0] == prompts[1]
    assert "NAMING POLICY" not in prompts[0]


def test_merge_keeps_the_users_choice():
    """merge_glossaries builds a fresh Glossary. Forgetting the field there
    resets the user's choice the moment Pass 1b succeeds — silently, because
    the fast-only fallback on the failure path DID keep it."""
    from app.glossary import (
        FastGlossary,
        StyleAnalysis,
        VoiceProfile,
        merge_glossaries,
    )

    fast = FastGlossary(names=["Corvian"], terms=[])
    style = StyleAnalysis(voice_profile=VoiceProfile(
        tone="dry", register="literary", narrator_pov="first",
        sentence_rhythm="long",
    ))
    merged = merge_glossaries(fast, style, "m1", "m2", name_policy="preserve")
    assert merged.name_policy == "preserve"


# ── K, part three: it has to work with the glossary switched OFF ──────────
#
# The control first shipped as a row inside the Glossary sub-panel, which
# `glossarySub.hidden = !glossaryOn` hides wholesale — and the value rode on the
# glossary dict, so with no glossary `_format_glossary` returned "" and the
# directive vanished. Both failures landed in exactly the configuration whose UI
# text promised it "applies to every name in the book".


def test_policy_renders_with_no_glossary_at_all():
    from app.jobs import _with_name_policy

    assert _with_name_policy(None, "preserve") == {"name_policy": "preserve"}
    out = _format_glossary(_with_name_policy(None, "preserve"))
    assert "# NAME POLICY" in out
    assert "stay as written" in out


def test_policy_reaches_the_system_prompt_with_no_glossary():
    """The end-to-end version of the same thing: what the model actually sees
    on a run with Auto-glossary and Voice & style both off."""
    from app.jobs import _with_name_policy
    from app.translator import _build_system

    system = _build_system("Swedish", _with_name_policy(None, "domesticate"), "", False)
    text = system if isinstance(system, str) else system[0]
    assert "# NAME POLICY" in text
    assert "carry that meaning across" in text


def test_a_stored_choice_outranks_the_run_setting():
    """Extraction was given this run's policy, and the review editor may have
    changed it since. Either way the stored value is the more specific one."""
    from app.jobs import _with_name_policy

    stored = {"names": [], "name_policy": "preserve"}
    assert _with_name_policy(stored, "domesticate")["name_policy"] == "preserve"


def test_run_setting_fills_a_glossary_that_has_none():
    """A glossary built before this field existed, or carried over from an
    earlier volume that predates it."""
    from app.jobs import _with_name_policy

    old = {"names": ["Corvian"], "terms": []}
    assert _with_name_policy(old, "domesticate")["name_policy"] == "domesticate"
    # …without mutating the caller's dict.
    assert "name_policy" not in old


def test_no_policy_changes_nothing():
    from app.jobs import _with_name_policy

    assert _with_name_policy(None, None) is None
    g = {"names": ["A"]}
    assert _with_name_policy(g, None) is g


# ── H. Name forms for Latin-script targets ────────────────────────────────


def test_latin_target_now_gets_a_name_form_instruction():
    """Was "" for every Latin target until session 197 — which is why a
    Slovenian reader got "Black Swan" and a Swedish one got "Svart svan",
    from the same absent glossary entry."""
    out = _name_rendering_extraction_instruction("Slovenian")
    assert "NAME FORMS" in out
    assert "keep_latin=true" in out
    assert "Slovenian" in out


def test_latin_instruction_forbids_the_two_answer_shape():
    """Same rule as L, stated at the point of production rather than repaired
    afterwards."""
    out = _name_rendering_extraction_instruction("Swedish")
    assert "exactly ONE form per entry" in out
    assert "parenthetical" in out


def test_non_latin_target_keeps_the_transliteration_question():
    out = _name_rendering_extraction_instruction("Russian")
    assert "non-Latin script" in out
    assert "transcription" in out
    assert "NAME FORMS" not in out


def test_latin_instruction_does_not_ask_about_meaning():
    """translate_meaning is the policy question (K), asked of the user. The
    extractor runs before the user has answered it, so it must not guess."""
    out = _name_rendering_extraction_instruction("Swedish")
    assert "translate_meaning" not in out


def test_no_target_language_asks_nothing():
    assert _name_rendering_extraction_instruction("") == ""
    assert _name_rendering_extraction_instruction(None) == ""


# ─── every start payload carries the choice (session 201) ───────────────────
#
# name_policy is threaded through five layers (main.ts → lib.rs → sidecar.rs →
# cli/sidecar.py → the job), so a missing line in ONE send site is invisible:
# the setting simply has no effect on that path and nothing errors. That is
# exactly what happened to the one-chapter preview — every layer below it was
# wired, the invoke call was not, so the preview ran on Auto while the full run
# of the same book ran on the user's choice. Parsed from source because the repo
# has no JS test runner (see test_custom_endpoint_sub_selects).

_ROOT = Path(__file__).resolve().parent.parent
_MAIN_TS = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
_LIB_RS = (_ROOT / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")

# Every Tauri command that starts work which reads a glossary or writes prose.
_POLICY_COMMANDS = [
    "start_translation",
    "start_batch_translation",
    "start_glossary",
    "start_preview_chapter",
]


@pytest.mark.parametrize("command", _POLICY_COMMANDS)
def test_the_rust_command_accepts_a_name_policy(command):
    m = re.search(rf"async fn {command}\((.*?)\n\) -> ", _LIB_RS, re.S)
    assert m, f"{command} not found in src-tauri/src/lib.rs"
    assert "name_policy: Option<String>" in m.group(1), (
        f"{command} does not accept name_policy"
    )


def test_every_invoke_of_those_commands_sends_the_policy():
    """The frontend half of the same rule. A command in the list above whose
    invoke omits namePolicy silently drops the user's choice."""
    offenders = []
    for command in _POLICY_COMMANDS:
        for m in re.finditer(rf'invoke<[^>]*>\("{command}",\s*\{{', _MAIN_TS):
            # Read the object literal that follows, brace-balanced.
            i = _MAIN_TS.index("{", m.end() - 1)
            depth, j = 0, i
            while j < len(_MAIN_TS):
                if _MAIN_TS[j] == "{":
                    depth += 1
                elif _MAIN_TS[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            payload = _MAIN_TS[i:j]
            if "namePolicy" not in payload:
                line = _MAIN_TS[:m.start()].count("\n") + 1
                offenders.append(f"{command} at src/main.ts:{line}")
    assert offenders == [], (
        "these start payloads drop the naming policy:\n  " + "\n  ".join(offenders)
    )


def test_the_policy_is_read_from_the_radio_group_not_a_select():
    """effectiveNamePolicy is what those payloads call; "" (Auto) must become
    null rather than an empty string the sidecar would have to interpret."""
    m = re.search(r"function effectiveNamePolicy\(.*?\n\}", _MAIN_TS, re.S)
    assert m, "effectiveNamePolicy not found"
    assert 'name="name-policy"' in m.group(0) and "|| null" in m.group(0)
