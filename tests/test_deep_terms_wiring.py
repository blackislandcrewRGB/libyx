"""Deep terms: the ordering fix, and the five surfaces the flag has to cross.

Two separate failures are pinned here, and neither one raises on its own.

**The ordering.** The term pass shipped as the LAST step in `build_glossary_fast`,
after both top-ups. It is the step that ADDS terms — 288 against 38 on the
measured book — and 67 of those arrived with no target rendering. A target form
is the only glossary channel measured to change translation output (§5c, +12.2
pp, 65 % of the errors removed), so running the pass after the top-up left that
channel empty on precisely the entries it exists to contribute. Nothing errored;
the glossary was simply worse.

**The wiring.** Pass 1a runs from three places and the flag reaches it from five
UI surfaces. A surface that drops it produces a working run with a quietly
smaller glossary — and the preview is the sharp one, because it PROMOTES its
glossary to the book's own (H12) and the reuse rule then stops the full run from
ever rebuilding it. One surface honouring a new option and its sibling silently
not is the shape D-272 was four bugs of.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import app.glossary as G
from app.glossary import FastGlossary, TermEntry

REPO = Path(__file__).resolve().parent.parent


async def _zero():
    return 0


# ─── D: the prompt and the pass agree on who owns terms ─────────────────────
#
# Pass 1a stops asking for TERMS exactly when the term pass is going to run, and
# the two conditions are one expression in `build_glossary_fast` rather than two
# that can drift. A drift in either direction is silent and total: ask nobody and
# the book has no terms at all; ask both and the narrowing bought nothing.


async def _prompt_for(monkeypatch, **kwargs) -> str:
    """Pass 1a's system prompt for one `build_glossary_fast` configuration."""
    seen: list[str] = []

    async def fake_pass1a(**kw):
        seen.append(kw["system_prompt"])
        return FastGlossary(names=[], terms=[])

    async def fake_term_pass(*a, **k):
        return 0

    monkeypatch.setattr(G, "_call_json_schema", fake_pass1a)
    monkeypatch.setattr(G, "classify_candidates", lambda *a, **k: _zero())
    monkeypatch.setattr("app.term_pass.run_term_pass", fake_term_pass)
    monkeypatch.setattr(G, "top_up_name_renderings", lambda *a, **k: _zero())
    monkeypatch.setattr(G, "top_up_term_forms", lambda *a, **k: _zero())

    await G.build_glossary_fast("t", "m", "Swedish", **kwargs)
    return seen[0]


@pytest.mark.asyncio
async def test_pass1a_drops_the_terms_ask_when_the_term_pass_will_run(monkeypatch):
    prompt = await _prompt_for(monkeypatch, chapters=["c"], deep_terms=True)
    assert "TERMS —" not in prompt
    assert "belong here TOO" in prompt, \
        "terms dropped without widening NAMES — sense-bearing proper nouns now " \
        "have nowhere to land and no promotion can recover them"


@pytest.mark.asyncio
async def test_pass1a_keeps_the_terms_ask_when_the_flag_is_off(monkeypatch):
    """The library-core default. Nothing else in the chain collects terms, so
    the prompt has to."""
    prompt = await _prompt_for(monkeypatch, chapters=["c"], deep_terms=False)
    assert "TERMS —" in prompt


@pytest.mark.asyncio
async def test_pass1a_keeps_the_terms_ask_when_there_are_no_chapters(monkeypatch):
    """The case a second copy of the condition would get wrong. `deep_terms` is
    true here, but the term pass is gated on `deep_terms AND chapters` — with no
    chapters it never runs, and a prompt that trusted the flag alone would ship a
    book with an empty terms field and no step that could have filled it."""
    prompt = await _prompt_for(monkeypatch, deep_terms=True)
    assert "TERMS —" in prompt


# ─── the ordering fix ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_term_pass_runs_before_the_form_top_up(monkeypatch):
    """Order, asserted as a sequence rather than a pair, because the term pass
    also has to stay AFTER the candidate pass — that one adds names and terms,
    and the exclusion list handed to the term pass is built from both."""
    order: list[str] = []

    async def fake_pass1a(**kwargs):
        order.append("pass1a")
        return FastGlossary(names=[], terms=[])

    async def fake_candidates(*a, **k):
        order.append("candidates")
        return 0

    async def fake_term_pass(*a, **k):
        order.append("term_pass")
        return 0

    async def fake_name_topup(*a, **k):
        order.append("name_topup")
        return 0

    async def fake_term_topup(*a, **k):
        order.append("term_topup")
        return 0

    monkeypatch.setattr(G, "_call_json_schema", fake_pass1a)
    monkeypatch.setattr(G, "classify_candidates", fake_candidates)
    monkeypatch.setattr("app.term_pass.run_term_pass", fake_term_pass)
    monkeypatch.setattr(G, "top_up_name_renderings", fake_name_topup)
    monkeypatch.setattr(G, "top_up_term_forms", fake_term_topup)

    await G.build_glossary_fast("t", "m", "Swedish", chapters=["c"],
                                deep_terms=True)

    assert order == ["pass1a", "candidates", "term_pass",
                     "name_topup", "term_topup"]


@pytest.mark.asyncio
async def test_a_term_the_term_pass_adds_gets_its_form_filled(monkeypatch):
    """The bug itself, end to end through the real top-up.

    Before the fix this asserted the opposite by construction: the top-up had
    already run and closed over the terms Pass 1a produced, so a term appended
    afterwards kept its blank forever.
    """
    # Three of them: the top-up declines to spend a call on fewer
    # (`_TERM_TOPUP_MIN_MISSING`), and the term pass returns tens to hundreds.
    added = ["soletaken", "otataral", "warren"]
    forms = {"soletaken": "skiftare", "otataral": "otataral-malm",
             "warren": "gångrum"}

    async def fake_call(**kwargs):
        caller = kwargs["caller"]
        if caller == "build_glossary_fast":
            return FastGlossary(names=[], terms=[])
        if caller == "top_up_term_forms":
            return G._TermFormTopUp(terms=[
                G.TermEntry(term=t, description="d",
                            suggested_translation=forms[t])
                for t in added
            ])
        raise AssertionError(f"unexpected caller {caller}")

    async def fake_term_pass(chapters, glossary, *a, **k):
        # What the real pass does with an answer it could not give: appends the
        # term with no rendering (term_pass.py stores a blank rather than
        # echoing the source — that is D-256's rule, one module over).
        glossary.terms = list(glossary.terms or []) + [
            TermEntry(term=t, description="term pass",
                      suggested_translation=None)
            for t in added
        ]
        return len(added)

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    monkeypatch.setattr(G, "classify_candidates", lambda *a, **k: _zero())
    monkeypatch.setattr(G, "top_up_name_renderings", lambda *a, **k: _zero())
    monkeypatch.setattr("app.term_pass.run_term_pass", fake_term_pass)

    out = await G.build_glossary_fast("t", "m", "Swedish", chapters=["c"],
                                      deep_terms=True)

    assert [t.term for t in out.terms] == added
    assert [t.suggested_translation for t in out.terms] == \
        [forms[t] for t in added]


@pytest.mark.asyncio
async def test_the_term_pass_still_sees_what_the_candidate_pass_added(
    monkeypatch,
):
    """The half of the old ordering that was right, and is easy to lose while
    fixing the other half: the candidate pass adds names and terms, and the term
    pass is told not to re-propose them."""
    seen: dict = {}

    async def fake_call(**kwargs):
        if kwargs["caller"] == "build_glossary_fast":
            return FastGlossary(names=[], terms=[])
        return FastGlossary(names=[], terms=[])

    async def fake_candidates(chapters, glossary, *a, **k):
        glossary.names = list(glossary.names or []) + ["Whiskeyjack"]
        return 1

    async def fake_term_pass(chapters, glossary, *a, **k):
        seen["names"] = list(glossary.names or [])
        return 0

    monkeypatch.setattr(G, "_call_json_schema", fake_call)
    monkeypatch.setattr(G, "classify_candidates", fake_candidates)
    monkeypatch.setattr(G, "top_up_name_renderings", lambda *a, **k: _zero())
    monkeypatch.setattr(G, "top_up_term_forms", lambda *a, **k: _zero())
    monkeypatch.setattr("app.term_pass.run_term_pass", fake_term_pass)

    await G.build_glossary_fast("t", "m", "Swedish", chapters=["c"],
                                deep_terms=True)

    assert seen["names"] == ["Whiskeyjack"]


# ─── the wiring, surface by surface ─────────────────────────────────────────

@pytest.mark.parametrize("path", ["cli/sidecar.py", "app/jobs.py"])
def test_every_pass1a_call_site_forwards_deep_terms(path):
    """Three call sites, one option. A site that forgets it silently ignores the
    user's choice — no error, just a smaller glossary. Same guard, and same
    reasoning, as `test_every_pass1a_call_site_passes_chapters`."""
    src = (REPO / path).read_text(encoding="utf-8")
    calls = re.findall(r"await build_glossary_fast\((.*?)\n\s*\)", src, re.S)
    assert calls, f"no build_glossary_fast call found in {path}"
    for call in calls:
        assert "deep_terms=" in call, \
            f"{path}: a Pass 1a call site drops deep_terms="


def test_every_glossary_phase_call_site_forwards_deep_terms():
    """`_run_glossary_as_phase` is the shared entry for translate, batch and the
    standalone glossary job — three callers, and the option has to survive all
    three."""
    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    calls = re.findall(r"await _run_glossary_as_phase\((.*?)\n\s*\)", src, re.S)
    assert len(calls) == 3, f"expected 3 call sites, found {len(calls)}"
    for call in calls:
        assert "deep_terms=" in call, \
            "a _run_glossary_as_phase call site drops deep_terms="


def test_the_preview_forwards_it_too():
    """The preview PROMOTES its glossary to the book's own (H12), and the reuse
    rule then keeps the full run from rebuilding it. A preview that ignored the
    flag would hand the paid run a glossary built without the term pass, with
    nothing anywhere saying so."""
    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    call = re.search(r"await preview_chapter_job\((.*?)\n\s*\)", src, re.S)
    assert call, "preview_chapter_job call not found"
    assert "deep_terms=" in call.group(1)


def _without_preset_snapshot(src: str) -> str:
    """main.ts with the run-preset snapshot cut out.

    A saved preset RECORDS the settings a job-start payload SENDS, so it names
    several of the same fields — but it starts no job, and counting it as a
    dispatch site would make this guard pass while a real surface is missing
    one. Cutting the two regions keeps the count measuring what it claims to.
    """
    out = src
    for sig in ("interface PresetSettings {", "function capturePreset("):
        if sig not in out:
            continue
        i = out.index(sig)
        depth, started = 0, False
        for k in range(i, len(out)):
            if out[k] == "{":
                depth += 1
                started = True
            elif out[k] == "}":
                depth -= 1
                if started and depth == 0:
                    out = out[:i] + out[k + 1:]
                    break
    return out


def test_every_ui_surface_sends_deep_terms():
    """Five invoke() payloads carry `namePolicy`; every one of them also starts a
    run that builds a glossary, so every one of them has to carry this too.

    Still asserted after the checkbox was removed, and the reason is the point:
    the flag did not move into the sidecar's default. `build_glossary_fast` keeps
    `deep_terms=False`, because whether to spend that is the CALLER's decision —
    a property of the library core, of which Libyx-the-app is one caller. So the
    payloads still have to say it, on every surface, or a run silently reverts to
    a sample-only term list."""
    src = _without_preset_snapshot((REPO / "src/main.ts").read_text(encoding="utf-8"))
    name_policy_sites = src.count("namePolicy:")
    assert name_policy_sites == 5, \
        f"payload count changed ({name_policy_sites}) — re-check this guard"
    # Five payloads + the estimate's own predicate, all now via the constant.
    assert src.count("deepTerms") >= 5


def test_the_library_core_default_stays_off():
    """The app decides; the module does not. Flipping this default would make
    every other caller of build_glossary_fast — tests, scripts, a future
    surface — silently pay for a whole-book scan it never asked for."""
    src = (REPO / "app/glossary.py").read_text(encoding="utf-8")
    assert "deep_terms: bool = False," in src, \
        "build_glossary_fast's default flipped — the spend decision left the caller"


@pytest.mark.parametrize("variant", ["Start", "StartBatch", "StartGlossary",
                                     "StartPreview"])
def test_the_rust_command_carries_deep_terms(variant):
    """serde drops unknown fields silently in both directions: a Python handler
    reading `deep_terms` from a command the Rust side never serialises gets
    False, forever, with no error on either side."""
    src = (REPO / "src-tauri/src/sidecar.rs").read_text(encoding="utf-8")
    body = src.split(f"    {variant} {{", 1)
    assert len(body) == 2, f"variant {variant} not found"
    # Up to the next variant at the same indent.
    block = re.split(r"\n    [A-Z][A-Za-z]* \{", body[1])[0]
    assert "deep_terms: Option<bool>," in block


# ─── the estimate ───────────────────────────────────────────────────────────

def test_the_estimate_mirrors_the_python_chunking_constants():
    """The term pass is the only glossary step whose call count depends on book
    length, so the estimate has to model it per book — with the same numbers the
    pass actually uses. Mirrored constants that nothing compares are how the
    target-language list ended up wrong in three places (D-240)."""
    import app.term_pass as TP

    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    chunk = re.search(r"const TERM_PASS_CHUNK_CHARS = ([\d_]+);", src)
    max_chunks = re.search(r"const TERM_PASS_MAX_CHUNKS\s*= ([\d_]+);", src)
    assert chunk and max_chunks, "estimate constants not found in main.ts"

    assert int(chunk.group(1).replace("_", "")) == TP._CHUNK_CHARS
    assert int(max_chunks.group(1).replace("_", "")) == TP._MAX_CHUNKS
