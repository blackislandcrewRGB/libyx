"""Voice & style without a glossary, and the occurrence backfill.

**Voice-only.** `deepEnabled = glossaryOn` was never a structural fact — it
arrived in a May-2026 layout redesign and only its batch half was ever
revisited. MEASURED (docs/VOICE_PASS_DECOUPLING_INVESTIGATION.md §4): Pass 1b
returns a complete profile from an EMPTY glossary on 3/3 books, first attempt.

The sharp test here is `test_glossary_off_and_voice_off_still_runs_nothing`.
Opening the phase gate to `deep_analysis` is a money bug waiting to happen: that
flag defaulted to True on the wire, so every pre-session-211 payload that said
glossary_mode="off" would suddenly buy a voice pass nobody asked for. The
existing `test_e2e_glossary_mode.py::test_off_mode_skips_glossary_phase` caught
exactly that during development — this file pins the fix from the other side.

**Backfill.** The editor's ranking reads a sibling file written during a
glossary BUILD, so 67 of 67 books in one real library had none and the editor
showed extraction order — which put the author, his publisher and his book
designer in the first twelve names.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _fn_ts(src: str, header: str) -> str:
    """One top-level function body, header line to its closing brace in column 0."""
    start = src.index(header)
    return src[start:src.index("\n}", start)]


# ─── the phase gate ─────────────────────────────────────────────────────────

def test_all_phase_gates_admit_the_voice_pass():
    """Three call sites, one predicate. A site keeping the two-term version
    silently drops the user's choice on exactly the runs that ask for it —
    the shape D-272 was four bugs of."""
    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    assert "if auto_glossary or series_seed_epub_id or deep_analysis:" in src
    assert not re.search(
        r"if auto_glossary or series_seed_epub_id:\n", src), \
        "a phase gate still requires the glossary for Voice & style"


def test_glossary_off_and_voice_off_still_runs_nothing():
    """The money guard. `deep_analysis` used to default True unconditionally;
    with the gate now reading it, that default would fire the phase on every
    old payload that said glossary_mode="off" — buying a voice pass nobody
    asked for. The default has to track Auto-glossary."""
    # Exempted BY FUNCTION rather than by a source snippet. The carve-out used
    # to be three exact lines of `_handle_start_glossary`, and an unrelated line
    # inserted between them silently un-exempted it — the property was intact
    # and the test failed anyway. The standalone glossary job is exempt because
    # it has no gate and always runs the phase, so its True default cannot fire
    # anything extra.
    import ast

    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name == "_handle_start_glossary":
            continue
        body = ast.get_source_segment(src, node) or ""
        if 'payload.get("deep_analysis", True)' in body:
            offenders.append(node.name)
    assert not offenders, \
        f"gated call site(s) still default deep_analysis to True: {offenders}"
    assert src.count(
        'payload.get("deep_analysis", glossary_mode == "auto")') == 2


def test_the_carry_over_branch_still_requires_a_seed():
    """The branch used to serve one case and now serves two. Carry-over must
    stay gated on the seed — without it, `apply_series_seed(paths, None, ...)`
    would run on an ordinary voice-only run."""
    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    body = src.split("    if not run_fast_pass:", 1)[1].split("\n    # ── Pass 1a", 1)[0]
    seed_at = body.index("if series_seed_epub_id:")
    apply_at = body.index("apply_series_seed(")
    assert seed_at < apply_at, \
        "apply_series_seed is reachable without a seed"


def test_the_voice_only_branch_passes_an_empty_glossary_and_the_name_policy():
    """name_policy is user-set and reaches every name in the book, including the
    ones no list captured (D-249) — it belongs on a voice-only glossary exactly
    as much as on a full one.

    Asserted over the branch rather than over the call's tail: the base is
    chosen (empty, or the glossary carried over from the seed) above the call.

    The base itself is no longer a literal here — it moved to
    `app.glossary.empty_glossary_base` when the batch collector needed the same
    one, and needed it for a reason worth recording: `Glossary` REQUIRES names
    and terms, so a voice-only run that starts from `{}` produces a dict that
    fails validation and gets discarded. The collector's first test caught
    exactly that. So this follows the invariant across the move instead of
    dropping it: the branch must call the shared base WITH the policy, and the
    shared base must be the thing that supplies names, terms and the policy.
    Checking only one end would let the other stop doing its half in silence."""
    from app.glossary import empty_glossary_base

    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    body = src.split("    if not run_fast_pass:", 1)[1].split("\n    # ── Pass 1a", 1)[0]
    assert "_upgrade_glossary_voice_style(" in body
    assert "empty_glossary_base(name_policy)" in body, \
        "the voice-only branch no longer hands the user's name policy to the " \
        "base it builds"

    base = empty_glossary_base("domesticate")
    assert base["names"] == [] and base["terms"] == [], \
        "empty_glossary_base stopped supplying the two fields Glossary " \
        "requires — a voice-only run's merge will now fail validation and be " \
        "thrown away"
    assert base["name_policy"] == "domesticate"


@pytest.mark.asyncio
async def test_the_upgrade_helper_reports_whether_it_wrote(monkeypatch, tmp_path):
    """The voice-only caller needs to know: a failure there leaves NO glossary,
    not an old one, and the run has to be flagged voice_degraded."""
    import cli.sidecar as S

    class _Runner:
        async def set_state(self, *a, **k):
            return None

    class _Paths:
        root = tmp_path
        source = tmp_path / "nope.epub"      # deliberately absent
        glossary = tmp_path / "glossary.json"

    wrote = await S._upgrade_glossary_voice_style(
        _Runner(), job_id="j", paths=_Paths(),
        existing={"names": [], "terms": []},
        target_language="Swedish", style_model="m",
    )
    assert wrote is False
    assert not _Paths.glossary.exists()


# ─── the UI half ────────────────────────────────────────────────────────────

def test_the_voice_toggle_is_no_longer_gated():
    """Asserting only that the RIGHT line exists is what let this regress. It
    did exist — and a second site put the gate back four lines later in the same
    call stack, so the toggle was still grey with Auto-glossary off. The load-
    bearing assertion is the ABSENCE of any competing glossary-derived write."""
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    assert "const deepEnabled = glossaryOn;" not in src
    assert "deepAnalysisToggle.disabled = false;" in src

    writes = re.findall(r"deepAnalysisToggle\.disabled\s*=\s*([^;]+);", src)
    offenders = [w for w in writes if "glossaryToggle" in w or "glossaryOn" in w]
    assert not offenders, (
        "a site still derives the voice toggle's enabled state from the glossary: "
        f"{offenders} — D-281 decoupled them")


def test_the_series_ui_does_not_clear_the_reuse_lock():
    """`setPolishControlsEnabled` disables the voice toggle for a reuse run and
    then calls `setSeriesInheritanceUi(false)` eight lines later. That function
    re-derived the flag from the glossary, which a reuse run force-locks ON — so
    the lock evaporated inside the same call that set it. It must now respect the
    reuse state instead."""
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    fn = re.search(r"function setSeriesInheritanceUi\(.*?\n}\n", src, re.S)
    assert fn, "setSeriesInheritanceUi not found"
    m = re.search(r"deepAnalysisToggle\.disabled\s*=\s*([^;]+);", fn.group(0))
    assert m, "setSeriesInheritanceUi no longer sets the flag"
    expr = m.group(1)
    assert "pendingReuseEpubId" in expr, \
        "the series UI can clear the reuse lock on the voice toggle again"
    assert "glossary" not in expr.lower()


def test_deep_terms_is_still_gated():
    """The distinction is the whole point: deep terms IS a step inside Pass 1a,
    so with no glossary pass there is genuinely nothing for it to extend.

    This used to be a UI gate (`deepTermsToggle.disabled = !glossaryOn`). The
    toggle is gone — the term pass runs on every glossary run — so the payloads
    now send it unconditionally, and the gate that matters is the BACKEND one:
    `run_fast_pass` false returns before `build_glossary_fast` is ever called, in
    both its branches. Asserted here rather than in the UI because this is the
    layer that spends money, and it is the layer D-281's cost bug got wrong."""
    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    body = src.split("    if not run_fast_pass:", 1)
    assert len(body) == 2, "the run_fast_pass early branch is gone"
    # Everything up to the next top-level statement in the function.
    block = re.split(r"\n    [a-zA-Z_#]", body[1])[0]
    assert block.count("return") >= 2, \
        "a run_fast_pass=False branch no longer returns — the term pass can now bill"
    assert "build_glossary_fast" not in block, \
        "build_glossary_fast reachable with run_fast_pass=False — deep_terms would bill"


def test_the_payloads_send_deep_terms_unconditionally():
    """Consequence of the above: with the backend gate holding, the UI does not
    need one. A payload that re-derives the condition would only be able to get
    it wrong — and every one of them used to read a toggle that no longer
    exists."""
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    assert "deepTermsToggle" not in src, \
        "a deep-terms toggle read survives — the checkbox is gone from index.html"
    assert "const DEEP_TERMS_ALWAYS_ON = true;" in src


def test_the_estimate_prices_a_voice_only_run():
    """Pass 1b is the EXPENSIVE half (median $0.082/book against Pass 1a's
    ~$0.06, D-234). A `deepOn` still gated on the glossary toggle would quote
    $0 for the one configuration where the voice pass is the entire bill."""
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    assert not re.search(
        r"deepOn\s*=\s*!reusing && (?:!seriesOn && )?glossaryToggle\.checked "
        r"&& deepAnalysisToggle\.checked", src), \
        "a cost estimate still zeroes Pass 1b when Auto-glossary is off"


def test_every_review_gate_admits_a_voice_only_run():
    """A voice-only run writes a real glossary.json and the editor renders its
    voice sections, so review-before-translate applies.

    This test used to sweep for `canReview =` / `willHaveGlossary =` sites and
    require at least three, each consulting some voice toggle. That shape was
    the bug: sweeping for the DERIVING sites could never see the one site that
    consumed the answer without deriving it (startTranslation's pause, gated on
    `glossaryToggle.checked` alone), and "at least three copies" rewarded the
    duplication. The translate flow now has one owner, `willBuildGlossary()`;
    the preview panel keeps its own, `previewWillBuildGlossary()`, because it
    reads different controls — and it got one for the same reason, one screen
    later: its Run button carried the narrower copy and ran a voice-only preview
    past the pause its own ticked checkbox promised (session 216).
    """
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    for fn, voice_term in (("willBuildGlossary", "deepAnalysisToggle.checked"),
                           ("previewWillBuildGlossary", "previewVoiceToggle.checked")):
        owner = src.split(f"function {fn}(", 1)[1].split("\n}", 1)[0]
        assert voice_term in owner, \
            f"{fn}: the review predicate ignores a voice-only run"

    # Nothing else re-derives either of them. A further copy is the next to drift.
    assert len(re.findall(r"(?:willHaveGlossary|canReview)\s*=", src)) == 1, \
        "a review predicate was hand-rolled again instead of calling the owner"
    preview = re.search(r"const canReview = ([^;]+);", src)
    assert preview and preview.group(1).strip() == "previewWillBuildGlossary()", \
        f"the preview review gate no longer reads its owner: {preview and preview.group(1)!r}"


# ─── the occurrence backfill ────────────────────────────────────────────────

def test_the_backfill_subcommand_is_registered():
    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    assert 'sub.add_parser(\n        "count-occurrences"' in src
    assert 'if args.command == "count-occurrences":' in src


def test_the_backfill_command_is_registered_and_offline():
    """No key injection: the counts come from the book already on disk. A
    version that injected keys would still work, but it would say the wrong
    thing about a step that must never be able to bill."""
    src = (REPO / "src-tauri/src/lib.rs").read_text(encoding="utf-8")
    assert "async fn count_glossary_occurrences(" in src
    handler = src.split("invoke_handler", 1)[1]
    assert "count_glossary_occurrences," in handler
    body = src.split("async fn count_glossary_occurrences(", 1)[1] \
              .split("\n}\n", 1)[0]
    assert "inject_keychain_keys" not in body, \
        "the offline backfill injects API keys"


def test_the_backfill_runs_before_the_first_render(monkeypatch):
    """Re-rendering a screen the user may already be editing is how edits get
    clobbered, and this editor has no dirty tracking. So the count has to
    resolve before renderGlossaryEditor, not after it."""
    src = (REPO / "src/main.ts").read_text(encoding="utf-8")
    body = src.split("async function enterGlossaryReview(", 1)[1] \
              .split("\n}\n", 1)[0]
    assert body.index("loadOccurrences(") < body.index("renderGlossaryEditor("), \
        "the occurrence backfill resolves after the editor has rendered"


def test_a_missing_book_is_not_an_error(tmp_path, monkeypatch):
    """The one genuinely unfixable case — the counts come from the book text.
    It must report ok:false, not raise: the editor then renders unranked,
    exactly as it did before this existed."""
    import cli.sidecar as S

    class _Paths:
        root = tmp_path
        source = tmp_path / "gone.epub"
        glossary = tmp_path / "glossary.json"

    _Paths.glossary.write_text(json.dumps({"names": [], "terms": []}))
    monkeypatch.setattr("app.storage.book_paths", lambda _id: _Paths)

    out = S._count_occurrences_impl("whatever")
    assert out["ok"] is False and "no longer on disk" in out["error"]


def test_the_backfill_writes_the_file_the_editor_reads(tmp_path, monkeypatch):
    """End to end through the real compute + write, against the real filename.
    A backfill writing a name the reader does not look for is inert, and inert
    is precisely the state this feature exists to fix."""
    import cli.sidecar as S
    from app.glossary_occurrences import OCCURRENCES_FILENAME

    class _Paths:
        root = tmp_path
        source = tmp_path / "book.epub"
        glossary = tmp_path / "glossary.json"

    _Paths.source.write_text("x")     # existence is all the impl checks
    _Paths.glossary.write_text(json.dumps({
        "names": ["Corvian", "Ulver"],
        "terms": [{"term": "atramen", "description": "d"}],
    }))
    monkeypatch.setattr("app.storage.book_paths", lambda _id: _Paths)
    monkeypatch.setattr(
        "app.epub.extract_book_chapters",
        lambda _p: ["Corvian walked. Corvian stopped. The atramen cloak."])

    out = S._count_occurrences_impl("whatever")
    assert out["ok"] is True

    data = json.loads((tmp_path / OCCURRENCES_FILENAME).read_text(encoding="utf-8"))
    assert data["names"]["Corvian"] == 2
    assert data["names"]["Ulver"] == 0
    assert data["terms"]["atramen"] == 1


def test_voice_and_style_is_not_gated_on_the_glossary():
    """The invariant D-281 actually measured, pinned as a fact about the CODE.

    The two tests this replaces asserted the voice card's POSITION — that it sat
    in a section of its own, outside #glossary-section, and that the Glossary
    header's Minimize did not reach it. Position was a proxy for the finding
    (Pass 1b returns a complete voice profile from an EMPTY glossary, 3/3 books,
    first attempt), and the proxy has now come apart from the thing: the
    restructure puts all three peers in one section named for all three, and the
    dependency is still gone.

    Worth recording how badly the old test held up. It read

        vs = html.index('id="voice-style-section"')
        assert vs < card < names

    which is an ORDER check wearing a containment check's name — it went on
    passing through the exact move it existed to catch, because the ids kept
    their relative order inside the new section. A test whose name says
    "is not inside X" must look at what X contains."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")

    # 1. The enable path sets it free unconditionally — no `glossaryOn &&`.
    fn = _fn_ts(ts, "function setPolishControlsEnabled(")
    assert "deepAnalysisToggle.disabled = false;" in fn, \
        "setPolishControlsEnabled no longer frees the voice toggle unconditionally"

    # 2. The series/reuse owner must not re-derive the glossary term. This is
    #    the line D-287 found put back four lines after it was cleared.
    inh = _fn_ts(ts, "function setSeriesInheritanceUi(")
    m = re.search(r"deepAnalysisToggle\.disabled = ([^;]+);", inh)
    assert m, "setSeriesInheritanceUi no longer owns the voice toggle's disabled state"
    assert "glossaryToggle" not in m.group(1), \
        f"the voice toggle is gated on the glossary again: {m.group(1)}"

    # 3. A voice-only run still counts as producing a glossary.
    assert "|| deepAnalysisToggle.checked" in _fn_ts(ts, "function willBuildGlossary("), \
        "willBuildGlossary no longer admits a voice-only run"

    # 4. Markup: the voice controls are a PEER block, not children of the
    #    glossary block. This is the containment assertion the old test only
    #    appeared to make — #glossary-group opens the Glossary sub-block, and
    #    #voice-style-section must close outside it.
    #
    #    The Glossary peer is TWO sibling elements since the equal-height pass:
    #    an .option-group-head (label row + lead card, the only part that shares
    #    a grid row with the other peers) and an .option-group-rest. The span to
    #    test against is therefore head-open → rest-close, not one element's
    #    close. Anchored on the id plus the rest's closing marker rather than on
    #    a class name, so a future layout change that renames the wrapper still
    #    leaves this measuring containment rather than silently finding nothing.
    html = (REPO / "index.html").read_text(encoding="utf-8")
    group_open = html.index('id="glossary-group"')
    group_close = html.index("<!-- /option-group-rest: Glossary -->")
    vs = html.index('id="voice-style-section"')
    assert group_open < group_close, "sanity: the Glossary sub-block markers moved"
    assert not (group_open < vs < group_close), \
        "the Voice & style block is nested inside the Glossary block again"


def test_the_disclosure_covers_the_whole_family_and_disables_nothing():
    """Replaces test_minimize_does_not_reach_voice_and_style.

    Its premise was that a collapse must NOT reach Voice & style, because the
    collapse lived in a header that named only the glossary. The section now
    names all three peers, so the opposite is required: closing it must hide
    every one of them, or a closed section would silently leave controls behind.

    What has to stay true is the other half — the disclosure changes VISIBILITY
    and nothing else. Four functions already write `disabled` across these
    controls in a fixed order, and setSeriesInheritanceUi's own comment records
    two bugs caused by one of them re-deriving another's term."""
    html = (REPO / "index.html").read_text(encoding="utf-8")
    body_open = html.index('id="glossary-body"')
    body_close = html.index("<!-- /#glossary-body -->")
    for el_id in ("glossary-option-card", "deep-analysis-option-card",
                  "names-section", "review-before-translate-card",
                  "series-option-card"):
        i = html.index(f'id="{el_id}"')
        assert body_open < i < body_close, \
            f"#{el_id} is outside #glossary-body — closing the section leaves it on screen"

    # The summary line is OUTSIDE the collapsible body: closing the section must
    # hide controls, not information.
    assert html.index('id="glossary-summary"') < body_open, \
        "the summary line is inside the collapsible body — it would vanish when closed"

    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    fn = _fn_ts(ts, "function applyGlossaryDisclosure(")
    assert "disabled" not in fn, \
        "the disclosure writes `disabled` — it is a fifth writer in the cascade"


def test_review_sits_directly_under_auto_glossary():
    """It is what happens NEXT to the list Auto-glossary builds, and it is
    opt-out — it should read as part of the default path, not as an extra after
    the series option most runs leave alone."""
    html = (REPO / "index.html").read_text(encoding="utf-8")
    auto = html.index('id="glossary-option-card"')
    review = html.index('id="review-before-translate-card"')
    series = html.index('id="series-option-card"')
    assert auto < review < series, \
        "the Glossary section order is not Auto-glossary → Review → Series"


# ── The Library badge for a voice-only run (D-349) ──────────────────────────
#
# Reported from the app: a book the user had run Voice & style on — Auto-glossary
# off — carried the badge "GLOSSARY + VOICE & STYLE". That pass still writes a
# `glossary.json`, holding the voice profile with empty name/term lists, and both
# the Rust flag and the chip read the file's EXISTENCE as "there is a glossary".
#
# The fix is a third fact, not a changed one: `has_glossary` still means "there
# is something to reuse and edit" (the profile is reused free, and the editor has
# had a voice-only heading since D-282), while `glossary_terms` says whether any
# terminology is in it. Making `has_glossary` false instead would have taken away
# the Edit glossary button from the only people who need it most.


def test_the_card_has_three_glossary_states_not_two():
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    chip = ts.split("gchip.className = \"lib-chip lib-chip-glossary\";", 1)[1] \
             .split("gchip.title", 1)[0]
    assert "b.glossary_terms && b.glossary_voice_style" in chip
    assert 'library.gchip.voice_style' in chip, \
        "no voice-only label — a voice pass is still reported as a glossary"
    # …and the terminology label is gated on terminology, not on the file.
    assert re.search(r"b\.glossary_terms \?\s*t\(\"library\.gchip\.glossary\"\)", chip), \
        "the plain Glossary label is not gated on glossary_terms"


def test_edit_glossary_still_opens_on_a_voice_only_book():
    """The button is gated on `has_glossary`, which must NOT have been narrowed
    to mean terminology — a voice profile is exactly the thing a user opens the
    editor to read."""
    ts = (REPO / "src/main.ts").read_text(encoding="utf-8")
    assert "if (b.has_glossary || b.status !== \"in_progress\")" in ts
    gate = ts.split("if (b.has_glossary || b.status !== \"in_progress\")", 1)[1][:700]
    assert "glossary_terms" not in gate, \
        "the editor button now depends on terminology — a voice-only book loses it"


def test_the_rust_flag_is_separate_from_the_file_existing():
    rs = (REPO / "src-tauri/src/db.rs").read_text(encoding="utf-8")
    fn = rs.split("fn glossary_flags(", 1)[1].split("\n}\n", 1)[0]
    assert 'arr_nonempty("names") || arr_nonempty("terms") || arr_nonempty("idiomatic_phrases")' in fn
    # cultural_notes arrive WITH the voice pass, so counting them would relabel a
    # voice-only glossary as terminology — the same bug, one field to the left.
    assert 'arr_nonempty("cultural_notes")' not in fn
    assert "pub glossary_terms: bool" in rs
