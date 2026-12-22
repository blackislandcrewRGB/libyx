"""Chapter-level concurrency in the realtime translate loop (D-385).

The loop runs chapters in WAVES: fill up to N, run them together, fold every
outcome in, then start the next N. Two properties carry the whole design and
each has a test here:

  * N == 1 is today's behaviour by construction — one chapter at a time, in
    spine order, each with its own predecessor's tail as continuity.
  * N > 1 replaces the rolling tail with a fixed ANCHOR: the first translatable
    chapter runs alone and its tail is shared by every chapter after it, so two
    runs of the same book send the same prompts.

Run with: pytest tests/test_chapter_concurrency.py -v
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

from app.translator import (  # noqa: E402
    ChapterOmissionReport,
    RescueProviderOutage,
    resolve_chapter_concurrency,
)

_DEEPSEEK = "deepseek/deepseek-v4-pro"
_MISTRAL = "mistral/mistral-large-latest"


# ── the gate ─────────────────────────────────────────────────────────────────


def test_the_gate_admits_the_three_measured_providers_and_nobody_else():
    """Every other provider degrades to 1 rather than raising: the value is
    saved per user and travels with the JOB, so it routinely meets a model it
    was not chosen for.

    Three are in, each on its own measurement rather than on the last one's
    argument — DeepSeek (concurrency-limited by publication), Mistral (which
    inverts that argument both ways but cannot exceed a ceiling its own rescue
    pass already spends), and OpenAI (whose per-minute ceiling varies by model
    and tier, which is why it needed `_ceiling_allows` to exist first). The
    others stay out because their behaviour under a burst is unmeasured.
    """
    assert resolve_chapter_concurrency(_DEEPSEEK, 4) == 4
    assert resolve_chapter_concurrency(_MISTRAL, 4) == 4
    assert resolve_chapter_concurrency("gpt-5.6-terra", 4) == 4
    for other in ("claude-sonnet-5", "gemini/gemini-3-pro"):
        assert resolve_chapter_concurrency(other, 4) == 1, other


def test_the_users_own_endpoint_runs_as_many_chapters_as_its_requests_at_once(monkeypatch):
    """D-699. The user's limit, not a measured one: the endpoint's one shared pool.
    Above it the extra chapters would only queue for the same permits."""
    import app.custom_endpoint as ce

    monkeypatch.setenv("LIBYX_CUSTOM_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", ce.MODE_CLOUD)
    for name in ("LIBYX_CUSTOM_PARALLEL", "PROVIDER_PARALLEL_OVERRIDE_CUSTOM"):
        monkeypatch.delenv(name, raising=False)
    assert resolve_chapter_concurrency("custom/m", 8) == ce.TUNING[ce.MODE_CLOUD].parallel
    monkeypatch.setenv("LIBYX_CUSTOM_PARALLEL", "2")
    assert resolve_chapter_concurrency("custom/m", 8) == 2
    assert resolve_chapter_concurrency("custom/m", 1) == 1
    # A model on this machine answers one request at a time: nothing to gain.
    monkeypatch.delenv("LIBYX_CUSTOM_PARALLEL")
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", ce.MODE_LOCAL)
    assert resolve_chapter_concurrency("custom/m", 8) == 1


def test_the_picker_offers_the_endpoints_own_requests_at_once():
    """The frontend mirror of the cap above, down to the mode's automatic value."""
    import app.custom_endpoint as ce

    main_ts = (Path(__file__).parent.parent / "src/main.ts").read_text("utf-8")
    body = main_ts.split("function chapterConcurrencyCapFor(", 1)[1].split("\n}\n", 1)[0]
    assert 'id.startsWith("custom/")' in body and "customEndpoint.parallel" in body
    local, cloud = ce.TUNING[ce.MODE_LOCAL].parallel, ce.TUNING[ce.MODE_CLOUD].parallel
    assert f"customIsLocalMode() ? {local} : {cloud}" in body


@pytest.mark.parametrize("model", [_DEEPSEEK, _MISTRAL])
def test_the_gate_caps_at_the_provider_in_flight_limit(model: str):
    """Above the semaphore the extra chapters only queue — same wall-clock, more
    peak memory — so the cap is reported rather than exceeded.

    Parametrised over both admitted providers because their caps DIFFER
    (DeepSeek 8, Mistral 4): a cap read from the wrong provider would let
    Mistral queue four chapters that cannot run, which is exactly the silent
    over-promise the cap exists to prevent.
    """
    from app.models import PROVIDER_PARALLEL_DEFAULTS
    from app.translator import _provider_from_model

    cap = PROVIDER_PARALLEL_DEFAULTS[_provider_from_model(model)]
    assert resolve_chapter_concurrency(model, cap + 50) == cap


def test_mistrals_cap_is_lower_than_deepseeks_and_the_ui_must_know():
    """The two admitted providers do not share a ceiling, so "8 chapters at
    once" is a real choice on DeepSeek and an impossible one on Mistral.

    Pinned as its own fact because the frontend hand-mirrors these numbers
    (`CHAPTER_CONCURRENCY_CAPS` in src/main.ts) to decide which options to
    offer — the same hand-mirroring shape the target-language registry and the
    RATES table are both gated against.
    """
    from app.models import PROVIDER_PARALLEL_DEFAULTS

    assert PROVIDER_PARALLEL_DEFAULTS["mistral"] < PROVIDER_PARALLEL_DEFAULTS["deepseek"]
    assert resolve_chapter_concurrency(_MISTRAL, 8) == 4, (
        "a user who picked 8 on DeepSeek and switched to Mistral must run at "
        "Mistral's own ceiling, not queue four chapters that cannot start"
    )


def test_anything_unusable_means_one():
    for bad in (None, 0, -3, "", "four", 1.0, [4]):
        assert resolve_chapter_concurrency(_DEEPSEEK, bad) == 1, bad


def test_the_cap_is_the_limit_not_the_free_permits():
    """Regression: reading `_sem_for(model)._value` would shrink the cap by
    however many calls happened to be in flight when the job started."""
    from app.translator import _sem_for

    async def _run():
        sem = _sem_for(_DEEPSEEK)
        async with sem, sem, sem:  # three permits held
            return resolve_chapter_concurrency(_DEEPSEEK, 8)

    from app.models import PROVIDER_PARALLEL_DEFAULTS
    assert asyncio.run(_run()) == PROVIDER_PARALLEL_DEFAULTS["deepseek"]


# ── driving the loop ─────────────────────────────────────────────────────────


def _epub(n: int) -> bytes:
    return build_epub_with_landmarks(
        [("bodymatter", f"html/ch{i}.xhtml", f"Chapter {i}") for i in range(1, n + 1)]
    )


class _Recorder:
    """Stands in for translate_chapter and records what the loop did.

    Tracks concurrency by counting entries/exits, and yields control several
    times per call so overlapping calls really do interleave rather than each
    running to completion before the next starts.
    """

    def __init__(self, *, fail: set[int] | None = None,
                 raise_on: dict[int, BaseException] | None = None,
                 delays: dict[int, int] | None = None,
                 timeline: list | None = None):
        self.calls: list[dict] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.completed: list[int] = []
        self._fail = fail or set()
        self._raise_on = raise_on or {}
        self._delays = delays or {}
        self._seq = 0
        # Shared with `_drive`'s set_state spy when supplied, so a test can ask
        # what the ENGINE was telling the screen at the moment a chapter was
        # still in flight — a question no post-hoc list of writes can answer.
        self._timeline = timeline

    async def __call__(self, *, xhtml_bytes, prev_summary, **kw):
        self._seq += 1
        nth = self._seq
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.calls.append({
            "nth": nth,
            "prev_summary": prev_summary,
            "in_flight_at_entry": self.in_flight,
        })
        if self._timeline is not None:
            self._timeline.append(("enter", nth))
        try:
            for _ in range(self._delays.get(nth, 2)):
                await asyncio.sleep(0)
            if nth in self._raise_on:
                raise self._raise_on[nth]
            report = ChapterOmissionReport()
            if nth in self._fail:
                report.failed_reason = "mock failure"
            self.completed.append(nth)
            return xhtml_bytes.decode("utf-8"), f"tail-of-{nth}", report
        finally:
            self.in_flight -= 1
            if self._timeline is not None:
                self._timeline.append(("exit", nth))


def _drive(tmp_path, make_runner, *, chapters: int, concurrency, rec: _Recorder,
           model: str = _DEEPSEEK, timeline: list | None = None,
           epub_id: str | None = None):
    """Run translate_book_job over `chapters` chapters. Returns (result, writes).

    Pass the same `timeline` list to the recorder to get one interleaved
    ordering of chapter entries, chapter exits and state writes.

    Pass an `epub_id` from an earlier run to drive a RESUME over the chapter
    files that run left on disk, instead of a fresh book.
    """
    from app.jobs import translate_book_job
    from app.storage import new_book

    if epub_id is None:
        epub_id = new_book("conc.epub", _epub(chapters)).epub_id
    writes: list[dict] = []

    async def _run():
        runner = make_runner()
        await runner.start()
        original = runner.set_state

        async def spy(job_id_, **kwargs):
            writes.append({"job_id": job_id_, **kwargs})
            if timeline is not None:
                # SNAPSHOT the lists. The engine passes its live accumulators by
                # reference (`done_indices=done_indices`, same as its siblings),
                # so holding the reference would show every write the final
                # contents and make a "did this run ahead?" test always pass.
                # Harmless in production — set_state serialises immediately.
                timeline.append(("state", {
                    k: (list(v) if isinstance(v, list) else v)
                    for k, v in kwargs.items()
                }))
            return await original(job_id_, **kwargs)

        runner.set_state = spy

        with (
            patch("app.jobs.translate_chapter", new=rec),
            patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)),
            patch("app.jobs._emit_single_pass_calibration",
                  new=AsyncMock(return_value=None)),
        ):
            return await translate_book_job(
                runner,
                job_id="conc-test",
                epub_id=epub_id,
                target_language="svenska",
                model=model,
                output_path=tmp_path / "out.epub",
                chapter_concurrency=concurrency,
            )

    return asyncio.run(_run()), writes, epub_id


# ── N == 1: unchanged ────────────────────────────────────────────────────────


def test_the_default_runs_one_chapter_at_a_time(tmp_path, make_runner):
    rec = _Recorder()
    _drive(tmp_path, make_runner, chapters=4, concurrency=None, rec=rec)
    assert rec.max_in_flight == 1
    assert len(rec.calls) == 4


def test_one_at_a_time_keeps_the_rolling_predecessor_tail(tmp_path, make_runner):
    """The default path's continuity is untouched: chapter k sees chapter k-1."""
    rec = _Recorder()
    _drive(tmp_path, make_runner, chapters=4, concurrency=1, rec=rec)
    tails = [c["prev_summary"] for c in rec.calls]
    assert tails == ["", "tail-of-1", "tail-of-2", "tail-of-3"]


def test_a_non_deepseek_model_ignores_the_request(tmp_path, make_runner):
    rec = _Recorder()
    _drive(tmp_path, make_runner, chapters=4, concurrency=4, rec=rec,
           model="claude-haiku-4-5-20251001")
    assert rec.max_in_flight == 1


# ── N > 1: waves and the anchor ──────────────────────────────────────────────


def test_four_at_a_time_really_overlaps(tmp_path, make_runner):
    rec = _Recorder()
    _drive(tmp_path, make_runner, chapters=9, concurrency=4, rec=rec)
    assert rec.max_in_flight == 4, (
        f"expected 4 chapters in flight, saw {rec.max_in_flight}"
    )
    assert len(rec.calls) == 9


def test_the_first_chapter_goes_alone_and_becomes_the_anchor(tmp_path, make_runner):
    """The anchor pass is one chapter wide, and every chapter after it shares
    that one tail — not its own predecessor's."""
    rec = _Recorder()
    _drive(tmp_path, make_runner, chapters=7, concurrency=3, rec=rec)

    first = rec.calls[0]
    assert first["in_flight_at_entry"] == 1, "the anchor chapter must run alone"
    assert first["prev_summary"] == ""

    rest = [c["prev_summary"] for c in rec.calls[1:]]
    assert rest == ["tail-of-1"] * 6, (
        "every parallel chapter must see the same anchor, so two runs of the "
        f"same book send the same prompts — got {sorted(set(rest))}"
    )


def test_a_failed_anchor_does_not_pin_the_book_to_one_at_a_time(tmp_path, make_runner):
    """A failed anchor chapter must not silently serialise the rest of the book.

    The anchor pass is one chapter wide and spent whether or not it succeeds; the
    anchor itself is then taken from the first chapter that DOES succeed, in
    spine order. So the wave right after a failed anchor runs with no continuity
    and later waves pick one up — deterministic (see the test below), and
    strictly better than either serialising the book or dropping continuity for
    all of it.
    """
    rec = _Recorder(fail={1})
    _drive(tmp_path, make_runner, chapters=7, concurrency=3, rec=rec)

    assert rec.max_in_flight == 3, "a failed anchor must not serialise the run"
    tails = [c["prev_summary"] for c in rec.calls]
    assert tails[0] == ""                       # the anchor chapter, which failed
    assert tails[1:4] == ["", "", ""]           # first wave: no anchor exists yet
    assert tails[4:] == ["tail-of-2"] * 3       # chapter 2 succeeded → it anchors


def test_the_prompts_are_reproducible_across_runs(tmp_path, make_runner):
    """The property the anchor design exists for: same book, same N, same
    prompts. A rolling "whatever finished last" anchor would satisfy every other
    test here and fail this one, which is why it is the anchor and not the
    latest tail."""
    seqs = []
    for i in range(2):
        rec = _Recorder(delays={2: 7, 3: 1, 4: 4, 5: 0, 6: 6})
        # Same tmp_path both times: `new_book` mints a fresh epub_id per call, so
        # only the output file is reused and the second run overwrites it.
        _drive(tmp_path, make_runner, chapters=7, concurrency=3, rec=rec)
        seqs.append([c["prev_summary"] for c in rec.calls])
    assert seqs[0] == seqs[1], seqs


def test_outcomes_are_folded_in_spine_order_not_completion_order(
        tmp_path, make_runner):
    """Chapters 2-4 fail; chapter 4 finishes first. The red tiles must still be
    recorded 1,2,3 (0-based) — bookkeeping cannot depend on the network.

    Honest about its reach: `asyncio.gather` already returns results in INPUT
    order, so today this passes whether or not the fold sorts by index (a
    mutation removing the sort survives this test, by design). It is a guard for
    the change that would break it — moving to `as_completed` for earlier
    per-chapter feedback — not proof that the sort is load-bearing now.
    """
    rec = _Recorder(fail={2, 3, 4}, delays={2: 9, 3: 5, 4: 0})
    _, writes, _eid = _drive(tmp_path, make_runner, chapters=4, concurrency=3, rec=rec)

    # completed[0] is the solo anchor chapter; the wave's own order starts after.
    assert rec.completed[1] == 4, (
        f"the fixture must finish chapter 4 first in the wave: {rec.completed}"
    )
    failed = [w["failed_indices"] for w in writes if "failed_indices" in w]
    assert failed[-1] == [1, 2, 3], failed


def test_the_concurrency_actually_used_is_recorded_on_the_job(tmp_path, make_runner):
    """The knob exists to compare runs, so a finished book has to say what it
    ran with — otherwise the only evidence is a rotated sidecar log."""
    rec = _Recorder()
    _, writes, _eid = _drive(tmp_path, make_runner, chapters=5, concurrency=4, rec=rec)
    recorded = [w["chapter_concurrency"] for w in writes
                if "chapter_concurrency" in w]
    assert recorded == [4]


# ── failure inside a wave ────────────────────────────────────────────────────


def test_an_outage_in_a_wave_ends_the_run_and_stops_dispatching(
        tmp_path, make_runner):
    """The recoverable-abort promise survives, with a bounded overshoot: the
    outage chapter's own wave siblings still ran, but no later wave starts."""
    rec = _Recorder(raise_on={3: RescueProviderOutage("provider busy (503)")})
    result, writes, _eid = _drive(tmp_path, make_runner, chapters=12, concurrency=3,
                            rec=rec)

    assert result["status"] == "interrupted"
    assert result["reason"] == "provider_outage"
    # 1 anchor + one wave of 3 = 4 dispatched, and nothing after.
    assert len(rec.calls) == 4, (
        f"a later wave was dispatched after the outage: {len(rec.calls)} calls"
    )
    assert [w for w in writes if w.get("status") in ("complete", "failed")] == []


def test_the_outage_message_counts_files_not_positions(tmp_path, make_runner):
    """`idx - 1` counted dispatched chapters — and every FAILED one — as done.
    With a wave in flight that is simply wrong, so the number the user is TOLD
    comes from chapters actually on disk.

    The two chapters that fail before the outage are what makes this test able to
    tell the difference: the outage lands on chapter 4, so `idx - 1` would say 3
    while only the anchor chapter is really saved.
    """
    rec = _Recorder(
        fail={2, 3},
        raise_on={4: RescueProviderOutage("provider busy (503)")},
    )
    result, _, _eid = _drive(tmp_path, make_runner, chapters=12, concurrency=3, rec=rec)

    assert result["chapters_completed"] == 1, result
    assert "1 chapters already translated are saved" in result["error"]


def test_the_control_is_wired_across_all_five_layers() -> None:
    """en.json, index.html, main.ts, sidecar.rs, lib.rs and cli/sidecar.py all
    have to agree for the control to do anything, and most of them fail SILENTLY:
    a missing i18n key renders as the raw key, a missing element id makes the
    section a no-op, and a field the Rust command drops never reaches Python at
    all. Same hand-mirroring risk the target-language registry has.
    """
    import json as _json

    root = Path(__file__).parent.parent
    en = _json.loads((root / "src/i18n/locales/en.json").read_text("utf-8"))
    main_ts = (root / "src/main.ts").read_text("utf-8")
    index_html = (root / "index.html").read_text("utf-8")
    sidecar_rs = (root / "src-tauri/src/sidecar.rs").read_text("utf-8")
    lib_rs = (root / "src-tauri/src/lib.rs").read_text("utf-8")
    sidecar_py = (root / "cli/sidecar.py").read_text("utf-8")

    # i18n — every key the markup references must exist, English included.
    for key in ("adv.chapterConcurrency.label", "adv.chapterConcurrency.infoAria",
                "adv.chapterConcurrency.one", "adv.chapterConcurrency.two",
                "adv.chapterConcurrency.four", "adv.chapterConcurrency.eight",
                "adv.chapterConcurrency.note",
                "prose.pop.adv.chapterConcurrency.heading",
                "prose.pop.adv.chapterConcurrency.p1",
                "prose.pop.adv.chapterConcurrency.p2",
                "prose.pop.adv.chapterConcurrency.p3"):
        assert key in en, key

    # Markup — the ids main.ts looks up, and exactly the four offered values.
    for el in ("chapter-concurrency-section", "chapter-concurrency-select",
               "chapter-concurrency-note", "chapter-concurrency-info-btn",
               "chapter-concurrency-info-popover", "chapter-concurrency-info-close"):
        assert f'id="{el}"' in index_html, el
    for n in (1, 2, 4, 8):
        assert f'<option value="{n}"' in index_html, n

    # Frontend — default, persistence, and the Cancel-pending value.
    assert "DEFAULT_CHAPTER_CONCURRENCY: ChapterConcurrency = 1" in main_ts
    assert "saveChapterConcurrency(chapterConcurrency)" in main_ts
    assert "chapterConcurrencyPending = null" in main_ts
    # Exactly TWO payloads carry it: the realtime translate start and the
    # realtime polish start, each of which owns a wave (D-385, D-390). The batch
    # twins submit every chapter at once and the previews do one, so none of
    # those has a wave to size — the count is what catches it being pasted onto
    # a fourth payload where it would be a promise nothing keeps.
    assert main_ts.count("      chapterConcurrency:") == 2, (
        "chapter concurrency belongs on start_translation and start_polish only"
    )

    # Rust — declared on those two commands, and skipped when absent so the
    # existing "N required fields" JSON-shape tests keep holding.
    assert sidecar_rs.count("chapter_concurrency: Option<u32>,") == 2
    assert lib_rs.count("chapter_concurrency: Option<u32>,") == 2
    # THREE shorthand forwards now, and they are three different things: the
    # two commands above, plus the progress-event payload that carries the
    # RESOLVED value back to the screen (Option<i64>, asserted separately so a
    # new command cannot hide inside this count).
    assert lib_rs.count("                chapter_concurrency,\n") == 3
    assert lib_rs.count("pub chapter_concurrency: Option<i64>,") == 1, (
        "the progress event must carry the resolved wave exactly once"
    )
    # BOTH declarations need the skip attribute, not just the first: a field
    # that serializes as null on one command changes that command's JSON shape
    # and breaks its field-count test.
    parts = sidecar_rs.split("chapter_concurrency: Option<u32>,")
    assert len(parts) == 3, "expected exactly two declarations"
    for decl in parts[:-1]:
        assert 'skip_serializing_if = "Option::is_none"' in decl[-200:], (
            "without the skip attribute the field serializes as null and "
            "changes the command's JSON shape"
        )

    # Python — read off the payload and forwarded to the job, on both handlers.
    assert sidecar_py.count(
        'chapter_concurrency = payload.get("chapter_concurrency")'
    ) == 2
    assert sidecar_py.count("chapter_concurrency=chapter_concurrency,") == 2


def test_values_above_the_cap_are_removed_from_the_picker_not_hidden() -> None:
    """Reported from a real 0.3.8 build: a Mistral run offered "8 chapters at
    once" and let the user pick it, against a semaphore of 4.

    The first cut set `opt.hidden = true` on the entries above the cap. That is
    inert for a `<select>` on macOS — the native popup lists and accepts a
    hidden `<option>` regardless — so the value was still selectable, the change
    handler saved it, and `resolve_chapter_concurrency` then clamped the run to
    4 without saying so: the exact silent over-promise the caps exist to
    prevent, reintroduced by the mechanism meant to enforce them.

    Both surfaces have to do this. The inline box is the translate path; the
    Advanced modal is the ONLY path a polish-on-Mistral run has.
    """
    main_ts = (Path(__file__).parent.parent / "src/main.ts").read_text("utf-8")

    fit = main_ts.split("function fitConcurrencySelect(", 1)
    assert len(fit) == 2, "fitConcurrencySelect is gone — who trims the list now?"
    body = fit[1].split("\n}", 1)[0]
    assert "replaceChildren" in body, (
        "the over-cap options must be DETACHED; a native select popup shows a "
        "hidden <option> anyway"
    )
    assert ".hidden" not in body, (
        "fitConcurrencySelect must not fall back on `hidden` — that is the bug"
    )

    # …and both callers actually route through it.
    inline = main_ts.split("function applyInlineProviderOptions(): void {", 1)[1]
    inline = inline.split("\n}\n", 1)[0]
    assert "fitConcurrencySelect(" in inline, "the inline box trims nothing"

    modal = main_ts.split(
        'function applyChapterConcurrencySection(origin: "translate" | "polish"): void {',
        1)[1].split("\n  }", 1)[0]
    assert "fitConcurrencySelect(" in modal, (
        "the Advanced modal trims nothing — a polish-on-Mistral run reaches "
        "this control and nothing else"
    )
    assert "chapterConcurrencyPending = chapterConcurrencyFrom(String(shown))" in modal, (
        "Save would commit a value the user can no longer see or choose"
    )


def test_the_frontend_caps_match_the_backend_semaphores() -> None:
    """`CHAPTER_CONCURRENCY_CAPS` in main.ts hand-mirrors
    `PROVIDER_PARALLEL_DEFAULTS`, and it decides which values the picker offers.

    Drift here is silent in the direction that matters: a frontend cap set too
    HIGH offers a number `resolve_chapter_concurrency` then clamps, which is the
    knob-that-does-nothing shape the caps exist to prevent — and nothing would
    fail, because the run still works, just not at the speed it advertised.

    The keys are PREFIXES OF MODEL IDS, not provider slugs — OpenAI ids are bare
    ("gpt-5.6-sol"), so "gpt-" is a family. Rather than re-encode that mapping
    here and give it its own way to be wrong, each prefix is resolved through
    the backend's own `_provider_from_model`.
    """
    import re as _re

    from app.models import PROVIDER_PARALLEL_DEFAULTS
    from app.translator import _CHAPTER_PARALLEL_PROVIDERS, _provider_from_model

    main_ts = (Path(__file__).parent.parent / "src/main.ts").read_text("utf-8")
    block = _re.search(
        r"CHAPTER_CONCURRENCY_CAPS:\s*Readonly<Record<string, number>>\s*=\s*\{(.*?)\n\};",
        main_ts, _re.DOTALL,
    )
    assert block, "CHAPTER_CONCURRENCY_CAPS not found in src/main.ts"
    caps = {m.group(1): int(m.group(2))
            for m in _re.finditer(r'"([\w/\-.]+)":\s*(\d+)', block.group(1))}
    assert caps, "no prefixes parsed out of CHAPTER_CONCURRENCY_CAPS"

    offered = set()
    for prefix, cap in caps.items():
        provider = _provider_from_model(f"{prefix}some-model")
        offered.add(provider)
        assert cap == PROVIDER_PARALLEL_DEFAULTS[provider], (
            f"{prefix!r} resolves to {provider!r}, whose semaphore is "
            f"{PROVIDER_PARALLEL_DEFAULTS[provider]}, but main.ts offers up to "
            f"{cap} — the extra values would be clamped without telling anyone"
        )
        assert resolve_chapter_concurrency(f"{prefix}some-model", cap) == cap, prefix

    # The user's own endpoint is admitted too, but its cap is the user's
    # setting rather than a constant, so it cannot sit in the static table —
    # test_the_picker_offers_the_endpoints_own_requests_at_once covers it.
    from app.custom_endpoint import CUSTOM_PROVIDER
    assert offered | {CUSTOM_PROVIDER} == set(_CHAPTER_PARALLEL_PROVIDERS), (
        f"the picker offers the control for {sorted(offered)} but the backend "
        f"gate admits {sorted(_CHAPTER_PARALLEL_PROVIDERS)} — one of them is lying"
    )


def test_a_fatal_setting_error_in_a_wave_still_kills_the_job(tmp_path, make_runner):
    """`_FATAL_TRANSLATION_ERRORS` means the SETTING is the fault, so the next
    chapter would fail identically. It must escape the wave, not be folded in as
    one chapter's bad luck."""
    from app.translator import ReasoningFilledOutputCap

    rec = _Recorder(raise_on={2: ReasoningFilledOutputCap("thinking filled 16k")})
    with pytest.raises(ReasoningFilledOutputCap):
        _drive(tmp_path, make_runner, chapters=9, concurrency=3, rec=rec)


# ── what the SCREEN is told while a wave is in flight (D-388) ────────────────


def _done_sets(timeline: list) -> list[tuple[int, list[int]]]:
    """Every published done-set, paired with how many chapters had actually
    returned by that point in the run."""
    exits = 0
    out: list[tuple[int, list[int]]] = []
    for kind, payload in timeline:
        if kind == "exit":
            exits += 1
        elif kind == "state" and payload.get("done_indices") is not None:
            out.append((exits, list(payload["done_indices"])))
    return out


def test_the_done_set_never_runs_ahead_of_the_chapters(tmp_path, make_runner):
    """THE DEFECT. The grid used to read `current_chapter` — the chapter
    DISPATCHED — and paint everything below it green, so a wave of N claimed up
    to N-1 finished chapters the instant it was sent. Measured live: three tiles
    were green 1, 2 and 4 minutes before their files existed.

    The invariant that makes that impossible: at no moment may the engine have
    published more finished chapters than have actually come back."""
    timeline: list = []
    rec = _Recorder(timeline=timeline)
    _drive(tmp_path, make_runner, chapters=9, concurrency=4, rec=rec,
           timeline=timeline)

    published = _done_sets(timeline)
    assert published, "the engine published no done-set at all — the grid has nothing to read"
    for returned, done in published:
        assert len(done) <= returned, (
            f"published {len(done)} finished chapters when only {returned} had "
            f"come back: {done}"
        )


def test_the_done_set_ends_up_naming_every_written_chapter(tmp_path, make_runner):
    """The other direction: a set that under-reports would leave finished tiles
    stuck on 'running' forever. 9 chapters, all written."""
    timeline: list = []
    rec = _Recorder(timeline=timeline)
    _drive(tmp_path, make_runner, chapters=9, concurrency=4, rec=rec,
           timeline=timeline)

    _, final = _done_sets(timeline)[-1]
    assert sorted(final) == list(range(9))


def test_a_failed_chapter_is_not_in_the_done_set(tmp_path, make_runner):
    """A chapter that came back untranslated keeps its SOURCE language and is
    badged red (D-384). Counting it as finished would paint it green in the same
    breath the failure list paints it red — and green wins on a tile that never
    got a file."""
    timeline: list = []
    rec = _Recorder(fail={3}, timeline=timeline)
    _drive(tmp_path, make_runner, chapters=6, concurrency=3, rec=rec,
           timeline=timeline)

    _, final = _done_sets(timeline)[-1]
    assert len(final) == 5
    failed = [w for w in timeline
              if w[0] == "state" and w[1].get("failed_indices")][-1][1]
    assert not (set(final) & set(failed["failed_indices"])), (
        "a chapter is in both the done set and the failed set"
    )


def test_a_resumed_chapter_counts_as_done(tmp_path, make_runner):
    """A Resume inherits chapters straight off disk without calling the model.
    They are finished in every sense the grid cares about, and leaving them out
    would draw an entire resumed book as still running."""
    timeline: list = []
    rec = _Recorder()
    _, _, epub_id = _drive(tmp_path, make_runner, chapters=5, concurrency=2,
                           rec=rec)

    # Second pass over the SAME book: every chapter file is already on disk.
    rec2 = _Recorder(timeline=timeline)
    _drive(tmp_path, make_runner, chapters=5, concurrency=2, rec=rec2,
           timeline=timeline, epub_id=epub_id)

    assert rec2.calls == [], "the resume re-translated something"
    _, final = _done_sets(timeline)[-1]
    assert set(range(5)) <= set(final), (
        f"a resumed chapter is missing from the done set: {sorted(final)}"
    )
    # Exactly the five, and nothing else. This used to be SIX: the fixture
    # carries a `properties="nav"` document, the run enumerated it as a chapter,
    # it was written through to disk as a skipped chapter, and on the second
    # pass it took the same file-exists branch and landed in the done set. The
    # run now enumerates chapters through `spine_documents_from_book` like the
    # assessment does, which leaves the navigation document out, so the set is
    # the chapters and only the chapters.
    #
    # A genuinely skipped chapter (front matter, an index) still lands here on a
    # resume, and that is still harmless by construction: the grid tests
    # `skipped` before `done` (tests/test_grid_shows_a_whole_wave.py), so such a
    # tile stays amber.
    assert len(final) == 5


def test_the_wave_itself_keeps_the_spend_moving(tmp_path, make_runner, monkeypatch):
    """`_spend_pulse` has its own tests, but they prove only that the pulse
    works — not that the wave is wrapped in it. Removing the `async with` from
    `_flush` left all of them green, which is precisely the shape of bug this
    file exists to catch: the run screen goes quiet for the length of a wave
    and no unit test notices.

    So: drive a real wave and require a state write to land BETWEEN a chapter
    starting and the first one finishing."""
    from app import jobs

    monkeypatch.setattr(jobs, "_SPEND_PULSE_SECONDS", 0)
    timeline: list = []
    # Enough yields per chapter that the pulse's own task gets scheduled while
    # they are in flight.
    rec = _Recorder(timeline=timeline, delays={n: 40 for n in range(1, 12)})
    _drive(tmp_path, make_runner, chapters=6, concurrency=3, rec=rec,
           timeline=timeline)

    kinds = [k for k, _ in timeline]
    first_enter = kinds.index("enter")
    first_exit = kinds.index("exit")
    during = [k for k in kinds[first_enter + 1:first_exit] if k == "state"]
    assert during, (
        "no state write between a chapter starting and the first one finishing "
        "— the spend figure is frozen for the whole wave again"
    )


# ── how far it has got, as opposed to how far it has reached ────────────────
#
# `current_chapter` is the chapter DISPATCHED. With a wave in flight it leads
# the finished count by up to `concurrency` chapters, and the loop's own comment
# says so — but the field is written from BOTH ends of the loop (the completion
# fold sets it to `done_count`, the dispatch sets it to `idx`), so a reader
# outside this file cannot tell which meaning the row is holding.
#
# It was read as progress. The Library card divided it by the total and drew
# "100% done" on a run whose longest chapter was still missing from disk —
# reported from the app, on a 7-section book at pointer 7 with 5 finished.
#
# `chapters_done` is the answer under its own name.


def _last(writes: list[dict], key: str):
    vals = [w[key] for w in writes if key in w]
    return vals[-1] if vals else None


def _drive_with_spy(epub_bytes: bytes, *, concurrency, make_runner,
                    on_write=None) -> list[dict]:
    """Run the loop over `epub_bytes`, returning every set_state payload.

    `on_write` is called with each payload as it is written — before the row is
    updated — so a test can ask what was true on DISK at that instant, which no
    post-hoc list of writes can answer.
    """
    from app.jobs import translate_book_job
    from app.storage import new_book

    epub_id = new_book("counts.epub", epub_bytes).epub_id
    writes: list[dict] = []

    async def _run():
        runner = make_runner()
        await runner.start()
        original = runner.set_state

        async def spy(job_id_, **kwargs):
            writes.append(dict(kwargs))
            if on_write is not None:
                on_write(epub_id, kwargs)
            return await original(job_id_, **kwargs)

        runner.set_state = spy
        with (
            patch("app.jobs.translate_chapter", new=_Recorder()),
            patch("app.jobs.translate_book_toc", new=AsyncMock(return_value=None)),
            patch("app.jobs._emit_single_pass_calibration",
                  new=AsyncMock(return_value=None)),
            patch("app.jobs.epub_safe_write"),
        ):
            await translate_book_job(
                runner, job_id="counts", epub_id=epub_id,
                target_language="svenska", model=_DEEPSEEK,
                chapter_concurrency=concurrency,
            )
        await runner.stop()

    asyncio.run(_run())
    return writes


def test_the_finished_count_is_published_under_its_own_name(tmp_path, make_runner):
    rec = _Recorder()
    _, writes, _eid = _drive(tmp_path, make_runner, chapters=5, concurrency=2, rec=rec)
    assert _last(writes, "chapters_done") == 5, \
        "the run must end saying it finished all five"


def test_the_finished_count_never_runs_ahead_of_the_chapters_on_disk(make_runner):
    """The whole point. Every reading of `chapters_done` must be a number of
    chapters that already exist; a figure that leads them is the defect."""
    from app.storage import book_paths

    lead: list[int] = []

    def check(epub_id: str, kwargs: dict) -> None:
        if "chapters_done" not in kwargs:
            return
        on_disk = len(list(book_paths(epub_id).chapters.glob("*.xhtml")))
        lead.append(kwargs["chapters_done"] - on_disk)

    _drive_with_spy(_epub(6), concurrency=3, make_runner=make_runner, on_write=check)
    assert lead, "no chapters_done was ever published"
    assert max(lead) <= 0, \
        f"chapters_done ran ahead of the files on disk by {max(lead)}"


def test_a_skipped_chapter_still_moves_the_finished_count(make_runner):
    """A skipped chapter is finished — its file is written and nothing more
    happens to it. Leaving it out would stall the figure on every book with
    front matter, which is most of them."""
    writes = _drive_with_spy(
        build_epub_with_landmarks([
            ("toc", "html/ch1.xhtml", "Contents"),
            ("bodymatter", "html/ch2.xhtml", "One"),
            ("bodymatter", "html/ch3.xhtml", "Two"),
        ]),
        concurrency=1, make_runner=make_runner)
    assert _last(writes, "skipped_indices"), \
        "the fixture must actually skip its contents page"
    assert _last(writes, "chapters_done") == 3, \
        "the skipped chapter is on disk and must be counted with the rest"


def test_gpt_4_1_is_kept_out_but_its_mini_sibling_is_not():
    """gpt-4.1 sits at 30 000 tokens/minute on Tier 1 — too little to carry a
    second reply against Libyx's own 16 000-token cap — so it is excluded up
    front rather than offered and then degraded.

    gpt-4.1-mini has 200 000 even on Tier 1 and must NOT be caught by the same
    rule: a prefix match on "gpt-4.1" would take both, which is why the
    exclusion is on the exact bare id.
    """
    from app.translator import _NO_CHAPTER_PARALLEL_MODELS

    assert resolve_chapter_concurrency("gpt-4.1", 8) == 1
    assert resolve_chapter_concurrency("openai/gpt-4.1", 8) == 1
    assert resolve_chapter_concurrency("o3", 8) == 1
    assert resolve_chapter_concurrency("gpt-4.1-mini", 8) == 8
    assert resolve_chapter_concurrency("gpt-5.6-sol", 8) == 8
    assert "gpt-4.1-mini" not in _NO_CHAPTER_PARALLEL_MODELS


def test_the_frontend_makes_the_same_exclusion():
    """Two lists of the same fact. If the picker still offers gpt-4.1 a wave,
    the sidecar takes it back and the user is told only by the line the next
    test pins — better not to offer it at all."""
    main_ts = (Path(__file__).parent.parent / "src/main.ts").read_text("utf-8")

    from app.translator import _NO_CHAPTER_PARALLEL_MODELS

    block = main_ts.split("NO_CHAPTER_CONCURRENCY_MODELS", 1)[1].split(";", 1)[0]
    for model in _NO_CHAPTER_PARALLEL_MODELS:
        assert f'"{model}"' in block, (
            f"{model} is excluded in translator.py but the picker still offers "
            f"it a wave"
        )


def test_a_degraded_wave_reaches_the_screen() -> None:
    """The cheap half of the honesty fix: when the sidecar runs fewer chapters
    at once than were asked for, the screen says so.

    Four layers and every one of them fails silently on its own. The Rust
    comment on the change-detection list says it outright — a field missing
    from that gate is "written to SQLite and never delivered", which makes its
    writer look broken rather than the gate.
    """
    root = Path(__file__).parent.parent
    lib_rs = (root / "src-tauri/src/lib.rs").read_text("utf-8")
    main_ts = (root / "src/main.ts").read_text("utf-8")
    html = (root / "index.html").read_text("utf-8")
    en = __import__("json").loads(
        (root / "src/i18n/locales/en.json").read_text("utf-8"))

    # Rust: declared, parsed out of `extra`, and — the easy one to forget — in
    # the list that decides whether a change is delivered at all.
    assert "pub chapter_concurrency: Option<i64>," in lib_rs
    assert '.and_then(|v| v.get("chapter_concurrency"))' in lib_rs
    assert "|| p.chapter_concurrency != curr.chapter_concurrency" in lib_rs, (
        "without an entry in the change-detection gate the field is written "
        "and never delivered — see the comment on that list"
    )

    # Frontend: on the event type, rendered, and called from the handler.
    assert "chapter_concurrency?: number | null;" in main_ts
    assert "function updateChapterConcurrencyLine(" in main_ts
    assert "updateChapterConcurrencyLine(evt);" in main_ts
    assert 'id="chapter-concurrency-actual"' in html
    assert "run.chapterConcurrency.reduced" in en

    # And it must only speak up when the run really was cut short.
    body = main_ts.split("function updateChapterConcurrencyLine(", 1)[1]
    body = body.split("\n}\n", 1)[0]
    assert "if (actual >= asked)" in body, (
        "the line must stay hidden when the run got what it asked for"
    )


def test_python_records_the_wave_even_when_it_was_degraded_to_one() -> None:
    """The write is gated on the REQUEST, not the outcome. Gated on the outcome
    (`concurrency > 1`) a request of 8 that resolved to 1 wrote nothing — so the
    one case worth reporting was the one case that left no trace."""
    src = (Path(__file__).parent.parent / "app/jobs.py").read_text("utf-8")
    assert "if concurrency > 1 or (chapter_concurrency or 1) > 1:" in src


def _main_ts_function(signature: str) -> str:
    src = (Path(__file__).parent.parent / "src/main.ts").read_text("utf-8")
    return src.split(signature, 1)[1].split("\n}\n", 1)[0]


def test_a_wave_is_only_asked_for_on_a_model_that_offers_one() -> None:
    """Reported from a real build (D-696): a run on the user's own endpoint said
    "Translating 1 chapter(s) at a time, not the 8 you picked — gemini/… on your
    account does not have the per-minute headroom". The 8 was a preference saved
    on another provider; the endpoint never showed the control. Both start sites
    now send what the chosen model can take, or nothing."""
    main_ts = (Path(__file__).parent.parent / "src/main.ts").read_text("utf-8")
    assert "chapterConcurrency > 1 ? chapterConcurrency : null" not in main_ts
    assert main_ts.count("chapterConcurrency: wave,") == 2
    helper = _main_ts_function("function chapterWaveFor(")
    assert "chapterConcurrencyCapFor(model)" in helper and "if (cap <= 0" in helper


def test_the_reduced_wave_line_speaks_for_the_run_it_describes() -> None:
    """It compared against the saved preference and named `modelSelect.value` —
    the built-in picker, stale whenever Your own or OpenRouter drove the run."""
    body = _main_ts_function("function updateChapterConcurrencyLine(")
    assert "modelSelect.value" not in body
    assert "const asked = runChapterWave.asked;" in body
    assert "runChapterWave = { asked: null" in _main_ts_function("function initJobProgress(")


def test_chapters_at_once_is_hidden_in_batch_mode() -> None:
    """Reported from a real build: the control was showing on OpenAI in batch.

    It sizes the REALTIME wave and nothing else — a batch submits every chapter
    at once, which is why `chapter_concurrency` rides on exactly two commands,
    both realtime (asserted above). Offering it in batch is a control with
    nothing to act on, and it contradicted the panel hints, which all open with
    "Running in Realtime".

    Not an OpenAI bug despite where it was seen: nothing in the box ever looked
    at the mode, so Mistral had it too. DeepSeek was the only one spared, and
    only because it has no batch queue at all to switch into.
    """
    main_ts = (Path(__file__).parent.parent / "src/main.ts").read_text("utf-8")

    body = main_ts.split("function applyInlineProviderOptions(): void {", 1)[1]
    body = body.split("\n}\n", 1)[0]
    assert 'mode === "batch" ? 0 : chapterConcurrencyCapFor(model)' in body, (
        "the cap must collapse to 0 in batch mode, which hides the section"
    )

    # …and the box has to be re-decided when the MODE changes, not only when the
    # model does. Without this the control stays on screen until something else
    # happens to repaint it — the same shape as the estimate bug in efe873de.
    apply_mode = main_ts.split(
        'function applyMode(newMode: "realtime" | "batch"): void {', 1)[1]
    apply_mode = apply_mode.split("\n}\n", 1)[0]
    assert "applyInlineProviderOptions();" in apply_mode, (
        "switching Batch<->Realtime does not repaint the options box"
    )
