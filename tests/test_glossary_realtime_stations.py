"""The realtime glossary screen's station timeline.

A batched glossary run drew a timeline; a realtime one drew a single sentence,
for the same passes and the same minutes of paid model time
(docs/LIVE_TRANSLATION_VIEW_INVESTIGATION.md §3). The difference was once
deliberate — the comment in index.html called the plain sentence "the only
honest signal the user gets that the queue was actually used" — but
`batch_fallback_reason` now says so explicitly, in words, whenever batch was
asked for and refused. That is what makes parity safe, so the test below pins
the fallback note as load-bearing: remove it and the ground for this whole
feature goes with it.

Same cross-language join as test_batch_journey_stations.py: Python decides which
phases fire, TypeScript decides which stations exist, and neither can see the
other. Every phase asserted here is checked against cli/sidecar.py, so a rename
on either side breaks this file rather than silently freezing the screen.
"""
from __future__ import annotations

import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
SIDECAR = (REPO / "cli" / "sidecar.py").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))


def _fn(src: str, sig: str) -> str:
    """A function's source, signature to closing brace.

    Copied from test_batch_journey_stations.py deliberately rather than shared:
    a type literal in a parameter list is a `{` at paren depth 0 too, and the
    body brace is the one followed by a newline.
    """
    i = src.index(sig)
    parens = 0
    body_start = None
    for k in range(i, len(src)):
        c = src[k]
        if c == "(":
            parens += 1
        elif c == ")":
            parens -= 1
        elif c == "{" and parens == 0 and src[k + 1] == "\n":
            body_start = k
            break
    assert body_start is not None, f"no body brace found after {sig!r}"
    depth = 0
    for k in range(body_start, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
    raise AssertionError(f"unbalanced braces after {sig!r}")


BUILDER = _fn(TS, "function buildGlossaryRealtimeStations(")
ADVANCE = _fn(TS, "function advanceGlossaryRealtimeStations(")
PAINT = _fn(TS, "function paintGlossaryRealtimeJourney(")
PRE_BOXES = _fn(TS, "function buildGridPreBoxes(")


# The three phases a realtime glossary run emits, the flag that gates each, and
# the station id it must light. `generating_glossary` rides along on the first
# station because the translate grid already matches it there — dropping it
# would leave the timeline dark for whichever entry point still emits it.
#
#   phase              station id         gating flag
REALTIME_PHASES = [
    ("glossary_fast",   "glossary_fast",   "autoGlossary"),
    ("glossary_series", "glossary_series", "hasSeed"),
    ("glossary_style",  "glossary_style",  "voice"),
]


def test_every_realtime_glossary_phase_has_a_station() -> None:
    """A phase with no station freezes the timeline — the F2 failure mode."""
    for phase, station, _flag in REALTIME_PHASES:
        assert f'phase="{phase}"' in SIDECAR, (
            f"cli/sidecar.py no longer emits phase {phase!r} — "
            f"the {station!r} station is now unreachable"
        )
        assert f'"{phase}"' in BUILDER, (
            f"buildGlossaryRealtimeStations has no station matching phase {phase!r}"
        )


def test_stations_are_gated_on_the_pass_actually_running() -> None:
    """A station for a pass that never runs earns a green tick for nothing.

    This is the F1 failure mode (D-281 / D-340): voice & style must NOT be
    nested inside the auto-glossary gate — voice-without-glossary is a real
    configuration and the one where the voice pass is the entire optional bill.
    """
    for _phase, station, flag in REALTIME_PHASES:
        assert f"if ({flag})" in BUILDER, (
            f"station {station!r} is not gated on {flag!r} — it would draw for "
            f"a pass the run never buys"
        )


def test_voice_station_is_not_nested_under_auto_glossary() -> None:
    """The specific shape of F1, asserted structurally rather than by name.

    Each gate opens and closes before the next begins, so no station can be
    conditional on another pass being on.
    """
    depth_at_push = []
    depth = 0
    for line in BUILDER.splitlines():
        stripped = line.strip()
        if stripped.startswith("boxes.push"):
            depth_at_push.append(depth)
        depth += line.count("{") - line.count("}")
    assert depth_at_push, "no stations are pushed at all"
    assert len(set(depth_at_push)) == 1, (
        "stations are pushed at differing nesting depths — one is gated "
        "inside another pass's branch"
    )


def test_realtime_stations_use_the_grid_vocabulary_not_the_chains() -> None:
    """A realtime run does all of Pass 1a under ONE phase; the batched chain
    splits it into four provider submissions and has a station for each.

    Borrowing the chain's five names here would promise stations that can never
    light, which is worse than the single sentence this replaced.
    """
    for key in ("grid.step.namesTerms", "grid.step.series", "grid.step.voiceStyle"):
        assert f't("{key}")' in BUILDER, f"{key} not used by the realtime builder"
        assert key in EN, f"{key} is referenced by main.ts but absent from en.json"
    for chain_only in ("pass1a", "candidates", "topups", "pass1b"):
        assert f'"{chain_only}"' not in BUILDER, (
            f"realtime builder uses the chain-only stage {chain_only!r}, which a "
            f"realtime run never reports"
        )


def test_realtime_and_translate_screens_agree_on_the_glossary_stations() -> None:
    """The same three passes, the same three ids, on both screens.

    buildGridPreBoxes is what a realtime TRANSLATE run draws. A user who builds
    a glossary standalone and one who builds it inline are watching the same
    work; the two surfaces disagreeing about its name or its shape is the bug
    this whole file exists to prevent.
    """
    for _phase, station, _flag in REALTIME_PHASES:
        assert f'id: "{station}"' in BUILDER, f"{station} missing from the glossary screen"
        assert f'id: "{station}"' in PRE_BOXES, f"{station} missing from the translate grid"


def test_advance_ratchets_and_ignores_unknown_phases() -> None:
    """Two ways to lose a station that has already earned its tick.

    The engine re-sets a phase more than once (a resumed pass, a retried call),
    and it emits phases this timeline has no station for (`starting`,
    `glossary_register`). Neither may move the timeline backwards.
    """
    assert "at < glossaryRealtimeFurthest" in ADVANCE, "no ratchet against a stale repeat"
    assert "at < 0" in ADVANCE, "an unknown phase is not ignored"


def test_done_is_only_ever_set_through_setBoxStatus() -> None:
    """`doneAt` is stamped inside setBoxStatus and nowhere else.

    A direct `b.status = "done"` looks identical on screen the instant it runs
    and silently costs the station its completion clock — the one thing a user
    coming back to the screen after ten minutes actually wants. Counting the
    call sites rather than merely finding one: an earlier version of this test
    passed with half of them converted.
    """
    assert 'status = "done"' not in ADVANCE.replace("setBoxStatus", ""), (
        'advanceGlossaryRealtimeStations assigns status = "done" directly '
        "instead of going through setBoxStatus — that station loses its clock"
    )
    # Two paths reach "done": the per-phase walk and the terminal sweep.
    assert ADVANCE.count("setBoxStatus") == 2, (
        f"expected 2 setBoxStatus call sites in the advance function, found "
        f"{ADVANCE.count('setBoxStatus')} — a path to done was added or removed"
    )


def test_chain_row_takes_the_timeline_from_the_realtime_painter() -> None:
    """Both draw into #glossary-journey. Two painters alternating on one element
    every five seconds is the failure; the chain row is the better answer and
    wins outright."""
    assert "glossaryChainSeen" in PAINT, (
        "the realtime painter does not stand down for a chain row"
    )
    assert "glossaryRealtimeStations = null" in TS, (
        "nothing clears the realtime stations when a chain row appears"
    )


def test_write_your_own_glossary_draws_no_timeline() -> None:
    """Every pass off: the run's only work is registering the book. A
    one-station timeline for `glossary_register` would dress a file copy up as
    an LLM pass — and the plain sentence must survive for exactly this case."""
    assert "glossary_register" not in BUILDER, (
        "the realtime builder draws a station for the register-only run"
    )
    assert "!glossaryRealtimeStations?.length" in TS, (
        "the plain sentence is no longer shown when there are no stations to draw"
    )


def test_batch_fallback_note_is_still_what_carries_the_honest_signal() -> None:
    """The load-bearing precondition for this whole feature.

    Hiding the realtime/batch difference is only defensible because the run
    SAYS when the queue was asked for and refused. If this note goes, the
    timeline parity has to be reconsidered, not silently kept.
    """
    assert "batch_fallback_reason" in TS, (
        "the realtime-fallback note is gone — with it goes the reason parity "
        "between the realtime and batched glossary screens is honest at all"
    )
    assert "glossaryChain.realtimeFallback" in EN
