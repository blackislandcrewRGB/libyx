"""The batch progress timeline — every paid phase has a station, and every
station names a pass that will actually run.

docs/BATCH_PROGRESS_UX_INVESTIGATION.md. Two failures put a user in front of a
frozen screen while their money was being spent:

  F1 — the Voice & Style station was nested inside the Auto-glossary gate. D-281
       decoupled those passes in the engine years ago; this surface kept the old
       shape, so a voice-without-glossary run — the one configuration where the
       voice pass is the ENTIRE optional bill (D-234) — drew no station for it.
       The Start receipt had the identical bug for the identical reason (D-340):
       nothing tested it.

  F2 — five phases matched no station at all (`starting`, `glossary_series`,
       `ranking_glossary`, `reading_epub`, `extracting_markers`). The matcher
       silently does nothing on an unknown phase, so the timeline simply stopped
       for the whole of the local prep.

Both are cross-language bugs: Python decides which phases fire, TypeScript
decides which stations exist, and neither can see the other. The tests below are
that join. The phase list is written out explicitly rather than scraped, because
a scrape of `phase="..."` would sweep in every realtime-only and polish-only
phase and prove nothing about the batch translate journey — but each entry is
then checked against the Python source, so a rename on either side breaks here.
"""
from __future__ import annotations

import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
JOBS = (REPO / "app" / "jobs.py").read_text(encoding="utf-8")
SIDECAR = (REPO / "cli" / "sidecar.py").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))


def _fn(src: str, sig: str) -> str:
    """A function's source, from its signature to its closing brace.

    Same extraction as test_start_row_receipt.py, and for the same reason: a
    type literal in a parameter list or return annotation is a `{` at paren
    depth 0 too, and taking it as the body yields a green-looking read of the
    wrong few words. A body brace is always followed by a newline.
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


PRE_BOXES = _fn(TS, "function buildGridPreBoxes(")
POST_BOXES = _fn(TS, "function buildGridPostBoxes(")


# Every phase a batch TRANSLATE run passes through, in the order it fires, with
# the file that emits it. The station column is what this timeline must show.
#
#   phase                  emitted by                       station
BATCH_TRANSLATE_PHASES = [
    ("starting",            SIDECAR, "prep"),
    ("glossary_fast",       SIDECAR, "glossary_fast"),
    ("glossary_series",     SIDECAR, "glossary_series"),
    ("glossary_style",      SIDECAR, "glossary_style"),
    ("ranking_glossary",    JOBS,    "batch_submitted"),
    ("reading_epub",        JOBS,    "batch_submitted"),
    ("extracting_markers",  JOBS,    "batch_submitted"),
    ("submitting_batch",    JOBS,    "batch_submitted"),
    ("batch_submitted",     JOBS,    "batch_submitted"),
    ("batch_polling",       JOBS,    "batch_polling"),
    ("batch_completed",     JOBS,    "batch_received"),
    ("fetching_results",    JOBS,    "batch_received"),
    ("reinserting",         JOBS,    "batch_applying"),
    ("rebuilding_epub",     JOBS,    "batch_applying"),
    # Translate's reviewer runs at the FAR end — inside finalize, after the
    # rebuild (app/jobs.py:10027) — where polish's runs before the upload. It is
    # a paid pass with its own model picker and its own line in the estimate,
    # and it had no station on this kind at all: the timeline sat on a finished
    # "Applying" through every per-chapter call, and the critic_done/critic_total
    # counters D-345 threaded through four layers had nowhere to render.
    ("critic_phase",        JOBS,    "reviewing"),
    ("done",                None,    "done"),
]


# The same for a batch POLISH run. The order is genuinely different, and that
# difference is the whole of F9: polish reads the book FIRST and reviews every
# chapter afterwards, where translate reads it LAST, just before the upload.
#
#   phase                   emitted by                      station
BATCH_POLISH_PHASES = [
    ("reading_epub",         JOBS,    "prep"),
    ("critic_phase",         JOBS,    "reviewing"),
    ("reviewing_translation", JOBS,   "reviewing"),
    ("building_polish_batch", JOBS,   "batch_submitted"),
    ("submitting_batch",     JOBS,    "batch_submitted"),
    ("batch_submitted",      JOBS,    "batch_submitted"),
    ("batch_polling",        JOBS,    "batch_polling"),
    ("fetching_results",     JOBS,    "batch_received"),
    ("reinserting",          JOBS,    "batch_applying"),
    ("rebuilding_epub",      JOBS,    "batch_applying"),
    ("done",                 None,    "done"),
]


def _inline_local_arrays(src: str) -> str:
    """Substitute `phases: name` with the `const name = [...]` it refers to.

    A phase list may be built into a local before the push (the Sending station
    is, because its contents depend on the job kind). Without this the scan sees
    a bare identifier, finds no quoted strings in it, and reports the station as
    claiming NOTHING — which reads as a passing "no phase is missing" check on an
    empty set. That is the failure mode this whole file exists to prevent, so it
    must not be reintroduced by the reader.
    """
    for name, literal in re.findall(r'const (\w+)\s*=\s*(\[[^\]]*\])\s*;', src, re.S):
        src = src.replace(f"phases: {name}", f"phases: {literal}")
    return src


def _station_phase_lists(src_texts=(PRE_BOXES, POST_BOXES)) -> dict[str, set[str]]:
    """id → the phases that station claims, read out of the two builders."""
    out: dict[str, set[str]] = {}
    for src in src_texts:
        src = _inline_local_arrays(src)
        for box in re.finditer(
            r'id:\s*"([a-z_]+)".*?phases:\s*\[([^\]]*)\]', src, re.S,
        ):
            out.setdefault(box.group(1), set()).update(
                re.findall(r'"([a-z_]+)"', box.group(2)))
    return out


_KIND_TERNARY = re.compile(
    r'cfg\.jobKind === "polish"\s*\n?\s*\?\s*(\[[^\]]*\])\s*\n?\s*:\s*(\[[^\]]*\])',
    re.S)


def _kind_phase_lists(kind: str) -> dict[str, set[str]]:
    """Station → phases for one job kind, read out of the source.

    Both builders branch on `cfg.jobKind`, so a flat scan unions the two kinds'
    lists together — and a union would call F9 fixed while it was still broken,
    because `reading_epub` appears somewhere either way. The arms are therefore
    resolved here: each `cfg.jobKind === "polish" ? [...] : [...]` is collapsed
    to the side that belongs to `kind`, and the flat scan is run on the result.
    """
    arm = 0 if kind == "polish" else 1
    resolved = [
        _KIND_TERNARY.sub(lambda m: m.group(arm + 1), src)
        for src in (PRE_BOXES, POST_BOXES)
    ]
    assert _KIND_TERNARY.search(PRE_BOXES) or _KIND_TERNARY.search(POST_BOXES), (
        "no per-kind phase branch found — the two engines order `reading_epub` "
        "differently and a single shared list cannot be right for both"
    )
    return _station_phase_lists(tuple(resolved))


# ── F2: no phase without a station ──────────────────────────────────────────

def test_every_batch_translate_phase_lands_on_a_station():
    """The whole of F2 in one assertion.

    An unmatched phase is not an error anywhere — `updateChapterGrid` finds no
    box and returns, leaving the timeline exactly as it was. That is why five
    of these went missing without a single symptom in the code.
    """
    claimed = _kind_phase_lists("translate")
    for phase, _src, station in BATCH_TRANSLATE_PHASES:
        assert station in claimed, f"no station with id {station!r}"
        assert phase in claimed[station], (
            f"phase {phase!r} is claimed by no station — the timeline freezes "
            f"for its whole duration (expected it on {station!r})"
        )


def test_every_batch_polish_phase_lands_on_the_right_station():
    """F9 — and the reason this is a separate table, not a shared one.

    A batch polish run reads the book FIRST (app/jobs.py:6393) and reviews every
    chapter afterwards (:6439), where translate reads it LAST. Sharing one
    `reading_epub` assignment put it on "Sending", which marked the Reviewing
    station done before the critic had started — a green ✓ standing in front of
    the longest paid phase in a polish run, one LLM call per chapter.
    """
    claimed = _kind_phase_lists("polish")
    for phase, _src, station in BATCH_POLISH_PHASES:
        assert station in claimed, f"no station with id {station!r}"
        assert phase in claimed[station], (
            f"on a polish run, phase {phase!r} is not claimed by {station!r}"
        )
    # The specific inversion, stated directly so its failure names itself.
    assert "reading_epub" not in claimed["batch_submitted"], (
        "polish's `reading_epub` is back on the Sending station — it fires "
        "BEFORE the critic, so this marks Reviewing done before it has run"
    )


def test_the_phase_names_are_the_ones_python_actually_emits():
    """The other half of the join: the tables must not drift from the engine.

    Without this, a phase renamed in Python would leave both the station lists
    and these tests agreeing with each other about a string nothing sends.
    """
    for phase, src, _station in (*BATCH_TRANSLATE_PHASES, *BATCH_POLISH_PHASES):
        if src is None:
            continue          # `done` is written by the runner, not as a phase= literal
        assert f'phase="{phase}"' in src, (
            f'no `phase="{phase}"` in the engine — either it was renamed, or '
            f"this table is describing a run that no longer exists"
        )


def test_polish_preparing_station_covers_both_of_its_phases():
    """`starting` is not enough on its own here, and neither is `reading_epub`.

    `_handle_start_polish_batch` only gained `phase="starting"` when P6 closed
    the busy-claim window (tests/test_polish_batch_slot_claim.py) — before that
    it wrote no state at all, and `reading_epub` was the only thing that could
    light this station. Both are kept: `starting` is the claim, `reading_epub`
    is the first real work, and the critic phase follows on the NEXT station.
    Dropping either leaves a stretch of a polish run with nothing lit.
    """
    handler = SIDECAR.split("async def _handle_start_polish_batch(", 1)[1].split(
        "\nasync def ", 1)[0]
    assert 'phase="starting"' in handler, (
        "the claim that gives this station its first phase is gone"
    )
    claimed = _kind_phase_lists("polish")
    assert {"starting", "reading_epub"} <= claimed["prep"]


def test_ranking_glossary_fires_twice_so_the_journey_ratchets():
    """`ranking_glossary` is emitted before the upload AND inside finalize.

    Putting it on the "Sending" station is only safe because the journey refuses
    to move backwards. Drop that guard and a nearly-finished run jumps back to
    "Sending" while its EPUB is being assembled.
    """
    assert JOBS.count("_ranked_glossary_async(") >= 3, (
        "expected the definition plus a submit-path and a finalize-path caller"
    )
    grid = _fn(TS, "function updateChapterGrid(")
    assert "gridFurthestStation" in grid, (
        "the backwards guard is gone — a phase that fires twice will throw the "
        "timeline back to an earlier station"
    )
    assert "gridJourney &&" in grid, (
        "the guard must be journey-only; realtime's grid is driven by chapter "
        "numbers and must keep its existing behaviour"
    )


# ── F1: the voice station is not the glossary's dependant ────────────────────

def test_voice_station_is_not_nested_inside_the_glossary_gate():
    """The D-281 shape, pinned.

    Read structurally rather than by string match: the Voice & Style push must
    not sit inside the `if (cfg.glossaryMode !== "off")` block. Nesting it there
    is what made a paid pass invisible, and it is an easy thing to reintroduce
    while "tidying" two adjacent ifs into one.
    """
    gate = PRE_BOXES.index('cfg.glossaryMode !== "off"')
    # The glossary gate's block, from its opening brace to the matching close.
    open_brace = PRE_BOXES.index("{", gate)
    depth = 0
    for k in range(open_brace, len(PRE_BOXES)):
        if PRE_BOXES[k] == "{":
            depth += 1
        elif PRE_BOXES[k] == "}":
            depth -= 1
            if depth == 0:
                gate_block = PRE_BOXES[open_brace:k + 1]
                break
    else:
        raise AssertionError("unbalanced braces in buildGridPreBoxes")

    assert "glossary_fast" in gate_block, "sanity: the gate should hold Pass 1a"
    assert "glossary_style" not in gate_block, (
        "Voice & Style is inside the Auto-glossary gate again — a "
        "voice-without-glossary run draws no station for the pass it pays for"
    )


def test_voice_station_is_suppressed_when_a_seed_hands_the_voice_down():
    """fix 11: never draw a station whose phase cannot fire.

    A series seed that carries a voice makes the engine skip Pass 1b
    (`seed_carries_voice`), while the toggle stays ticked and merely dimmed. A
    station drawn from the raw toggle would sit pending and then be swept to a
    green ✓ by the "everything before is done" rule — a receipt for a pass that
    never ran.
    """
    assert "def seed_carries_voice" in JOBS or "seed_carries_voice" in SIDECAR, (
        "the engine-side rule this mirrors has moved"
    )
    for sig in ("async function startBatchTranslation(",
                "async function startRealtimeTranslation("):
        body = _fn(TS, sig)
        assert "deepAnalysis: deepAnalysis && !seriesInheritsVoice()" in body, (
            f"{sig} hands initJobProgress the raw toggle again — see fix 11"
        )
        assert "seriesSeed:" in body, (
            f"{sig} no longer tells the journey a seed is in play, so the "
            f"carry-over phase gets no station"
        )


def test_prep_station_exists_only_for_batch_runs():
    """Realtime keeps its phase label and its chapter tiles; the journey is the
    only surface that hides them, so it is the only one that needs the station."""
    assert 'jobMode === "batch"' in PRE_BOXES, (
        "the Preparing station is unconditional — a realtime run would grow a "
        "step tile it does not need"
    )
    assert 'id: "prep"' in PRE_BOXES


# ── Every station can say what it is for ─────────────────────────────────────

def test_every_station_has_a_blurb_and_a_label():
    blurb = _fn(TS, "function journeyBlurb(")
    ids = set(_station_phase_lists())
    for station in ids:
        assert f'case "{station}":' in blurb, (
            f"station {station!r} renders with an empty gloss under its name"
        )


def test_every_new_ui_string_exists_in_the_catalogue():
    """A missing key renders as the key itself, in front of the user."""
    for key in [
        "grid.step.preparing", "grid.step.series", "grid.step.sending",
        "grid.blurb.preparing", "grid.blurb.glossarySeries",
        "grid.blurb.batchSendingTranslate", "grid.blurb.batchSendingPolish",
        "batch.progress.awaitingCounts", "batch.progress.awaitingCountsDetail",
        "batch.progress.nextCheckSeconds", "batch.progress.lastCheckedShort",
        "batch.progress.sentAgo",
        "job.prep.detail", "job.prep.detailElapsed",
        "grid.action.stationPeekHint",
        "notify.doneTitle", "notify.doneBody",
        "notify.failedTitle", "notify.failedBody",
    ]:
        assert key in EN, f"{key} is referenced by main.ts but absent from en.json"


def test_the_dead_keep_open_line_is_gone():
    """`job.preparingKeepOpen` named a station it could never appear beside.

    It was written into `#batch-status-meta`, which journey mode hides outright
    — so the one sentence telling a user not to quit during the paid prep phase
    was invisible on the only screen that has one.
    """
    assert "job.preparingKeepOpen" not in EN
    assert "preparingKeepOpen" not in TS.replace(
        "`job.preparingKeepOpen` finally renders", "")


# ── R3: the no-percentage sentence is about Google, not about waiting ────────

def test_no_percentage_copy_is_reserved_for_providers_without_counts():
    """"{provider} doesn't report a percentage" was shown to Mistral users.

    Mistral, OpenAI and Anthropic all expose per-request counts
    (app/batch_providers.py `batch_progress`); they just haven't landed before
    the first poll, which is at least 30 s after submit. The old code keyed the
    copy on "counts are null", turning a fact about the clock into a false claim
    about the provider's API — and it stayed up for the rest of the run.
    """
    providers = (REPO / "app" / "batch_providers.py").read_text(encoding="utf-8")
    fn = providers.split("def batch_progress(", 1)[1].split("\ndef ", 1)[0]
    for provider in ("mistral", "openai", "anthropic"):
        assert f'provider == "{provider}"' in fn, (
            f"{provider} no longer reports counts — the UI's provider split needs "
            f"to change with it"
        )

    box = _fn(TS, "async function updateBatchProgressBox(")
    assert "COUNTING_PROVIDERS" in box, (
        "the no-percentage branch is unconditional again — Mistral/OpenAI/"
        "Anthropic users are told their provider cannot report progress"
    )
    counting = TS.split("const COUNTING_PROVIDERS = new Set(", 1)[1].split(")", 1)[0]
    assert {"anthropic", "openai", "mistral"} == set(re.findall(r'"(\w+)"', counting))


def test_queued_and_running_are_told_apart_where_the_provider_says_so():
    """`check_batch_status` folds QUEUED and RUNNING into one `pending`.

    That is right for the poller — both mean "ask again later" — and wrong for
    the screen. Observed 2026-08-09: a Mistral batch reported RUNNING for nearly
    three hours at 0 of 18 finished, on an account whose previous 123-request
    batch took 17 minutes, and the box said "queued on Mistral's side" the whole
    time because `pending` was all it had. The provider's own status was in the
    object the poller already fetches.
    """
    providers = (REPO / "app" / "batch_providers.py").read_text(encoding="utf-8")
    # The fold still exists — this is an ADDITION to the probe, not a change to
    # the poller's vocabulary.
    assert "return STATUS_PENDING" in providers

    for fn_name, expect in [("_mistral_started", '"QUEUED"'),
                            ("_openai_started", '"validating"')]:
        fn = providers.split(f"def {fn_name}(", 1)[1].split("\ndef ", 1)[0]
        assert expect in fn, f"{fn_name} no longer recognises the not-started state"
        assert "return False" in fn and "return True" in fn
        assert "return None" in fn, (
            f"{fn_name} must stay tri-state — an unknown status is not 'queued'"
        )

    # Anthropic reports every unfinished request as `processing` from the moment
    # the batch is accepted, so it has no such signal. Claiming one would be a
    # guess, and this is where a future edit would most plausibly make it.
    anthropic = providers.split("def _anthropic_progress_of(", 1)[1].split("\ndef ", 1)[0]
    assert '"started"' not in anthropic, (
        "Anthropic cannot distinguish queued from running — do not claim it does"
    )

    box = _fn(TS, "async function updateBatchProgressBox(")
    assert "p.counts.started === true" in box, (
        "the zero-completed branch is back to one message for both states"
    )


def test_a_running_batch_that_finishes_nothing_eventually_says_so():
    """The note the 2026-08-09 incident earned.

    Gated on `started`, deliberately: a long queue is the provider's business
    and nothing is wrong with it. A provider that is RUNNING and has finished
    nothing after an hour is a different thing, and the user had no way to learn
    it except by asking the API by hand.
    """
    line = _fn(TS, "function repaintBatchCheckedLine(")
    assert 'p.counts?.started === true' in line, (
        "the stall note fires on a queue too — it must not"
    )
    assert "BATCH_STALL_WARNING_MS" in line
    assert "batch.progress.stalled" in line
    threshold = TS.split("const BATCH_STALL_WARNING_MS =", 1)[1].split(";", 1)[0]
    assert "60" in threshold, (
        "the stall threshold moved — a shorter one risks telling users to pay "
        "for a re-run of a batch that was merely slow"
    )
    # And it must be advisory: the app never cancels on the user's behalf.
    assert "cancel_job" not in line


def test_last_checked_is_only_claimed_after_a_real_check():
    """`updated_at` is stamped by the submit, so it is not evidence of a check.

    Falling back to it made a batch that had never been polled report "Last
    checked less than a minute ago" — describing a write as a provider round
    trip, next to a progress bar that had never moved.
    """
    line = _fn(TS, "function repaintBatchCheckedLine(")
    assert "p.counts?.checked_at ?? null" in line, (
        "the checked-line fell back to updated_at again"
    )
    # Comments stripped: the fallback is named in the comment that explains why
    # it is gone, and a substring test would read that as the code doing it.
    code = re.sub(r"//.*", "", line)
    assert "updated_at" not in code


# ── Part 10 / R2: the restored journey is not a guess ────────────────────────

def test_the_translate_reviewer_gets_a_station_and_only_when_it_runs():
    """R3, from both sides.

    The station has to exist (the phase fires on a paid pass) and it has to be
    gated (D-345 fix 11: a station for a pass that never fires earns a false ✓).
    `reviewerOn` must therefore reach initJobProgress from the translate start
    paths — it only ever came from the polish one.
    """
    claimed = _kind_phase_lists("translate")
    assert "critic_phase" in claimed.get("reviewing", set()), (
        "batch translate has no station for its reviewer — the timeline sits "
        "on a finished 'Applying' for the whole of a paid pass"
    )
    assert "cfg.reviewerOn" in POST_BOXES, (
        "the reviewer station is drawn unconditionally — a run without the "
        "reviewer would get a green ✓ for a pass that never fired"
    )
    for sig in ("async function startBatchTranslation(",
                "async function startRealtimeTranslation("):
        assert "reviewerOn:" in _fn(TS, sig), (
            f"{sig} no longer tells the journey whether the reviewer is on"
        )


def test_restore_reads_the_run_config_instead_of_hardcoding_it():
    """R2: `restoreActiveBatchUI` used to invent the pass configuration.

    It hardcoded `glossaryMode: "auto"` and `deepAnalysis: false`, so a reopened
    run came back with a ✓ on a names-and-terms pass a default (opt-in, D-303)
    run never performed, and with NO station for a voice pass that did run — and
    a phase matching no station freezes the timeline (F2, above). The engine now
    records what the run will pay for at start; this is the read.
    """
    body = _fn(TS, "async function restoreActiveBatchUI(")
    assert "readJourneyConfig(" in body, (
        "the restore is guessing the pass configuration again"
    )
    assert 'glossaryMode: journey ? (journey.glossary ? "auto" : "off") : "auto"' in body, (
        "the restored glossary station is back to a hardcoded 'auto'"
    )
    for field in ("deepAnalysis: journey?.voice",
                  "seriesSeed:   journey?.series",
                  "reviewerOn:   journey?.reviewer"):
        assert field in body, f"restore no longer carries `{field}`"
    # And the writer: both batch start handlers must persist it, or the read
    # above degrades to the old literals on every run.
    for handler in ("_handle_start_batch", "_handle_start_polish_batch"):
        body = SIDECAR.split(f"async def {handler}(", 1)[1].split("\nasync def ", 1)[0]
        assert "journey={" in body, (
            f"{handler} does not persist the journey config — the restore has "
            f"nothing to read and silently falls back to guessing"
        )


def test_a_station_is_only_stamped_when_it_was_seen_running():
    """R2's third consequence, and the subtlest.

    The completion stamp is rendered as a clock time and exists precisely for
    the reopen case. The restore marks every earlier station done in ONE
    assignment, so a stamp on any pending→done transition dated the whole
    timeline to the moment the window opened. Requiring `running` first also
    covers a skipped pass, which has no honest finish time at all.
    """
    fn = _fn(TS, "function setBoxStatus(")
    assert 'box.status === "running"' in fn, (
        "setBoxStatus stamps doneAt on any transition again — a restored "
        "journey will date every station to the reopen"
    )
    assert 'box.status !== "done"' not in fn
