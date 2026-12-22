"""A glossary chain in flight must be findable after the window closes.

WHAT WAS WRONG

The backend half of a restart has always worked: `JobRunner.start()` re-promotes
a chain's job row from `interrupted` back to `running` — its own statement,
separate from the translate one precisely so a chain does not resume into the
translate progress screen — and `resume_glossary_batches` re-dispatches a
collect for anything already finished at the provider.

The frontend never asked. `restoreActiveBatchUI` reads `get_active_batch_job`,
whose SQL selects `FROM batch_state`, and a chain deliberately lives in its own
table. And `list_library` skipped any glossary-only book that was not
`complete`, so the book was not on a card either.

Together: close the window mid-chain and a paid, in-flight run existed in
exactly zero places in the app. It still finished — the sidecar owns it — but
for hours there was no evidence of it anywhere.

WHAT IS PINNED HERE

The two ends of the restore, and the one hazard admitting a running book opens:
its half-built glossary must not offer the editor. The Rust side of both lives
in `src-tauri/src/db.rs` tests (`list_library_shows_a_running_glossary_chain_as_in_progress`,
`get_active_glossary_chain_*`); this file holds the cross-language contract and
the frontend's own rules.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN_TS = REPO / "src" / "main.ts"
LIB_RS = REPO / "src-tauri" / "src" / "lib.rs"
DB_RS = REPO / "src-tauri" / "src" / "db.rs"
SIDECAR = REPO / "cli" / "sidecar.py"
EN_JSON = REPO / "src" / "i18n" / "locales" / "en.json"


# ── T6: the restore ─────────────────────────────────────────────────────────

def test_the_boot_path_asks_for_a_running_chain():
    """The chain restore runs after the batch restore has had its turn, and is
    awaited.

    "After the batch restore" stopped meaning "on the next line" when several
    runs could survive a restart: with more than one, boot deliberately restores
    NONE of them and lands on the Library instead
    (BACKGROUND_JOBS_INVESTIGATION.md §8.5). What still has to hold is the
    order — both restores target the same window, and the chain defers to a
    translate batch that claimed it."""
    src = MAIN_TS.read_text(encoding="utf-8")
    assert "async function restoreActiveGlossaryChainUI" in src
    # The boot block, up to the one call of the chain restore.
    boot, _, _ = src.partition("await restoreActiveGlossaryChainUI();")
    assert boot != src, "the chain restore is no longer awaited at boot"
    assert "await restoreActiveBatchUI();" in boot.rsplit("DOMContentLoaded", 1)[-1], \
        "the chain restore must run after the batch restore, and be awaited"


def test_the_chain_restore_defers_to_a_translate_batch():
    """Both restores target the same window. A translate batch owns the progress
    screen; the chain must not paint over it."""
    src = MAIN_TS.read_text(encoding="utf-8")
    body = src.split("async function restoreActiveGlossaryChainUI", 1)[1] \
              .split("\n}\n", 1)[0]
    assert 'state.kind !== "idle"' in body, \
        "a restore that already claimed the UI must win"


def test_the_chain_restore_bails_on_a_finished_job():
    """The row outlives the job by moments — the collector clears the row and
    writes the terminal status in that order. Restoring then would open a
    progress screen that never moves."""
    src = MAIN_TS.read_text(encoding="utf-8")
    body = src.split("async function restoreActiveGlossaryChainUI", 1)[1] \
              .split("\n}\n", 1)[0]
    assert "get_job_status" in body
    assert '"complete", "failed", "cancelled"' in body


def test_a_restored_chain_exits_to_the_library():
    """There is no run to resume — the window that started it is gone. Offering
    "Start translation →" would promise a continuation nothing can deliver."""
    src = MAIN_TS.read_text(encoding="utf-8")
    body = src.split("async function restoreActiveGlossaryChainUI", 1)[1] \
              .split("\n}\n", 1)[0]
    assert 'glossaryReviewResumeTarget = "library"' in body


def test_the_command_is_registered():
    src = LIB_RS.read_text(encoding="utf-8")
    assert "async fn get_active_glossary_chain(" in src
    assert re.search(r"^\s+get_active_glossary_chain,\s*$", src, re.M), \
        "defined but not in the handler list — every call would throw"


def test_interrupted_is_not_terminal_for_a_chain():
    """Every restart marks running jobs interrupted before the sweep re-promotes
    the ones whose work is at a provider. Believing that event dumps the user off
    a run that is alive and billing — but a REALTIME glossary really is over when
    it says so, which is why the guard is on the chain flag and not on the
    status alone."""
    src = MAIN_TS.read_text(encoding="utf-8")
    assert 'if (evt.status === "interrupted" && glossaryChainSeen) return;' in src
    body = src.split("async function reconcileGlossaryJob", 1)[1] \
              .split("\n}\n", 1)[0]
    assert '"interrupted"' not in body, \
        "the chain poll only runs while a row exists — interrupted is not its terminal"


def test_the_library_admits_a_running_chain_but_not_as_continuable():
    """`glossary` means "finished, continue from it". A running chain must land
    on `in_progress` instead, or the card offers Continue on a glossary three
    stages are still writing."""
    src = DB_RS.read_text(encoding="utf-8")
    body = src.split("pub fn list_library", 1)[1]
    assert 'jstatus != Some("running")' in body, \
        "a running glossary chain is skipped again"
    assert "} else if is_glossary_only && !in_progress {" in body


def test_a_half_built_glossary_does_not_offer_the_editor():
    """The frontend's guard is `has_glossary || status !== "in_progress"`, and
    its comment says the button is not offered while a job runs. That held only
    because no in-progress book ever reached `glossary_flags`. Admitting the
    chain would have broken it silently — Pass 1a writes a glossary a minute in,
    and the editor would open on a file three more stages are still writing."""
    src = DB_RS.read_text(encoding="utf-8")
    assert "|| (is_glossary_only && !in_progress)" in src
    ts = MAIN_TS.read_text(encoding="utf-8")
    assert 'if (b.has_glossary || b.status !== "in_progress") {' in ts, \
        "the frontend guard moved — re-check what the db.rs flag now implies"


# ── T7: saying so when the queue was not used ───────────────────────────────

def test_the_reason_is_recorded_by_the_run_not_inferred_by_the_ui():
    """"No chain row" means nothing in the first seconds of a run — a chain about
    to be submitted has no row either. So the backend writes WHY, and only when
    batch was actually asked for."""
    src = SIDECAR.read_text(encoding="utf-8")
    body = src.split("async def _handle_start_glossary", 1)[1] \
              .split("\nasync def ", 1)[0]
    assert "batch_fallback_reason=_fallback" in body
    assert "if _fallback:" in body, \
        "a run that never asked for the queue must record nothing"
    # Both refusal paths must set it: the shape gate and the submitter's own.
    assert body.count("_fallback = ") >= 2


def test_the_note_is_asked_for_once_and_only_when_unqueued():
    src = MAIN_TS.read_text(encoding="utf-8")
    assert "async function showRealtimeFallbackNote" in src
    body = src.split("async function updateGlossaryChainBox", 1)[1] \
              .split("\n}\n", 1)[0]
    assert "!glossaryChainSeen && !glossaryFallbackChecked" in body
    assert "glossaryFallbackChecked = true" in body


def test_the_note_names_the_price_not_just_the_mode():
    """The badge quoted half. A note that only said "running in real time" would
    leave the user to work out what that costs them."""
    strings = json.loads(EN_JSON.read_text(encoding="utf-8"))
    note = strings["glossaryChain.realtimeFallback"]
    assert "{{reason}}" in note
    assert "full price" in note


# ── T8: the three labels that could not be translated ───────────────────────

def test_every_batch_stage_label_can_be_translated():
    """`_PHASE_LABEL_KEYS` is what attaches an i18n key to a live-progress label.
    It held two of the five chain labels, so a batched run showed English
    mid-chain in all 42 languages — and the three that were missing are the ones
    covering most of the visible wait."""
    from app.glossary_batch import _STAGE_LABELS
    from app.job_runner import _PHASE_LABEL_KEYS

    strings = json.loads(EN_JSON.read_text(encoding="utf-8"))
    for stage, label in _STAGE_LABELS.items():
        key = _PHASE_LABEL_KEYS.get(label)
        assert key, f"stage {stage!r} label {label!r} has no i18n key"
        assert key in strings, f"{key} is claimed but missing from en.json"


# ── T3: the fan-out counters, instrumented rather than assumed ──────────────

def test_a_moving_request_count_is_logged_once_per_change():
    """The screen draws a percentage from these counts on the term pass — the
    only stage that fans out. Whether that percentage measures anything is a
    property of the provider nobody has observed, so the poll logs each CHANGE
    and the next long run answers it for free. Logging every poll instead would
    bury it: the schedule backs off to five minutes and a chain can run for
    hours."""
    src = (REPO / "app" / "glossary_batch.py").read_text(encoding="utf-8")
    body = src.split("async def poll_glossary_batches", 1)[1] \
              .split("\nasync def ", 1)[0]
    assert "glossary batch progress:" in body
    assert 'prev.get("completed")' in body, \
        "an unchanged poll must stay silent, or the signal is buried"
