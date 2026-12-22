"""The batched glossary's progress surface, pinned across three languages.

A chain is five separate provider waits and the screen showed one unchanging
sentence for all of them — not because the data was missing, but because nothing
read it. Every number was already written on `glossary_batch_state` at each
submit and each poll; no Rust command selected from that table at all, so the
frontend could not see any of it.

That makes this a plumbing contract, and plumbing breaks silently. The three
pieces live in three languages and none of them can see the others:

  * Python writes the row (`set_glossary_batch_state`).
  * Rust reads it with a hand-written SELECT (`read_glossary_chain_progress`)
    — which compiles perfectly against a column that does not exist and fails
    at runtime, in front of the user, hours into a paid run.
  * TypeScript draws it.

So the tests here are joins, not unit tests: every column the SELECT names must
exist in the DDL, every extra key it digs out must be one Python actually
writes, and every stage `plan_for` can emit must be nameable by the UI.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DB_RS = REPO / "src-tauri" / "src" / "db.rs"
LIB_RS = REPO / "src-tauri" / "src" / "lib.rs"
MAIN_TS = REPO / "src" / "main.ts"
EN_JSON = REPO / "src" / "i18n" / "locales" / "en.json"


def _rust_fn(src: str, name: str) -> str:
    """The body of a Rust fn, from its signature to the next top-level item."""
    body = src.split(f"pub fn {name}(", 1)[1]
    return body.split("\npub fn ", 1)[0].split("\n/// ", 1)[0]


def _select_columns(body: str, table: str) -> list[str]:
    """Column names selected FROM `table`.

    Picks the statement by its FROM clause rather than taking the first SELECT
    in the function — the table-exists guard is a `SELECT 1 FROM sqlite_master`
    and would otherwise be the one measured."""
    before = body.split(f"FROM {table}", 1)[0]
    select = before.rsplit("SELECT", 1)[1]
    return [c.strip() for c in select.replace("\n", " ").split(",") if c.strip()]


# ── The SELECT must match the table Python creates ──────────────────────────

def test_every_column_the_rust_reader_selects_exists_in_the_ddl():
    """A renamed column is a runtime error in a paid run, not a build error.

    `read_glossary_chain_progress` writes its column list by hand. Rust cannot
    check it — the query is a string — so this is the only place the two can be
    held together."""
    from app.job_runner import _GLOSSARY_BATCH_STATE_DDL

    ddl_columns = {
        line.strip().split()[0]
        for line in _GLOSSARY_BATCH_STATE_DDL.splitlines()
        if line.strip() and not line.strip().startswith(("CREATE", ")", "("))
    }
    body = _rust_fn(DB_RS.read_text(encoding="utf-8"),
                    "read_glossary_chain_progress")
    columns = _select_columns(body, "glossary_batch_state")
    assert len(columns) > 8, "the SELECT list was not parsed"
    for col in columns:
        assert col in ddl_columns, (
            f"read_glossary_chain_progress selects {col!r}, which "
            f"glossary_batch_state does not have"
        )
    # And it must read the table it claims to.
    assert "FROM glossary_batch_state" in body
    assert "WHERE job_id = ?1" in body, \
        "the chain is looked up by job_id — the id the caller has"


def test_the_reader_is_keyed_on_the_table_the_chain_actually_writes():
    """Not `batch_state`. The two tables are deliberately separate (four shipped
    readers treat any batch_state row as translate-or-polish), and a reader
    pointed at the wrong one would return nothing forever, silently."""
    body = _rust_fn(DB_RS.read_text(encoding="utf-8"),
                    "read_glossary_chain_progress")
    assert "FROM batch_state" not in body


def test_absent_extra_keys_degrade_rather_than_erroring():
    """A first poll has no counts, an uncollected chain has no cost, an old row
    has no plan. Each must degrade on its own — a row that fails to parse is a
    screen with no stage to name, which is the frozen sentence again."""
    body = _rust_fn(DB_RS.read_text(encoding="utf-8"),
                    "read_glossary_chain_progress")
    assert ".optional()" in body, "an absent row must be Ok(None), never Err"
    for key in ("stage_plan", "batch_progress", "chain_cost_usd"):
        assert f'"{key}"' in body, f"the reader never looks for {key}"
    assert body.count("and_then") >= 3, \
        "extra keys must each degrade to None independently"


def test_the_command_is_registered():
    """An unregistered command is an invoke that throws on every tick, which the
    frontend swallows as transient — so this fails invisibly."""
    src = LIB_RS.read_text(encoding="utf-8")
    assert "async fn get_glossary_chain_progress(" in src
    assert re.search(r"^\s+get_glossary_chain_progress,\s*$", src, re.M), \
        "get_glossary_chain_progress is defined but not in the handler list"


# ── The extra keys must be ones Python writes ───────────────────────────────

def test_python_writes_the_running_cost_the_reader_expects():
    """`chain_cost_usd` is priced in Python because the discount rules live
    there; Rust only carries the number. If the write is dropped the wait goes
    back to saying nothing about money until the run is over."""
    src = (REPO / "app" / "glossary_batch.py").read_text(encoding="utf-8")
    spend = src.split("async def _record_stage_spend", 1)[1] \
               .split("\nasync def ", 1)[0]
    assert "chain_cost_usd=" in spend, \
        "the collector no longer writes the running total onto the row"
    assert "chain_usage=merged" in spend, \
        "the raw usage must keep being written — the total is derived from it"


def test_the_stage_row_carries_what_the_timeline_draws():
    """stage_index/stage_total/stage_plan are what turn one row into a chain.
    `_submit_stage` rewrites the first two per stage; `submit_glossary_chain`
    writes the plan once."""
    src = (REPO / "app" / "glossary_batch.py").read_text(encoding="utf-8")
    submit_stage = src.split("async def _submit_stage", 1)[1] \
                      .split("\n# What the progress screen says", 1)[0]
    assert "stage_index=" in submit_stage and "stage_total=" in submit_stage
    assert "request_count=" in submit_stage, \
        "without it the fan-out stage cannot show slices"
    assert "submitted_at=" in submit_stage, \
        "elapsed is measured per stage, not per chain"
    chain = src.split("async def submit_glossary_chain", 1)[1] \
               .split("\nasync def ", 1)[0]
    assert "stage_plan=plan" in chain


# ── Every stage the planner can emit must be nameable ───────────────────────

def test_every_stage_a_plan_can_contain_has_a_station_label_and_blurb():
    """The timeline's stations come from the row's own plan, so a stage the UI
    cannot name renders as a raw id like `topups`. Enumerating `plan_for`'s
    real output rather than a hardcoded list is the point: this fails the day a
    sixth stage joins the chain, which is when the copy is cheapest to write."""
    from app.glossary_batch import plan_for

    strings = json.loads(EN_JSON.read_text(encoding="utf-8"))
    stages: set[str] = set()
    for run_fast in (True, False):
        for run_style in (True, False):
            for deep_terms in (True, False):
                for fields in (None, ["names"], ["terms"], ["names", "terms"],
                               ["names", "idiomatic_phrases"]):
                    stages.update(plan_for(run_fast_pass=run_fast,
                                           run_style_pass=run_style,
                                           deep_terms=deep_terms,
                                           collect_fields=fields))
    assert stages, "plan_for produced no stages at all — the sweep is wrong"
    for stage in sorted(stages):
        assert f"glossaryChain.station.{stage}" in strings, \
            f"stage {stage!r} has no station label"
        assert f"glossaryChain.blurb.{stage}" in strings, \
            f"stage {stage!r} has no plain-language blurb"


def test_the_timeline_reads_the_plan_and_does_not_hardcode_five():
    """D-324's third bug was a fixed five-stage plan ignoring the field
    selection: a names-only run bought the term pass it had deselected. A
    timeline that hardcoded five would re-tell that lie visually — promising
    passes the run will never make."""
    src = MAIN_TS.read_text(encoding="utf-8")
    body = src.split("function chainStations(", 1)[1].split("\n}", 1)[0]
    assert "stage_plan" in body, "the stations are not derived from the plan"
    for stage in ("pass1a", "candidates", "terms", "topups", "pass1b"):
        assert f'"{stage}"' not in body, \
            f"chainStations hardcodes {stage!r} instead of reading the plan"


# ── The frontend contract ───────────────────────────────────────────────────

def test_the_chain_surface_is_polled_and_not_left_to_the_progress_channel():
    """The channel emits only when a field in Rust's `progress_changed` differs,
    and none of the fields the chain's poll loop writes are among them — so
    between stage transitions it is silent for minutes by design. A surface that
    must move every few seconds cannot be built on it."""
    src = MAIN_TS.read_text(encoding="utf-8")
    assert "get_glossary_chain_progress" in src
    assert "function startGlossaryChainTimer" in src
    timer = src.split("function startGlossaryChainTimer", 1)[1] \
               .split("\n}", 1)[0]
    assert "setInterval" in timer
    assert "if (glossaryChainTimer) return;" in timer, \
        "a re-render mid-run must not stack a second poll"


def test_the_poll_doubles_as_the_watchdog_this_screen_never_had():
    """`startWatchdog` returns immediately unless the state is translating or
    previewing, which was a sound call for a one-minute realtime glossary and
    leaves a batched chain with no way back if the progress channel dies."""
    src = MAIN_TS.read_text(encoding="utf-8")
    assert "async function reconcileGlossaryJob" in src
    body = src.split("async function reconcileGlossaryJob", 1)[1] \
              .split("\n}\n", 1)[0]
    assert "get_job_status" in body
    assert "handleProgressEvent" in body, \
        "the terminal state must go through the one owner of what it means"
    # The latch, or a completion arriving twice loads the glossary twice.
    assert "glossaryChainReconciled" in src


def test_cancel_is_offered_only_while_there_is_something_left_to_stop():
    """A control that changes nothing must not be offered (D-201 rule 1). Once
    the row is ready_to_collect the remaining work is Libyx writing paid results
    to disk, and stopping that would throw them away."""
    src = MAIN_TS.read_text(encoding="utf-8")
    body = src.split("async function updateGlossaryChainBox", 1)[1] \
              .split("\n}\n", 1)[0]
    assert 'p.status === "submitted" || p.status === "polling"' in body
    assert "glossaryChainCancelBtn.hidden = !stoppable" in body


def test_the_cancel_dialog_says_what_survives():
    """The generic batch warning ("you will still be charged for work already
    completed") is true here word for word; what differs is what is KEPT, which
    is the slot polish and translate already differ in."""
    strings = json.loads(EN_JSON.read_text(encoding="utf-8"))
    hint = strings["glossaryChain.cancelHint"]
    assert "paid for" in hint and "stay on disk" in hint, \
        "the hint must say the finished steps are kept"
    src = MAIN_TS.read_text(encoding="utf-8")
    assert 'glossaryChainCancelBtn.addEventListener' in src
    handler = src.split("glossaryChainCancelBtn.addEventListener", 1)[1] \
                 .split("});", 1)[0]
    assert "cancel-batch-extra" in handler, \
        "the glossary-specific line must go in the dialog's extra slot"
    assert "cancelBatchDialog" in handler, \
        "cancelling a paid chain must not skip the confirmation"


def test_the_sidecar_cancels_the_chain_at_the_provider_too():
    """The chain's poller honours a cancel, but on a tick up to five minutes
    away — and the stage most likely to be running is the term pass, up to
    twelve requests. `ready_to_collect` is deliberately excluded: those results
    are already paid for and the collector is what puts them on disk."""
    src = (REPO / "cli" / "sidecar.py").read_text(encoding="utf-8")
    body = src.split("async def _handle_cancel", 1)[1] \
              .split("\nasync def ", 1)[0]
    assert "get_glossary_batch_state" in body
    assert "_POLLABLE_GLOSSARY_BATCH_STATUSES" in body, \
        "cancelling a ready_to_collect chain would discard paid results"
    assert "set_glossary_batch_state" in body
    assert body.index("get_glossary_batch_state") > body.index("get_batch_state"), \
        "the glossary arm must not replace the translate one"
