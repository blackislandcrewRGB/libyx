from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import aiosqlite


_JOB_HOT_COLS: frozenset[str] = frozenset({
    "status", "phase", "phase_label", "epub_id", "job_kind", "target_language",
    "model", "mode", "glossary_mode", "provider", "provider_batch_id",
    "submitted_at", "finished_at", "cancelled", "current_chapter", "total_chapters",
    "error", "output_path", "usage_by_model", "glossary_cost_usd", "cost_usd",
})

_BATCH_HOT_COLS: frozenset[str] = frozenset({
    "job_id", "status", "kind", "provider", "provider_batch_id",
    "next_check_at", "poll_step", "submitted_at", "completed_at",
    "failed_at", "finalized_at", "total_chapters", "output_path",
    "last_provider_status", "last_check_error", "seen_at",
})

# D-216: live-progress labels are localized in the frontend. The sidecar keeps
# emitting the English `phase_label` (it is the fallback the UI shows if a key is
# missing), and set_state auto-attaches the matching i18n key here so the ~25
# static call sites in jobs.py need no per-site edit. The frontend renders the
# key, falling back to `phase_label`. Parametric labels (a chapter name in the
# text) pass their own `phase_label_key` explicitly and are absent from this map
# — the frontend interpolates the chapter name it already receives. Keep this in
# sync with the phase.* keys in src/i18n/locales/en.json.
_PHASE_LABEL_KEYS: dict[str, str] = {
    "Reading book…": "phase.readingEpub",
    "Analyzing book style…": "phase.analyzingBookStyle",
    "Extracting names and terms…": "phase.extractingNamesTerms",
    "Analyzing voice and style…": "phase.analyzingVoiceStyle",
    # The batched chain's three middle stages. They had no key, so they reached
    # the UI as raw English and stayed English in all 42 languages — and they are
    # the labels a batched run shows for most of its visible wait, because only
    # the first and last stage were ever in this map.
    # `test_every_batch_stage_label_can_be_translated` enumerates
    # `_STAGE_LABELS` against this dict, which is how the gap was found.
    "Looking for entries the sample missed…": "phase.lookingForMissedEntries",
    "Reading the whole book for terminology…": "phase.readingWholeBookTerms",
    "Filling in the target forms…": "phase.fillingTargetForms",
    "Glossary ready": "phase.glossaryReady",
    "Glossary ready (cached)": "phase.glossaryReadyCached",
    "Glossary ready (fast-only)": "phase.glossaryReadyFastOnly",
    "Translating chapters…": "phase.translatingChapters",
    "Reviewing translation…": "phase.reviewingTranslation",
    "Translation complete — polishing…": "phase.translationCompletePolishing",
    "Checking the polished text…": "phase.checkingPolishedText",
    "Polishing chapters…": "phase.polishingChapters",
    "Building output…": "phase.buildingOutput",
    "Polish ready": "phase.polishReady",
    "Building preview EPUB…": "phase.buildingPreviewEpub",
    "Preview ready": "phase.previewReady",
    "Loading translated chapters…": "phase.loadingTranslatedChapters",
    # Part 10 / R1: eight labels the pipeline sets were absent here, and the gap
    # did not merely leave them English — a label with no key leaves the PREVIOUS
    # phase's key sitting in `extra`, and the frontend prefers the key over
    # everything. Four of the eight already had a phase.* string in en.json and
    # were simply never wired. `test_phase_label_keys_cover_every_label`
    # enumerates the literals in jobs.py/sidecar.py against this dict.
    "Applying translations…": "phase.applyingTranslations",
    "Applying polish…": "phase.applyingPolish",
    "Carrying over the earlier book's glossary…": "phase.carryingOverGlossary",
    "Downloading results…": "phase.downloadingResults",
    "Polishing…": "phase.polishing",
    "Polish preview ready": "phase.polishPreviewReady",
    "Polish skipped — no glossary": "phase.polishSkippedNoGlossary",
    "Preparing the glossary…": "phase.rankingGlossary",
}

# Statuses the poll loop still asks the provider about.
#
# `cancelling` is here because a cancel is not instant AT THE PROVIDER, and the
# results of every request that finished before it are published only when the
# batch reaches a terminal state. Dropping the row the moment the user pressed
# Cancel — which is what happened before — meant Libyx stopped watching exactly
# when it needed to keep watching: a 30-request batch at 29 completed had its
# paid work published minutes later, to nobody. The row is polled until the
# provider settles and then becomes `cancelled`, which IS terminal.
_ACTIVE_BATCH_STATUSES = ("submitted", "polling", "ready_to_finalize", "cancelling")

# The glossary chain's batches live in their OWN table, not in batch_state, and
# that is a deliberate architectural choice rather than a filing convenience.
# Four shipped readers treat any batch_state row as a translate-or-polish batch:
#
#   • db.rs `is_glossary_only` decides "this book only ever built a glossary" on
#     the book having NO batch row. A glossary batch filed here would erase
#     status="glossary" — and with it the Library's "Continue translation →",
#     which is the entire point of building a glossary ahead of time.
#   • db.rs `get_finalized_batches` selects every finalized row with no kind
#     filter, so a finished glossary would pop the "your book is ready" banner.
#   • db.rs `get_active_batch` takes the newest non-terminal row, kind-agnostic.
#   • batch_state's PRIMARY KEY is epub_id — one row per book — while the
#     glossary chain needs to walk several submissions for the same book.
#
# Keeping the table separate leaves all four untouched and correct: while the
# chain runs the job row says status='running', so the Library card reads
# "in progress"; when it finishes the job row says complete + job_kind='glossary'
# with still no batch_state row, which is exactly the shape is_glossary_only
# already looks for.
#
# The cost is a second poll loop and a second startup path. That is cheaper than
# teaching four call sites in shipped code about a fifth kind of row — and much
# cheaper than the failure mode of getting one of them wrong.
_GLOSSARY_BATCH_STATE_DDL = """
CREATE TABLE IF NOT EXISTS glossary_batch_state (
    epub_id              TEXT PRIMARY KEY,
    job_id               TEXT,
    status               TEXT,
    stage                TEXT,
    stage_index          INTEGER,
    stage_total          INTEGER,
    provider             TEXT,
    model                TEXT,
    provider_batch_id    TEXT,
    request_count        INTEGER,
    next_check_at        REAL,
    poll_step            INTEGER,
    submitted_at         REAL,
    completed_at         REAL,
    failed_at            REAL,
    collected_at         REAL,
    last_provider_status TEXT,
    last_check_error     TEXT,
    extra                TEXT NOT NULL DEFAULT '{}',
    updated_at           REAL NOT NULL
)
"""

# `stage`/`stage_index`/`stage_total` are what makes one row serve a chain: the
# glossary is not one call but a sequence (Pass 1a → candidates → term slices →
# top-ups → Pass 1b), and the row is rewritten in place as each submission
# gives way to the next. `model` rides along because the stages do not share
# one: extraction and voice default to different models, on providers that may
# differ too, and the key to poll with follows the model.
_GLOSSARY_BATCH_HOT_COLS: frozenset[str] = frozenset({
    "job_id", "status", "stage", "stage_index", "stage_total", "provider",
    "model", "provider_batch_id", "request_count", "next_check_at",
    "poll_step", "submitted_at", "completed_at", "failed_at", "collected_at",
    "last_provider_status", "last_check_error",
})

# Rows the glossary poller must keep an eye on. `ready_to_collect` is the
# analogue of translate's `ready_to_finalize`: the provider is done and the
# results are sitting there, paid for, waiting to be pulled. It stays in this
# set so a restart finds it — the poller itself skips it, because at that point
# there is nothing left to ask the provider.
_ACTIVE_GLOSSARY_BATCH_STATUSES = ("submitted", "polling", "ready_to_collect")

# The subset the poller actually sends a provider request for.
_POLLABLE_GLOSSARY_BATCH_STATUSES = ("submitted", "polling")

# Recovery grace window for start()-time orphan reconciliation.
#
# A new JobRunner.start() flips any leftover status='running' rows to
# 'interrupted' on the assumption they belong to a previous crashed instance.
# That assumption breaks when a second JobRunner opens the same DB while a
# live one is still updating rows (e.g. a developer CLI launched alongside the
# UI sidecar). To avoid invalidating a peer's active job, only reconcile rows
# whose updated_at is older than this grace window — a live JobRunner refreshes
# updated_at on every set_state call (per-chapter during translation), so a
# row younger than the grace window is presumed alive.
#
# Trade-off: after a hard sidecar kill+restart inside the grace window, the
# previous instance's running rows linger as 'running' until the grace expires.
# Acceptable — UI can surface "stalled" status independently if needed.
_STALE_RECOVERY_GRACE_SEC = 120.0

_JOB_STATE_DDL = """
CREATE TABLE IF NOT EXISTS job_state (
    job_id            TEXT PRIMARY KEY,
    status            TEXT,
    phase             TEXT,
    phase_label       TEXT,
    epub_id           TEXT,
    job_kind          TEXT,
    target_language   TEXT,
    model             TEXT,
    mode              TEXT,
    glossary_mode     TEXT,
    provider          TEXT,
    provider_batch_id TEXT,
    submitted_at      REAL,
    finished_at       REAL,
    cancelled         INTEGER NOT NULL DEFAULT 0,
    current_chapter   INTEGER,
    total_chapters    INTEGER,
    error             TEXT,
    output_path       TEXT,
    usage_by_model    TEXT,
    glossary_cost_usd REAL,
    cost_usd          REAL,
    extra             TEXT NOT NULL DEFAULT '{}',
    updated_at        REAL NOT NULL
)
"""

_BATCH_STATE_DDL = """
CREATE TABLE IF NOT EXISTS batch_state (
    epub_id              TEXT PRIMARY KEY,
    job_id               TEXT,
    status               TEXT,
    kind                 TEXT,
    provider             TEXT,
    provider_batch_id    TEXT,
    next_check_at        REAL,
    poll_step            INTEGER,
    submitted_at         REAL,
    completed_at         REAL,
    failed_at            REAL,
    finalized_at         REAL,
    total_chapters       INTEGER,
    output_path          TEXT,
    seen_at              REAL,
    last_provider_status TEXT,
    last_check_error     TEXT,
    extra                TEXT NOT NULL DEFAULT '{}',
    updated_at           REAL NOT NULL
)
"""


# Lone UTF-16 surrogates: valid in a Windows filename, valid in a Python str,
# and rejected by the strict UTF-8 codec that sqlite3 binds TEXT parameters
# through.
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _utf8_safe(s: str) -> str:
    """Make a str bindable as a SQLite TEXT parameter.

    Hot-column values are bound raw, unlike the `extra` blob — that one goes
    through `json.dumps`, whose default `ensure_ascii=True` escapes a surrogate
    to six harmless ASCII characters. So only the hot path can fail, and it
    failed for real: a book whose filename carried `\\udc81` crashed batch
    submit inside `set_batch_state` with UnicodeEncodeError, taking the job
    with it.

    `safe_filename` now strips these at the source for paths, but `error` and
    `last_check_error` are hot columns too and never pass through it — an
    exception string can carry anything. Hence a backstop here, and hence
    substitution rather than deletion: in a diagnostic string, evidence that a
    character was there beats its silent disappearance.
    """
    return _SURROGATE_RE.sub("�", s)


def normalise_output_path(path: "str | os.PathLike[str]") -> str:
    """Canonical spelling of a destination file, for comparing two of them.

    Two jobs aiming at one file have to compare equal even when the strings
    do not: Rust hands back Windows extended-length paths (`\\\\?\\C:\\...`,
    `std::fs::canonicalize` in `validate_output_path`) while a path stored by
    an older build has no prefix, a save dialog can return `.`/`..` segments,
    and both shipped platforms are case-insensitive.

    Deliberately a STRING normalisation. `os.path.realpath` would touch the
    filesystem, and at claim time the destination is a file that does not exist
    yet — which is the whole reason the collision is invisible (D-703).

    Known limit: `os.path.normcase` is identity on POSIX, so two spellings that
    differ only in case are treated as different destinations on macOS even
    though its default filesystem would treat them as one file. Folding case
    unconditionally would be wrong on Linux, where they ARE two files.
    """
    raw = str(path)
    if raw.startswith("\\\\?\\UNC\\"):
        raw = "\\\\" + raw[len("\\\\?\\UNC\\"):]
    elif raw.startswith("\\\\?\\"):
        raw = raw[len("\\\\?\\"):]
    return os.path.normcase(os.path.normpath(raw))


def _encode(v: Any) -> Any:
    if isinstance(v, (dict, list)):
        return json.dumps(v)
    if isinstance(v, str):
        return _utf8_safe(v)
    return v


def _maybe_decode(v: Any) -> Any:
    """Revive a column `_encode` stored as JSON. The exact inverse of it.

    The leading-character gate is the whole point, not an optimisation.
    `_encode` JSON-encodes ONLY dict and list; every other value is bound raw,
    so SQLite gives numbers, booleans and NULL back as native types that never
    reach the `isinstance(v, str)` branch. A bare `json.loads` on every string
    was therefore wider than the encoder that fed it, and it ate any string
    that happened to be valid JSON on its own.

    That is not hypothetical: `epub_id` is `uuid.uuid4().hex[:12]`
    (storage.py), so **0.64 % of books — about one in 156 — draw an id that
    parses as a number**. `183671072730` came back as an int and
    `book_paths(int)` died on `WORK_DIR / epub_id`, killing a user's glossary
    chain mid-flight (the id shape `\\d+e\\d+` is the other half of that 0.64 %
    and decodes to a float, usually `inf`). Both shapes now stay strings,
    because a bare scalar is something the encoder cannot have written.
    """
    if not isinstance(v, str):
        return v
    if not v.startswith(("{", "[")):
        return v
    try:
        return json.loads(v)
    except (json.JSONDecodeError, ValueError):
        return v


class JobRunner:
    """SQLite-backed async job state store replacing arq+Redis (D-006)."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None
        # Wall-clock at start(). A job_state row whose updated_at predates this
        # can only belong to a previous (crashed) process — never a live
        # in-process job — so it is safe to reconcile lazily (F9). Set in start().
        self._boot_time: float = 0.0
        # Guards the read-modify-write on every `extra` blob (job_state,
        # batch_state, glossary_batch_state). Those three are SELECT → mutate →
        # UPDATE with an `await` in the middle, so two concurrent writers can
        # both read the pre-state and the second UPDATE silently drops the
        # first's keys. Everything outside `extra` is a single UPDATE and needs
        # no lock.
        #
        # NOT hypothetical: the critic phase already writes from inside its own
        # `asyncio.gather` (`_report_one` in jobs.py, `critic_done` +
        # six counters — all non-hot, so all in `extra`), which is why the live
        # "reviewed" count could stall or go backwards. Chapter-level
        # parallelism would put `failed_indices` and the other five per-chapter
        # index lists on the same path, where a dropped write is a missing red
        # tile and a missing end-of-run warning instead of a stuttering counter.
        #
        # One lock for all three tables rather than one per table: they share a
        # single aiosqlite connection, so the writes serialize there anyway, and
        # the held time is one SELECT plus one UPDATE.
        self._extra_lock = asyncio.Lock()
        # Called once, with the job_id, the first time a job's status becomes
        # "failed". Set by the sidecar to app.jobs.write_failure_receipt.
        #
        # A callback rather than a direct call because the dependency only runs
        # one way: this module knows nothing about books, paths or pricing, and
        # importing app.jobs here would be a cycle. And a hook rather than a
        # call at each raising site because there are 74 of those — every
        # provider path, every finalize, every guard — and the one that gets
        # forgotten when a 75th is added is the one nobody notices is missing.
        self.on_job_failed: Any | None = None
        # job_ids already announced, so a second `status="failed"` write for the
        # same job (several paths write it twice — an inner handler and the
        # outer `except`, or a state write followed by a batch-state write)
        # does not re-run the hook.
        self._failed_announced: set[str] = set()

    async def start(self) -> None:
        """Open connection, apply PRAGMAs, create tables (idempotent)."""
        if self._conn is not None:
            return
        self._conn = await aiosqlite.connect(self._db_path)
        # Do NOT use WAL mode: Rust opens read-only connections every 500 ms to
        # poll job_state.  On Windows, WAL-mode read-only connections require
        # the -shm WAL-index file to be accessible, which can fail silently
        # (SQLITE_CANTOPEN / SQLITE_READONLY) when the Python sidecar holds the
        # file.  DELETE journal mode flushes each commit straight to the main DB
        # file, which is always visible to subsequent read-only opens regardless
        # of platform.  The brief write lock (< 10 ms) is fine for our pattern
        # of one writer + occasional Rust readers on 500 ms intervals.
        await self._conn.execute("PRAGMA journal_mode=DELETE")
        await self._conn.execute("PRAGMA busy_timeout=5000")

        # Remove stale WAL artefacts left by a previous WAL-mode session or
        # hard kill.  PRAGMA journal_mode=DELETE above checkpointed all
        # outstanding WAL frames into the main file before returning, so both
        # files are now redundant and safe to delete.
        #
        # Why this matters on Windows: SQLite's bundled (rusqlite) or system
        # library opens a read-only connection, sees a .wal file alongside the
        # DB, and attempts WAL recovery — which requires write access to the
        # .shm WAL-index.  A read-only opener cannot obtain that write access,
        # so the open silently fails (SQLITE_READONLY / SQLITE_CANTOPEN).
        # The Rust subscribe_progress loop catches the error and retries next
        # tick, meaning no progress events ever reach the frontend.
        #
        # Once the files are gone, every new read-only connection sees a plain
        # single-file DELETE-mode DB and opens without issue.
        _log = logging.getLogger("app.job_runner")
        if self._db_path != ":memory:":
            for _suffix in ("-wal", "-shm"):
                _artefact = self._db_path + _suffix
                if os.path.exists(_artefact):
                    try:
                        os.unlink(_artefact)
                        _log.info("start: removed stale WAL artefact %s", _artefact)
                    except OSError as _exc:
                        _log.warning(
                            "start: could not remove stale WAL artefact %s: %s",
                            _artefact, _exc,
                        )

        await self._conn.execute(_JOB_STATE_DDL)
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_job_state_status ON job_state(status)"
        )
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_job_state_epub_id ON job_state(epub_id)"
        )
        await self._conn.execute(_BATCH_STATE_DDL)
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_batch_state_status ON batch_state(status)"
        )
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS"
            " idx_batch_state_next_check ON batch_state(next_check_at)"
        )
        await self._conn.execute(_GLOSSARY_BATCH_STATE_DDL)
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS"
            " idx_glossary_batch_state_status ON glossary_batch_state(status)"
        )
        await self._conn.execute(
            "CREATE INDEX IF NOT EXISTS"
            " idx_glossary_batch_state_next_check"
            " ON glossary_batch_state(next_check_at)"
        )
        await self._conn.commit()

        # Migration: rename cost_eur → cost_usd and glossary_cost_eur →
        # glossary_cost_usd in existing databases.  RENAME COLUMN requires
        # SQLite 3.25+ (2018).  If the old column doesn't exist (fresh install
        # with new DDL), the rename fails and we fall through to ADD COLUMN,
        # which also fails if the column was already renamed — both are no-ops.
        try:
            await self._conn.execute(
                "ALTER TABLE job_state RENAME COLUMN cost_eur TO cost_usd"
            )
            await self._conn.commit()
        except aiosqlite.OperationalError:
            pass  # already renamed, or column never existed

        try:
            await self._conn.execute(
                "ALTER TABLE job_state ADD COLUMN cost_usd REAL"
            )
            await self._conn.commit()
        except aiosqlite.OperationalError:
            pass  # column already exists

        try:
            await self._conn.execute(
                "ALTER TABLE job_state RENAME COLUMN glossary_cost_eur TO glossary_cost_usd"
            )
            await self._conn.commit()
        except aiosqlite.OperationalError:
            pass  # already renamed, or column never existed

        try:
            await self._conn.execute(
                "ALTER TABLE job_state ADD COLUMN glossary_cost_usd REAL"
            )
            await self._conn.commit()
        except aiosqlite.OperationalError:
            pass  # column already exists

        try:
            await self._conn.execute(
                "ALTER TABLE batch_state ADD COLUMN seen_at REAL"
            )
            await self._conn.execute(
                "UPDATE batch_state SET seen_at = ? WHERE status = 'finalized'",
                (time.time(),),
            )
            await self._conn.commit()
        except aiosqlite.OperationalError:
            pass  # column already exists — no-op

        # Reconcile orphan rows left by a hard kill (SIGKILL / OOM / OS crash).
        # stop() does the same UPDATE on graceful shutdown, but hard kills skip
        # it, leaving status='running' rows that the frontend would show as
        # permanently in-flight. 'interrupted' is a recognized terminal status
        # on the Rust side (lib.rs:161).
        #
        # Only reconcile rows that haven't been touched within the grace window
        # — a peer JobRunner against the same DB (e.g. a developer CLI launched
        # alongside the UI sidecar) refreshes updated_at on every set_state, so
        # a fresh row indicates a live owner that this start() must not stomp.
        now = time.time()
        self._boot_time = now
        await self._conn.execute(
            "UPDATE job_state SET status = 'interrupted', updated_at = ?"
            " WHERE status = 'running' AND updated_at < ?",
            (now, now - _STALE_RECOVERY_GRACE_SEC),
        )
        # Re-promote any batch jobs that were just marked interrupted but whose
        # batch is still active at the provider (submitted/polling/ready_to_finalize).
        # stop() and the recovery sweep above both flip running→interrupted without
        # checking batch_state, so batch jobs get incorrectly marked as interrupted
        # on every restart. Repair them here before the UI gets a chance to read
        # job_state (D-110).
        await self._conn.execute(
            """UPDATE job_state
               SET status = 'running', phase = 'batch_polling', updated_at = ?
               WHERE status = 'interrupted'
                 AND provider_batch_id IS NOT NULL
                 AND job_id IN (
                     SELECT job_id FROM batch_state
                     WHERE status IN ('submitted', 'polling', 'ready_to_finalize')
                       AND job_id IS NOT NULL
                 )""",
            (now,),
        )
        # The same repair for a glossary chain, and it needs its own statement
        # rather than a UNION arm on the query above: that one hard-codes
        # phase='batch_polling', which is the translate progress screen's phase.
        # A glossary chain resuming into it would drive the wrong UI.
        #
        # D-110 is the reason both exist at all — running→interrupted is applied
        # on every restart without consulting either batch table, so a job whose
        # work is sitting at the provider reads as abandoned. Missing this arm
        # would have made every glossary batch look interrupted after a restart,
        # which is precisely the state the feature exists to survive.
        await self._conn.execute(
            """UPDATE job_state
               SET status = 'running', phase = 'glossary_batch_polling',
                   updated_at = ?
               WHERE status = 'interrupted'
                 AND job_id IN (
                     SELECT job_id FROM glossary_batch_state
                     WHERE status IN ('submitted', 'polling', 'ready_to_collect')
                       AND job_id IS NOT NULL
                 )""",
            (now,),
        )
        await self._conn.commit()

    async def stop(self) -> None:
        """Mark running jobs as interrupted, close connection."""
        if self._conn is None:
            return
        try:
            await self._conn.execute(
                "UPDATE job_state SET status = 'interrupted', updated_at = ?"
                " WHERE status = 'running'",
                (time.time(),),
            )
            await self._conn.commit()
        finally:
            await self._conn.close()
            self._conn = None

    async def set_state(self, job_id: str, **fields: Any) -> None:
        """Upsert job state: hot columns directly, long-tail via RMW."""
        assert self._conn is not None, "call start() first"
        # D-216: attach the i18n key for a static live-progress label so the
        # frontend can localize it. Parametric labels set `phase_label_key`
        # themselves; don't override those.
        _pl = fields.get("phase_label")
        if _pl and "phase_label_key" not in fields and _pl in _PHASE_LABEL_KEYS:
            fields["phase_label_key"] = _PHASE_LABEL_KEYS[_pl]
        # Part 10 / R1: a phase that brings no label of its own must not inherit
        # the previous phase's. `phase_label` is a hot column and `phase_label_key`
        # lives in the read-modify-write `extra` blob, so BOTH survive a phase
        # change — and the frontend's resolvePhaseLabel prefers the key over the
        # newer English label AND over its own PHASE_LABELS entry for the current
        # phase. Measured over the user's library: 14 of 187 stored rows carry a
        # stale key, 11 of them finished batch translations whose screen still
        # read "Reading book…". Cleared only when the phase actually CHANGES —
        # the translate loop re-sets `phase="translating"` once per chapter
        # without a label and must keep the one it was given.
        if "phase" in fields and "phase_label" not in fields:
            _cur = await self._conn.execute(
                "SELECT phase FROM job_state WHERE job_id = ?", (job_id,)
            )
            _row = await _cur.fetchone()
            if _row is not None and _row[0] != fields["phase"]:
                fields["phase_label"] = None
                fields["phase_label_key"] = None
                fields["phase_label_params"] = None
        hot = {k: _encode(v) for k, v in fields.items() if k in _JOB_HOT_COLS}
        extra_new = {k: v for k, v in fields.items() if k not in _JOB_HOT_COLS}
        now = time.time()

        await self._conn.execute(
            "INSERT OR IGNORE INTO job_state (job_id, updated_at) VALUES (?, ?)",
            (job_id, now),
        )
        if hot:
            set_clause = ", ".join(f"{k} = ?" for k in hot)
            await self._conn.execute(
                f"UPDATE job_state SET {set_clause}, updated_at = ? WHERE job_id = ?",
                [*hot.values(), now, job_id],
            )
        else:
            await self._conn.execute(
                "UPDATE job_state SET updated_at = ? WHERE job_id = ?",
                (now, job_id),
            )

        if extra_new:
            async with self._extra_lock:  # see _extra_lock in __init__
                cur = await self._conn.execute(
                    "SELECT extra FROM job_state WHERE job_id = ?", (job_id,)
                )
                row = await cur.fetchone()
                extra = json.loads(row[0]) if (row and row[0]) else {}
                extra.update(extra_new)
                await self._conn.execute(
                    "UPDATE job_state SET extra = ?, updated_at = ? WHERE job_id = ?",
                    (json.dumps(extra), now, job_id),
                )

        await self._conn.commit()

        # AFTER the commit, so the hook reads the state it is describing —
        # including the `error` this very call just wrote. Running it before
        # would hand the receipt the previous status and a missing error.
        if fields.get("status") == "failed" and self.on_job_failed is not None:
            if job_id not in self._failed_announced:
                self._failed_announced.add(job_id)
                try:
                    await self.on_job_failed(job_id)
                except Exception:
                    # A job is already dying here. Bookkeeping must not be the
                    # thing that replaces its error with a different one.
                    logging.getLogger("app.job_runner").exception(
                        "on_job_failed hook raised for %s", job_id)

    async def get_state(self, job_id: str) -> dict:
        """Return flattened job state dict; {} if not found."""
        assert self._conn is not None, "call start() first"
        cur = await self._conn.execute(
            "SELECT * FROM job_state WHERE job_id = ?", (job_id,)
        )
        row = await cur.fetchone()
        if row is None:
            return {}
        cols = [d[0] for d in cur.description]
        result: dict[str, Any] = {}
        for col, val in zip(cols, row):
            if col == "extra":
                result.update(json.loads(val) if val else {})
            else:
                result[col] = _maybe_decode(val)
        return result

    async def is_cancelled(self, job_id: str) -> bool:
        """Return True if the job has been cancelled."""
        assert self._conn is not None, "call start() first"
        cur = await self._conn.execute(
            "SELECT cancelled FROM job_state WHERE job_id = ?", (job_id,)
        )
        row = await cur.fetchone()
        return bool(row[0]) if row is not None else False

    async def cancel(self, job_id: str) -> None:
        """Set cancelled=1 for job_id. Safe to call before the job's first
        set_state — creates the row if it doesn't exist yet, so a cancel
        request issued immediately after submit is never silently lost."""
        assert self._conn is not None, "call start() first"
        now = time.time()
        await self._conn.execute(
            "INSERT INTO job_state (job_id, cancelled, updated_at) VALUES (?, 1, ?)"
            " ON CONFLICT(job_id) DO UPDATE SET cancelled = 1, updated_at = ?",
            (job_id, now, now),
        )
        await self._conn.commit()

    async def get_epub_id_for_job(self, job_id: str) -> str | None:
        """Return the epub_id for a given job_id, or None if not found."""
        assert self._conn is not None, "call start() first"
        cur = await self._conn.execute(
            "SELECT epub_id FROM job_state WHERE job_id = ?", (job_id,)
        )
        row = await cur.fetchone()
        return row[0] if row else None

    async def get_running_job_for_epub(self, epub_id: str) -> str | None:
        """Return the job_id of any currently-running job for epub_id, or None.

        Used by preview_chapter_job to enforce the concurrency block policy
        (D-056 section F): at most one active job per epub_id at a time.
        Matches status='running' only — pending/interrupted/cancelled rows
        do not block a new job.

        F9: the startup sweep only reconciles running rows older than the grace
        window, so a sidecar crash + relaunch within the grace leaves a phantom
        'running' row that would wedge this book for the whole session (every new
        job refused). Reconcile lazily here: a running row last touched before
        THIS process booted cannot belong to a live in-process job, so flip it to
        'interrupted' and let the new job through — UNLESS an active provider
        batch still backs it (the book genuinely stays busy until finalize).

        **"An active provider batch" means either table.** This asked only
        `batch_state` for one release, so a live GLOSSARY chain read as no
        backing at all and the book was freed under it — measured, not feared:
        killed mid-chain and relaunched inside the grace, this returned None for
        a glossary-backed job and the job_id for an identical translate-backed
        one. The cost is not a state discrepancy. This is the guard that stops a
        second job on one book (`_refuse_if_busy`, cli/sidecar.py), and
        `glossary_batch_state` is keyed by epub_id — ONE row per book — so the
        second chain overwrites the first's `provider_batch_id` and the paid,
        in-flight batch at the provider becomes unreachable. The user pays twice
        and can collect neither.

        `start()` had both arms from the beginning (see the two re-promotion
        statements there); only this lazy path was left behind — and the two
        paths are complementary, never redundant: `start()` handles the row that
        was stale ENOUGH to be swept, this one the row that was not.
        """
        assert self._conn is not None, "call start() first"
        cur = await self._conn.execute(
            "SELECT job_id, updated_at FROM job_state"
            " WHERE epub_id = ? AND status = 'running'",
            (epub_id,),
        )
        row = await cur.fetchone()
        if not row:
            return None
        job_id, updated_at = row[0], row[1]
        if not await self._running_row_is_live(job_id, updated_at, ctx=f"epub_id={epub_id}"):
            return None
        return job_id

    async def _running_row_is_live(
        self, job_id: str, updated_at: "float | None", *, ctx: str,
    ) -> bool:
        """Is this status='running' row a job that is actually still running?

        Extracted from get_running_job_for_epub so the output-path claim
        (get_running_job_for_output_path) asks the question the same way rather
        than growing a second, drifting copy of it — the two guards refuse for
        different reasons but must agree on what "running" means.

        Returns False (after flipping the row to 'interrupted') for a phantom:
        a running row last touched before THIS process booted, with no live
        provider batch behind it in either table. See the caller's docstring
        (F9) for why the grace window leaves those behind.
        """
        assert self._conn is not None, "call start() first"
        if updated_at is None or updated_at >= self._boot_time:
            return True
        batch_cur = await self._conn.execute(
            "SELECT 1 FROM batch_state WHERE job_id = ?"
            " AND status IN ('submitted', 'polling', 'ready_to_finalize')",
            (job_id,),
        )
        backed = await batch_cur.fetchone() is not None
        if not backed:
            # Separate statement rather than a UNION arm, for the reason
            # start() gives at its own second arm: the two tables have
            # different status vocabularies, and spelling them out is what
            # keeps a reader from assuming one set covers both.
            gloss_cur = await self._conn.execute(
                "SELECT 1 FROM glossary_batch_state WHERE job_id = ?"
                " AND status IN ('submitted', 'polling', 'ready_to_collect')",
                (job_id,),
            )
            backed = await gloss_cur.fetchone() is not None
        if backed:
            return True
        await self._conn.execute(
            "UPDATE job_state SET status = 'interrupted', updated_at = ?"
            " WHERE job_id = ? AND status = 'running'",
            (time.time(), job_id),
        )
        await self._conn.commit()
        logging.getLogger("app.job_runner").info(
            "reconciled phantom running job %s (%s, updated_at predates boot) "
            "— slot freed", job_id, ctx,
        )
        return False

    async def get_running_job_for_output_path(
        self, output_path: "str | os.PathLike[str]", *,
        exclude_job_id: str | None = None,
    ) -> str | None:
        """Return the job_id of a live job already writing to `output_path`.

        The one-job-per-book guard (get_running_job_for_epub) does not cover
        this: two DIFFERENT books are each allowed to run, and nothing stopped
        them being aimed at the same destination file, where the second finish
        silently overwrote the first (D-703, Ron's report). The destination is
        the only value in the whole chain that is not derived from the book.

        The claim lives in `extra.output_path_claim`, written by the start
        handlers, rather than in the `output_path` column: that column is a hot
        one several readers treat as "the finished file" — db.rs builds the
        Library card's reveal from it — and a running job has no finished file.

        Running rows are few (the app caps concurrent runs), so normalising in
        Python beats storing a second, pre-normalised column that could drift
        out of step with the path actually written.
        """
        assert self._conn is not None, "call start() first"
        target = normalise_output_path(output_path)
        cur = await self._conn.execute(
            "SELECT job_id, updated_at, extra FROM job_state WHERE status = 'running'"
        )
        rows = await cur.fetchall()
        for job_id, updated_at, extra_raw in rows:
            if exclude_job_id is not None and job_id == exclude_job_id:
                continue
            try:
                claim = (json.loads(extra_raw) if extra_raw else {}).get(
                    "output_path_claim")
            except (TypeError, ValueError):
                continue
            if not claim or normalise_output_path(claim) != target:
                continue
            if await self._running_row_is_live(
                    job_id, updated_at, ctx=f"output_path={claim}"):
                return job_id
        return None

    async def set_batch_state(self, epub_id: str, **fields: Any) -> None:
        """Upsert batch state: hot columns directly, long-tail via RMW."""
        assert self._conn is not None, "call start() first"
        hot = {k: _encode(v) for k, v in fields.items() if k in _BATCH_HOT_COLS}
        extra_new = {k: v for k, v in fields.items() if k not in _BATCH_HOT_COLS}
        now = time.time()

        await self._conn.execute(
            "INSERT OR IGNORE INTO batch_state (epub_id, updated_at) VALUES (?, ?)",
            (epub_id, now),
        )
        if hot:
            set_clause = ", ".join(f"{k} = ?" for k in hot)
            await self._conn.execute(
                f"UPDATE batch_state SET {set_clause}, updated_at = ? WHERE epub_id = ?",
                [*hot.values(), now, epub_id],
            )
        else:
            await self._conn.execute(
                "UPDATE batch_state SET updated_at = ? WHERE epub_id = ?",
                (now, epub_id),
            )

        if extra_new:
            async with self._extra_lock:  # see _extra_lock in __init__
                cur = await self._conn.execute(
                    "SELECT extra FROM batch_state WHERE epub_id = ?", (epub_id,)
                )
                row = await cur.fetchone()
                extra = json.loads(row[0]) if (row and row[0]) else {}
                extra.update(extra_new)
                await self._conn.execute(
                    "UPDATE batch_state SET extra = ?, updated_at = ? WHERE epub_id = ?",
                    (json.dumps(extra), now, epub_id),
                )

        await self._conn.commit()

    async def get_batch_state(self, epub_id: str) -> dict:
        """Return flattened batch state dict; {} if not found."""
        assert self._conn is not None, "call start() first"
        cur = await self._conn.execute(
            "SELECT * FROM batch_state WHERE epub_id = ?", (epub_id,)
        )
        row = await cur.fetchone()
        if row is None:
            return {}
        cols = [d[0] for d in cur.description]
        result: dict[str, Any] = {}
        for col, val in zip(cols, row):
            if col == "extra":
                result.update(json.loads(val) if val else {})
            else:
                result[col] = _maybe_decode(val)
        return result

    async def scan_active_batches(self) -> list[dict]:
        """Return batches with status in (submitted, polling, ready_to_finalize)."""
        assert self._conn is not None, "call start() first"
        placeholders = ", ".join("?" * len(_ACTIVE_BATCH_STATUSES))
        cur = await self._conn.execute(
            f"SELECT * FROM batch_state WHERE status IN ({placeholders})",
            _ACTIVE_BATCH_STATUSES,
        )
        rows = await cur.fetchall()
        cols = [d[0] for d in cur.description]
        result = []
        for row in rows:
            item: dict[str, Any] = {}
            for col, val in zip(cols, row):
                if col == "extra":
                    item.update(json.loads(val) if val else {})
                else:
                    item[col] = _maybe_decode(val)
            result.append(item)
        return result

    # ── Glossary-chain batches (own table; see _GLOSSARY_BATCH_STATE_DDL) ──
    #
    # Deliberately three small methods rather than parameterising the batch_state
    # ones on a table name. The two tables have different columns, different
    # status vocabularies and different lifecycles, and a shared implementation
    # taking `table=` would read as "these are the same thing" — which is the
    # belief that would put a glossary row in batch_state and break the Library.

    async def set_glossary_batch_state(self, epub_id: str, **fields: Any) -> None:
        """Upsert glossary-chain batch state: hot columns directly, rest via RMW."""
        assert self._conn is not None, "call start() first"
        hot = {k: _encode(v) for k, v in fields.items()
               if k in _GLOSSARY_BATCH_HOT_COLS}
        extra_new = {k: v for k, v in fields.items()
                     if k not in _GLOSSARY_BATCH_HOT_COLS}
        now = time.time()

        await self._conn.execute(
            "INSERT OR IGNORE INTO glossary_batch_state (epub_id, updated_at)"
            " VALUES (?, ?)",
            (epub_id, now),
        )
        if hot:
            set_clause = ", ".join(f"{k} = ?" for k in hot)
            await self._conn.execute(
                f"UPDATE glossary_batch_state SET {set_clause}, updated_at = ?"
                " WHERE epub_id = ?",
                [*hot.values(), now, epub_id],
            )
        else:
            await self._conn.execute(
                "UPDATE glossary_batch_state SET updated_at = ? WHERE epub_id = ?",
                (now, epub_id),
            )

        if extra_new:
            async with self._extra_lock:  # see _extra_lock in __init__
                cur = await self._conn.execute(
                    "SELECT extra FROM glossary_batch_state WHERE epub_id = ?",
                    (epub_id,),
                )
                row = await cur.fetchone()
                extra = json.loads(row[0]) if (row and row[0]) else {}
                extra.update(extra_new)
                await self._conn.execute(
                    "UPDATE glossary_batch_state SET extra = ?, updated_at = ?"
                    " WHERE epub_id = ?",
                    (json.dumps(extra), now, epub_id),
                )

        await self._conn.commit()

    async def get_glossary_batch_state(self, epub_id: str) -> dict:
        """Return flattened glossary-batch state dict; {} if not found."""
        assert self._conn is not None, "call start() first"
        cur = await self._conn.execute(
            "SELECT * FROM glossary_batch_state WHERE epub_id = ?", (epub_id,)
        )
        row = await cur.fetchone()
        if row is None:
            return {}
        cols = [d[0] for d in cur.description]
        result: dict[str, Any] = {}
        for col, val in zip(cols, row):
            if col == "extra":
                result.update(json.loads(val) if val else {})
            else:
                result[col] = _maybe_decode(val)
        return result

    async def scan_active_glossary_batches(self) -> list[dict]:
        """Rows in (submitted, polling, ready_to_collect).

        `ready_to_collect` is in here on purpose although the poller skips it:
        it is how a restart finds a chain whose provider finished while the app
        was closed. Results at the provider are already paid for, so a row that
        cannot be found again is money thrown away.
        """
        assert self._conn is not None, "call start() first"
        placeholders = ", ".join("?" * len(_ACTIVE_GLOSSARY_BATCH_STATUSES))
        cur = await self._conn.execute(
            f"SELECT * FROM glossary_batch_state WHERE status IN ({placeholders})",
            _ACTIVE_GLOSSARY_BATCH_STATUSES,
        )
        rows = await cur.fetchall()
        cols = [d[0] for d in cur.description]
        result = []
        for row in rows:
            item: dict[str, Any] = {}
            for col, val in zip(cols, row):
                if col == "extra":
                    item.update(json.loads(val) if val else {})
                else:
                    item[col] = _maybe_decode(val)
            result.append(item)
        return result

    async def clear_glossary_batch_state(self, epub_id: str) -> None:
        """Drop a book's glossary-chain row.

        Deleted rather than moved to a terminal status: nothing outside the
        chain reads this table, and a book that has finished its glossary should
        be able to build another one later (a re-run, a second target language)
        without inheriting a stale provider_batch_id and stage counter.
        """
        assert self._conn is not None, "call start() first"
        await self._conn.execute(
            "DELETE FROM glossary_batch_state WHERE epub_id = ?", (epub_id,)
        )
        await self._conn.commit()

    async def poll_batch_jobs(self) -> dict:
        """Delegate to app.jobs.poll_batch_jobs (the canonical implementation)."""
        from app.jobs import poll_batch_jobs  # lazy import — avoids circular at module load
        return await poll_batch_jobs(self)

    async def poll_glossary_batches(self) -> dict:
        """Delegate to app.glossary_batch.poll_glossary_batches."""
        from app.glossary_batch import poll_glossary_batches
        return await poll_glossary_batches(self)

    async def _next_wake_delay(self) -> float:
        """Seconds until the earliest active batch needs a provider check.

        Returns a value in [5.0, 300.0].  When no active batches exist,
        returns 30.0 so the loop idles cheaply and picks up new submissions
        within 30 s.  When next_check_at is in the past (batch overdue),
        returns 5.0 — a short yield rather than zero to prevent a tight loop
        if check_batch_status keeps failing immediately.
        """
        assert self._conn is not None, "call start() first"
        # The earliest due check across BOTH tables. Reading only batch_state
        # would leave a glossary chain waking on the 30 s idle tick — correct but
        # blunt, and it would silently ignore the backoff schedule the glossary
        # poller had just written.
        cur = await self._conn.execute(
            """SELECT MIN(next_check_at) FROM (
                   SELECT next_check_at FROM batch_state
                    WHERE status IN ('submitted', 'polling')
                   UNION ALL
                   SELECT next_check_at FROM glossary_batch_state
                    WHERE status IN ('submitted', 'polling')
               )"""
        )
        row = await cur.fetchone()
        if row is None or row[0] is None:
            return 30.0
        delay = float(row[0]) - time.time()
        return max(5.0, min(300.0, delay))

    async def _poll_loop(self) -> None:
        """Background task: sleep until the next batch is due, then poll.

        Spawned once by cli/sidecar.py:main() after runner.start().
        Runs for the lifetime of the sidecar process.  Cancelled cleanly
        when the event loop exits (shutdown or stdin EOF).
        """
        import logging
        _log = logging.getLogger("app.job_runner")
        try:
            while True:
                delay = await self._next_wake_delay()
                await asyncio.sleep(delay)
                try:
                    await self.poll_batch_jobs()
                except Exception:
                    _log.exception("_poll_loop: poll_batch_jobs raised unexpectedly")
                # Separate try: a translate poll that blows up must not take the
                # glossary chain's tick with it, and the reverse. They share a
                # loop for cheapness, not because their failures are related.
                try:
                    await self.poll_glossary_batches()
                except Exception:
                    _log.exception(
                        "_poll_loop: poll_glossary_batches raised unexpectedly")
        except asyncio.CancelledError:
            import logging as _logging
            _logging.getLogger("app.job_runner").info("_poll_loop: cancelled — exiting")
            raise
