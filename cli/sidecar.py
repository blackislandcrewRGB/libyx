"""Production sidecar entry — Tauri-launched, stdin-JSON-controlled.

Per D-009: replaces cli/translate_book.py for production use. Tauri's
Rust shell spawns this binary, writes JSON commands to stdin, and
observes progress via the SQLite state DB (not stdout — pipeline code
emits debug print() calls that would corrupt a stdout-JSONL channel).
Stdin is the only command channel; stderr is human-readable logs.

Commands:
  {"cmd":"start","job_id":"...","epub_path":"...","target":"...",
   "model":"...","glossary_mode":"off","polish_mode":"off",
   "polish_intensity":"standard","polish_custom_instructions":"",
   "translate_custom_instructions":""}
      Register EPUB into work_dir(), start translate_book_job in a
      background task. Returns immediately (job runs async).
  {"cmd":"cancel","job_id":"..."}
      Mark job cancelled. Chapter loop in jobs.py checks is_cancelled()
      between chapters and exits gracefully.
  {"cmd":"shutdown"}
      Cancel all active jobs, await them, exit 0. Reuses the cancel
      primitive — same chapter-boundary semantic.

API keys: read from env vars set by Tauri's Command::env() (Rust shell
reads from api_keys.json via keychain.rs). Unlike cli/translate_book.py, this entry does
NOT call os.environ.setdefault — Tauri is responsible.

Logging: stderr only (basicConfig to stderr). Stdout is left intact for
pipeline print() calls; Rust ignores it for IPC.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import logging.handlers
import posixpath
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Awaitable, Callable

# Force UTF-8 on the outbound streams. Rust reads our stderr with
# String::from_utf8_lossy (src-tauri/src/sidecar.rs) and writes it to the
# captured log, but CPython gives stdout/stderr the *ANSI code page* on Windows
# — cp1252 on a Western install, cp932 on Japanese. Every non-ASCII character in
# a log line (book titles, chapter headings, provider error text) therefore
# reached that log as U+FFFD, which is exactly the text a bug report is built
# from. The rotating sidecar.log below was never affected; it sets encoding
# explicitly. Same asymmetry, opposite direction, as the stdin bug in
# `_read_line` — see docs/WINDOWS_STDIN_ENCODING_INVESTIGATION.md §6 F2.
#
# backslashreplace, not strict: a log write must never raise, and an escaped
# code point is evidence where a dropped character is silence.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    except (AttributeError, ValueError, OSError):
        pass  # None (frozen GUI build) or already-replaced (pytest capture)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)

# Rotating log file so error reports survive without stderr capture.
#
# Anchored on the state DB, not on platformdirs directly: the bug-report reader
# on the Rust side looks for sidecar.log next to state.db (`lib.rs:1342`, work_dir
# = state_db_path().parent), so the writer uses the same anchor and the two stay
# aligned under *every* combination of LIBYX_WORK_DIR / LIBYX_STATE_DB — not just
# the default one where they happen to coincide. Calling platformdirs here made
# the file ignore both overrides: an isolated work dir still wrote into the user's
# real data dir, so pytest noise ate the 2 MB crash-report budget.
try:
    from app.paths import state_db_path as _state_db_path
    _log_dir = _state_db_path().parent
    _log_dir.mkdir(parents=True, exist_ok=True)
    _fh = logging.handlers.RotatingFileHandler(
        _log_dir / "sidecar.log",
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(_fh)
except Exception:
    pass  # non-fatal: logs go to stderr only if file setup fails

logger = logging.getLogger("cli.sidecar")


def _register_job(jobs: dict, job_id: str, task: asyncio.Task) -> None:
    """Track a background job task and auto-reap from the dict on completion.

    Without auto-reap, completed Task objects accumulated in `jobs`
    indefinitely, retaining their coroutine frames (paths, glossary
    dicts, etc.). _handle_cancel and _handle_shutdown already tolerate
    missing entries, so popping on done is safe.
    """
    jobs[job_id] = task
    task.add_done_callback(lambda t, jid=job_id: jobs.pop(jid, None))


async def _refuse_if_book_busy(runner, job_id: str, epub_id: str, *, cmd: str) -> bool:
    """Enforce the one-job-per-book invariant (D-056 §F) on the start handlers.

    Returns True (after marking THIS job failed) when another job is already
    running for `epub_id`; the caller must `return` immediately. stdin commands
    dispatch serially, so the check is race-free against a second start landing
    in the same tick. preview_chapter_job and _handle_recover_batch already
    enforce this; the realtime/batch start handlers previously skipped it,
    letting a double-click — or a polish started on a still-translating book —
    interleave writes to the same chapters/ + output EPUB and double-spend
    tokens, with the last rebuild winning nondeterministically.
    """
    blocking = await runner.get_running_job_for_epub(epub_id)
    if blocking and blocking != job_id:
        msg = (
            f"A job is already running for this book (job {blocking}). "
            "Wait for it to finish before starting another."
        )
        logger.warning("%s: refusing job_id=%s — %s", cmd, job_id, msg)
        await runner.set_state(job_id, status="failed", error=msg)
        return True
    return False


async def _refuse_if_output_claimed(
    runner, job_id: str, output_path: "Path | None", *, cmd: str,
) -> bool:
    """Enforce one-live-job-per-destination-file (D-703).

    `_refuse_if_book_busy` above guards the BOOK. This guards the FILE, which
    is a different question with a different answer: two different books are
    each allowed to run, and nothing stopped the user aiming both at one
    destination. Ron's report is what that looks like from outside — two
    finished books, one file, and both Library cards revealing it, every layer
    reporting honestly (docs/OUTPUT_PATH_COLLISION_INVESTIGATION.md).

    The OS save dialog's "file exists — overwrite?" is the only other guard,
    and CONCURRENCY is precisely what disarms it: both dialogs are shown at
    start, before either run has written anything, so neither file exists to
    ask about.

    Refuses rather than silently picking `… (2).epub`, for the reason
    finalize_batch_job already gives at its own fallback: "the user picked that
    folder, and silently relocating a file they can still reach is its own
    surprise". A refusal before any paid work costs a re-pick; a silent
    relocation costs the user a file they will look for where they put it.

    Returns True (after marking THIS job failed) when the destination belongs
    to a live job; the caller must `return` immediately.
    """
    if output_path is None:
        return False
    from app.jobs import _err
    blocking = await runner.get_running_job_for_output_path(
        output_path, exclude_job_id=job_id)
    if not blocking:
        return False
    name = Path(output_path).name
    msg = (
        f"Another run is already saving to {name} (job {blocking}). "
        "Pick a different file for this one, or wait for that run to finish."
    )
    logger.warning("%s: refusing job_id=%s — %s", cmd, job_id, msg)
    await runner.set_state(
        job_id, status="failed",
        **_err(msg, "error.outputPathClaimed", filename=name),
    )
    return True


# Upload preflight caps. The compressed cap bounds what is read from disk; the
# uncompressed cap is the zip-bomb guard AND the real memory bound — ebooklib
# holds every manifest item's bytes in memory, so peak RSS tracks the
# UNCOMPRESSED total, not the file size.
#
# Raised from 200 MB / 2 GB (D-273). The old cap was written as a junk-input
# filter on the stated assumption that "normal books are a few MB compressed",
# and it rejected a legitimate class of book: illustrated magazines and
# photo-heavy non-fiction run 250-500 MB, nearly all of it pre-compressed JPEG
# that the pipeline never touches. Measured on synthetic magazine EPUBs
# (docs/LARGE_EPUB_MAGAZINE_INVESTIGATION.md §4): every stage is linear in file
# size, a 501 MB / 400-chapter / 1200-image book finalizes in 15 s, and peak RSS
# is ~1.1x the uncompressed size now that the whole-file byte copies are gone
# (app.epub._as_epub_path). 1 GB on disk leaves 2x headroom over the largest
# real case reported; 3 GB uncompressed keeps peak RSS survivable on an 8 GB
# machine while staying orders of magnitude above any legitimate file — a zip
# bomb expands 1000x+, so the guard still does its job.
_MAX_EPUB_BYTES = 1024 * 1024 * 1024                   # 1 GB on disk
_MAX_EPUB_UNCOMPRESSED_BYTES = 3 * 1024 * 1024 * 1024  # 3 GB decompressed


class _EpubTooLargeError(Exception):
    """A file that busts the upload caps, carrying the user-facing message.

    Exists so `_run_assess` can refuse without its blanket `except Exception`
    logging a traceback for what is an ordinary, expected answer.
    """


def _epub_size_error(epub_path: Path) -> str | None:
    """Return a user-facing message if `epub_path` busts the size caps, else None.

    Shared by the job-start upload preflight and the drop-time assess
    (`_run_assess`) so the two cannot drift. Before this existed only the
    start path checked: an oversized magazine assessed green, rendered a
    scorecard, a chapter picker and a price, and hit the refusal only when the
    user pressed Start (D-273). Same failure shape as D-272 — one surface
    gated, the sibling surface forgotten.

    Cheap by construction: `stat()` plus the zip central directory, no
    decompression. Returns None for anything it cannot measure — the callers
    have their own error paths for unreadable files, and this helper must never
    be the thing that refuses a readable book.
    """
    import zipfile

    try:
        size = epub_path.stat().st_size
    except OSError:
        return None
    if size > _MAX_EPUB_BYTES:
        return (
            f"This EPUB is {size // (1024 * 1024)} MB. Libyx opens files up to "
            f"{_MAX_EPUB_BYTES // (1024 * 1024 * 1024)} GB. If it is an "
            "illustrated book or a magazine, downsampling the images is usually "
            "enough to bring it under the limit — the text is unaffected."
        )
    try:
        with zipfile.ZipFile(epub_path) as zf:
            uncompressed = sum(info.file_size for info in zf.infolist())
    except (zipfile.BadZipFile, OSError):
        return None
    if uncompressed > _MAX_EPUB_UNCOMPRESSED_BYTES:
        return (
            "This file expands to an unreasonable size when decompressed — "
            "refusing to open it."
        )
    return None


async def _require_target_language(runner, job_id: str, payload: dict,
                                   cmd: str) -> "str | None":
    """The target language, or None after stamping the job failed.

    This used to be ``payload.get("target", "Swedish")``. A default here can
    only ever be right for one user and is wrong *silently* for everyone else:
    the job succeeds, the EPUB is well-formed, and only the language is somebody
    else's. Making it required with a bare ``payload["target"]`` is worse still
    — the KeyError is raised before the handler can stamp anything, so the job
    disappears with no state for the UI to show. Hence the same shape
    ``_validate_and_read_epub_upload`` uses: fail the job, say why, return None.
    """
    target = (payload.get("target") or "").strip()
    if target:
        return target
    msg = f"{cmd}: no target language in the request — Libyx will not guess one."
    logger.error("%s (job_id=%s)", msg, job_id)
    await runner.set_state(job_id, status="failed", error=msg)
    return None


async def _validate_and_read_epub_upload(
    runner, job_id: str, epub_path: Path | None, *, cmd: str,
    resplit_boundaries: "list[dict] | None" = None,
) -> bytes | None:
    """Preflight an uploaded EPUB before it is registered as a book.

    Returns the file bytes, or None (after marking the job failed with a clear
    message) when the file is missing, empty, too large, a zip-bomb, or not a
    parseable EPUB. Centralises the upload guard so every entry point (start /
    start_batch / start_glossary / start_preview) rejects junk identically and
    *early* — before new_book() registers a folder + meta.json and the failure
    surfaces only deep inside the job as a raw parse error.
    """
    import zipfile
    from app.epub import safe_read_epub, EpubParseError

    async def _fail(msg: str) -> None:
        logger.error("%s: rejecting upload — %s", cmd, msg)
        await runner.set_state(job_id, status="failed", error=msg)

    if epub_path is None or not epub_path.exists():
        await _fail(f"EPUB not found: {epub_path}")
        return None
    try:
        size = epub_path.stat().st_size
    except OSError as exc:
        await _fail(f"Could not read the selected file: {exc}")
        return None
    if size == 0:
        await _fail("The selected file is empty — not a valid EPUB.")
        return None
    # Size + zip-bomb caps, shared with the drop-time assess so the two cannot
    # drift (_epub_size_error). Both read only stat() + the zip central
    # directory — nothing is decompressed before ebooklib sees the archive.
    size_err = _epub_size_error(epub_path)
    if size_err:
        await _fail(size_err)
        return None
    # Zip readability. _epub_size_error deliberately returns None for an
    # unreadable archive (it must never be the thing that refuses a book), so
    # the "not a zip" message still has to be produced here.
    try:
        with zipfile.ZipFile(epub_path):
            pass
    except zipfile.BadZipFile:
        await _fail("The selected file is not a valid EPUB (not a zip archive).")
        return None
    except OSError as exc:
        await _fail(f"Could not read the selected file: {exc}")
        return None
    # Structural validity: must parse as an EPUB. Catches renamed PDFs, DRM, and
    # truncated/garbage archives that are technically zips but not EPUBs. Runs
    # AFTER the zip-bomb guard so a bomb is rejected before ebooklib reads it.
    try:
        safe_read_epub(epub_path)
    except EpubParseError:
        await _fail(
            "The selected file isn't a readable EPUB (it may be corrupted, "
            "DRM-protected, or not an EPUB at all)."
        )
        return None
    data = epub_path.read_bytes()
    # D-196: when the user confirmed intra-document chapter boundaries for a
    # monolithic book, materialise the re-split here so the registered book has
    # real per-chapter spine documents. Best-effort — a hiccup falls back to the
    # original bytes so a translation is never blocked by re-split trouble.
    if resplit_boundaries:
        try:
            from app.epub_resplit import (ResplitFragmentUnreadable,
                                          resplit_uploaded_epub)
            data = resplit_uploaded_epub(data, resplit_boundaries)
        except ResplitFragmentUnreadable as exc:
            # Still best-effort — the book translates fine uncut, and refusing
            # the whole run over a chapter split the reader can redo would cost
            # more than it saves. But this one is not a hiccup: a piece of the
            # file cannot be read, the confirmed chapters do not exist, and
            # `logger.warning` in a log nobody opens is how that stayed
            # invisible. Loud, and named.
            logger.error(
                "%s: chapter re-split REFUSED — %s. The book will be "
                "translated as one document; the confirmed chapter boundaries "
                "have not been applied.", cmd, exc,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: chapter re-split failed, using original file: %s", cmd, exc)
    return data


async def _dispatch_startup_resume(runner, jobs: dict) -> int:
    """Dispatch finalize for batches left at ready_to_finalize by a previous
    process exit (force-quit mid-finalize, crash after provider completed).

    Dispatch by `kind`, mirroring poll_batch_jobs: a polish batch resumed
    through the translate finalizer would find every translated chapter
    already complete, skip them all, and overwrite the user's polish
    destination with the unpolished draft — silently discarding the paid
    polish results. Unknown kind (including None) is skipped with a
    warning, same as the poll-loop dispatch.

    Returns the number of finalize tasks dispatched.
    """
    from app.jobs import _finalize_batch_job_safe, _finalize_polish_batch_job_safe

    dispatched = 0
    active = await runner.scan_active_batches()
    for _row in active:
        if _row.get("status") != "ready_to_finalize":
            continue
        _jid = _row.get("job_id")
        _eid = _row.get("epub_id")
        if not (_jid and _eid):
            continue
        _kind = _row.get("kind", "translate")
        if _kind == "translate":
            _finalize = _finalize_batch_job_safe
        elif _kind == "polish":
            _finalize = _finalize_polish_batch_job_safe
        else:
            logger.warning(
                "startup-resume: unknown batch kind=%r for epub_id=%s "
                "job_id=%s — skipping finalize dispatch",
                _kind, _eid, _jid,
            )
            continue
        _register_job(jobs, _jid, asyncio.create_task(
            _finalize(runner, _jid, _eid),
            name=f"finalize_resume_{_eid}",
        ))
        dispatched += 1
        logger.info(
            "startup-resume: dispatching %s finalize epub_id=%s job_id=%s",
            _kind, _eid, _jid,
        )
    return dispatched


async def _read_line(loop: asyncio.AbstractEventLoop) -> str | None:
    """Read one line from stdin, EOF returns None. Empty string = skip this line.

    Reads **bytes** and decodes UTF-8 explicitly. `sys.stdin`'s text layer is
    unusable as a command channel: CPython gives it the platform's *locale*
    encoding, which on Windows is the ANSI code page (cp1252 on a Western
    install), while Rust puts UTF-8 on the wire — serde_json emits raw non-ASCII
    and `child.write(json.as_bytes())` sends it unescaped.

    The Windows default that made this silent is the error handler, not the
    codec: CPython's config_get_stdio_errors() returns "surrogateescape" on
    Windows unconditionally. With "strict" (the POSIX default) the first
    undecodable byte would have raised UnicodeDecodeError right here. Instead
    `Á` (UTF-8 C3 81) became `Ã` + U+DC81 and travelled on — into output paths,
    into the model's custom instructions, into meta.json. A Brazilian user's
    Desktop is `Área de Trabalho`, so their every batch finalize died four
    minutes and one paid translation later, with the message "Disk full".

    Bytes rather than `sys.stdin.reconfigure(...)` because reconfigure raises
    once anything has been read from the stream, and because it would leave the
    channel's correctness resting on a platform default we don't control.

    sys.stdin.buffer.readline is blocking; run in executor so the event loop
    stays responsive (so background jobs keep running).
    """
    raw = await loop.run_in_executor(None, sys.stdin.buffer.readline)
    if raw == b"":
        return None
    try:
        line = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        # Skip, don't die: one malformed command must not take the process and
        # every in-flight job with it. Same contract as the JSON-decode failure
        # in _dispatch, which is where a "" return lands as a no-op.
        logger.error("non-UTF-8 bytes on stdin: %s (line=%r) — command ignored",
                     exc, raw[:400])
        return ""
    return line.rstrip("\n")


def _parse_temperature(
    payload: dict, key: str, default: float | None, job_id: str = "",
) -> float | None:
    """Parse a temperature field from a command payload.

    Returns `default` when the field is absent, null, or unparseable as a
    float (logging a warning in the unparseable case). A valid 0.0 is preserved
    — unlike a truthiness check (`raw or default`), which would silently coerce
    an explicit zero to the default. Single source of truth for all five
    translate/polish temperature parse sites.
    """
    raw = payload.get(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        logger.warning("[%s] Invalid %s=%r — using %r", job_id, key, raw, default)
        return default


def _parse_cost_estimate(payload: dict, job_id: str = "") -> float | None:
    """The pre-run cost estimate the user was shown, or None.

    The estimator lives entirely in the frontend — it owns the rate table, the
    per-pass token model and the rules about which passes a given configuration
    actually pays for — so this is a value carried across, never recomputed. A
    second implementation on this side would be a second model vocabulary to
    keep in sync, which is the D-331 trap.

    None is the normal case and means "no receipt for this run": the frontend
    already sends null for a resume, a preview, a glossary-only run, a run whose
    passes are not all priced, and a free-tier run. Junk is treated as absent
    rather than as zero — a receipt claiming a $0.00 quote against a real bill
    would be a fabricated overrun. Negative likewise: a quote cannot be below
    nothing, so a negative is corruption, not a discount.
    """
    raw = payload.get("cost_estimate_usd")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning("[%s] Invalid cost_estimate_usd=%r — no receipt", job_id, raw)
        return None
    if value != value or value in (float("inf"), float("-inf")) or value < 0:
        logger.warning("[%s] Out-of-range cost_estimate_usd=%r — no receipt",
                       job_id, raw)
        return None
    return value


def _bind_deepseek_effort(payload: dict) -> None:
    """Bind this job's provider reasoning levels for the duration of its task.

    Named for DeepSeek because that is the lever it was written for; it now binds
    the OpenAI one too (see the body). Kept as one function on purpose — the
    placement rule below is the hard part, and it is identical for both.

    Called as the FIRST statement of every `_run()`, and that placement is
    load-bearing rather than stylistic. `asyncio.create_task` copies the current
    context at creation time, so binding in the handler body would also mutate
    the dispatch loop's own context — and the next command handled by that loop
    would inherit the previous job's level. Inside `_run()` the binding is
    strictly task-local, which is the same guarantee `set_cache_write_pays`
    relies on.

    Bound on EVERY job kind, including the ones that cannot reach DeepSeek
    (batch translate refuses the provider outright). A job that makes no
    DeepSeek call reads the value never; a job that makes one on a model the
    user did not think about — the glossary running on DeepSeek while the
    translation runs on Claude — reads the right one. Uniform is cheaper to
    reason about than a list of exceptions.

    Total by construction: an absent field, a null, or a typo resolves to "off"
    inside `set_deepseek_effort`, never to reasoning switched on. An older
    frontend that does not send the field at all therefore keeps today's
    behaviour exactly.
    """
    from app.translator import set_deepseek_effort
    set_deepseek_effort(payload.get("deepseek_thinking"))
    # The OpenAI twin, bound in the same breath and for the same reasons — the
    # contextvar-copy-at-task-creation argument above applies identically, so
    # splitting them into two functions would only give the next caller two
    # things to remember instead of one.
    #
    # Unlike DeepSeek's, this level reaches ONE pass (translate) and one model
    # family; `_openai_reasoning_effort` enforces both. Binding it on every job
    # kind is still right for the same reason: a glossary running on OpenAI
    # while the translation runs on Claude reads the value it should.
    from app.translator import set_openai_effort
    set_openai_effort(payload.get("openai_reasoning"))
    # The Anthropic twin — a boolean rather than a level, because only two
    # models take the setting and their on-lever has no levels (`adaptive` is
    # the model deciding for itself, not a depth we pick). Bound on every job
    # kind for the same reason as the two above, and OFF for any payload that
    # does not carry the field, which is every payload an older frontend sends.
    from app.translator import set_anthropic_thinking
    set_anthropic_thinking(payload.get("anthropic_thinking"))
    # The Gemini twin (D-684): a level, like OpenAI's, reaching one model
    # (gemini-3.8-flash) on one pass (translate). Bound on every job kind for the
    # same reason as the three above; absent or unrecognised resolves to `low`,
    # which is what every Gemini 3 translate call sent before the setting existed.
    from app.translator import set_gemini_effort
    set_gemini_effort(payload.get("gemini_thinking"))


async def _record_reasoning_levels(runner, job_id: str) -> None:
    """Write the reasoning levels this job is running at onto its row.

    Called right after `_bind_deepseek_effort`, so it records the RESOLVED
    values — what the job will actually send — rather than the raw payload. An
    unknown or absent level resolves to the safe default in the setters, and this
    records that default, which is the honest answer to "what did this run use".

    WHY IT EXISTS. A finished or failed run kept no record of its reasoning
    level, and nothing in the request log carries it either. When a DeepSeek run
    began burning its whole output cap on hidden thinking (2026-08-13), the
    question "was that at high or at low?" could not be answered from the row,
    the log, or the raw batch dump — only by reading a `[Headers]` line if one
    happened to be printed for that call, which for the failing calls it was not.
    Three paid runs went into narrowing what one recorded field would have said.

    Fail-soft on purpose: a diagnostic field is never worth failing a job over.
    """
    from app.translator import (
        anthropic_thinking_on, deepseek_effort, gemini_effort, openai_effort,
    )
    try:
        await runner.set_state(
            job_id,
            deepseek_thinking=deepseek_effort(),
            openai_reasoning=openai_effort(),
            # Recorded as the resolved boolean for the same reason as the two
            # above: "was that run's Claude allowed to think?" is answerable
            # from the row or it is answerable only by paying to find out.
            anthropic_thinking="on" if anthropic_thinking_on() else "off",
            gemini_thinking=gemini_effort(),
        )
    except Exception:
        logger.debug("reasoning-level record failed", exc_info=True)


def _parse_chapter_overrides(payload: dict) -> "dict[str, bool] | None":
    """Parse the chapter-selection panel's per-chapter choices: a JSON object
    {spine chapter_id: should_translate}. Defensive — only str→bool entries are
    kept. Returns None when absent/empty so the jobs fall back to fully-automatic
    skip classification (today's behaviour). See translate_book_job."""
    raw = payload.get("chapter_overrides")
    if not isinstance(raw, dict):
        return None
    parsed = {str(k): bool(v) for k, v in raw.items() if isinstance(v, bool)}
    return parsed or None


def _parse_retranslate_ids(payload: dict) -> "list[str] | None":
    """Parse the chapter review view's explicit "do these again" list: spine
    chapter_ids whose already-written files must be dropped so the run
    re-translates them.

    Distinct from `chapter_overrides` on purpose — see
    `invalidate_chapters_for_retranslate` for why re-ticking an already-selected
    chapter cannot be expressed as an override change. None when absent/empty so
    every existing caller keeps today's behaviour exactly."""
    raw = payload.get("retranslate_chapter_ids")
    if not isinstance(raw, list):
        return None
    parsed = [str(c) for c in raw if isinstance(c, str) and c.strip()]
    return parsed or None


def _parse_collect_fields(payload: dict) -> "list[str] | None":
    """Parse the user's extraction field selection off a start payload.

    A list of Pass 1a field names (`names`, `terms`, `idiomatic_phrases`,
    `name_renderings`). None when absent, empty or unusable, and None means
    **every field** — the behaviour of every run before this existed, so an old
    client and a malformed payload both keep today's pipeline exactly.

    Filtered against the pipeline's own tuple rather than trusted: a field name
    no pass can satisfy would be recorded as this book's selection and then be
    permanently outstanding, which is the freeze
    `tests/test_glossary_field_freeze.py` exists to prevent.
    """
    from app.glossary import PASS1A_FIELD_NAMES

    raw = payload.get("collect_fields")
    if not isinstance(raw, list):
        return None
    wanted = {f for f in raw if isinstance(f, str)}
    kept = [f for f in PASS1A_FIELD_NAMES if f in wanted]
    return kept or None


def _parse_resplit_boundaries(payload: dict) -> "list[dict] | None":
    """Parse the confirmed intra-document chapter boundaries (D-196). A list of
    {block_index:int, title, kind, anchor}; the upload preflight re-splits a
    monolithic EPUB at these before registering it. None when absent/empty so
    normal books take today's path untouched."""
    raw = payload.get("resplit_boundaries")
    if not isinstance(raw, list) or not raw:
        return None
    return [b for b in raw if isinstance(b, dict) and isinstance(b.get("block_index"), int)] or None


async def _handle_start(runner, jobs: dict, payload: dict) -> None:
    """Spin up translate_book_job in a background task.

    Two registration modes:
      • `epub_path` (legacy / default): register a fresh book via new_book.
      • `epub_id` (glossary-editor flow): reuse an already-registered book so
        a user-edited glossary.json on disk is picked up. The glossary phase
        is a no-op in this case because a valid glossary already exists
        (`_run_glossary_as_phase` / generate jobs skip regeneration), so edits
        are never clobbered even when glossary_mode="auto".
    """
    from app.jobs import translate_book_job
    from app.models import default_glossary_model_for
    from app.storage import (
        book_paths,
        invalidate_changed_chapter_overrides,
        invalidate_chapters_for_retranslate,
        new_book,
        persist_book_chapter_overrides,
    )

    job_id = payload["job_id"]
    epub_id_in = payload.get("epub_id") or None
    epub_path_str = payload.get("epub_path")
    epub_path = Path(epub_path_str) if epub_path_str else None
    target = await _require_target_language(runner, job_id, payload, cmd="start")
    if target is None:
        return
    model = payload["model"]
    glossary_mode = payload.get("glossary_mode", "off")
    polish_mode = payload.get("polish_mode", "off")
    polish_intensity = payload.get("polish_intensity", "standard")
    polish_custom_instructions = payload.get("polish_custom_instructions", "")
    translate_custom_instructions = payload.get("translate_custom_instructions", "")
    output_path_str = payload.get("output_path")
    output_path = Path(output_path_str) if output_path_str else None
    # Optional per-pass model overrides. Both None and "" are treated as
    # "not provided" via Python falsiness — fall through to each helper's
    # own hardcoded default.
    polish_model = payload.get("polish_model") or None
    glossary_fast_model = payload.get("glossary_fast_model") or None
    glossary_style_model = payload.get("glossary_style_model") or None
    # "domesticate" | "preserve" | None (auto). Reaches BOTH the extraction and
    # the translate prompt: the second half is the larger one, because it governs
    # names the glossary never captured (docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §8.4).
    name_policy = payload.get("name_policy") or None
    # deep_analysis=True (default): run Pass 1b voice/style analysis.
    # deep_analysis=False: skip Pass 1b, use fast-only glossary.
    #
    # The DEFAULT tracks Auto-glossary, and that is load-bearing. Voice & style
    # can now run with no Pass 1a at all, so this flag alone is enough to fire
    # the glossary phase — and a client that sends glossary_mode="off" without
    # naming deep_analysis (every pre-session-211 payload) meant "no glossary
    # work", not "spend on a voice pass I never asked for". Defaulting to True
    # here was harmless only while the phase gate ignored it.
    deep_analysis: bool = bool(
        payload.get("deep_analysis", glossary_mode == "auto"))
    # deep_terms: read the whole book for terminology instead of the Pass 1a
    # sample. Default FALSE on the wire as well as in the pipeline — this is the
    # one glossary option that scales its cost with book length.
    deep_terms: bool = bool(payload.get("deep_terms", False))
    collect_fields = _parse_collect_fields(payload)
    series_seed_epub_id = payload.get("series_seed_epub_id") or None
    # Capture the user's Auto-glossary choice BEFORE relabelling glossary_mode
    # below — the relabel would otherwise read back as "not auto" and silently
    # turn the extraction off on exactly the runs that asked for it.
    auto_glossary = glossary_mode == "auto"
    # Record what the run actually did, not what the toggle said. A carry-over
    # run has glossary_mode="off" on the wire yet translates against a full
    # glossary — leaving it "off" would put a false "no glossary" in the side
    # panel and in the colophon of a book that had one.
    if series_seed_epub_id:
        glossary_mode = "series" if auto_glossary else "series-carry"
    bilingual_mode: bool = bool(payload.get("bilingual_mode", False))
    bilingual_order: str = payload.get("bilingual_order", "translation_first")
    # translate_temperature: optional float forwarded to the translate pass
    # (both realtime and batch). None = use translator/batch default
    # (provider default for realtime, _BATCH_TEMPERATURE=0.3 for batch).
    translate_temperature = _parse_temperature(payload, "translate_temperature", None, job_id)
    skip_boilerplate: bool = bool(payload.get("skip_boilerplate", True))
    include_colophon: bool = bool(payload.get("include_colophon", False))
    review_translation: bool = bool(payload.get("review_translation", False))
    review_model = payload.get("review_model") or None
    chapter_overrides = _parse_chapter_overrides(payload)
    retranslate_ids = _parse_retranslate_ids(payload)
    glossary_scope: bool = bool(payload.get("glossary_scope", False))
    polish_temperature = _parse_temperature(payload, "polish_temperature", 1.0, job_id)
    # chapter_concurrency: how many chapters the realtime translate pass may run
    # at once (D-385). A REQUEST, not a setting — resolve_chapter_concurrency
    # degrades it to 1 on every provider it was not measured for and caps it at
    # that provider's in-flight limit. Absent/None means one at a time, so an
    # older frontend keeps today's behaviour exactly.
    chapter_concurrency = payload.get("chapter_concurrency")

    if epub_id_in:
        paths = book_paths(epub_id_in)
        if not paths.source.exists():
            logger.error("start: unknown epub_id=%s (source missing)", epub_id_in)
            await runner.set_state(
                job_id, status="failed",
                error=f"Unknown book (epub_id={epub_id_in}); source missing",
            )
            return
    else:
        data = await _validate_and_read_epub_upload(
            runner, job_id, epub_path, cmd="start",
            resplit_boundaries=_parse_resplit_boundaries(payload))
        if data is None:
            return
        paths = new_book(epub_path.name, data, epub_path)
    logger.info(
        "start: job_id=%s epub_id=%s model=%s target=%s reused=%s deep_terms=%s",
        job_id, paths.epub_id, model, target, bool(epub_id_in), deep_terms,
    )
    # Refuse a second job on this book, and claim the slot, BEFORE mutating any
    # of a still-running job's on-disk artifacts (F2). A reuse run (epub_id_in)
    # may share its epub_id with a live job; the preview rmtree + chapter-override
    # invalidation below would otherwise delete that job's paid chapter files and
    # clobber its persisted selection before the guard even ran. A fresh upload
    # has a brand-new epub_id, so the guard is a no-op there.
    if await _refuse_if_book_busy(runner, job_id, paths.epub_id, cmd="start"):
        return
    if await _refuse_if_output_claimed(runner, job_id, output_path, cmd="start"):
        return

    # Mark the book busy NOW — synchronously, before the destructive cleanup
    # below, before scheduling _run, and before the (possibly minutes-long)
    # glossary phase. get_running_job_for_epub matches status='running' +
    # epub_id only, so without this the row's status stays unset through the
    # entire glossary phase, leaving _refuse_if_book_busy blind and letting a
    # second start on the same book run a second paid job.
    await runner.set_state(
        job_id, status="running", epub_id=paths.epub_id, phase="starting",
        # The destination this run has claimed (D-703). Written in the same
        # statement that claims the book, and for the same reason: the claim
        # has to be visible to the NEXT start before this job does anything
        # slow. A long-tail `extra` key rather than the `output_path` column —
        # that column means "the finished file" to db.rs and to the Library
        # card's reveal button, and a running job has no finished file.
        output_path_claim=str(output_path) if output_path else None,
        # Written once, here, and never again: the quote is a fact about the
        # moment the user pressed Start. `_build_run_stats` reads it back out of
        # `extra` at job end so the durable summary carries both halves of the
        # comparison. Not a hot column — it needs no index and no live reader.
        cost_estimate_usd=_parse_cost_estimate(payload, job_id),
        # Same field, same meaning, as the two batch starters write it — see
        # `_handle_start_batch`. A realtime run needed it only once several
        # books could run at once: the progress view is ONE view rebound to
        # whichever run the user focuses, and rebinding rebuilds the chip row
        # and the grid's pre/post boxes from a JobConfig. Without this the
        # rebuild would have to guess, and guessing here draws a ✓ on a pass
        # that never ran (part 10, R2).
        journey={
            "glossary": auto_glossary,
            "voice": deep_analysis,
            "series": bool(series_seed_epub_id),
            "reviewer": review_translation,
            "bilingual": bilingual_mode,
        },
    )

    # Continuing a preview into a full run: the preview/ subdir is now redundant
    # (its glossary was already promoted to the parent, H12), and leaving it
    # would keep the book showing as a "preview" in the Library. Best-effort
    # cleanup — never block the translate on it. Runs AFTER the busy-guard so a
    # refused second job can't delete a live job's preview/ working dir.
    if epub_id_in and paths.preview_root.exists():
        try:
            import shutil as _shutil
            _shutil.rmtree(paths.preview_root, ignore_errors=True)
            logger.info("start: cleared preview/ for reused epub_id=%s", epub_id_in)
        except Exception as exc:
            logger.warning("start: could not clear preview/ (%s)", exc)
    # A reuse run may have chapter files on disk from the previous run; drop the
    # ones whose picker selection changed so the loop re-processes them under the
    # new choice (a re-selected chapter must not ship as source; a de-selected
    # one must not keep a stale translation). Runs BEFORE persist so it can read
    # the previous selection. No-op on a fresh book (empty chapters/).
    if epub_id_in:
        invalidate_changed_chapter_overrides(paths, chapter_overrides)
        # Chapter review view: the user ticked chapters to re-do. Their
        # selection did not necessarily change, so the call above may have
        # cleared nothing — without this the run would skip them on file
        # existence and report success having done nothing.
        if retranslate_ids:
            _n = invalidate_chapters_for_retranslate(paths, retranslate_ids)
            logger.info(
                "start: cleared %d/%d chapter(s) for re-translation on epub_id=%s",
                _n, len(retranslate_ids), paths.epub_id,
            )
    # G2: persist the chapter selection so a later resume/reuse can restore the
    # picker (assess_book reads it back). None → clears any stored selection.
    persist_book_chapter_overrides(paths, chapter_overrides)

    async def _run() -> None:
        _bind_deepseek_effort(payload)
        await _record_reasoning_levels(runner, job_id)
        try:
            # A series seed is a glossary source in its own right, so the phase
            # runs even with Auto-glossary off — that combination is "carry the
            # earlier volume over, read nothing new", which is the free option.
            # And so is the voice pass: MEASURED to work from an empty glossary
            # (docs/VOICE_PASS_DECOUPLING_INVESTIGATION.md §4), so Auto-glossary
            # off + Voice & style on is a real run, not a no-op. All three
            # sites carry this gate; a site that keeps the two-term version
            # silently drops the user's choice on exactly the runs that ask.
            if auto_glossary or series_seed_epub_id or deep_analysis:
                await _run_glossary_as_phase(
                    runner,
                    job_id=job_id,
                    epub_id=paths.epub_id,
                    target_language=target,
                    fast_model=glossary_fast_model or default_glossary_model_for(model),
                    style_model=glossary_style_model or "claude-opus-4-8",
                    run_style_pass=deep_analysis,
                    run_fast_pass=auto_glossary,
                    series_seed_epub_id=series_seed_epub_id,
                    name_policy=name_policy,
                    deep_terms=deep_terms,
                    collect_fields=collect_fields,
                    chapter_overrides=chapter_overrides,
                    skip_boilerplate=skip_boilerplate,
                    scope_to_selection=glossary_scope,
                    # F6: record the Pass 1a/1b spend as a glossary calibration so
                    # translate_book_job's _attach_glossary_stats folds it into the
                    # displayed book cost (the fresh per-run aggregator installed
                    # next never sees these tokens). Realtime only — batch hands off
                    # via submit_usage and would double-count with a calibration file.
                    emit_calibration=True,
                )
            elif glossary_mode != "off":
                logger.warning(
                    "[%s] Unknown glossary_mode=%r — skipping glossary phase",
                    job_id, glossary_mode,
                )

            run_polish = polish_mode == "auto"
            if polish_mode not in ("auto", "off"):
                logger.warning(
                    "[%s] Unknown polish_mode=%r — skipping polish phase",
                    job_id, polish_mode,
                )
                run_polish = False

            result = await translate_book_job(
                runner,
                job_id=job_id,
                epub_id=paths.epub_id,
                target_language=target,
                model=model,
                glossary_mode=glossary_mode,
                name_policy=name_policy,
                output_path=output_path,
                final=not run_polish,
                bilingual_mode=bilingual_mode,
                bilingual_order=bilingual_order,
                temperature=translate_temperature,
                skip_boilerplate=skip_boilerplate,
                include_colophon=include_colophon,
                custom_instructions=translate_custom_instructions,
                review_translation=review_translation,
                review_model=review_model,
                chapter_overrides=chapter_overrides,
                chapter_concurrency=chapter_concurrency,
            )
            logger.info("job %s translate finished: %s", job_id, result.get("output_path", "?"))

            if run_polish:
                await _run_polish_as_phase(
                    runner,
                    job_id=job_id,
                    epub_id=paths.epub_id,
                    target_language=target,
                    model=polish_model or model,
                    translate_output_path=result.get("output_path", ""),
                    intensity=polish_intensity,
                    custom_instructions=polish_custom_instructions,
                    bilingual_mode=bilingual_mode,
                    bilingual_order=bilingual_order,
                    temperature=polish_temperature,
                    include_colophon=include_colophon,
                )
            logger.info("job %s finished", job_id)
        except asyncio.CancelledError:
            # task.cancel() was called — update DB then propagate so asyncio
            # can mark the task cancelled.
            logger.info("job %s interrupted by task cancellation", job_id)
            try:
                await runner.set_state(job_id, status="cancelled", phase="cancelled")
            except Exception:
                pass
            raise
        except Exception as exc:
            logger.exception("job %s raised: %s", job_id, exc)
            try:
                # One failure gets a localized key rather than the raw English
                # string: the model burned its whole output budget thinking. It
                # is the only fault here the user can fix themselves, in ten
                # seconds, and the fix is a setting — so it is exactly the one
                # that must not arrive in English on 42 languages.
                from app.custom_endpoint import is_custom_model
                from app.jobs import _err
                from app.translator import CustomReasoningRefused, ReasoningFilledOutputCap
                # D-697: on the user's own endpoint the fix lives in its advanced
                # section on the Translate page, not in Advanced options — and a
                # refused thinking level is a different fix again.
                if isinstance(exc, CustomReasoningRefused):
                    extra_err = _err(str(exc), "error.customReasoningRefused")
                elif isinstance(exc, ReasoningFilledOutputCap):
                    extra_err = _err(str(exc), "error.reasoningFilledOutputCapCustom"
                                     if is_custom_model(model) else "error.reasoningFilledOutputCap")
                else:
                    extra_err = {"error": str(exc)}
                await runner.set_state(
                    job_id,
                    status="failed",
                    error_traceback=traceback.format_exc(),
                    **extra_err,
                )
            except Exception:
                pass

    _register_job(jobs, job_id, asyncio.create_task(_run()))


async def _handle_start_glossary(runner, jobs: dict, payload: dict) -> None:
    """Generate a glossary ONLY (Pass 1a + optional Pass 1b), then end with
    status="complete". Step 1 of the glossary-editor flow.

    Registers the book ONCE via new_book and surfaces epub_id in job state so
    the frontend can: read glossary.json (get_glossary) → present an editable
    table → persist edits (save-glossary one-shot) → start translation against
    the SAME epub_id (reusing this registration + the edited glossary).

    Reuses `_run_glossary_as_phase` so the artifact is byte-identical to what an
    inline `glossary_mode="auto"` translate run would produce; the only
    difference is this job writes the terminal status="complete" itself
    (legitimate here — the glossary IS the whole job).
    """
    from app.storage import book_paths, existing_valid_glossary, new_book

    job_id = payload["job_id"]
    epub_path_str = payload.get("epub_path")
    epub_path = Path(epub_path_str) if epub_path_str else None
    target = await _require_target_language(runner, job_id, payload, cmd="start_glossary")
    if target is None:
        return
    fast_model = payload.get("glossary_fast_model") or "claude-haiku-4-5-20251001"
    style_model = payload.get("glossary_style_model") or "claude-opus-4-8"
    name_policy = payload.get("name_policy") or None
    deep_analysis: bool = bool(payload.get("deep_analysis", True))
    deep_terms: bool = bool(payload.get("deep_terms", False))
    collect_fields = _parse_collect_fields(payload)
    # The picker's selection and the "only the chapters I chose" box. The
    # selection means nothing to this job unless the box is ticked: an
    # unscoped glossary reads the whole book whatever is selected.
    chapter_overrides = _parse_chapter_overrides(payload)
    glossary_scope: bool = bool(payload.get("glossary_scope", False))
    skip_boilerplate: bool = bool(payload.get("skip_boilerplate", True))
    series_seed_epub_id = payload.get("series_seed_epub_id") or None
    # Auto-glossary. Only ever False alongside a seed (carry the earlier volume
    # over, read nothing new); defaults True so every existing caller is
    # unchanged.
    auto_glossary: bool = bool(payload.get("auto_glossary", True))
    # Send this run to the provider's queue instead of running it now. Defaults
    # False, so every existing caller keeps the realtime behaviour it has today
    # — the inline glossary phase inside a translation must NEVER take this
    # path, because it would swap a ~1.6-minute wait the user is watching for a
    # queue with a 24-hour SLA in the middle of a run.
    batch_mode: bool = bool(payload.get("batch", False))

    data = await _validate_and_read_epub_upload(
        runner, job_id, epub_path, cmd="start_glossary",
        resplit_boundaries=_parse_resplit_boundaries(payload))
    if data is None:
        return

    paths = new_book(epub_path.name, data, epub_path)
    logger.info(
        "start_glossary: job_id=%s epub_id=%s deep=%s deep_terms=%s",
        job_id, paths.epub_id, deep_analysis, deep_terms,
    )

    # The FIRST label, before any pass has reported one of its own. It has to
    # name the pass this run will actually start with, and there are four
    # answers, not two.
    #
    # It used to be two: "does this run read the book at all?" — true for
    # auto-glossary, voice and a seed alike, so all three announced "Extracting
    # names and terms…". For a voice-only run that is simply the wrong pass, and
    # it stands for as long as the EPUB takes to parse and sample, which on a
    # long book is the whole visible wait. D-303 made that the common case: with
    # Auto-glossary off by default, "voice only" is now an ordinary
    # configuration rather than an unusual one.
    #
    # Ordered to match what `_run_glossary_as_phase` ACTUALLY does, which is not
    # the order the passes are listed in the UI. Pass 1a first when it runs at
    # all. Then the seed — with Auto-glossary off the carry-over is what that
    # branch does first, so announcing Pass 1b there would be a second wrong
    # label rather than a fix. The carry-over used to be all it did (P8: a
    # terminology-only seed threw away the voice pass the UI promised); now a
    # seed with no voice to hand down falls through to Pass 1b afterwards, which
    # reports its own label when it gets there. The order is unchanged either
    # way — but if the carry-over ever stops running first, this is one of the
    # two places that has to move with it.
    if auto_glossary:
        first_phase, first_label = "glossary_fast", "Extracting names and terms…"
    elif series_seed_epub_id:
        first_phase, first_label = (
            "glossary_series", "Carrying over the earlier book's glossary…")
    elif deep_analysis:
        first_phase, first_label = "glossary_style", "Analyzing voice and style…"
    else:
        # "Write the glossary yourself": every pass off, so the job's whole
        # purpose is `new_book` above — the editor can only save against a
        # registered book. Announcing an extraction here would be a visible lie
        # for as long as the EPUB takes to copy and its cover to come out.
        first_phase, first_label = "glossary_register", "Getting the book ready…"

    async def _run() -> None:
        _bind_deepseek_effort(payload)
        await _record_reasoning_levels(runner, job_id)
        try:
            # Surface epub_id immediately so the frontend can act on it the
            # moment the job appears, even before Pass 1a returns.
            await runner.set_state(
                job_id, status="running",
                phase=first_phase,
                phase_label=first_label,
                epub_id=paths.epub_id, job_kind="glossary",
                target_language=target, model=style_model,
                submitted_at=time.time(),
            )
            # ── Batch: hand the pass to the provider's queue ─────────────────
            # Gated on the ONE shape that is fully batchable today: voice &
            # style with no Pass 1a. The chain has five stages and only the last
            # is built, so a run that also wants names or terms cannot be
            # batched end to end — and half-batching it would be worse than
            # either, mixing a queue wait into a run that still needs the app
            # open for the realtime half.
            #
            # Falls back to realtime rather than failing whenever the batch
            # cannot be had (an unintegrated provider, a custom endpoint, no
            # key). The user asked for a cheaper glossary, not for a different
            # outcome, and realtime produces the same artifact at full price —
            # the same call `batch.notSupportedCustomEndpoint` makes on the
            # translate side, except that one has no realtime equivalent to
            # fall back TO.
            # Any glossary run with a pass to run, which is every shape the
            # chain has stages for. It was voice-only until the extraction
            # stages landed and a live five-stage run proved them end to end
            # (787 s, $0.1455 on *All Systems Amber*, every handoff submitting its
            # own successor).
            #
            # The series carry-over stays out because it has no stage — the
            # backend would refuse it and fall back to realtime, which works but
            # is the wrong price to have quoted.
            #
            # `submit_glossary_chain` refuses a few more shapes on its own (an
            # unintegrated provider, a custom endpoint, a book that already has
            # a glossary) and the fallback is realtime in every case. That is
            # deliberate belt-and-braces rather than a gap here: `new_book`
            # allocates a fresh random epub_id per upload, so a run reaching
            # this handler never has a glossary on disk.
            _batchable = batch_mode and (auto_glossary or deep_analysis) \
                and not series_seed_epub_id and not glossary_scope
            # Why the queue was not used, when it was asked for. Recorded on the
            # job rather than only logged, because the alternative is the UI
            # INFERRING it from the absence of a chain row — and "no row yet"
            # and "no row ever" are the same observation in the first seconds of
            # a run. The user was quoted half price by the badge; if that is not
            # what the run does, the run should be the thing that says so.
            #
            # Only written when the user asked for batch. A realtime run that
            # never wanted the queue has nothing to explain.
            _fallback: str | None = None
            if batch_mode and not _batchable:
                _fallback = (
                    "This run carries a series carry-over, which has no queued "
                    "form — it runs in real time."
                    if series_seed_epub_id else
                    # The queued chain reads the whole book; a glossary of only
                    # the chosen chapters has no queued form yet.
                    "A glossary of only the chosen chapters has no queued "
                    "form — it runs in real time."
                    if glossary_scope else
                    "This run has no glossary passes to queue."
                )
                logger.info(
                    "[%s] batch requested but this run is not batchable "
                    "(auto_glossary=%s deep=%s seed=%s) — running in realtime",
                    job_id, auto_glossary, deep_analysis,
                    bool(series_seed_epub_id),
                )
            if _batchable:
                from app.glossary_batch import (
                    GlossaryBatchUnavailable, submit_glossary_chain)
                try:
                    await submit_glossary_chain(
                        runner, job_id=job_id, epub_id=paths.epub_id,
                        target_language=target, style_model=style_model,
                        # The extraction half of the chain runs on this one, on
                        # its own provider and its own key. Unused while the only
                        # plan is voice-only, and passed anyway because the
                        # alternative — remembering to add it when the extraction
                        # stages join a plan — is how the fan-out ends up on the
                        # voice model.
                        fast_model=fast_model,
                        name_policy=name_policy,
                        collect_fields=collect_fields,
                        run_fast_pass=auto_glossary,
                        run_style_pass=deep_analysis,
                        # Decides whether the whole-book term pass gets a stage
                        # AND whether Pass 1a is asked for terms at all — the
                        # same interlock `build_glossary_fast` applies.
                        deep_terms=deep_terms,
                    )
                except GlossaryBatchUnavailable as exc:
                    # Its message is written to be read by a person — every one
                    # of them ends in what happens instead — so it is the note
                    # itself rather than a code to map.
                    _fallback = str(exc)
                    logger.info(
                        "[%s] batch unavailable (%s) — running in realtime",
                        job_id, exc,
                    )
                else:
                    # Submitted. The job stays `running`; the poll loop takes it
                    # from here and the collector writes the terminal status.
                    # Returning is what makes that true — falling through would
                    # run the pass a second time, in realtime, and bill for it.
                    logger.info(
                        "[%s] the glossary chain is in the queue — the poll "
                        "loop owns this job now", job_id)
                    return
            if _fallback:
                await runner.set_state(job_id, batch_fallback_reason=_fallback)
            await _run_glossary_as_phase(
                runner,
                job_id=job_id,
                epub_id=paths.epub_id,
                target_language=target,
                fast_model=fast_model,
                style_model=style_model,
                run_style_pass=deep_analysis,
                run_fast_pass=auto_glossary,
                series_seed_epub_id=series_seed_epub_id,
                name_policy=name_policy,
                deep_terms=deep_terms,
                collect_fields=collect_fields,
                chapter_overrides=chapter_overrides,
                skip_boilerplate=skip_boilerplate,
                scope_to_selection=glossary_scope,
                # F6: emit a glossary calibration so a later translate reusing this
                # epub_id folds the (already-paid) Pass 1a/1b cost into its total.
                emit_calibration=True,
            )
            has_glossary = existing_valid_glossary(book_paths(paths.epub_id)) is not None
            # What this run cost. The standalone glossary job was the one PAID
            # job whose spend reached nothing the user can see: the calibration
            # record carried the figure, `job_state.cost_usd` stayed NULL, and
            # get_stats reads only the translate/polish summaries. With the term
            # pass on that is real money — $1.56 on an 11-slice book — with no
            # receipt anywhere in the app.
            #
            # `_running_cost_usd()` prices the aggregator `_run_glossary_as_phase`
            # bound to THIS task (emit_calibration=True installs one, and a
            # contextvar set inside an awaited coroutine is visible to its
            # caller). It returns None rather than a fabricated $0.00 when a
            # bucket is unpriced (D-230), and the key is then omitted entirely —
            # a NULL column reads as "no figure", a 0.0 would read as "free".
            #
            # Only `cost_usd`, not `glossary_cost_usd`: for this job kind they
            # are the same number, nothing reads the glossary column off a job
            # row (a later translate folds glossary spend from the CALIBRATION
            # record, keyed by epub_id), and a second unread copy is what drifts.
            from app.jobs import _running_cost_usd
            _cost = _running_cost_usd()
            await runner.set_state(
                job_id, status="complete", phase="done",
                phase_label="Glossary ready" if has_glossary else "No glossary extracted",
                epub_id=paths.epub_id, glossary_generated=has_glossary,
                finished_at=time.time(),
                **({"cost_usd": _cost} if _cost is not None else {}),
            )
            logger.info(
                "start_glossary: job %s done (epub_id=%s, glossary=%s, cost=%s)",
                job_id, paths.epub_id, has_glossary,
                f"${_cost:.4f}" if _cost is not None else "unpriced",
            )
        except asyncio.CancelledError:
            logger.info("glossary job %s interrupted by task cancellation", job_id)
            try:
                await runner.set_state(job_id, status="cancelled", phase="cancelled")
            except Exception:
                pass
            raise
        except Exception as exc:
            logger.exception("glossary job %s raised: %s", job_id, exc)
            try:
                await runner.set_state(
                    job_id, status="failed", error=str(exc),
                    error_traceback=traceback.format_exc(),
                )
            except Exception:
                pass

    _register_job(jobs, job_id, asyncio.create_task(_run()))


async def _upgrade_glossary_voice_style(
    runner,
    *,
    job_id: str,
    paths,
    existing: dict,
    target_language: str,
    style_model: str,
) -> bool:
    """Pass 1b-only upgrade: add voice & style to a glossary that lacks it.

    Fires from _run_glossary_as_phase in two cases.

    **Upgrade.** A book already has a glossary on disk (idempotency would
    normally skip all LLM work) but it has no voice_profile and this run asked
    for voice & style. Reuses the existing names/terms/idioms as the Pass 1b
    context — user edits are preserved and NOT re-extracted — and merges only
    the four style fields into the existing glossary dict, so user-set fields
    (formality, gender edits made later via the editor round-trip,
    name_renderings) survive untouched.

    **Voice only.** Auto-glossary is off and voice & style is on, so `existing`
    is a synthetic empty base and this is the entire glossary phase. MEASURED
    (docs/VOICE_PASS_DECOUPLING_INVESTIGATION.md §4): Pass 1b returns a complete
    profile from an empty FastGlossary on 3/3 books, first attempt, and finds
    its character names in the sample text. The glossary's contribution is
    narrow — it upgrades a descriptor to a proper name once or twice a book
    (`The Curator` → `Ulver`), which is why the empty base is a real option and
    not a degraded one.

    Returns True iff a glossary was written. Best-effort: any failure logs a
    warning, writes nothing, and returns False — on the upgrade path that
    leaves the existing glossary exactly as it was, and on the voice-only path
    it leaves no glossary, which the caller reports as voice_degraded. Never
    writes a terminal job status (same invariant as _run_glossary_as_phase).
    """
    from app.epub import extract_book_chapters
    from app.glossary import (
        PASS1B_FIELD_NAMES,
        PASS1B_SAMPLE_CHARS,
        FastGlossary,
        Glossary,
        GlossaryPassCancelled,
        build_style_analysis_realtime,
        select_representative_samples,
    )
    from app.storage import write_text_atomic

    await runner.set_state(
        job_id, phase="glossary_style",
        phase_label="Analyzing voice and style…",
    )

    try:
        chapters = extract_book_chapters(paths.source)
    except Exception as exc:
        logger.warning(
            "[%s] Voice upgrade: could not parse EPUB (%s) — keeping existing glossary",
            job_id, exc,
        )
        return False
    samples_text = select_representative_samples(chapters, max_chars=PASS1B_SAMPLE_CHARS)
    if not samples_text.strip():
        logger.warning(
            "[%s] Voice upgrade: no text in EPUB — keeping existing glossary",
            job_id,
        )
        return False

    try:
        fast = FastGlossary.model_validate({
            "names": existing.get("names") or [],
            "terms": existing.get("terms") or [],
            "idiomatic_phrases": existing.get("idiomatic_phrases") or [],
            "name_renderings": existing.get("name_renderings") or [],
        })
        style, _ = await build_style_analysis_realtime(
            samples_text, fast, style_model, target_language,
            failure_log_path=paths.root / "pass1_failures.log",
            # Same paid call as the full chain's Pass 1b, same cancel.
            should_stop=lambda: runner.is_cancelled(job_id),
        )
    except GlossaryPassCancelled:
        logger.info("[%s] Voice upgrade Pass 1b cancelled by user", job_id)
        await runner.set_state(job_id, status="cancelled", phase="cancelled")
        return False
    except Exception as exc:
        logger.warning(
            "[%s] Voice upgrade Pass 1b failed (%s) — keeping existing glossary",
            job_id, exc,
        )
        return False

    # Moved into app/glossary.py when the batch collector needed the identical
    # merge — see `merge_style_into_glossary` for why it is shared rather than
    # copied. Behaviour here is unchanged.
    from app.glossary import merge_style_into_glossary
    upgraded = merge_style_into_glossary(existing, style, style_model)

    try:
        Glossary.model_validate(upgraded)
    except Exception as exc:
        logger.warning(
            "[%s] Voice upgrade produced an invalid glossary (%s) — keeping existing",
            job_id, exc,
        )
        return False
    write_text_atomic(
        paths.glossary,
        json.dumps(upgraded, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "[%s] Voice & style done — %d character voice(s) written (%s)",
        job_id, len(upgraded.get("character_voices") or []),
        "merged into existing glossary" if (existing.get("names")
                                            or existing.get("terms"))
        else "voice-only glossary, no names or terms",
    )
    return True


async def _upgrade_glossary_names(
    runner,
    *,
    job_id: str,
    paths,
    existing: dict,
    target_language: str,
    fast_model: str,
    name_policy: str | None = None,
    deep_terms: bool = False,
    collect_fields: "list[str] | None" = None,
) -> bool:
    """Pass 1a-only upgrade: add names & terms to a glossary that has none.

    The mirror of `_upgrade_glossary_voice_style`, and it exists because that
    one had no counterpart. The idempotency rule below skips all LLM work when a
    valid glossary is on disk, with a single carve-out for adding voice — so
    once voice-only runs became possible (Auto-glossary off + Voice & style on),
    a book could reach a state that no later run could complete. Its own comment
    named the hazard in the other direction: *no flow ever retries voice
    extraction on the same epub_id*. The same was then true of names, and
    nothing said so.

    Detected by PROVENANCE, not by an empty list: `extracted_by["names"]` is
    written by every Pass 1a and by nothing else. All 67 glossaries in the
    reference library carry it, so no existing book can be misread as missing
    the pass — where "names is empty" would also match a real extraction that
    legitimately found nothing, and re-run it on every future job.

    Merges only the Pass 1a fields, so voice and formality survive — and within
    those four fields, entries carrying a `user_authored` mark survive too. That
    second half was missing: the assignment replaced names and terms wholesale,
    so ticking Auto-glossary on a glossary a person wrote deleted their list and
    charged them for the deletion (D-298 built the marks; nothing read them
    here).

    Returns True iff a glossary was written; never raises.
    """
    from app.epub import extract_book_chapters
    from app.glossary import (
        _PASS1A_FIELDS,
        Glossary,
        build_glossary_fast,
        merge_pass1a_preserving_authored,
        pass1a_fields_requested,
        select_pass1a_samples,
        surviving_authored_marks,
    )
    from app.glossary_occurrences import write_occurrences
    from app.storage import write_text_atomic

    await runner.set_state(
        job_id, phase="glossary_fast",
        phase_label="Extracting names and terms…",
    )
    try:
        chapters = extract_book_chapters(paths.source)
    except Exception as exc:
        logger.warning(
            "[%s] Names upgrade: could not parse EPUB (%s) — keeping existing glossary",
            job_id, exc,
        )
        return False
    book_text = "\n\n".join(chapters)
    if not book_text.strip():
        logger.warning("[%s] Names upgrade: no text in EPUB — keeping existing", job_id)
        return False

    try:
        fast = await build_glossary_fast(
            select_pass1a_samples(chapters, max_chars=150_000),
            fast_model, target_language,
            failure_log_path=paths.root / "pass1_failures.log",
            name_policy=name_policy,
            chapters=chapters,
            deep_terms=deep_terms,
            collect_fields=collect_fields,
            # G1 — every paid step of the extraction now honours this.
            should_stop=lambda: runner.is_cancelled(job_id),
        )
    except Exception as exc:
        logger.warning(
            "[%s] Names upgrade Pass 1a failed (%s) — keeping existing glossary",
            job_id, exc,
        )
        return False

    upgraded = dict(existing)
    dump = fast.model_dump(by_alias=True)
    # Still derived from _PASS1A_FIELDS rather than spelled out, and now
    # narrowed to what this upgrade actually ran — an upgrade that adds names
    # to a terms-only book must not also claim the idioms it skipped.
    _requested = set(pass1a_fields_requested(collect_fields))
    fast_fields = tuple(f for f, _ in _PASS1A_FIELDS if f in _requested)
    # Entries a person typed are kept and win their key; everything else is
    # replaced exactly as before. See merge_pass1a_preserving_authored — for a
    # glossary with no marks (every extracted one, and every one written before
    # session 216) this is the old wholesale assignment, unchanged.
    #
    # Narrowed to the fields that RAN, and that is load-bearing rather than
    # tidiness. The caller hands us `_owed` — the requested fields that lack
    # provenance — precisely so a book that already has terms does not pay for
    # the whole-book term pass again ($1.56 on the 11-slice book D-288
    # measured). So `fast` legitimately carries nothing for the fields it was
    # not asked for, and the merge returns all four regardless: assigning them
    # all writes an empty list over paid extraction output. It was unreachable
    # only while every stamp claimed all four and `_owed` therefore always fell
    # back to the whole request — an honest stamp is what makes it reachable,
    # so the two have to land together.
    _merged_1a = merge_pass1a_preserving_authored(existing, dump)
    upgraded.update({f: v for f, v in _merged_1a.items() if f in _requested})
    upgraded["user_authored"] = surviving_authored_marks(existing, upgraded)
    extracted_by = dict(existing.get("extracted_by") or {})
    for field in fast_fields:
        # Field-level provenance still says Pass 1a ran here, because it did.
        # Which individual entries a person owns is `user_authored`'s job, and
        # the two answer different questions — the idempotency rule reads this
        # one to decide whether the book still owes an extraction.
        extracted_by[field] = fast_model
    upgraded["extracted_by"] = extracted_by

    try:
        Glossary.model_validate(upgraded)
    except Exception as exc:
        logger.warning(
            "[%s] Names upgrade produced an invalid glossary (%s) — keeping existing",
            job_id, exc,
        )
        return False
    write_text_atomic(
        paths.glossary,
        json.dumps(upgraded, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # The editor ranks on these and they are keyed to the entries that just
    # appeared; without this the upgraded book opens in extraction order (E1).
    write_occurrences(paths.root, upgraded, chapters)
    logger.info(
        "[%s] Names upgrade done — %d name(s), %d term(s) merged into a "
        "glossary that had none",
        job_id, len(upgraded.get("names") or []), len(upgraded.get("terms") or []),
    )
    return True


async def _top_up_glossary_scope(
    runner,
    *,
    job_id: str,
    paths,
    existing: dict,
    have_scope: "frozenset[str]",
    missing: "frozenset[str]",
    target_language: str,
    fast_model: str,
    name_policy: str | None,
    deep_terms: bool,
    collect_fields: "list[str] | None",
    emit_calibration: bool,
    snap,
) -> dict:
    """Read the chapters a scoped glossary has not seen, and fold their names in.

    The other half of scoping a glossary to the chosen chapters. Without it the
    idempotency skip would hand the story read first's glossary to every later
    story of the book, and those would be translated with none of their own
    names — worse than an unscoped glossary, which is too big but never short.

    Pass 1a (and the term pass, when asked) runs on `missing` alone. Voice &
    style is not redone: it is one judgement, not a list, and the glossary
    already carries one. The merge is `merge_series_glossary` with the existing
    glossary as the seed, so everything already there, the reader's own edits
    included, wins every conflict; the fresh chapters only ADD.

    Order of writes: glossary, then scope. A failure between them leaves a
    glossary that already has the names and a record that says it does not,
    which costs one repeat top-up. The other order could record chapters as
    read whose names never reached the file.

    Raises GlossaryPhaseError when the extraction fails, like a fresh Pass 1a
    (D-209): the alternative is a chapter translated without its names while
    the run reports a glossary.
    """
    from app.epub import extract_book_chapters
    from app.glossary import (
        Glossary,
        build_glossary_fast,
        merge_series_glossary,
        pass1a_fields_requested,
        pass1a_provenance,
        select_pass1a_samples,
    )
    from app.glossary_occurrences import write_occurrences
    from app.jobs import GlossaryPhaseError, emit_inline_glossary_calibration
    from app.storage import write_glossary_scope, write_text_atomic

    await runner.set_state(
        job_id, phase="glossary_fast",
        phase_label="Extracting names and terms…",
    )
    try:
        chapters = extract_book_chapters(paths.source, only_ids=missing)
    except Exception as exc:
        raise GlossaryPhaseError(
            f"Could not read the book to build the glossary: {exc}"
        ) from exc
    new_scope = have_scope | missing
    if not "".join(chapters).strip():
        # Nothing to read in them (image pages, say). They are covered now in
        # the only sense that matters: there are no names in them to miss.
        write_glossary_scope(paths, new_scope)
        return existing

    logger.info(
        "[%s] glossary top-up: reading %d chapter(s) the glossary has not seen",
        job_id, len(missing),
    )
    started_at = time.time()
    snap_start = snap()
    try:
        fast = await build_glossary_fast(
            select_pass1a_samples(chapters, max_chars=150_000),
            fast_model, target_language,
            failure_log_path=paths.root / "pass1_failures.log",
            name_policy=name_policy,
            chapters=chapters,
            deep_terms=deep_terms,
            collect_fields=collect_fields,
            should_stop=lambda: runner.is_cancelled(job_id),
        )
    except Exception as exc:
        logger.warning("[%s] Glossary top-up failed (%s) — aborting translate", job_id, exc)
        raise GlossaryPhaseError(f"Glossary extraction failed: {exc}") from exc
    snap_after = snap()

    fresh = Glossary(
        names=fast.names,
        terms=fast.terms,
        idiomatic_phrases=fast.idiomatic_phrases,
        name_renderings=fast.name_renderings,
        extracted_by=pass1a_provenance(
            fast_model, produced=pass1a_fields_requested(collect_fields)),
    ).model_dump(by_alias=True)
    merged, report = merge_series_glossary(existing, fresh)
    try:
        Glossary.model_validate(merged)
    except Exception as exc:
        raise GlossaryPhaseError(
            f"The glossary top-up produced an invalid glossary: {exc}") from exc
    write_text_atomic(
        paths.glossary,
        json.dumps(merged, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_glossary_scope(paths, new_scope)
    try:
        # Counted over every chapter the glossary now covers, so the editor's
        # ranking describes the same text the glossary was built from.
        write_occurrences(
            paths.root, merged,
            extract_book_chapters(paths.source, only_ids=new_scope))
    except Exception as exc:  # the counts are display only
        logger.warning("[%s] could not recount glossary occurrences: %s", job_id, exc)

    if emit_calibration:
        emit_inline_glossary_calibration(
            paths=paths, job_id=job_id, target_language=target_language,
            fast_model=fast_model, style_model=fast_model,
            snap_pass1a_start=snap_start, snap_after_pass1a=snap_after,
            snap_after_pass1b=None,
            pass1a_wall=time.time() - started_at, pass1b_wall=None,
            pass1b_attempts=None, started_at=started_at,
        )
    logger.info(
        "[%s] glossary top-up: +%s new entries, %d conflict(s) kept as they were",
        job_id, report.total_added, len(report.conflicts),
    )
    return merged


async def _run_glossary_as_phase(
    runner,
    job_id: str,
    epub_id: str,
    target_language: str,
    fast_model: str = "claude-haiku-4-5-20251001",
    style_model: str = "claude-opus-4-8",
    run_style_pass: bool = True,
    run_fast_pass: bool = True,
    emit_calibration: bool = False,
    series_seed_epub_id: str | None = None,
    name_policy: str | None = None,
    deep_terms: bool = False,
    collect_fields: "list[str] | None" = None,
    chapter_overrides: "dict[str, bool] | None" = None,
    skip_boilerplate: bool = True,
    scope_to_selection: bool = False,
) -> None:
    """Two-pass glossary as a sub-phase of a translation job.

    INVARIANT: must never write status="complete" to job_id.
    The Rust subscribe_progress channel closes on any terminal status —
    status="complete" must only be written at the end of translate_book_job.

    `series_seed_epub_id` continues from an earlier volume's glossary
    (docs/SERIES_GLOSSARY_INVESTIGATION.md). Pass 1b is skipped for a seed that
    HAS a voice to hand down: the author's voice is a property of the series,
    not of the volume, and it is the expensive half (median $0.082/book, D-234).
    A seed qualifies on names OR terms OR voice, so a terminology-only one hands
    down no voice and this run makes its own (D-293 narrowed the skip; P8 made
    the run honour the narrowing).

    `run_fast_pass` is what the user's Auto-glossary toggle means on a series
    run, and it is the whole cost decision:

      True  — this volume is read too, and its own new names are merged on top
              of what carries over. One fixed-budget scan, a few cents.
      False — no extraction. The earlier volume's glossary is copied across
              verbatim, and that half is free. Names that first appear in this
              volume are absent from it (measured on one real series: 46 and 38
              such names in volumes two and three). Free END TO END only when
              there is also no voice to build: a terminology-only seed leaves
              `run_style_pass` on, and Pass 1b then runs after the carry-over.

    Not only meaningful together with a seed: no seed and no fast pass is the
    voice-only run, which MEASURED complete from an empty glossary. No seed, no
    fast pass and no voice is the bare registration the glossary editor needs.

    `deep_terms` is the user's Deep terms choice, forwarded to Pass 1a. It only
    means anything when the fast pass actually runs — a carry-over reads no text,
    so there is nothing to slice.

    `scope_to_selection` is the reader's "only the chapters I chose" choice. A
    fresh glossary then reads just the chapters this run translates
    (`chapter_overrides` + `skip_boilerplate`, decided exactly as the translate
    job decides them) and records them in `glossary_scope.json`. Whatever this
    run chose, a glossary that carries such a record is topped up when the run
    translates a chapter outside it: those chapters alone are read, and their
    names are folded in with the existing glossary winning every conflict. See
    docs/GLOSSARY_CHAPTER_SCOPE_INVESTIGATION.md.
    """
    from app.custom_endpoint import CUSTOM_PROVIDER, is_custom_model
    from app.epub import extract_book_chapters
    from app.glossary_occurrences import write_occurrences
    from app.glossary import (
        PASS1A_FIELD_NAMES,
        PASS1B_SAMPLE_CHARS,
        Glossary,
        GlossaryPassCancelled,
        build_glossary_fast,
        build_style_analysis_realtime,
        empty_glossary_base,
        glossary_work_owed,
        merge_glossaries,
        pass1a_fields_requested,
        pass1a_provenance,
        select_pass1a_samples,
        select_representative_samples,
    )
    from app.jobs import (
        GlossaryPhaseError,
        _install_usage_aggregator,
        apply_series_seed,
        emit_inline_glossary_calibration,
        resolve_series_seed,
        seed_carries_voice,
    )
    from app.storage import (
        book_paths,
        existing_valid_glossary,
        read_glossary_scope,
        write_glossary_scope,
        write_text_atomic,
    )
    from app.usage_aggregator import current_aggregator

    paths = book_paths(epub_id)

    # Continuing a series inherits the voice along with the terminology, so the
    # style pass is off regardless of what the caller asked for. Kept as one
    # assignment at the top so every `run_style_pass` check below — including
    # the voice-upgrade branch in the idempotency skip — sees the same answer.
    #
    # ONLY when the seed has a voice to hand down. A seed qualifies on names OR
    # terms OR voice, so a fast-only glossary could be picked and this line would
    # then skip the pass the user asked for in favour of inheriting nothing —
    # under a UI note reading "Inherited from the earlier book". 5 of the 68
    # seedable books in the reference library are that shape. See
    # `seed_carries_voice`, and note the frontend gates its lock on the same
    # `voice_style` flag the picker row already shows.
    if series_seed_epub_id and seed_carries_voice(series_seed_epub_id):
        run_style_pass = False

    # F6: the realtime translate + glossary-editor paths don't install a usage
    # aggregator (translate_book_job installs its own fresh one AFTER this phase,
    # so the Pass 1a/1b tokens would be dropped). Self-install one when the caller
    # asked for a calibration record and none is bound; batch installs its own and
    # hands off via submit_usage instead (emit_calibration stays False there). The
    # snap_* below feed emit_inline_glossary_calibration for clean per-pass cost.
    if emit_calibration and current_aggregator() is None:
        _install_usage_aggregator()

    def _snap() -> dict:
        _agg = current_aggregator()
        return _agg.snapshot() if _agg is not None else {}

    _snap_1a_start: dict = {}
    _snap_after_1a: dict = {}
    _gloss_started_at: float | None = None
    _t_after_1a: float | None = None

    # Idempotency: skip all LLM work if a valid glossary already exists on disk
    # (covers retries and jobs interrupted mid-translate that left a good glossary).
    # Exception: when voice & style was requested but the existing glossary has
    # no voice_profile (an earlier Pass 1b failed → fast-only fallback, or deep
    # analysis was off on the original run), run a Pass 1b-only upgrade instead
    # of skipping — without it a degraded glossary is frozen forever for this
    # book (no flow ever retries voice extraction on the same epub_id).
    existing = existing_valid_glossary(paths)
    if existing is not None and run_fast_pass:
        # The top-up. Only a glossary that says which chapters it read can owe
        # one; a whole-book glossary (no record) never does. Whether THIS run
        # asked for a scoped glossary does not matter: a reader coming back for
        # the next story with the box unticked must still get that story's
        # names, and must not be billed for re-reading the whole book to get them.
        have_scope = read_glossary_scope(paths)
        if have_scope is not None:
            from app.jobs import chapter_ids_to_translate
            try:
                want = chapter_ids_to_translate(
                    paths.source, chapter_overrides, skip_boilerplate)
            except Exception as exc:
                raise GlossaryPhaseError(
                    f"Could not read the book to build the glossary: {exc}"
                ) from exc
            missing = want - have_scope
            if missing:
                existing = await _top_up_glossary_scope(
                    runner, job_id=job_id, paths=paths, existing=existing,
                    have_scope=have_scope, missing=missing,
                    target_language=target_language, fast_model=fast_model,
                    name_policy=name_policy, deep_terms=deep_terms,
                    collect_fields=collect_fields,
                    emit_calibration=emit_calibration, snap=_snap,
                )
    if existing is not None:
        # Two carve-outs, not one. The voice half has been here since a failed
        # Pass 1b could freeze a book on a fast-only glossary. The names half is
        # its mirror, and became necessary the moment a run could produce a
        # voice-only glossary: without it, "Auto-glossary off + Voice & style
        # on" wrote a glossary that no later run could ever complete, because
        # this block skipped everything on seeing a valid file.
        #
        # `extracted_by["names"]` is the marker, not an empty list — see
        # _upgrade_glossary_names for why the list is the wrong probe.
        needs_names, needs_voice = glossary_work_owed(
            existing, run_fast_pass=run_fast_pass, run_style_pass=run_style_pass,
            requested_fields=collect_fields)
        if not needs_names and not needs_voice:
            logger.info("[%s] glossary already on disk for %s — skipping", job_id, epub_id)
            return
        # P10: an upgrade is a paid pass like any other, and this block returned
        # without a receipt for either half. `_upgrade_glossary_names` is a full
        # Pass 1a INCLUDING the term pass — $1.56 on the 11-slice book D-288
        # measured — so this is the larger of the two omissions, not the smaller.
        # Snapshots around each half so the record attributes the spend to the
        # pass that made it rather than to whichever model is named first.
        _upg_started_at = time.time()
        _snap_upg_start = _snap()
        _snap_after_names: dict | None = None
        _t_after_names: float | None = None
        if needs_names:
            logger.info(
                "[%s] glossary on disk for %s has no Pass 1a — running a "
                "names & terms upgrade", job_id, epub_id,
            )
            # Repair only what is MISSING, not everything requested. A book
            # that already has terms and is now being given names must not pay
            # for the whole-book term pass a second time — $1.56 on the
            # 11-slice book D-288 measured. Falls back to the full request when
            # nothing is identifiably missing, so the reachable case today (a
            # voice-only or hand-written glossary, where all four are owed) is
            # unchanged.
            _eb_now = existing.get("extracted_by") or {}
            _requested = (collect_fields if collect_fields
                          else list(PASS1A_FIELD_NAMES))
            _owed = [f for f in _requested if f not in _eb_now] or _requested
            if await _upgrade_glossary_names(
                runner, job_id=job_id, paths=paths, existing=existing,
                target_language=target_language, fast_model=fast_model,
                name_policy=name_policy,
                deep_terms=deep_terms and "terms" in _owed,
                collect_fields=_owed,
            ):
                # Re-read: the voice step below merges onto the file, and using
                # the pre-upgrade dict would write the names straight back out.
                existing = existing_valid_glossary(paths) or existing
                # The upgrade read the whole book, so no chapter is owed a
                # top-up any more.
                write_glossary_scope(paths, None)
            _snap_after_names = _snap()
            _t_after_names = time.time()
        if needs_voice:
            logger.info(
                "[%s] glossary on disk for %s lacks voice profile and deep analysis "
                "is on — running Pass 1b-only voice upgrade", job_id, epub_id,
            )
            await _upgrade_glossary_voice_style(
                runner, job_id=job_id, paths=paths, existing=existing,
                target_language=target_language, style_model=style_model,
            )
        if emit_calibration:
            # Adds to what the book already paid rather than replacing it —
            # `_glossary_calibration_totals` sums every glossary record, which
            # is the half of this fix that had to land first. Under the old
            # newest-wins read this write would have made things worse: a $0.08
            # voice upgrade shadowing a $1.56 extraction is a wrong number where
            # the missing emit only left an incomplete one.
            emit_inline_glossary_calibration(
                paths=paths, job_id=job_id, target_language=target_language,
                fast_model=fast_model, style_model=style_model,
                snap_pass1a_start=_snap_upg_start if needs_names else None,
                snap_after_pass1a=(_snap_after_names
                                   if _snap_after_names is not None
                                   else _snap_upg_start),
                snap_after_pass1b=_snap() if needs_voice else None,
                pass1a_wall=((_t_after_names - _upg_started_at)
                             if _t_after_names else None),
                pass1b_wall=((time.time() - (_t_after_names or _upg_started_at))
                             if needs_voice else None),
                pass1b_attempts=None,
                started_at=_upg_started_at,
            )
        return

    # From here on there is no valid glossary, so any scope record on disk
    # describes a glossary that is gone. Cleared first: the Pass 1a path below
    # writes a new one when this run is scoped, and every other path builds a
    # glossary that is either whole-book or has no names to scope.
    write_glossary_scope(paths, None)

    # Check the seed before anything is paid for: a seed that has gone missing
    # or belongs to another language must stop the run here, not after Pass 1a's
    # bill. SeriesSeedError propagates — falling back to a from-scratch glossary
    # would produce exactly the drift the user chose the feature to avoid.
    if series_seed_epub_id:
        resolve_series_seed(series_seed_epub_id, target_language)

    # ── Auto-glossary off: three different runs, not one ─────────────────────
    # This branch used to be a single case. It is three, and conflating them is
    # what made "Voice & style" look like it needed a glossary — and then, once
    # the seed arrived, what let a seed throw the voice pass away.
    if not run_fast_pass:
        # (a) Carry-over. The user turned Auto-glossary off on a series run, so
        # this volume is not read and no extraction is charged. Happens before
        # the EPUB is even opened — which also means an unparseable book can't
        # fail a run that needs nothing from it.
        carried: dict | None = None
        if series_seed_epub_id:
            await runner.set_state(
                job_id, phase="glossary_series",
                phase_label="Carrying over the earlier book's glossary…",
            )
            carried = apply_series_seed(
                paths, series_seed_epub_id, None, target_language)
            if not run_style_pass:
                logger.info(
                    "[%s] Series carry-over only (Auto-glossary off) — no glossary pass run",
                    job_id,
                )
                return
            # Otherwise fall through to the voice pass. This used to return
            # unconditionally, and that was P8
            # (docs/POST_0_3_0_BUGHUNT_INVESTIGATION.md): the gate at the top of
            # this function has ALREADY switched `run_style_pass` off when the
            # seed has a voice to hand down, so still holding True here means it
            # does not — and the UI note shown for exactly that seed shape
            # (`glossary.series.voiceNotInherited`) reads "this run does its own
            # if you leave this on". It did not. 5 of the 68 seedable books in
            # the reference library carry terminology only, one of them the
            # obvious first volume of a saga.

        # (b) Nothing to read — and that is now a thing to ask for, not a
        # defect. It was written as a warning back when every caller gated on
        # `auto_glossary or seed or deep_analysis` and this could only be
        # reached by mistake. "Write the glossary yourself" reaches it on
        # purpose: registering the book IS the work, because the editor can
        # only save against a registered book and nothing else registers one
        # without reading it. Returning here leaves no glossary.json behind
        # — deliberately, since an empty one would make the book seedable in
        # list_series_seeds and light the Library's glossary badge on the
        # strength of a run that opened nothing.
        elif not run_style_pass:
            logger.info(
                "[%s] No pass requested — the book is registered and the "
                "glossary is the user's to write", job_id,
            )
            return

        # (c) The voice pass, on its own. Either from nothing — MEASURED as
        # fully functional on an empty glossary
        # (docs/VOICE_PASS_DECOUPLING_INVESTIGATION.md §4), and the resulting
        # glossary has names=[] and terms=[]: schema-valid, with
        # `_format_glossary` emitting the voice sections and no orphan
        # NAMES & TERMS header — or from the glossary just carried over, which
        # is strictly the better base: Pass 1b gets the inherited names as
        # context, the same way it gets this volume's fresh ones on the full
        # path.
        #
        # The custom-endpoint preflight below is inside the Pass 1a section and
        # would be skipped entirely on this path, so a user's own server that
        # is simply not running would surface several minutes of backoff later
        # as "Pass 1b failed" rather than "nothing answered at …" (D-262).
        if is_custom_model(style_model):
            from app.model_preflight import ModelUnavailableError, assert_models_live
            try:
                await assert_models_live([(style_model, CUSTOM_PROVIDER)],
                                         want_batch=False)
            except ModelUnavailableError as exc:
                logger.warning("[%s] Voice-only preflight failed: %s", job_id, exc)
                raise GlossaryPhaseError(str(exc)) from exc

        _voice_started_at = time.time()
        _snap_before_1b = _snap()
        wrote = await _upgrade_glossary_voice_style(
            runner, job_id=job_id, paths=paths,
            # name_policy is user-set and reaches every name in the book,
            # including the ones no list ever captured (D-249) — so it belongs
            # on a voice-only glossary exactly as much as on a full one. On the
            # seed path it is already on the carried glossary (the seed's own
            # value wins, and `series_merge.json` reports that override).
            # Extracted to app/glossary.py when the batch collector needed the
            # same base — `Glossary` requires names and terms, so a voice-only
            # run cannot start from {}. Unchanged in content.
            existing=(carried if carried is not None
                      else empty_glossary_base(name_policy)),
            target_language=target_language, style_model=style_model,
        )
        _t_after_1b = time.time()
        if wrote and series_seed_epub_id:
            # Re-merge, the same way the full path re-merges after Pass 1b. The
            # voice upgrade writes its four style fields over whatever base it
            # was handed, so a seed carrying cultural notes but no voice profile
            # would lose them — 0 of the 69 glossaries in the reference library
            # are that shape (they come out of the same pass), so this keeps the
            # seed-wins rule honest rather than correcting anything observed.
            # `merge_series_glossary` merges `extracted_by` fresh-first, so the
            # style provenance just written survives the second pass.
            final = existing_valid_glossary(paths)
            if final is not None:
                apply_series_seed(
                    paths, series_seed_epub_id, final, target_language)
        if not wrote:
            # Same semantics as the Pass 1b failure on the full path: the run
            # continues without, and the flag keeps a banner up saying the step
            # that was paid for did not produce anything. NOT an abort — D-209's
            # abort is about Pass 1a, where the alternative is a whole book
            # translated with drifting names; here the alternative is exactly
            # what Auto-glossary off already means. On the seed path the carried
            # glossary is still on disk and still complete as terminology; what
            # is missing is the voice this run promised to build itself.
            try:
                await runner.set_state(job_id, voice_degraded=True)
            except Exception:
                pass
        if emit_calibration:
            # P9. This branch used to return without a calibration record, and
            # that record is the ONLY channel by which glossary spend reaches a
            # book's displayed cost: `_attach_glossary_stats` returns its input
            # unchanged when `_load_glossary_calibration` finds nothing. On the
            # realtime translate path the tokens are then billed to an
            # aggregator this phase installed for itself and which dies with it,
            # because translate_book_job installs a fresh one afterwards — so
            # the voice pass was paid for and appeared nowhere. Under-reporting,
            # the D-288 family.
            #
            # `snap_pass1a_start=None` rather than a pair of equal snapshots: an
            # all-zero pass1a naming the extraction model would say the pass ran
            # and cost nothing, which is the D-230 falsehood in a different
            # column. Emitted even when `wrote` is False — a Pass 1b that failed
            # after several attempts still spent money, and that is exactly when
            # the user most needs to see where it went.
            emit_inline_glossary_calibration(
                paths=paths, job_id=job_id, target_language=target_language,
                fast_model=fast_model, style_model=style_model,
                snap_pass1a_start=None,
                snap_after_pass1a=_snap_before_1b,
                snap_after_pass1b=_snap(),
                pass1a_wall=None,
                pass1b_wall=_t_after_1b - _voice_started_at,
                pass1b_attempts=None,
                started_at=_voice_started_at,
            )
        logger.info(
            "[%s] Voice & style (Auto-glossary off, %s) — wrote=%s", job_id,
            "on the inherited glossary" if series_seed_epub_id
            else "no names or terms", wrote,
        )
        return

    # ── Pass 1a: fast extraction ─────────────────────────────────────────────
    await runner.set_state(
        job_id, phase="glossary_fast",
        phase_label="Extracting names and terms…",
    )

    # This phase runs BEFORE translate_book_job, so its preflight (jobs.py,
    # "_preflight") has not happened yet — a custom endpoint that is simply not
    # running would otherwise be discovered here, several minutes of backoff
    # into the first Pass 1a call, and reported as "Glossary extraction failed"
    # rather than "nothing answered at http://localhost:11434/v1". Only the
    # custom family is checked: every built-in model is covered by the existing
    # preflight further down, and duplicating it here would add a live probe to
    # every ordinary run.
    if is_custom_model(fast_model) or (run_style_pass and is_custom_model(style_model)):
        from app.model_preflight import ModelUnavailableError, assert_models_live
        _gloss_preflight = [
            (m, CUSTOM_PROVIDER)
            for m in ({fast_model} | ({style_model} if run_style_pass else set()))
            if is_custom_model(m)
        ]
        try:
            await assert_models_live(_gloss_preflight, want_batch=False)
        except ModelUnavailableError as exc:
            logger.warning("[%s] Glossary preflight failed: %s", job_id, exc)
            raise GlossaryPhaseError(str(exc)) from exc

    fresh_scope: "frozenset[str] | None" = None
    try:
        if scope_to_selection:
            from app.jobs import chapter_ids_to_translate
            fresh_scope = chapter_ids_to_translate(
                paths.source, chapter_overrides, skip_boilerplate)
        chapters = extract_book_chapters(paths.source, only_ids=fresh_scope)
    except Exception as exc:
        # D-209: the user asked for a glossary and the book can't even be read to
        # build one — abort the whole translate rather than silently translating
        # without it. Mirrors preview's PreviewGlossaryError.
        logger.warning("[%s] Could not parse EPUB for glossary: %s — aborting translate", job_id, exc)
        raise GlossaryPhaseError(
            f"Could not read the book to build the glossary: {exc}"
        ) from exc
    if fresh_scope is not None:
        logger.info(
            "[%s] glossary scoped to the chosen chapters: %d of the book's "
            "spine documents", job_id, len(fresh_scope),
        )

    book_text = "\n\n".join(chapters)
    if not book_text.strip():
        # Not an error — the book has no extractable prose to mine for names.
        # Proceed without a glossary (valid no-op, same carve-out as preview).
        logger.warning("[%s] No text in EPUB — running without glossary", job_id)
        return

    pass1a_input = select_pass1a_samples(chapters, max_chars=150_000)
    _snap_1a_start = _snap()
    _gloss_started_at = time.time()
    try:
        fast = await build_glossary_fast(
            pass1a_input, fast_model, target_language,
            failure_log_path=paths.root / "pass1_failures.log",
            name_policy=name_policy,
            chapters=chapters,          # whole book — feeds the candidate pass
            deep_terms=deep_terms,      # and the chunked term pass, when asked
            collect_fields=collect_fields,
            # G1 — every paid step of the extraction now honours this.
            should_stop=lambda: runner.is_cancelled(job_id),
        )
    except Exception as exc:
        # D-209: Pass 1a errored (e.g. a provider 503 that outlived translator.py's
        # backoff). Abort the whole translate instead of quietly translating the
        # entire book with no glossary — names/terms would drift between chapters
        # and nothing would tell the user the step they paid for silently no-op'd.
        logger.warning("[%s] Pass 1a failed (%s) — aborting translate", job_id, exc)
        raise GlossaryPhaseError(
            f"Glossary extraction failed: {exc}"
        ) from exc
    _snap_after_1a = _snap()
    _t_after_1a = time.time()

    # Write fast-only glossary atomically so a Pass 1b failure leaves a
    # usable single-pass glossary on disk.
    fast_only = Glossary(
        names=fast.names,
        terms=fast.terms,
        idiomatic_phrases=fast.idiomatic_phrases,
        name_renderings=fast.name_renderings,  # N2 — survive a Pass 1b failure
        name_policy=name_policy,               # user-set: survive it too
        # ditto — and it is what a later Continue reads instead of the toggle,
        # which is the D-299 shape this field exists to close.
        collect_fields=collect_fields,
        # Only what this run asked for: a terms-only book must not come out
        # claiming an extraction of names it declined and was never billed for.
        extracted_by=pass1a_provenance(
            fast_model, produced=pass1a_fields_requested(collect_fields)),
    )
    # The scope BEFORE the glossary. The other order has a window where a
    # glossary built from one story sits on disk claiming to be whole-book, and
    # a failure in that window would leave every later story without its names.
    # This order's failure is a record with no glossary, which the next run
    # clears (above) before it builds one.
    write_glossary_scope(paths, fresh_scope)
    write_text_atomic(
        paths.glossary,
        json.dumps(fast_only.model_dump(by_alias=True), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "[%s] Pass 1a done: %d names, %d terms, %d idioms",
        job_id, len(fast.names), len(fast.terms), len(fast.idiomatic_phrases),
    )
    # Counted here, where `chapters` is already in memory, so the review editor
    # can rank what it shows. Written after the fast-only glossary too: if Pass
    # 1b fails, this file is the final one and the editor still opens on it.
    write_occurrences(paths.root, fast_only.model_dump(by_alias=True), chapters)

    # ── Series merge ─────────────────────────────────────────────────────────
    # After Pass 1a, before Pass 1b's early return: the merge needs this
    # volume's fresh names, and it supplies the voice the skipped pass would
    # have built. Writes the merged glossary over the fast-only one.
    if series_seed_epub_id:
        await runner.set_state(
            job_id, phase="glossary_series",
            phase_label="Carrying over the earlier book's glossary…",
        )
        merged_seed = apply_series_seed(
            paths, series_seed_epub_id,
            fast_only.model_dump(by_alias=True),
            target_language,
        )
        # Re-count over the MERGED glossary. The count above was written from
        # the fresh pass, and the merge has just added the earlier volume's
        # entries to the file the editor reads — so without this every carried
        # entry reaches the review screen with no count at all. Measured on the
        # one real series run: 57 names and 15 terms uncounted, of which eight
        # terms do reach the prompt (`autarch` x129 among them) yet show no
        # badge, the tab counts read 19/52 against a true 27/86, and the 22
        # carried names occurring ZERO times in this volume display as *common*
        # while live one-offs fold away as rare — the editor reads a missing
        # count as `?? Infinity` there and as `?? 0` when sorting.
        #
        # It has to be here rather than left to the frontend: `loadOccurrences`
        # backfills only when the file is ABSENT, so an incomplete one is not
        # self-healing. And a series run force-enables the review screen under
        # "Turned on so you can see what carried over" — the one screen the
        # feature points at was the one screen without the data.
        #
        # Costs one more pass over `chapters` (already in memory): ~3.7 ms per
        # entry, so well under a second on any glossary this side of a ten-volume
        # saga. Docs: SERIES_CARRYOVER_FILTER_INVESTIGATION.md F1.
        write_occurrences(paths.root, merged_seed, chapters)

    # ── Pass 1b: style analysis ──────────────────────────────────────────────
    if not run_style_pass:
        logger.info("[%s] Voice & style analysis skipped (run_style_pass=False)", job_id)
        if emit_calibration:
            emit_inline_glossary_calibration(
                paths=paths, job_id=job_id, target_language=target_language,
                fast_model=fast_model, style_model=style_model,
                snap_pass1a_start=_snap_1a_start, snap_after_pass1a=_snap_after_1a,
                snap_after_pass1b=None,
                pass1a_wall=(_t_after_1a - _gloss_started_at)
                            if (_t_after_1a and _gloss_started_at) else None,
                pass1b_wall=None, pass1b_attempts=None,
                started_at=_gloss_started_at,
            )
        return

    await runner.set_state(
        job_id, phase="glossary_style",
        phase_label="Analyzing voice and style…",
    )

    samples_text = select_representative_samples(chapters, max_chars=PASS1B_SAMPLE_CHARS)
    try:
        style, _pass1b_attempts = await build_style_analysis_realtime(
            samples_text, fast, style_model, target_language,
            failure_log_path=paths.root / "pass1_failures.log",
            # The single most expensive call in the chain, and until 2026-08-11
            # the only paid step that ignored a cancel — a user cancelled and
            # watched the run start this pass anyway.
            should_stop=lambda: runner.is_cancelled(job_id),
        )
    except GlossaryPassCancelled:
        # A cancel is not a failure. Falling into the handler below would raise
        # the "voice & style couldn't be built" banner for a run the user chose
        # to stop, and would stamp voice_degraded on the book.
        logger.info("[%s] Pass 1b cancelled by user", job_id)
        await runner.set_state(job_id, status="cancelled", phase="cancelled")
        return
    except Exception as exc:
        logger.warning("[%s] Pass 1b failed (%s) — using fast-only glossary", job_id, exc)
        # Persistent flag so the translate run that chains off this glossary can
        # keep a banner up: voice & style was requested (and paid for) but
        # couldn't be built, and translation continues with names/terms only.
        # Merges into the job row's extra; the per-chapter writes below never
        # clear it (fix 15 / D-192 Nc).
        try:
            await runner.set_state(job_id, voice_degraded=True)
        except Exception:
            pass
        if emit_calibration:
            # Pass 1a spend only — 1b raised before contributing (pass1b=None).
            emit_inline_glossary_calibration(
                paths=paths, job_id=job_id, target_language=target_language,
                fast_model=fast_model, style_model=style_model,
                snap_pass1a_start=_snap_1a_start, snap_after_pass1a=_snap_after_1a,
                snap_after_pass1b=None,
                pass1a_wall=(_t_after_1a - _gloss_started_at)
                            if (_t_after_1a and _gloss_started_at) else None,
                pass1b_wall=None, pass1b_attempts=None,
                started_at=_gloss_started_at,
            )
        return

    merged = merge_glossaries(fast, style, fast_model, style_model,
                            name_policy=name_policy,
                            collect_fields=collect_fields)
    final = merged.model_dump(by_alias=True)
    if series_seed_epub_id:
        # Reachable only since Pass 1b stopped being unconditionally off on a
        # series run (see the top of this function). `merge_glossaries` builds
        # from THIS volume's Pass 1a object, not from the file on disk, so
        # writing it out here would silently overwrite the carry-over performed
        # a hundred lines ago and hand the user a volume with no inherited
        # terminology at all.
        #
        # Re-merging rather than patching is deliberate: the merge is always
        # seed × fresh, never file × fresh, so applying it a second time with
        # the *complete* fresh glossary is exactly equivalent to having applied
        # it once at the end. The seed still wins every collision, and this
        # volume's voice lands in the fields the seed left empty — which is the
        # whole reason Pass 1b was allowed to run. It also rewrites
        # `series_merge.json`, and that second report is the accurate one: the
        # first was written before the voice fields existed.
        final = apply_series_seed(
            paths, series_seed_epub_id, final, target_language,
        )
    else:
        write_text_atomic(
            paths.glossary,
            json.dumps(final, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    write_occurrences(paths.root, final, chapters)
    logger.info("[%s] Pass 1b done — merged glossary written to disk", job_id)
    if emit_calibration:
        _t_after_1b = time.time()
        emit_inline_glossary_calibration(
            paths=paths, job_id=job_id, target_language=target_language,
            fast_model=fast_model, style_model=style_model,
            snap_pass1a_start=_snap_1a_start, snap_after_pass1a=_snap_after_1a,
            snap_after_pass1b=_snap(),
            pass1a_wall=(_t_after_1a - _gloss_started_at)
                        if (_t_after_1a and _gloss_started_at) else None,
            pass1b_wall=(_t_after_1b - _t_after_1a) if _t_after_1a else None,
            pass1b_attempts=_pass1b_attempts,
            started_at=_gloss_started_at,
        )


async def _run_polish_as_phase(
    runner,
    job_id: str,
    epub_id: str,
    target_language: str,
    model: str,
    translate_output_path: str,
    intensity: str = "standard",
    custom_instructions: str = "",
    bilingual_mode: bool = False,
    bilingual_order: str = "translation_first",
    temperature: float = 1.0,
    include_colophon: bool = False,
) -> None:
    """Polish phase: runs after translate_book_job(final=False).

    INVARIANT: this function MUST write status="complete" — it is the
    terminal phase when polish_mode="auto". The Rust subscribe_progress
    channel waits for the first terminal status write to close.
    """
    from app.jobs import polish_book_job_source_aware
    from app.storage import book_paths

    paths = book_paths(epub_id)

    # No glossary gate — the third instance of the same false premise, and the
    # only one that failed quietly. "Polish requires the glossary for
    # terminology consistency" was never true: `_polish_prompt_glossary`
    # returns None and polish runs on the freeze list's no-glossary branch. A
    # user who asked for translate+polish on an Auto-glossary-off book got a
    # run marked complete with the UNPOLISHED file as its output and one
    # warning line in a log they never see. See `_handle_start_polish`.

    await runner.set_state(
        job_id, phase="polishing",
        phase_label="Polishing…",
    )

    await polish_book_job_source_aware(
        runner,
        job_id=job_id,
        epub_id=epub_id,
        target_language=target_language,
        intensity=intensity,
        model=model,
        custom_instructions=custom_instructions,
        bilingual_mode=bilingual_mode,
        bilingual_order=bilingual_order,
        temperature=temperature,
        include_colophon=include_colophon,
    )


async def _handle_start_batch(runner, jobs: dict, payload: dict) -> None:
    """Spin up translate_book_batch_job in a background task.

    Unlike _handle_start, returns immediately after submission — finalization
    is driven by _poll_loop.  output_path is required (save dialog must be
    shown before submit since the user may not be present at finalization).
    """
    from app.jobs import (
        _install_usage_aggregator,
        persist_glossary_submit_usage,
        translate_book_batch_job,
    )
    from app.models import default_glossary_model_for
    from app.storage import (
        book_paths,
        invalidate_changed_chapter_overrides,
        invalidate_chapters_for_retranslate,
        new_book,
        persist_book_chapter_overrides,
    )

    job_id = payload["job_id"]
    epub_id_in = payload.get("epub_id") or None
    epub_path_str = payload.get("epub_path")
    epub_path = Path(epub_path_str) if epub_path_str else None
    target = await _require_target_language(runner, job_id, payload, cmd="start_batch")
    if target is None:
        return
    model = payload["model"]
    glossary_mode = payload.get("glossary_mode", "off")
    output_path = Path(payload["output_path"])
    # deep_analysis=True (default): run Pass 1b voice/style analysis.
    # deep_analysis=False: skip Pass 1b, use fast-only glossary.
    #
    # The DEFAULT tracks Auto-glossary, and that is load-bearing. Voice & style
    # can now run with no Pass 1a at all, so this flag alone is enough to fire
    # the glossary phase — and a client that sends glossary_mode="off" without
    # naming deep_analysis (every pre-session-211 payload) meant "no glossary
    # work", not "spend on a voice pass I never asked for". Defaulting to True
    # here was harmless only while the phase gate ignored it.
    deep_analysis: bool = bool(
        payload.get("deep_analysis", glossary_mode == "auto"))
    series_seed_epub_id = payload.get("series_seed_epub_id") or None
    # Capture the user's Auto-glossary choice BEFORE relabelling glossary_mode
    # below — the relabel would otherwise read back as "not auto" and silently
    # turn the extraction off on exactly the runs that asked for it.
    auto_glossary = glossary_mode == "auto"
    # Record what the run actually did, not what the toggle said. A carry-over
    # run has glossary_mode="off" on the wire yet translates against a full
    # glossary — leaving it "off" would put a false "no glossary" in the side
    # panel and in the colophon of a book that had one.
    if series_seed_epub_id:
        glossary_mode = "series" if auto_glossary else "series-carry"
    glossary_fast_model: str | None = payload.get("glossary_fast_model") or None
    glossary_style_model: str | None = payload.get("glossary_style_model") or None
    name_policy: str | None = payload.get("name_policy") or None
    deep_terms: bool = bool(payload.get("deep_terms", False))
    collect_fields = _parse_collect_fields(payload)
    bilingual_mode: bool = bool(payload.get("bilingual_mode", False))
    bilingual_order: str = payload.get("bilingual_order", "translation_first")
    translate_temperature = _parse_temperature(payload, "translate_temperature", None, job_id)
    skip_boilerplate: bool = bool(payload.get("skip_boilerplate", True))
    include_colophon: bool = bool(payload.get("include_colophon", False))
    review_translation: bool = bool(payload.get("review_translation", False))
    review_model = payload.get("review_model") or None
    chapter_overrides = _parse_chapter_overrides(payload)
    glossary_scope: bool = bool(payload.get("glossary_scope", False))
    retranslate_ids = _parse_retranslate_ids(payload)
    translate_custom_instructions: str = payload.get("translate_custom_instructions", "")

    if epub_id_in:
        paths = book_paths(epub_id_in)
        if not paths.source.exists():
            logger.error("start_batch: unknown epub_id=%s (source missing)", epub_id_in)
            await runner.set_state(
                job_id, status="failed",
                error=f"Unknown book (epub_id={epub_id_in}); source missing",
            )
            return
    else:
        data = await _validate_and_read_epub_upload(
            runner, job_id, epub_path, cmd="start_batch",
            resplit_boundaries=_parse_resplit_boundaries(payload))
        if data is None:
            return
        paths = new_book(epub_path.name, data, epub_path)
    logger.info(
        "start_batch: job_id=%s epub_id=%s model=%s target=%s reused=%s",
        job_id, paths.epub_id, model, target, bool(epub_id_in),
    )
    # Refuse a second job on this book, and claim the slot, BEFORE the reuse
    # chapter-override invalidation below deletes a still-running job's paid
    # chapter files / clobbers its persisted selection (F2). A fresh upload has
    # a brand-new epub_id, so the guard is a no-op there.
    if await _refuse_if_book_busy(runner, job_id, paths.epub_id, cmd="start_batch"):
        return
    if await _refuse_if_output_claimed(runner, job_id, output_path, cmd="start_batch"):
        return

    # Mark the book busy NOW — synchronously, before the invalidation below,
    # before scheduling _run and before the (possibly minutes-long) glossary
    # phase. get_running_job_for_epub matches status='running' + epub_id only,
    # so without this the row's status stays unset through the entire glossary
    # phase, leaving _refuse_if_book_busy blind and letting a second start on
    # the same book run a second paid job.
    await runner.set_state(
        job_id, status="running", epub_id=paths.epub_id, phase="starting",
        output_path_claim=str(output_path) if output_path else None,  # D-703
        # Which passes this run will actually pay for. Persisted because the
        # quit-and-reopen restore rebuilds the journey's stations from a
        # JobConfig and had nothing to rebuild it FROM — it hardcoded
        # glossary "auto" / voice off, so a default (opt-in, D-303) run came
        # back with a green ✓ on a names-and-terms pass that never ran, and a
        # voice pass that did run had no station at all (part 10, R2). Same
        # rule as the live config: what the engine will DO, not what the
        # toggle said.
        journey={
            "glossary": auto_glossary,
            "voice": deep_analysis,
            "series": bool(series_seed_epub_id),
            "reviewer": review_translation,
            "bilingual": bilingual_mode,
        },
        # See _handle_start.
        cost_estimate_usd=_parse_cost_estimate(payload, job_id),
    )

    # A reuse run may have chapter files on disk from the previous run; drop the
    # ones whose picker selection changed so the loop re-processes them under the
    # new choice (mirrors _handle_start). Runs BEFORE persist so it can read the
    # previous selection. No-op on a fresh book (empty chapters/).
    if epub_id_in:
        invalidate_changed_chapter_overrides(paths, chapter_overrides)
        # Mirrors _handle_start — see there for why an explicit list is needed
        # on top of the override diff.
        if retranslate_ids:
            _n = invalidate_chapters_for_retranslate(paths, retranslate_ids)
            logger.info(
                "start_batch: cleared %d/%d chapter(s) for re-translation on "
                "epub_id=%s", _n, len(retranslate_ids), paths.epub_id,
            )
    # G2: persist the chapter selection so a later resume/reuse can restore the
    # picker (assess_book reads it back). None → clears any stored selection.
    persist_book_chapter_overrides(paths, chapter_overrides)

    async def _run() -> None:
        _bind_deepseek_effort(payload)
        await _record_reasoning_levels(runner, job_id)
        try:
            # A series seed is a glossary source in its own right, so the phase
            # runs even with Auto-glossary off — that combination is "carry the
            # earlier volume over, read nothing new", which is the free option.
            # And so is the voice pass: MEASURED to work from an empty glossary
            # (docs/VOICE_PASS_DECOUPLING_INVESTIGATION.md §4), so Auto-glossary
            # off + Voice & style on is a real run, not a no-op. All three
            # sites carry this gate; a site that keeps the two-term version
            # silently drops the user's choice on exactly the runs that ask.
            if auto_glossary or series_seed_epub_id or deep_analysis:
                # Capture the glossary/voice (Pass 1a/1b) spend under a dedicated
                # aggregator and persist it to submit_usage.json. translate_book_batch_job
                # installs its own fresh aggregator below and finalize runs in a separate
                # process, so without this hand-off the glossary phase's spend is dropped
                # from the batch-translate cost (D-171). Mirrors the polish critic path.
                _gloss_agg = _install_usage_aggregator()
                await _run_glossary_as_phase(
                    runner,
                    job_id=job_id,
                    epub_id=paths.epub_id,
                    target_language=target,
                    fast_model=glossary_fast_model or default_glossary_model_for(model),
                    style_model=glossary_style_model or "claude-opus-4-8",
                    run_style_pass=deep_analysis,
                    run_fast_pass=auto_glossary,
                    series_seed_epub_id=series_seed_epub_id,
                    name_policy=name_policy,
                    deep_terms=deep_terms,
                    collect_fields=collect_fields,
                    chapter_overrides=chapter_overrides,
                    skip_boilerplate=skip_boilerplate,
                    scope_to_selection=glossary_scope,
                )
                persist_glossary_submit_usage(paths, _gloss_agg)
            elif glossary_mode != "off":
                logger.warning(
                    "[%s] Unknown glossary_mode=%r — skipping glossary phase",
                    job_id, glossary_mode,
                )

            result = await translate_book_batch_job(
                runner,
                job_id=job_id,
                epub_id=paths.epub_id,
                target_language=target,
                model=model,
                glossary_mode=glossary_mode,
                name_policy=name_policy,
                output_path=output_path,
                bilingual_mode=bilingual_mode,
                bilingual_order=bilingual_order,
                temperature=translate_temperature,
                skip_boilerplate=skip_boilerplate,
                include_colophon=include_colophon,
                custom_instructions=translate_custom_instructions,
                review_translation=review_translation,
                review_model=review_model,
                chapter_overrides=chapter_overrides,
            )
            logger.info("job %s batch submitted: %s", job_id, result)
        except asyncio.CancelledError:
            logger.info("job %s batch interrupted by task cancellation", job_id)
            try:
                await runner.set_state(job_id, status="cancelled", phase="cancelled")
            except Exception:
                pass
            raise
        except Exception as exc:
            logger.exception("job %s batch raised: %s", job_id, exc)
            try:
                await runner.set_state(job_id, status="failed", error=str(exc))
            except Exception:
                pass

    _register_job(jobs, job_id, asyncio.create_task(_run()))


async def _handle_start_polish(runner, jobs: dict, payload: dict) -> None:
    """Spin up polish_book_job_source_aware in a background task.

    Operates on existing translate artifacts (source.epub + chapters/ +
    glossary.json) — no file upload.  Mirrors _handle_start but dispatches
    to the polish pipeline only.
    """
    import shutil
    from app.jobs import polish_book_job_source_aware
    from app.storage import book_paths

    job_id = payload["job_id"]
    epub_id = payload["epub_id"]
    # Empty when absent → the polish job resolves the real language from the
    # book's record (resolve_polish_target_language); never silently force one.
    target_language = payload.get("target_language", "")
    model = payload["model"]
    intensity = payload.get("intensity", "standard")
    custom_instructions = payload.get("custom_instructions", "")
    output_path_str = payload.get("output_path")
    output_path = Path(output_path_str) if output_path_str else None
    critic_model_raw = payload.get("critic_model") or None
    critic_disable = bool(payload.get("critic_disable", False))
    critic_guidance_only = bool(payload.get("critic_guidance_only", False))
    include_analysis = bool(payload.get("include_analysis", False))
    force_fresh = bool(payload.get("force_fresh", False))
    include_colophon: bool = bool(payload.get("include_colophon", False))
    polish_temperature = _parse_temperature(payload, "polish_temperature", 1.0, job_id)
    # chapter_concurrency: how many chapters the polish pass may run at once
    # (D-390). Same contract as the translate twin (:602) — a REQUEST, degraded
    # to 1 by resolve_chapter_concurrency on every provider it was not measured
    # for. Absent/None means one at a time, so an older frontend keeps today's
    # behaviour exactly.
    chapter_concurrency = payload.get("chapter_concurrency")

    paths = book_paths(epub_id)
    if not paths.source.exists():
        logger.error("start_polish: source.epub missing for epub_id=%s", epub_id)
        await runner.set_state(job_id, status="failed", error=f"source.epub missing for epub_id={epub_id}")
        return
    # NO glossary gate. D-249's commit removed this precondition from
    # `polish_book_job_source_aware`, `polish_book_batch_job` and
    # `scan_polishable_books` — and missed the two handlers here, which run
    # BEFORE any of them. A book translated with Auto-glossary off has no
    # glossary.json at all, the Library offers Polish on it (main.ts gates on
    # `status === "completed"` alone, deliberately), the Rust scan returns it —
    # and then this line refused, naming a file the user was never told about.
    # Nothing was defending it: `_polish_prompt_glossary` already logs "No valid
    # glossary.json; polishing without", `_format_glossary_freeze_list` has
    # always had a no-glossary branch, and the polish PREVIEW handler below has
    # never required one. The configuration is recommended by the app's own
    # glossary help ("turn it off for a memoir or an essay collection").
    if await _refuse_if_book_busy(runner, job_id, epub_id, cmd="start_polish"):
        return
    if await _refuse_if_output_claimed(runner, job_id, output_path, cmd="start_polish"):
        return

    # Claim the slot NOW — synchronously, before `_run` is scheduled (F11).
    # The guard above only READS; without the write, a double-click gets two
    # handler invocations that both see a free book, and two full-book polish
    # jobs interleave writes to polish_chapters/ at double the spend.
    # `polish_book_job_source_aware` does not set status='running' until it has
    # read the source EPUB and every translated chapter, so the window is wide.
    # `_handle_start`, `_handle_start_batch` and `_handle_start_polish_batch`
    # all carry this line already; this handler was written without it.
    await runner.set_state(
        job_id, status="running", epub_id=epub_id, phase="starting",
        output_path_claim=str(output_path) if output_path else None,  # D-703
        cost_estimate_usd=_parse_cost_estimate(payload, job_id),
        # See `_handle_start`. Polish's only conditional station is the
        # reviewer, exactly as in `_handle_start_polish_batch`.
        journey={
            "glossary": False,
            "voice": False,
            "series": False,
            "reviewer": not critic_disable,
            "bilingual": False,
        },
    )

    logger.info(
        "start_polish: job_id=%s epub_id=%s model=%s intensity=%s critic_model=%s critic_disable=%s force_fresh=%s",
        job_id, epub_id, model, intensity, critic_model_raw, critic_disable, force_fresh,
    )

    async def _run() -> None:
        _bind_deepseek_effort(payload)
        await _record_reasoning_levels(runner, job_id)
        try:
            result = await polish_book_job_source_aware(
                runner,
                job_id=job_id,
                epub_id=epub_id,
                target_language=target_language,
                intensity=intensity,
                model=model,
                custom_instructions=custom_instructions,
                critic_model=critic_model_raw,
                critic_disable=critic_disable if critic_disable else None,
                force_fresh=force_fresh,
                temperature=polish_temperature,
                include_colophon=include_colophon,
                critic_guidance_only=critic_guidance_only,
                include_analysis=include_analysis,
                chapter_concurrency=chapter_concurrency,
            )
            job_output = result.get("output_path", "")
            if output_path and job_output and str(output_path) != job_output:
                try:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(job_output, output_path)
                    await runner.set_state(job_id, output_path=str(output_path))
                    logger.info("start_polish: copied output to %s", output_path)
                except Exception as exc:
                    logger.warning("start_polish: copy to output_path failed: %s", exc)
            logger.info("job %s polish finished", job_id)
        except asyncio.CancelledError:
            logger.info("job %s polish interrupted", job_id)
            try:
                await runner.set_state(job_id, status="cancelled", phase="cancelled")
            except Exception:
                pass
            raise
        except Exception as exc:
            logger.exception("job %s polish raised: %s", job_id, exc)
            try:
                await runner.set_state(job_id, status="failed", error=str(exc))
            except Exception:
                pass

    _register_job(jobs, job_id, asyncio.create_task(_run()))


async def _handle_start_polish_batch(runner, jobs: dict, payload: dict) -> None:
    """Spin up polish_book_batch_job in a background task.

    Mirrors _handle_start_polish but dispatches to the batch pipeline:
    submits to the Anthropic Messages-Batches API and returns immediately.
    Finalization is driven by _poll_loop.  output_path is required (save
    dialog must be shown before submit since the user may not be present
    at finalization).
    """
    import shutil
    from app.jobs import polish_book_batch_job
    from app.storage import book_paths

    job_id = payload["job_id"]
    epub_id = payload["epub_id"]
    # Empty when absent → the polish job resolves the real language from the
    # book's record (resolve_polish_target_language); never silently force one.
    target_language = payload.get("target_language", "")
    model = payload["model"]
    intensity = payload.get("intensity", "standard")
    custom_instructions = payload.get("custom_instructions", "")
    output_path = Path(payload["output_path"])
    critic_model_raw = payload.get("critic_model") or None
    critic_disable = bool(payload.get("critic_disable", False))
    critic_guidance_only = bool(payload.get("critic_guidance_only", False))
    include_analysis = bool(payload.get("include_analysis", False))
    force_fresh = bool(payload.get("force_fresh", False))
    include_colophon: bool = bool(payload.get("include_colophon", False))
    polish_temperature = _parse_temperature(payload, "polish_temperature", 1.0, job_id)

    paths = book_paths(epub_id)
    if not paths.source.exists():
        logger.error("start_polish_batch: source.epub missing for epub_id=%s", epub_id)
        await runner.set_state(job_id, status="failed", error=f"source.epub missing for epub_id={epub_id}")
        return
    # No glossary gate — same reasoning as `_handle_start_polish` above.
    if await _refuse_if_book_busy(runner, job_id, epub_id, cmd="start_polish_batch"):
        return
    if await _refuse_if_output_claimed(
            runner, job_id, output_path, cmd="start_polish_batch"):
        return

    # Claim the slot NOW — synchronously, before `_run` is scheduled.
    # `get_running_job_for_epub` matches status='running' + epub_id and nothing
    # else, and `polish_book_batch_job` does not write that status until after
    # the file checks, the target-language persist and a LIVE model preflight
    # (app/jobs.py:6392). For that whole window the guard above is blind, so a
    # second start on the same book passes it and runs a second paid job.
    #
    # _handle_start_batch has carried the same line since the glossary phase
    # made its window minutes long (see the comment there); the polish sibling
    # was written without it. Also gives polish a `starting` phase, which is
    # what its Preparing station is for.
    await runner.set_state(
        job_id, status="running", epub_id=epub_id, phase="starting",
        output_path_claim=str(output_path) if output_path else None,  # D-703
        # See _handle_start_batch: the restore rebuilds the journey from this.
        # Polish's only conditional station is the reviewer, and `critic_disable`
        # is the flag that decides whether the phase fires at all.
        # See _handle_start.
        cost_estimate_usd=_parse_cost_estimate(payload, job_id),
        journey={
            "glossary": False,
            "voice": False,
            "series": False,
            "reviewer": not critic_disable,
            "bilingual": False,
        },
    )

    logger.info(
        "start_polish_batch: job_id=%s epub_id=%s model=%s intensity=%s critic_model=%s critic_disable=%s force_fresh=%s",
        job_id, epub_id, model, intensity, critic_model_raw, critic_disable, force_fresh,
    )

    async def _run() -> None:
        _bind_deepseek_effort(payload)
        await _record_reasoning_levels(runner, job_id)
        try:
            result = await polish_book_batch_job(
                runner,
                job_id=job_id,
                epub_id=epub_id,
                target_language=target_language,
                intensity=intensity,
                model=model,
                output_path=output_path,
                custom_instructions=custom_instructions,
                critic_model=critic_model_raw,
                critic_disable=critic_disable if critic_disable else None,
                force_fresh=force_fresh,
                temperature=polish_temperature,
                include_colophon=include_colophon,
                critic_guidance_only=critic_guidance_only,
                include_analysis=include_analysis,
            )
            logger.info("job %s polish-batch submitted: %s", job_id, result)
            # Persist the user's chosen destination on job_state as an early
            # hint. polish_book_batch_job also stores it in batch_meta, and
            # finalize_polish_batch_job copies the finished EPUB there.
            await runner.set_state(job_id, output_path=str(output_path))
        except asyncio.CancelledError:
            logger.info("job %s polish-batch interrupted by task cancellation", job_id)
            try:
                await runner.set_state(job_id, status="cancelled", phase="cancelled")
            except Exception:
                pass
            raise
        except Exception as exc:
            logger.exception("job %s polish-batch raised: %s", job_id, exc)
            try:
                await runner.set_state(job_id, status="failed", error=str(exc))
            except Exception:
                pass

    _register_job(jobs, job_id, asyncio.create_task(_run()))


async def _handle_cancel(runner, jobs: dict, payload: dict) -> None:
    job_id = payload["job_id"]
    logger.info("cancel: job_id=%s", job_id)
    await runner.cancel(job_id)
    # Phase 1: DB flag — caught by should_stop() at the next batch boundary.
    # Phase 2: task.cancel() — raises CancelledError at the current await
    # (typically an in-flight LLM HTTP call), so cancellation is immediate
    # rather than waiting for the batch to finish naturally.
    # Second source: a batch FINALIZE never lands in `jobs`. It is spawned from
    # poll_batch_jobs, which runs inside JobRunner._poll_loop with no access to
    # this dict, and the batch job's own registered task returned right after
    # submit. Without this lookup a Cancel during finalize found a done task,
    # took the else branch below, and wrote "cancelled" to the screen while the
    # finalize carried on. The DB flag does cover the chapter-level redo
    # (should_stop is threaded into translate_chapter), but not the per-block
    # rescue gather — and it never interrupts an in-flight call the way this
    # does.
    from app.jobs import _finalize_task_for

    task = jobs.get(job_id) or _finalize_task_for(job_id)
    if task and not task.done():
        task.cancel()
        logger.info("cancel: task.cancel() sent for job_id=%s", job_id)
    else:
        # Task already completed (e.g. batch job was submitted to provider and
        # _run() returned) or was never registered.  The CancelledError handler
        # that normally writes status="cancelled" will never fire, so write the
        # terminal status directly here.  This is what causes the UI to stay
        # frozen on "Cancelling…" if omitted — the Rust poller only transitions
        # the frontend when it sees a terminal status in job_state.
        #
        # F8: but a cancel racing a job that JUST finished must not clobber a
        # terminal status. The UI poll is ~500 ms behind, so a user can hit
        # Cancel after the job already wrote complete/failed. Overwriting
        # 'complete' with 'cancelled' makes a fully-paid run look cancelled
        # (invites a re-run + re-bill) and masks 'failed'. Only write cancelled
        # when the job hasn't already reached a terminal state (None → never
        # started → still write, so the UI unfreezes).
        try:
            _existing = (await runner.get_state(job_id)).get("status")
            if _existing in ("complete", "failed", "cancelled", "interrupted"):
                logger.info(
                    "cancel: job_id=%s already terminal (%s) — not overwriting",
                    job_id, _existing,
                )
            else:
                await runner.set_state(job_id, status="cancelled", phase="cancelled")
                logger.info("cancel: wrote terminal status for done/absent task job_id=%s", job_id)
        except Exception as exc:
            logger.warning("cancel: set_state failed for job_id=%s: %s", job_id, exc)

    # If this is a batch job: cancel at the provider, then mark local state.
    # Ownership + status guard (H2): batch_state is keyed by epub_id and
    # rows persist after terminal states, so cancelling a later job on the
    # same book must only touch a batch that (a) belongs to THIS job and
    # (b) is still active. Without the guard, a cancel could kill an
    # in-flight paid batch owned by a different job, or overwrite a
    # terminal 'finalized' row and erase the unseen completion banner.
    try:
        from app.job_runner import _ACTIVE_BATCH_STATUSES

        epub_id = await runner.get_epub_id_for_job(job_id)
        if epub_id:
            batch = await runner.get_batch_state(epub_id)
            if (
                batch
                and batch.get("job_id") == job_id
                # …and not one that is ALREADY waiting out a cancel. `cancelling`
                # joined the active set so the poll loop keeps watching it; a
                # second Cancel press must not re-send the provider call and
                # must not overwrite the row with the terminal `cancelled` that
                # would stop the watch.
                and batch.get("status") != "cancelling"
                and batch.get("status") in _ACTIVE_BATCH_STATUSES
            ):
                provider = batch.get("provider")
                provider_batch_id = batch.get("provider_batch_id")
                if provider and provider_batch_id:
                    from app.batch_providers import cancel_batch_provider, get_api_key
                    api_key = get_api_key(provider)
                    if api_key:
                        # Sync SDK HTTP call. to_thread keeps the event loop
                        # responsive, but the stdin command loop dispatches
                        # serially (await handler(...)), so a slow/hung provider
                        # cancel endpoint would block every subsequent command
                        # (a queued shutdown/start would stall on it). Bound the
                        # wait: on timeout the underlying thread finishes the
                        # best-effort cancel in the background, the dispatch loop
                        # is released, and local state is still marked cancelled
                        # below.
                        try:
                            await asyncio.wait_for(
                                asyncio.to_thread(
                                    cancel_batch_provider,
                                    provider, provider_batch_id, api_key,
                                ),
                                timeout=10,
                            )
                            logger.info(
                                "cancel: provider-side cancel sent for %s batch %s",
                                provider, provider_batch_id,
                            )
                        except asyncio.TimeoutError:
                            logger.warning(
                                "cancel: provider-side cancel for %s batch %s timed "
                                "out (>10s) — proceeding; local state marked cancelled",
                                provider, provider_batch_id,
                            )
                    else:
                        logger.warning(
                            "cancel: no API key for provider %s — "
                            "cannot cancel batch %s at provider",
                            provider, provider_batch_id,
                        )
                # WHICH terminal state depends on whether the provider is
                # holding work worth coming back for. A cancel is not instant at
                # the provider, and the results of every request that finished
                # before it are published only when the batch settles — so
                # writing the terminal `cancelled` here dropped the row out of
                # the poll scan at exactly the moment it needed to stay in it.
                #
                # Measured on a real run: a 30-request OpenAI batch stood at 29
                # completed, 0 failed, and sat in `cancelling` for over half an
                # hour. Every one of those 29 was paid for, and nobody was
                # watching for them.
                #
                # `cancelling` keeps the poll going until the provider settles,
                # and the poll loop then writes `cancelled` — the state on which
                # the Library offers Recover. A batch with nothing finished
                # takes the old path: there is nothing to wait for.
                #
                # …and a zero is only evidence of "nothing finished" on the two
                # providers whose counts move mid-run. Anthropic freezes every
                # count until the batch ends and Google reports none at all, so
                # reading their zero as "nothing to wait for" sent EVERY
                # Anthropic cancel down the terminal path — the exact forfeit
                # this state exists to prevent, on the one provider that can
                # never escape it. On those, an unknown waits.
                from app.batch_providers import reports_live_progress
                _done = ((batch.get("batch_progress") or {}).get("completed") or 0)
                _counts_are_evidence = reports_live_progress(provider)
                _may_hold_work = bool(_done) or not _counts_are_evidence
                _local_status = (
                    "cancelling" if (provider_batch_id and _may_hold_work)
                    else "cancelled"
                )
                await runner.set_batch_state(epub_id, status=_local_status)
                logger.info("cancel: batch_state %s for epub_id=%s (provider "
                            "had finished %s request(s); counts are %s on %s)",
                            _local_status, epub_id, _done,
                            "live" if _counts_are_evidence else "not readable",
                            provider)
            elif batch:
                logger.info(
                    "cancel: batch for epub_id=%s left untouched "
                    "(owner job_id=%s, status=%s)",
                    epub_id, batch.get("job_id"), batch.get("status"),
                )
    except Exception as exc:
        logger.warning("cancel: batch_state update failed: %s", exc)

    # The same, for a glossary chain — its own table, its own active statuses.
    #
    # The chain's poller already honours a cancel, so this is not what makes
    # cancelling work; it is what makes it PROMPT. The poll schedule backs off to
    # five minutes, and the stage most likely to be running is the term pass,
    # which is up to twelve requests. Waiting for the next tick means paying for
    # requests the user asked to stop, which is what the confirmation dialog
    # tells them cancelling avoids.
    #
    # `ready_to_collect` is deliberately NOT in the set: those results are
    # already paid for and sitting at the provider, and the collector is the one
    # thing that can still put them on disk. Cancelling there would throw away
    # work the user has been billed for — the outcome this whole table was shaped
    # to prevent. The collector's own cancel check stops the chain from
    # submitting anything FURTHER.
    try:
        from app.job_runner import _POLLABLE_GLOSSARY_BATCH_STATUSES

        epub_id = await runner.get_epub_id_for_job(job_id)
        if epub_id:
            chain = await runner.get_glossary_batch_state(epub_id)
            if (
                chain
                and chain.get("job_id") == job_id
                and chain.get("status") in _POLLABLE_GLOSSARY_BATCH_STATUSES
            ):
                provider = chain.get("provider")
                provider_batch_id = chain.get("provider_batch_id")
                if provider and provider_batch_id:
                    from app.batch_providers import cancel_batch_provider, get_api_key
                    api_key = get_api_key(provider)
                    if api_key:
                        # Same 10 s bound and same reason as the batch_state cancel
                        # above: the stdin command loop dispatches serially, so a
                        # hung provider endpoint would stall every later command.
                        try:
                            await asyncio.wait_for(
                                asyncio.to_thread(
                                    cancel_batch_provider,
                                    provider, provider_batch_id, api_key,
                                ),
                                timeout=10,
                            )
                            logger.info(
                                "cancel: provider-side cancel sent for glossary "
                                "chain %s batch %s (stage=%s)",
                                provider, provider_batch_id, chain.get("stage"),
                            )
                        except asyncio.TimeoutError:
                            logger.warning(
                                "cancel: provider-side cancel for glossary chain "
                                "%s batch %s timed out (>10s) — proceeding; local "
                                "state marked cancelled",
                                provider, provider_batch_id,
                            )
                    else:
                        logger.warning(
                            "cancel: no API key for provider %s — cannot cancel "
                            "glossary batch %s at provider",
                            provider, provider_batch_id,
                        )
                await runner.set_glossary_batch_state(epub_id, status="cancelled")
                logger.info(
                    "cancel: glossary_batch_state cancelled for epub_id=%s", epub_id)
            elif chain:
                logger.info(
                    "cancel: glossary chain for epub_id=%s left untouched "
                    "(owner job_id=%s, status=%s)",
                    epub_id, chain.get("job_id"), chain.get("status"),
                )
    except Exception as exc:
        logger.warning("cancel: glossary_batch_state update failed: %s", exc)


async def _handle_shutdown(runner, jobs: dict, payload: dict) -> bool:
    """Cancel all running jobs, await drain, signal main loop to exit."""
    logger.info("shutdown: %d active job(s) draining", len(jobs))
    for job_id in list(jobs.keys()):
        await runner.cancel(job_id)
    if jobs:
        await asyncio.gather(*jobs.values(), return_exceptions=True)
    logger.info("shutdown: all jobs drained")
    return True


async def _handle_start_preview(runner, jobs: dict, payload: dict) -> None:
    """Spin up preview_chapter_job in a background task (D-056/D-057)."""
    from app.jobs import preview_chapter_job
    from app.storage import book_paths, new_book

    job_id    = payload["job_id"]
    model     = payload["model"]
    target    = payload.get("target_language", "English")

    enable_glossary       = bool(payload.get("enable_glossary", False))
    collect_fields        = _parse_collect_fields(payload)
    enable_voice_analysis = bool(payload.get("enable_voice_analysis", False))
    enable_polish         = bool(payload.get("enable_polish", False))

    epub_id_in = payload.get("epub_id")
    if epub_id_in:
        # Reuse an already-registered book: the "Review glossary before
        # translating" preview pause ran start_glossary first, which built +
        # promoted glossary.json under this epub_id and let the user edit it.
        # The preview reuses that book so _prepare_preview_glossary's reuse
        # branch picks up the (edited) glossary — no re-extraction, no new cost.
        paths = book_paths(epub_id_in)
        if not paths.source.exists():
            await runner.set_state(
                job_id, status="failed",
                error=f"Book not found to preview: {epub_id_in}",
            )
            return
        epub_id = epub_id_in
        # F2: refuse before the rmtree so a reuse-preview on a still-running book
        # can't delete the live job's preview/ working dir. The slot is claimed
        # below, once both branches have settled on an epub_id.
        if await _refuse_if_book_busy(runner, job_id, epub_id, cmd="start_preview"):
            return
        # Clear any stale preview/ from an earlier preview on this book so the
        # new sample starts clean (mirrors the reuse-clear in _handle_start).
        if paths.preview_root.exists():
            try:
                import shutil as _shutil
                _shutil.rmtree(paths.preview_root, ignore_errors=True)
            except OSError as exc:
                logger.warning("start_preview: could not clear stale preview/ (%s)", exc)
    else:
        epub_path = Path(payload["epub_path"])
        data = await _validate_and_read_epub_upload(
            runner, job_id, epub_path, cmd="start_preview",
            resplit_boundaries=_parse_resplit_boundaries(payload))
        if data is None:
            return
        paths  = new_book(epub_path.name, data, epub_path)
        epub_id = paths.epub_id

    # Claim the slot synchronously, before `_run` is scheduled (F11). This
    # handler used to rely entirely on preview_chapter_job's own concurrency
    # block, but that is a check-then-set inside the task: two tasks created in
    # the same tick both read "free" before either writes, and the double-click
    # runs two paid previews. The in-task check now compares against its own
    # job_id, so claiming here does not make the job refuse itself.
    # Unconditional: the fresh-upload branch minted a brand-new epub_id, so
    # there is nothing to race, and the row wants status='running' either way.
    await runner.set_state(
        job_id, status="running", epub_id=epub_id, phase="starting",
    )

    logger.info(
        "start_preview: job_id=%s epub_id=%s model=%s target=%s "
        "glossary=%s voice=%s polish=%s",
        job_id, epub_id, model, target,
        enable_glossary, enable_voice_analysis, enable_polish,
    )

    async def _run() -> None:
        _bind_deepseek_effort(payload)
        await _record_reasoning_levels(runner, job_id)
        try:
            await preview_chapter_job(
                runner,
                job_id=job_id,
                epub_id=epub_id,
                collect_fields=collect_fields,
                target_language=target,
                model=model,
                enable_glossary=enable_glossary,
                enable_voice_analysis=enable_voice_analysis,
                enable_polish=enable_polish,
                glossary_fast_model=payload.get("glossary_fast_model") or "claude-haiku-4-5-20251001",
                glossary_style_model=payload.get("glossary_style_model") or "claude-opus-4-8",
                name_policy=payload.get("name_policy") or None,
                # Preview PROMOTES its glossary to the book's own (H12,
                # _prepare_preview_glossary), so a preview run that ignored this
                # flag would hand the full translate a glossary built without the
                # term pass — and the reuse rule means the full run never rebuilds
                # it. One surface honouring the toggle and its sibling silently
                # not is the shape D-272 was four bugs of.
                deep_terms=bool(payload.get("deep_terms", False)),
                # Same chain, same lesson, third setting: the preview's promoted
                # glossary IS what the full run reuses, and the full run's
                # idempotency check returns before apply_series_seed. A seedless
                # preview therefore locked the book out of its carry-over for
                # good — silently, and with the UI clearing the user's series
                # selection on the way past.
                series_seed_epub_id=payload.get("series_seed_epub_id") or None,
                polish_model=payload.get("polish_model") or None,
                polish_intensity=payload.get("polish_intensity") or "standard",
                polish_custom_instructions=payload.get("polish_custom_instructions") or "",
                translate_custom_instructions=payload.get("translate_custom_instructions") or "",
                # Preview polishes the whole chapter with no critic gate by
                # default — the critic is bound to "Add translation notes" in
                # the real polish flow, which is off unless the user opts in.
                polish_critic_disable=bool(payload.get("polish_critic_disable", True)),
                bilingual_mode=bool(payload.get("bilingual_mode", False)),
                bilingual_order=payload.get("bilingual_order") or "translation_first",
                temperature=_parse_temperature(payload, "translate_temperature", None, job_id),
                polish_temperature=_parse_temperature(payload, "polish_temperature", 1.0, job_id),
            )
        except asyncio.CancelledError:
            logger.info("preview job %s interrupted by task cancellation", job_id)
            try:
                await runner.set_state(job_id, status="cancelled", phase="cancelled")
            except Exception:
                pass
            raise
        except Exception as exc:
            logger.exception("preview job %s raised: %s", job_id, exc)
            try:
                await runner.set_state(
                    job_id, status="failed",
                    error=str(exc),
                    error_traceback=traceback.format_exc(),
                )
            except Exception:
                pass

    _register_job(jobs, job_id, asyncio.create_task(_run()))


async def _handle_start_polish_preview(runner, jobs: dict, payload: dict) -> None:
    """Spin up polish_preview_job — a one-chapter before/after polish sample.

    Operates on an already-translated book (source.epub + chapters/), no upload.
    Mirrors _handle_start_polish but runs the preview job (one chapter, no critic).
    """
    from app.jobs import polish_preview_job
    from app.storage import book_paths

    job_id = payload["job_id"]
    epub_id = payload["epub_id"]
    model = payload["model"]
    target_language = payload.get("target_language", "")
    intensity = payload.get("intensity", "standard")
    custom_instructions = payload.get("custom_instructions", "")
    polish_temperature = _parse_temperature(payload, "polish_temperature", 1.0, job_id)

    paths = book_paths(epub_id)
    if not paths.source.exists():
        logger.error("start_polish_preview: source.epub missing for epub_id=%s", epub_id)
        await runner.set_state(job_id, status="failed",
                               error=f"source.epub missing for epub_id={epub_id}")
        return
    if await _refuse_if_book_busy(runner, job_id, epub_id, cmd="start_polish_preview"):
        return

    # Claim the slot synchronously (F11) — see _handle_start_polish. Safe now
    # that polish_preview_job's own concurrency block compares the blocking
    # job_id against its own, so it no longer refuses itself on this row.
    await runner.set_state(
        job_id, status="running", epub_id=epub_id, phase="starting",
    )

    logger.info(
        "start_polish_preview: job_id=%s epub_id=%s model=%s intensity=%s",
        job_id, epub_id, model, intensity,
    )

    async def _run() -> None:
        _bind_deepseek_effort(payload)
        await _record_reasoning_levels(runner, job_id)
        try:
            await polish_preview_job(
                runner,
                job_id=job_id,
                epub_id=epub_id,
                target_language=target_language,
                model=model,
                intensity=intensity,
                custom_instructions=custom_instructions,
                polish_temperature=polish_temperature,
            )
        except asyncio.CancelledError:
            logger.info("polish preview job %s interrupted by task cancellation", job_id)
            try:
                await runner.set_state(job_id, status="cancelled", phase="cancelled")
            except Exception:
                pass
            raise
        except Exception as exc:
            logger.exception("polish preview job %s raised: %s", job_id, exc)
            try:
                await runner.set_state(
                    job_id, status="failed",
                    error=str(exc),
                    error_traceback=traceback.format_exc(),
                )
            except Exception:
                pass

    _register_job(jobs, job_id, asyncio.create_task(_run()))


async def _handle_discard_preview(runner, jobs: dict, payload: dict) -> None:
    """Delete preview/ subdirectory for epub_id. Fire-and-forget, no job_id."""
    import shutil
    from app.storage import book_paths

    epub_id = payload.get("epub_id", "")
    if not epub_id:
        logger.error("discard_preview: missing epub_id")
        return
    preview_dir = book_paths(epub_id).preview_root
    if preview_dir.exists():
        shutil.rmtree(preview_dir, ignore_errors=True)
        logger.info("discard_preview: removed %s", preview_dir)
    else:
        logger.info("discard_preview: preview dir not found for epub_id=%s", epub_id)


async def _handle_recover_batch(runner, jobs: dict, payload: dict) -> None:
    """Recover a previously-aborted batch by re-running finalize in salvage mode.

    Driven by the Library view's "Recover" action. The book is identified purely
    by `epub_id`; all batch metadata (provider_batch_id, custom_id_map, model,
    target_language, …) is read from the persisted batch_state row, with a disk
    mirror + local batch_raw snapshot as fallbacks. Salvage mode re-fetches the
    results, assembles the 100%-paid chapters, and routes truncated/missing
    chapters through per-block rescue instead of aborting.

    Dispatch is by batch `kind` (mirroring _dispatch_startup_resume and
    poll_batch_jobs). A polish batch routed through the *translate* finalizer
    hits finalize_batch_job's kind guard, which returns {"error": "wrong_kind"}
    — a plain dict, not an exception — so the old hardcoded job_kind="translate"
    left the row promoted to running/finalizing with no finalize and no terminal
    status, wedging the book forever (and blocking every future job on it via the
    concurrency guard). We now select the matching finalizer and convert any
    {"error": ...} return into a terminal failed status. (The Library currently
    only surfaces the Recover button for translate batches — see db.rs — so the
    polish branch is reachable via startup-resume / future UI, not the button
    today.)
    """
    from app.jobs import _finalize_batch_job_safe, _finalize_polish_batch_job_safe
    from app.storage import book_paths

    job_id = payload["job_id"]
    epub_id = payload["epub_id"]
    model_override = payload.get("model") or None
    paths = book_paths(epub_id)
    if not paths.source.exists():
        logger.error("recover_batch: unknown epub_id=%s (source missing)", epub_id)
        await runner.set_state(
            job_id, status="failed",
            error=f"Unknown book (epub_id={epub_id}); source missing",
        )
        return

    # Resolve batch kind before dispatch. Default to "translate" when the
    # batch_state row or its kind is absent, matching the Library's
    # recoverability gate (db.rs `unwrap_or("translate")`).
    _meta = await runner.get_batch_state(epub_id) or {}
    kind = _meta.get("kind") or "translate"
    if kind not in ("translate", "polish"):
        msg = f"Cannot recover batch of unknown kind={kind!r}"
        logger.error("recover_batch: %s (epub_id=%s)", msg, epub_id)
        await runner.set_state(job_id, status="failed", error=msg)
        return
    logger.info(
        "recover_batch: job_id=%s epub_id=%s kind=%s model_override=%s",
        job_id, epub_id, kind, model_override,
    )

    # Concurrency guard (D-056 §F invariant): never let a recover overlap an
    # active job for the same book — two finalizes would interleave chapter +
    # EPUB writes. stdin commands are dispatched serially, so the claim below
    # lands before any second recover's guard check (the realistic double-fire
    # is the user re-entering the Library mid-recover and clicking again).
    blocking = await runner.get_running_job_for_epub(epub_id)
    if blocking and blocking != job_id:
        msg = (
            f"A job is already running for this book (job {blocking}). "
            "Wait for it to finish before recovering again."
        )
        logger.warning("recover_batch: refusing job_id=%s — %s", job_id, msg)
        await runner.set_state(job_id, status="failed", error=msg)
        return
    # Claim the slot + tag this job with epub_id + the real kind before dispatch,
    # so the next recover's guard sees it as running and the Library shows
    # "in_progress" (the finalizers never set epub_id on the row).
    await runner.set_state(
        job_id, epub_id=epub_id, status="running",
        phase="finalizing", job_kind=kind,
    )

    async def _run() -> None:
        _bind_deepseek_effort(payload)
        await _record_reasoning_levels(runner, job_id)
        try:
            if kind == "polish":
                # The polish finalizer re-fetches results from the provider and
                # is idempotent; it takes no salvage/model_override (its rescue
                # uses the batch's own model).
                result = await _finalize_polish_batch_job_safe(
                    runner, job_id, epub_id,
                )
            else:
                result = await _finalize_batch_job_safe(
                    runner, job_id, epub_id, salvage=True,
                    model_override=model_override,
                )
            logger.info("recover_batch job %s done: %s", job_id, result)
            # A finalizer can return {"error": ...} (e.g. wrong_kind, no_metadata)
            # WITHOUT raising and WITHOUT setting a terminal status — without this
            # the row would stay stuck at running/finalizing forever.
            if isinstance(result, dict) and result.get("error"):
                await runner.set_state(
                    job_id, status="failed",
                    error=f"Recovery failed: {result['error']}",
                )
        except asyncio.CancelledError:
            logger.info("recover_batch job %s cancelled", job_id)
            try:
                await runner.set_state(job_id, status="cancelled", phase="cancelled")
            except Exception:
                pass
            raise
        except Exception as exc:
            logger.exception("recover_batch job %s raised: %s", job_id, exc)
            try:
                await runner.set_state(job_id, status="failed", error=str(exc))
            except Exception:
                pass

    _register_job(jobs, job_id, asyncio.create_task(_run()))


_HANDLERS: dict[str, Callable[..., Awaitable[Any]]] = {
    "start": _handle_start,
    "start_glossary": _handle_start_glossary,
    "start_batch": _handle_start_batch,
    "start_preview": _handle_start_preview,
    "discard_preview": _handle_discard_preview,
    "start_polish_preview": _handle_start_polish_preview,
    "start_polish": _handle_start_polish,
    "start_polish_batch": _handle_start_polish_batch,
    "recover_batch": _handle_recover_batch,
    "cancel": _handle_cancel,
    "shutdown": _handle_shutdown,
}


async def _dispatch(runner, jobs: dict, line: str) -> bool:
    """Dispatch one JSON command line. Returns True if shutdown was issued."""
    line = line.strip()
    if not line:
        return False
    try:
        payload = json.loads(line)
    except json.JSONDecodeError as exc:
        logger.error("invalid JSON on stdin: %s (line=%r)", exc, line)
        return False

    cmd = payload.get("cmd")
    handler = _HANDLERS.get(cmd)
    if handler is None:
        logger.error("unknown cmd: %r", cmd)
        return False

    # A job the app has already declared dead must not begin paid work.
    #
    # The command that starts a run is written into this pipe BEFORE Python is
    # ready to read it (`start_translation` spawns, then writes, then the
    # frontend subscribes). Anything that declares the job dead in the meantime
    # — the subscribe_progress give-up, a cancel pressed on the starting screen
    # — marks the row `cancelled`, and without this guard the line still sat in
    # the pipe waiting to start a full paid translation with no UI attached to
    # it. `JobRunner.cancel` was built for this order of events; nothing read it
    # early enough. Every `is_cancelled` check in app/jobs.py sits inside the
    # chapter loop or later, so the earliest of them still pays for a chapter.
    #
    # Gated at the dispatcher, not in the seven start handlers, so a new
    # `start_*` command inherits the guard on the day it is added.
    #
    # `cancel` and `shutdown` are deliberately NOT gated: a second Cancel press
    # must still reach the provider, where a batch may be settling, and the app
    # must stay quittable.
    job_id = payload.get("job_id")
    if str(cmd).startswith("start") and job_id:
        try:
            already_cancelled = await runner.is_cancelled(job_id)
        except Exception:
            # A DB that cannot answer must not block the run — failing open here
            # matches every other pre-flight in this file.
            already_cancelled = False
        if already_cancelled:
            logger.info(
                "%s refused: job %s was cancelled before the command was read",
                cmd, job_id,
            )
            # Leave it terminal. A row at cancelled=1 with no status is invisible
            # to every terminal-status reader, so the Library would draw the book
            # as in progress forever.
            try:
                await runner.set_state(job_id, status="cancelled", phase="cancelled")
            except Exception:
                logger.warning("could not write terminal status for %s", job_id)
            return False

    # Isolate per-command failures from the process lifetime. A handler that
    # raises in its synchronous prologue (e.g. a malformed payload missing a
    # required key like job_id/epub_path, which are read via subscript) must
    # not tear down the sidecar and every in-flight job with it — log and keep
    # serving. CancelledError is a BaseException on 3.11+ and is not caught here.
    try:
        result = await handler(runner, jobs, payload)
    except Exception:
        logger.exception("handler for cmd=%r raised — command ignored", cmd)
        return False
    return cmd == "shutdown" and result is True


async def main(db_path: str | None = None) -> int:
    from app.job_runner import JobRunner
    from app.paths import state_db_path

    # LINE-BUFFER STDOUT. Every diagnostic the translator prints rather than logs
    # — `[Headers]`, `[Cache]`, `[Reasoning] reasoning_tokens=`, `[RateLimit]`,
    # and the per-call "LLM call from …" line that names the reasoning channel —
    # goes to stdout, which Python BLOCK-buffers when it is a pipe rather than a
    # terminal. The Rust host forwards the pipe to the log, so those lines only
    # surfaced once ~8 kB had accumulated: a run's first minutes showed zero
    # `[stdout]` lines, and a call that hung or died early published nothing at
    # all. Measured 2026-08-13 while diagnosing a DeepSeek run that burned its
    # whole output cap: 0 stdout lines in the live log against 101 in the finished
    # one, which is why the level being asked for could not be read while it
    # mattered. Anything routed through `logger` was never affected (stderr is
    # unbuffered) — that asymmetry is what made the gap look like missing code.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):  # not a TextIOWrapper (redirected/closed)
        pass

    if db_path is None:
        db_path = str(state_db_path())
    db_parent = Path(db_path).parent
    if db_parent and not db_parent.exists():
        db_parent.mkdir(parents=True, exist_ok=True)

    from app.calibration import git_sha

    runner = JobRunner(db_path)
    # Record what a fatally-failed run managed to do before it died — how many
    # chapters are on disk and paid for, and what it burned. Wired here rather
    # than inside JobRunner because that module knows nothing about books or
    # pricing, and wired as ONE hook rather than at each of the 74 sites that
    # write status="failed". Best-effort throughout: it can only add a file.
    from app.jobs import write_failure_receipt
    runner.on_job_failed = lambda jid: write_failure_receipt(runner, jid)
    await runner.start()
    logger.info("sidecar started, db=%s git_sha=%s", db_path, git_sha())

    # The wrong-language guard fails open by design — a detector that cannot load
    # must never fail a translation job. That makes its absence invisible, and it
    # is exactly the kind of thing a frozen build loses silently (the model ships
    # as package data, so it is present only if the spec collected it). Say once,
    # at startup, whether it is actually armed — this line is what a bug report
    # needs to distinguish "the guard passed" from "the guard never ran".
    from app.language_check import detector_available
    logger.info("wrong-language guard: %s",
                "armed" if detector_available() else "UNAVAILABLE (checks will no-op)")

    # Which EPUB backend read and wrote every book of this run. Same reason as
    # the line above: a bug report about a delivered file is unreadable without
    # it, and deliberately not in the delivered book (that is the frozen data
    # tokens' shelf, not build metadata's). There is one backend since D-671,
    # and the line stays because logs from before it say `ebooklib` here.
    from app.epub_backend import backend_name
    logger.info("EPUB backend: %s", backend_name())

    # Warm every provider's lazily-imported litellm config, single-threaded,
    # before any job (or a resumed batch finalize) can trigger the same imports
    # concurrently — see translator.warm_litellm_providers for the frozen-import
    # race this prevents.
    from app.translator import warm_litellm_providers
    await warm_litellm_providers()

    # Remove .tmp debris left by any hard-killed previous run (R-04).
    from app.paths import work_dir
    from app.storage import sweep_stale_tmp_files
    _swept = sweep_stale_tmp_files(work_dir())
    if _swept:
        logger.info("startup sweep: removed %d stale .tmp file(s)", _swept)

    # Discard preview/ dirs orphaned by the previous session (D-057).
    # runner.start() has already set all status='running' → 'interrupted',
    # so every epub_id has no running job; all previews are cleaned up.
    from app.jobs import discard_orphaned_preview_dirs
    _discarded = await discard_orphaned_preview_dirs(runner)
    if _discarded:
        logger.info("startup sweep: removed %d orphaned preview dir(s)", _discarded)

    jobs: dict[str, asyncio.Task] = {}
    loop = asyncio.get_running_loop()

    # Start background batch poll loop — runs for the process lifetime.
    asyncio.create_task(runner._poll_loop(), name="poll_loop")

    # Startup-resume: immediately dispatch finalize for any batch row that was
    # ready_to_finalize when the process previously exited (e.g., force-quit
    # mid-finalize, or sidecar crash after provider completed).
    await _dispatch_startup_resume(runner, jobs)

    # The glossary chain's equivalent: collect every stage the provider
    # finished while the app was closed. Those results are paid for and sitting
    # at the provider, so a restart that could not find them again would be
    # throwing the money away.
    try:
        from app.glossary_batch import resume_glossary_batches
        await resume_glossary_batches(runner)
    except Exception:
        # Never let a diagnostic keep the sidecar from coming up.
        logger.exception("startup: glossary batch report raised")

    try:
        while True:
            line = await _read_line(loop)
            if line is None:
                logger.info("stdin EOF, shutting down")
                # EOF treated as implicit shutdown — drain whatever's running.
                await _handle_shutdown(runner, jobs, {})
                break
            if await _dispatch(runner, jobs, line):
                break
    finally:
        await runner.stop()

    return 0


def _run_selftest_imports(*, warm: bool) -> int:
    """Diagnostic: hammer litellm's cold provider resolution from many threads.

    Reproduces the frozen-import race that made Anthropic (and every provider)
    fail with 'GetLLMProvider Exception - Error -3 while decompressing data:
    unknown compression method' — see translator.warm_litellm_providers. Run the
    FROZEN sidecar binary two ways to prove the fix:

        libyx-sidecar _selftest-imports          # cold  -> expect failures
        libyx-sidecar _selftest-imports --warm   # warmed -> expect 0 failures

    A threading.Barrier releases all workers at the same instant to maximise
    contention on the first (cold) import. Prints a JSON summary; exits non-zero
    if any worker raised.
    """
    import asyncio
    import json

    import litellm

    from app.translator import _WARMUP_MODELS, warm_litellm_providers

    n_calls = 32
    errors: list[str] = []

    async def one_call(idx: int) -> None:
        model = _WARMUP_MODELS[idx % len(_WARMUP_MODELS)]
        try:
            # Mirrors the real translation path (concurrent acompletion) that
            # first triggers each provider's lazy config import — mock_response
            # exercises the full pre-network import chain without a key/network.
            await litellm.acompletion(
                model=model,
                messages=[{"role": "user", "content": "probe"}],
                mock_response="ok",
                api_key="probe",
            )
        except Exception as exc:  # noqa: BLE001 — that's what we're measuring
            errors.append(f"{model}: {type(exc).__name__}: {exc}")

    async def run() -> None:
        if warm:
            await warm_litellm_providers()
        # Fire all calls at once so the cold first-imports overlap maximally.
        await asyncio.gather(*(one_call(i) for i in range(n_calls)))

    asyncio.run(run())

    print(json.dumps({
        "warm": warm,
        "concurrent_calls": n_calls,
        "failures": len(errors),
        "errors": errors[:8],
    }))
    return 1 if errors else 0


def _load_persisted_chapter_overrides_for_assess(epub_path: str) -> "dict[str, bool]":
    """Read back the user's persisted chapter-selection deviations for a
    registered book so assess_book can restore the picker on a reuse/resume run
    (G2). A registered book's source path is
    ``<work_dir>/<epub_id>/source.epub`` — its parent is the book root, whose
    name is the epub_id and whose meta.json holds the stored selection. A
    freshly-dropped local file has an arbitrary path/name, so it never matches
    (the ``source.epub`` name guard) and this returns {}. Best-effort — an
    unreadable meta.json degrades to "no saved selection", never an error."""
    try:
        p = Path(epub_path)
        if p.name != "source.epub":
            return {}
        from app.storage import BookPaths, read_book_chapter_overrides

        root = p.parent
        return read_book_chapter_overrides(BookPaths(epub_id=root.name, root=root))
    except Exception:
        return {}


def _run_record_for_assess(epub_path: str) -> "set[str] | None":
    """The run's own `skipped_chapters` record for a registered book, as a set of
    spine item names, or None when there is no record.

    This is the ONLY artifact that says what a past run actually passed through
    untranslated, and it is therefore what separates "you skipped this" from "this
    was selected and came back in the source language anyway". None and an empty
    set mean different things — no record at all vs. a run that skipped nothing —
    so the nullability is load-bearing. Best-effort; never raises."""
    try:
        p = Path(epub_path)
        if p.name != "source.epub":
            return None
        summary = p.parent / "production_summary.json"
        if not summary.exists():
            return None
        data = json.loads(summary.read_text(encoding="utf-8"))
        names = data.get("skipped_chapters")
        if not isinstance(names, list):
            return None
        return {str(n) for n in names}
    except Exception:
        return None


def _synthesize_overrides_from_run(
    epub_path: str, skipped_names: "set[str] | None",
) -> "dict[str, bool] | None":
    """Rebuild the picker's tick state from what the last run actually did.

    Without this the picker reopens showing the *heuristic's* defaults, which for
    a book like The Reckoning means the bibliography renders ticked even though the
    run skipped it — the panel would contradict the status pill sitting next to
    it, and the estimate would price chapters the user had already declined.

    Only used when the book carries no saved `chapter_overrides` — measured at 0
    of 75 books, so in practice this is the normal path, not the fallback. The
    result is a deviation map in exactly the same shape the picker produces
    itself: an entry only where the run's behaviour differs from the heuristic.

    P5 caveat: `skipped_chapters` is rewritten shorter on every resume, so a
    chapter skipped in run 1 may be unlisted in run 2 and come back ticked. That
    is the same failure the heuristic-only default has today, so this is never
    worse and is usually right."""
    if skipped_names is None:
        return None
    try:
        from app.epub import _read_spine_documents, chapter_is_non_translatable

        doc_items, landmarks, toc_map, _fixed = _read_spine_documents(
            Path(epub_path))
        out: dict[str, bool] = {}
        for chapter_id, name, content in doc_items:
            selected = name not in skipped_names
            default_skip, _reason = chapter_is_non_translatable(
                content,
                landmark_type=(landmarks or {}).get(chapter_id),
                filename=name,
                toc_title=(toc_map or {}).get(name),
                skip_boilerplate=True,
            )
            # Record only deviations — same contract as the picker's own payload.
            if selected == bool(default_skip):
                out[chapter_id] = selected
        return out or None
    except Exception:
        return None


def _chapters_dir_for_assess(epub_path: str) -> "Path | None":
    """The book's `chapters/` directory when `epub_path` is a registered book's
    source, else None.

    Same `source.epub` name guard as `_load_persisted_chapter_overrides_for_assess`
    — a freshly-dropped local file has an arbitrary path and never matches, so a
    first-time drop is never charged the prior-state comparison. Returns None
    when the directory does not exist yet (a registered book that has not been
    run). Best-effort; never raises."""
    try:
        p = Path(epub_path)
        if p.name != "source.epub":
            return None
        chapters = p.parent / "chapters"
        return chapters if chapters.is_dir() else None
    except Exception:
        return None


def _glossary_scope_for_assess(epub_path: str) -> "list[str] | None":
    """The registered book's glossary scope, for the estimate to price a top-up.

    None for a fresh drop, a book with no glossary, or a whole-book glossary —
    all three mean "no top-up owed". Same `source.epub` guard as the two
    helpers above. Best-effort; never raises."""
    try:
        from app.storage import BookPaths, read_glossary_scope
        p = Path(epub_path)
        if p.name != "source.epub" or not (p.parent / "glossary.json").exists():
            return None
        scope = read_glossary_scope(BookPaths(root=p.parent, epub_id=p.parent.name))
        return sorted(scope) if scope is not None else None
    except Exception:
        return None


def _run_assess(epub_path: str, *, skip_boilerplate: bool = True) -> int:
    """One-shot translatability assessment: print ONLY a JSON object to the
    real stdout, then exit. Invoked by the Rust `assess_epub` Tauri command at
    drop time — separate from the long-running stdin command loop.

    The pipeline emits stray print()/log output during imports and parsing,
    which would corrupt the JSON channel, so fd 1 is redirected to stderr for
    the whole computation and the result is written to the saved real-stdout fd
    at the very end. Always exits 0 with a structured {"ok": bool, ...} payload
    so the UI never has to parse a non-zero exit / partial output.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)  # point fd 1 at stderr so stray prints can't corrupt output
    try:
        # Same size caps the job-start upload preflight applies (D-273). Without
        # this the drop of an oversized book assessed green — scorecard, chapter
        # picker and a price — and the refusal arrived only on Start. Runs first:
        # it is stat() + zip central directory, far cheaper than the assessment,
        # and there is no point measuring a book that cannot be opened.
        size_err = _epub_size_error(Path(epub_path))
        if size_err:
            raise _EpubTooLargeError(size_err)

        from app.translatability import assess_epub

        # G2: for a registered book (path is <work_dir>/<epub_id>/source.epub),
        # attach the user's persisted chapter selection so assess_book restores
        # the picker on a reuse/resume run. Empty (and thus omitted) for a fresh
        # local-file drop, whose path is not a registered source.epub.
        overrides = _load_persisted_chapter_overrides_for_assess(epub_path)
        # What the last run actually did — the evidence that separates a
        # deliberate skip from a chapter that came back untranslated anyway.
        run_skipped = _run_record_for_assess(epub_path)
        if not overrides:
            # No saved selection (the normal case: 0 of 75 books have one), so
            # reconstruct the picker's ticks from the run itself rather than
            # falling back to the heuristic and contradicting the status pills.
            overrides = _synthesize_overrides_from_run(epub_path, run_skipped) or {}
        # Same registered-book test decides whether there is a prior run to
        # report on: chapters/ is the sibling of source.epub. A fresh drop has
        # no such directory, so every row reports prior_state=None and the
        # picker renders exactly as it always has.
        prior_chapters_dir = _chapters_dir_for_assess(epub_path)
        report = assess_epub(
            epub_path, skip_boilerplate=skip_boilerplate,
            chapters_dir=prior_chapters_dir, chapter_overrides=overrides,
            skipped_names=run_skipped,
        )
        report_dict = report.to_dict()
        if overrides:
            report_dict["chapter_overrides"] = overrides
        glossary_scope = _glossary_scope_for_assess(epub_path)
        if glossary_scope is not None:
            report_dict["glossary_scope"] = glossary_scope
        payload = json.dumps({"ok": True, "report": report_dict})
    except _EpubTooLargeError as exc:
        # Expected refusal, not a fault — a clean warning, no traceback.
        logger.warning("assess: refusing %s — %s", epub_path, exc)
        payload = json.dumps({"ok": False, "error": str(exc)})
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad book
        logger.exception("assess failed for %s", epub_path)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


#: Prefix that lets the Rust side pick a progress line out of the noise on
#: stderr. It has to be a prefix and not a bare JSON line because this channel
#: is shared: `_run_convert_pdf` points fd 1 at fd 2, so pdfminer's warnings and
#: the whole import chain's logging arrive here too.
CONVERT_PROGRESS_PREFIX = "LIBYX-PROGRESS "


def _emit_convert_progress():
    """A page-progress callback for `pdf_epub.convert`, writing one line per
    whole percent to stderr.

    Per PERCENT and not per page: the reading loop calls back 968 times on the
    longest book in the corpus, and every one of those would cross a pipe, a
    Tauri channel and a DOM write to move a bar by a tenth of a pixel. The first
    and last page always report, so the bar starts where the reader is looking
    and finishes full rather than at 99%.
    """
    last = -1

    def report(done: int, total: int) -> None:
        nonlocal last
        pct = int(done * 100 / total) if total else 0
        if pct == last and done not in (1, total):
            return
        last = pct
        print(f"{CONVERT_PROGRESS_PREFIX}"
              f'{{"phase":"reading","done":{done},"total":{total}}}',
              file=sys.stderr, flush=True)

    return report


def _run_kepub(epub_path: str, kepub_path: str) -> int:
    """One-shot: write a KEPUB beside a finished EPUB, print JSON, exit.

    Invoked by the Rust `kepub_convert` command when the Send-to-e-reader pane
    has its "Kobo format" box ticked. The conversion is `app.kepub` (kepubify's
    rules, ported — see that module's docstring for why not the binary).

    Same fd-1→stderr discipline as `_run_assess`: the import chain prints, and
    a stray line would corrupt the one JSON object Rust parses. Always exits 0
    with `{"ok": bool, ...}`; a failure carries `error` written for the pane.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        from app.kepub import convert_epub_to_kepub

        report = convert_epub_to_kepub(Path(epub_path), Path(kepub_path))
        payload = json.dumps({
            "ok": True,
            "path": kepub_path,
            "documents": report.documents,
            "spans": report.spans,
            "skipped": report.skipped,
        })
    except Exception as exc:  # noqa: BLE001 — the pane gets one line, whatever broke
        payload = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        os.dup2(real_stdout_fd, 1)
        os.close(real_stdout_fd)
    sys.stdout.write(payload + "\n")
    sys.stdout.flush()
    return 0


def _run_convert_pdf(pdf_path: str, mode: str,
                     repair_hyphens: bool = True,
                     hyphen_model: str | None = None) -> int:
    """One-shot: convert a PDF to an EPUB Libyx can open, print JSON, exit.

    Invoked by the Rust `convert_pdf` command at drop time, BEFORE anything else
    sees the file. That placement is the whole design (§7 of
    docs/PDF_TRANSLATION_INVESTIGATION.md): once a PDF has become an EPUB, the
    rest of the pipeline — assess, glossary, translate, polish, Compare, the
    colophon, Send — proceeds without knowing a PDF was ever involved, and not
    one line below this point had to change.

    `mode` is "book" or "magazine" and comes from the user. No heuristic is
    trusted with that question: the two produce different EPUBs (one undivided
    document for Detect chapters, or one document per article) and guessing
    wrong is worse than asking.

    Same fd-1→stderr discipline as `_run_assess` — pdfminer and the import chain
    both print, and either would corrupt the JSON channel. Always exits 0 with a
    structured payload so the UI never parses a partial line.
    """
    import json
    import os
    import tempfile

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        from app.pdf_classify import classify_pdf
        from app.pdf_epub import convert

        source = Path(pdf_path)
        verdict = classify_pdf(source)
        if not verdict.translatable:
            # A refusal, not a fault. The classifier's `detail` is written for a
            # reader, and `reason` is the stable code the UI can branch on.
            payload = json.dumps({
                "ok": False, "refused": True,
                "reason": verdict.reason, "error": verdict.detail,
                "signals": verdict.signals,
            })
        else:
            # Written beside the PDF is wrong (the folder may be read-only, and
            # a stray .epub next to the user's library is litter). A temp file
            # is enough: new_book() copies it into the work dir on registration.
            out_dir = Path(tempfile.mkdtemp(prefix="libyx-pdf-"))
            out = out_dir / f"{source.stem}.epub"
            meta = convert(source, out, mode=mode,
                           repair_hyphens=repair_hyphens,
                           hyphen_model=hyphen_model,
                           on_progress=_emit_convert_progress())
            # …and leave the folder readable as a book. `source.epub` beside it
            # (hard-linked, so not a second copy of a 3MB file) plus a meta.json
            # is everything `_compare_impl` needs from a root — which is what
            # lets the reading view open on a conversion nobody has registered
            # yet. A book is only registered when a RUN starts, so until then
            # there is no epub_id to ask about, and the text just converted is
            # the one thing there is no way to look at. Best-effort: a
            # filesystem that refuses the link means no preview, never a failed
            # import.
            preview_root: str | None = None
            # The receipt goes in the SAME file, and that is what makes it
            # durable: `new_book` carries it into the book's own meta.json at
            # registration, so the Library route shows what the import did just
            # as the conversion route does. Until this, the numbers existed for
            # one dialog and were then unrecoverable — the book that most needs
            # them is the one being looked at a week later.
            receipt = {
                "folios_dropped": getattr(meta, "folios_dropped", 0),
                "running_heads_dropped": getattr(meta, "running_heads_dropped", 0),
                "publisher_marks_dropped": getattr(meta, "publisher_marks_dropped", 0),
                "hyphens_repaired": getattr(meta, "hyphens_repaired", 0),
                "sections_written": getattr(meta, "sections_written", 0),
                "references_carried": getattr(meta, "references_carried", 0),
                "apparatus_carried": getattr(meta, "apparatus_carried", 0),
                "blocks_discarded": getattr(meta, "blocks_discarded", 0),
                "notes": [],
            }
            try:
                (out_dir / "source.epub").hardlink_to(out)
                (out_dir / "meta.json").write_text(json.dumps({
                    "epub_id": "", "filename": out.name, "title": meta.title,
                    "author": meta.author, "language": meta.language,
                    "import_receipt": receipt,
                }), encoding="utf-8")
                preview_root = str(out_dir)
            except OSError as exc:
                logger.warning("convert-pdf: no preview root for %s — %s", out, exc)
            payload = json.dumps({
                "ok": True,
                "epub_path": str(out),
                "preview_root": preview_root,
                "mode": mode,
                "title": meta.title,
                "author": meta.author,
                "language": meta.language,
                "title_source": meta.title_source,
                "language_source": meta.language_source,
                "hyphens_repaired": getattr(meta, "hyphens_repaired", 0),
                "references_carried": getattr(meta, "references_carried", 0),
                "apparatus_carried": getattr(meta, "apparatus_carried", 0),
                "folios_dropped": getattr(meta, "folios_dropped", 0),
                "running_heads_dropped": getattr(meta, "running_heads_dropped", 0),
                "publisher_marks_dropped": getattr(meta, "publisher_marks_dropped", 0),
                "sections_written": getattr(meta, "sections_written", 0),
            })
    except ValueError as exc:
        # convert() raises this for "nothing readable here" — expected, not a
        # crash, and the message is already written for a reader.
        logger.warning("convert-pdf: refusing %s — %s", pdf_path, exc)
        payload = json.dumps({"ok": False, "refused": True,
                              "reason": "no_text", "error": str(exc)})
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad file
        logger.exception("convert-pdf failed for %s", pdf_path)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _run_pile(action: str, args: list[str], *, title: str = "",
              language: str = "", author: str = "", source_url: str = "",
              fetch_pictures: bool = True) -> int:
    """One-shot pile operations: add, compose, list, remove, rename, order,
    cover, uncover, bind.

    One subcommand rather than six, because each one is a single call the UI
    makes and answers with the whole pile. Six subparsers here would mean six
    Tauri commands there, all of them the same four lines.

    Same fd-1→stderr discipline as `_run_convert_pdf`, and the same contract:
    always exit 0 with a structured payload, so the UI never parses a partial
    line. `refused: true` is a file the user can do something about — not an
    EPUB, nothing readable in it — as opposed to a fault.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        from app import clippings
        from app.epub_merge import MergeError
        from app.paste_compose import ComposeError

        def pile() -> list:
            return [clippings.as_payload(c) for c in clippings.list_clippings()]

        def cover() -> str | None:
            """The chosen cover as a PATH, not as bytes.

            Every action answers with it, the way every action answers with the
            whole pile — so the panel cannot drift from what is on disk. A path
            rather than a data URL because this reply is sent on every reorder
            and every rename, and a re-encoded JPEG is a few hundred kilobytes;
            the UI reads the file once, when the path changes.
            """
            found = clippings.stored_cover()
            return str(found) if found else None

        if action == "add":
            source = Path(args[0])
            added = clippings.add_clipping(source.name, source.read_bytes())
            payload = json.dumps({"ok": True,
                                  "added": clippings.as_payload(added),
                                  "pile": pile(), "cover": cover()})
        elif action == "list":
            payload = json.dumps({"ok": True, "pile": pile(), "cover": cover()})
        elif action == "remove":
            # Every id it was given, not just the first. The argument has always
            # been a list — the caller sent one element and this read `args[0]`,
            # so clearing five articles meant five sidecar spawns and five full
            # re-reads of the pile. One call now, and the count comes back
            # instead of a bool: "how many went" is the only thing a caller can
            # act on when it asked about several.
            removed = sum(1 for cid in args if clippings.remove_clipping(cid))
            payload = json.dumps({"ok": True, "removed": removed,
                                  "pile": pile(), "cover": cover()})
        elif action == "rename":
            clippings.rename_clipping(args[0], title)
            payload = json.dumps({"ok": True, "pile": pile(), "cover": cover()})
        elif action == "order":
            clippings.reorder_clippings(list(args))
            payload = json.dumps({"ok": True, "pile": pile(), "cover": cover()})
        elif action == "refresh":
            clippings.refresh_clipping(args[0])
            payload = json.dumps({"ok": True, "pile": pile(), "cover": cover()})
        elif action == "cover":
            # Arrives as a FILE for the same reason a paste does: it is a
            # re-encoded JPEG of a few hundred kilobytes, which is no size for
            # an argument vector.
            clippings.set_cover(Path(args[0]).read_bytes())
            payload = json.dumps({"ok": True, "pile": pile(), "cover": cover()})
        elif action == "uncover":
            clippings.clear_cover()
            payload = json.dumps({"ok": True, "pile": pile(), "cover": cover()})
        elif action == "compose":
            # The paste arrives as a FILE, never as an argument. The measured
            # specimen was 328 KB of HTML; argv is the wrong pipe for that, and
            # a size limit that only bites on long articles is a bug that waits.
            source_html = Path(args[0]).read_text(encoding="utf-8", errors="replace")
            # No "en" fallback here any more: an unnamed language is detected
            # from the text by the composer (D-683).
            added = clippings.compose_clipping(
                source_html, title=title, language=language,
                author=author, source_url=source_url,
                fetch_pictures=fetch_pictures)
            payload = json.dumps({"ok": True,
                                  "added": clippings.as_payload(added),
                                  "pile": pile(), "cover": cover()})
        elif action == "add-text":
            # A dropped .md or .txt. Rendered to HTML and sent through the same
            # composer a paste uses, so it is stored, edited and bound exactly
            # like one (D-478, D-683).
            added = clippings.add_text_clipping(Path(args[0]),
                                                fetch_pictures=fetch_pictures)
            payload = json.dumps({"ok": True,
                                  "added": clippings.as_payload(added),
                                  "pile": pile(), "cover": cover()})
        elif action == "keep":
            # `keep on ID…` / `keep off ID…` — several at once, one call.
            changed = clippings.set_keep_original(list(args[1:]),
                                                  args[0] == "on")
            payload = json.dumps({"ok": True, "changed": changed,
                                  "pile": pile(), "cover": cover()})
        elif action == "render":
            # Pasted Markdown → HTML for the paste dialog to SHOW. Touches
            # nothing: what the user then confirms goes through `compose` like
            # any other paste. One renderer for files and pastes, so the preview
            # is what a dropped file of the same text would have become.
            from app.text_intake import markdown_to_html
            text = Path(args[0]).read_text(encoding="utf-8", errors="replace")
            payload = json.dumps({"ok": True, "html": markdown_to_html(text)})
        elif action == "bind":
            payload = json.dumps(_bind_pile(args, title=title, language=language))
        else:
            payload = json.dumps({"ok": False,
                                  "error": f"unknown pile action {action!r}"})
    except (MergeError, ComposeError) as exc:
        # Written for a reader already — the user chose the wrong file, pasted
        # nothing, or the pile is empty. Not a fault.
        logger.warning("pile %s refused: %s", action, exc)
        payload = json.dumps({"ok": False, "refused": True, "error": str(exc)})
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad file
        logger.exception("pile %s failed", action)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _run_calibre_list(library: str = "") -> int:
    """One-shot: read the user's Calibre library and print it as JSON.

    Read-only from end to end — `app.calibre_library` opens `metadata.db` with
    `mode=ro`, so SQLite itself refuses a write. Nothing here creates, moves or
    modifies a single file in the user's library.

    `library` empty means "whichever one Calibre has open"; a path switches to
    another library the user has opened before. The whole library comes back in
    one reply because it is one query — the whole library in 7 ms on the reference
    machine — so the picker's search runs in memory rather than round-tripping.

    Same fd-1→stderr discipline and the same always-exit-0 contract as
    `_run_pile`: `refused: true` is a situation the user can act on (no Calibre,
    a library folder that moved, a database from a newer Calibre) rather than a
    fault.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        from app.calibre_library import library_payload

        payload = json.dumps(library_payload(library or None))
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad library
        logger.exception("calibre-list failed for %r", library)
        payload = json.dumps({"ok": False, "error": str(exc), "books": [],
                              "libraries": []})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _run_fetch_article(url: str) -> int:
    """One-shot: fetch an article from its address and print it.

    Deliberately does NOT touch the pile. The frontend puts what comes back into
    the same field a paste lands in, so the user reads it — and sees a refusal,
    or a page that gave up only its cookie banner — before anything is stored.
    A door that files things away before you have looked at them is a door you
    stop trusting.

    Same fd-1→stderr discipline and the same always-exit-0 contract as
    `_run_pile`: `refused: true` is something the user can act on (a site that
    will not hand the page over), as opposed to a fault.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        from app.article_fetch import FetchError, fetch_article

        got = fetch_article(url)
        payload = json.dumps({
            "ok": True, "url": got.url, "title": got.title, "author": got.author,
            "published": got.published, "language": got.language, "site": got.site,
            "html": got.html, "words": got.words, "pictures": got.pictures,
            "warnings": got.warnings,
        })
    except FetchError as exc:
        logger.warning("fetch-article refused: %s", exc)
        payload = json.dumps({"ok": False, "refused": True, "error": str(exc)})
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad page
        logger.exception("fetch-article failed for %s", url)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _bind_pile(ids: list[str], *, title: str, language: str = "") -> dict:
    """Bind the pile into an EPUB, somewhere the user can find it again.

    The folder carries the `source.epub` hard link and `meta.json` that
    `_run_convert_pdf` leaves, so the reading view can open the result before
    anything registers it — a book only gets an id when a RUN starts, and until
    then the book just built is the one thing there would be no way to look at.

    What differs from the conversion is WHERE. A converted PDF goes to a temp
    folder because it is a step on the way to a translation; a bound book is a
    thing the user just made, and "where did it go" is the first question it
    raises. It goes under the work dir — see `clippings.bound_book_path`.
    """
    import json
    from dataclasses import asdict

    from app import clippings

    name = (title or "Collected articles").strip()
    out = clippings.bound_book_path(name)
    out_dir = out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    report = clippings.bind_clippings(out, title=name,
                                      ids=list(ids) or None,
                                      language=language or None)
    preview_root: str | None = None
    try:
        (out_dir / "source.epub").hardlink_to(out)
        (out_dir / "meta.json").write_text(json.dumps({
            "epub_id": "", "filename": out.name, "title": report.title,
            "author": "", "language": report.language,
        }), encoding="utf-8")
        preview_root = str(out_dir)
    except OSError as exc:
        logger.warning("pile bind: no preview root for %s — %s", out, exc)
    return {
        "ok": True,
        "epub_path": str(out),
        "folder": str(out_dir),
        "preview_root": preview_root,
        "title": report.title,
        "language": report.language,
        "chapters": report.chapter_count,
        "words": report.words,
        "warnings": report.warnings,
        "sources": [asdict(s) for s in report.sources],
    }


def _run_assess_polish(chapters_dir: str) -> int:
    """One-shot polish truncation assessment: print ONLY a JSON object with the
    densest polish sub-batch's required output tokens to the real stdout, then
    exit. Invoked by the Rust `assess_polishable_book` Tauri command when a book
    is selected for polishing. Same fd-1→stderr redirect discipline as
    `_run_assess` so stray import/parse output can't corrupt the JSON channel.
    Always exits 0 with a structured {"ok": bool, ...} payload.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)  # point fd 1 at stderr so stray prints can't corrupt output
    try:
        from pathlib import Path

        from app.translatability import (
            assess_polishable_book,
            polish_translatable_chars,
        )

        required = assess_polishable_book(chapters_dir)
        # Translatable-only byte total (apparatus + deselected passthrough
        # excluded) so the polish cost estimate can scope out what polish skips
        # — the polish analogue of translate's D-168 scope fix. source.epub is
        # the sibling of chapters/ in the book work-dir.
        translatable = polish_translatable_chars(
            chapters_dir, Path(chapters_dir).parent / "source.epub"
        )
        payload = json.dumps({
            "ok": True,
            "required_output_tokens": required,
            "translatable_chars": translatable,
        })
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad book
        logger.exception("assess-polish failed for %s", chapters_dir)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _save_glossary_impl(epub_id: str, raw_glossary: Any) -> dict[str, Any]:
    """Validate a user-edited glossary dict and persist it atomically to
    {epub_id}/glossary.json. Returns a {"ok": bool, ...} result dict.

    Validation goes through the same Pydantic `Glossary` model the translate
    path reads with, so a malformed edit is rejected here with a clear error
    instead of being silently dropped at translate-time
    (existing_valid_glossary → None → no glossary used). Pure (no stdout/fd
    side effects) so it is directly unit-testable; the CLI wrapper
    `_run_save_glossary` handles I/O.
    """
    from app.glossary import Glossary
    from app.storage import book_paths, write_text_atomic

    paths = book_paths(epub_id)
    if not paths.source.exists():
        return {"ok": False, "error": f"Unknown book (epub_id={epub_id})"}
    try:
        validated = Glossary.model_validate(raw_glossary)
    except Exception as exc:  # noqa: BLE001 — surface a clear validation error
        return {"ok": False, "error": f"Invalid glossary: {exc}"}
    write_text_atomic(
        paths.glossary,
        json.dumps(validated.model_dump(by_alias=True), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"ok": True, "epub_id": epub_id}


def _run_save_glossary(epub_id: str, glossary_json_path: str) -> int:
    """One-shot: validate a user-edited glossary and persist it atomically to
    {epub_id}/glossary.json. Print ONLY a JSON object to the real stdout, then
    exit. Invoked by the Rust `save_glossary` Tauri command after the user
    edits the glossary table.

    The edited glossary is read from `glossary_json_path` (a temp file Rust
    writes) rather than argv, so large glossaries (style examples, many terms)
    can't hit argv length limits.

    Same fd-1→stderr redirect discipline as `_run_assess`. Always exits 0 with
    a structured {"ok": bool, ...} payload.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)  # point fd 1 at stderr so stray prints can't corrupt output
    try:
        raw = json.loads(Path(glossary_json_path).read_text(encoding="utf-8"))
        result = _save_glossary_impl(epub_id, raw)
        payload = json.dumps(result)
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad edit
        logger.exception("save-glossary failed for %s", epub_id)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _first_heading_display(content: bytes) -> str:
    """The chapter's own first heading, in its original case, for use as a label.

    NOT `app.epub._first_heading_text` — that one lowercases, because it exists
    to classify a document, not to name one. "PROLOGUE" is a fine classification
    key and a poor thing to show a reader.
    """
    from app.translator import _parse_xhtml

    root = _parse_xhtml(content)
    if root is None:
        return ""
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1].lower() if isinstance(el.tag, str) else ""
        if tag in ("h1", "h2", "h3", "h4"):
            text = " ".join("".join(el.itertext()).split())
            if text:
                return text[:120]
    return ""


def _tidy_filename_label(name: str) -> str:
    """A last-resort label from a file name: no directory, no extension.

    "OEBPS/DICK_9780307497192_EPUB_C01_R1.HTM" is not a chapter title, but
    "DICK_9780307497192_EPUB_C01_R1" at least fits the rail without truncating to
    the same prefix as every one of its neighbours.
    """
    base = name.rsplit("/", 1)[-1]
    for ext in (".xhtml", ".html", ".htm"):
        if base.lower().endswith(ext):
            return base[: -len(ext)]
    return base


def _chapter_label(toc_name: str | None, name: str, chapter_id: str,
                   content: bytes) -> str:
    """What to call this chapter on screen, best source first.

    MEASURED over the reference library: 850 of 2816 spine documents (30%) have
    no TOC entry and fell straight through to a file name — 59 of 74 books are
    affected, so this is the normal case rather than an oddity. The chapter's own
    first heading recovers a real title for 43% of them ("Prologue", "Dead
    Reckoning"), and the rest at least stop reading as identical path prefixes.

    Collapses whitespace: TOC titles often carry embedded newlines
    (e.g. "I\\nRESURRECTION AND DEATH") that look broken in a dropdown.
    """
    label = " ".join((toc_name or "").split())
    if label:
        return label
    looks_like_a_file = "/" in name or name.lower().endswith(
        (".htm", ".html", ".xhtml"))
    if looks_like_a_file:
        heading = _first_heading_display(content)
        if heading:
            return heading
        return _tidy_filename_label(name)
    return " ".join((name or chapter_id).split())


def _compare_impl(epub_id: str, *, root: "Path | None" = None) -> dict[str, Any]:
    """Assemble a book's three per-chapter texts for the compare viewer.

    Reads the SOURCE EPUB once (via _read_spine_documents) for spine order,
    human chapter labels AND — since session 189 — the source XHTML itself,
    which that same parse already had in hand and used to discard. Each chapter
    then carries up to three texts: the source, the translated
    (chapters/{sid}.xhtml) and the polished (polish_chapters/{sid}.xhtml), so
    the viewer can offer all three pairings (original⇄translation,
    original⇄polished, translation⇄polished) without a second sidecar spawn.

    Chapters are NO LONGER dropped for missing a side. A chapter with no
    translated file is a fact about the book — 43 spine documents on the
    reference machine — and a view that omits it without saying so is the same
    defect D-232 was about. The frontend decides what to show; this function
    reports. `source_blocks` (letter-bearing blocks in the SOURCE) is what
    separates "a cover/nav document, nothing to read" from "a real chapter that
    never got translated", so that decision can be made without re-parsing.

    `state` is `app.chapter_status`'s verdict for the chapter — translated,
    gaps, unchanged_{skipped,selected,unknown}, no_text, unknown or missing —
    i.e. what the last run actually did, on the same evidence hierarchy the
    Re-translate panel uses. None when the book has no prior run.

    `changed_blocks` per chapter comes from the polish pass's own
    {sid}.polish_diff.json (block-level record of what polish rewrote); it is
    the count polish recorded and is None for chapters polished before that
    artifact existed. It is advisory only — the viewer computes its own inline
    highlight from the two XHTML files, so a missing count never breaks the view.

    Pure (no stdout/fd side effects) so it is directly unit-testable; the CLI
    wrapper `_run_compare` handles the I/O + fd discipline.
    """
    import zipfile

    from app.chapter_status import _blocks, _has_letters, compute_chapter_states
    from app.epub import _opf_base_dir, _read_spine_documents
    from app.proof_flags import load_dismissed
    from app.storage import BookPaths, book_paths, load_meta, safe_id

    # `root` is a directory that is NOT a registered book: a PDF just converted,
    # sitting in its temp folder with the EPUB written as `source.epub`. Every
    # path below is derived from the root, and none of the output directories
    # exist there — so the same function returns the same shape with
    # `translated: False` and the source alone, which is exactly the reading
    # view. See docs/SOURCE_REVIEW_INVESTIGATION.md.
    paths = BookPaths(epub_id=epub_id, root=root) if root else book_paths(epub_id)
    if not paths.source.exists():
        return {"ok": False, "error": f"Unknown book (epub_id={epub_id})"}

    meta = load_meta(paths)
    # An EMPTY chapters/ is a book that was never run, not a book whose every
    # chapter went missing — new_book() creates the directory at registration
    # (storage.py:656), so its existence proves nothing. Same test
    # compute_chapter_states makes, and the reason it can return {}. Checked
    # before the spine parse: a book with nothing to compare against shouldn't
    # pay for one.
    translated = any(paths.chapters.glob("*.xhtml")) if paths.chapters.is_dir() else False
    polished = (
        any(paths.polish_chapters.glob("*.xhtml"))
        if paths.polish_chapters.is_dir() else False
    )

    # An untranslated book is still read, and `translated: False` still travels
    # with it. It used to return here with an empty chapter list, on the ground
    # that "a book with nothing to compare against shouldn't pay for one" —
    # which is true of the COMPARISON and false of the book. A PDF import
    # produces a source EPUB that nothing else in the app can show, so until a
    # translation had been paid for there was no way to see what was imported.
    # Everything below already tolerates the case: `compute_chapter_states`
    # returns {} for a book with no chapters directory (chapter_status.py:146),
    # and both output paths are read with `.exists()` guards.
    doc_items, _landmarks, toc_map, _fixed = _read_spine_documents(paths.source)

    # A document's `name` above is ebooklib's, i.e. the MANIFEST href — relative
    # to the OPF, not the name of the zip entry. 443 of the library's 1003 books
    # (44%) keep their OPF in a subfolder, and for every one of them a picture
    # resolved against the bare name misses the archive entirely. `_opf_base_dir`
    # is the same mapping head-reinjection has used since D-081, which named this
    # exact mismatch; the reading view's `href` simply never asked for it.
    opf_base = _opf_base_dir(str(paths.source))

    # The chapter as the FILE holds it, not as ebooklib re-serialises it.
    #
    # `item.get_content()` hands back a pretty-printed round-trip of the parsed
    # tree, and pretty-printing indents INSIDE inline markup. One pasted article
    # holds `<i>…newsletter. </i><i><a>Sign up for it here</a></i><i>.</i>` on one
    # line; ebooklib returns it with a newline and eight spaces between each of
    # those, which the browser then renders as a space — the reader sees "Sign up
    # for it here ." with a gap before the full stop that the article does not
    # have.
    #
    # It also broke every correction on such a paragraph, and that is the reason
    # this is read here rather than filed as a cosmetic complaint. `source_edit`
    # addresses a block by its text and reads the ARCHIVE, so the view was
    # sending an address carrying whitespace the file has never held; `locate`
    # missed, and the answer came back as "that paragraph is no longer in the
    # chapter — it may have been changed by an earlier edit" about a paragraph in
    # plain view. Worse, a `set_block` on one WOULD have matched had the address
    # resolved, and would have written the injected whitespace into the book for
    # good. The view and the editor have to be reading the same bytes.
    #
    # **Only while the source is still the thing being addressed**, which is the
    # same gate `source_edit.refuse_reason` uses. The rule is that the source
    # column has to be read the same way as whatever it is lined up against: for
    # the reading view that is the ARCHIVE, because `source_edit` writes there;
    # for Compare it is the pipeline's own reading, because `chapters/{sid}.xhtml`
    # was produced from it and the two columns pair by index. Measured over the
    # 1003-EPUB library: 989 books read to the same block count either way, but
    # **11 do not** — a Calibre conversion whose empty `<div>`s survive ebooklib's
    # round-trip and are dropped by the archive's own bytes (18 blocks against 8
    # on one chapter). Reading raw unconditionally would have unpaired Compare's
    # columns on those, for no gain: a translated book cannot be source-edited.
    #
    # Falls back to ebooklib's copy per document: a book whose OPF points at an
    # entry the archive does not have still opens, exactly as it did before.
    raw_documents: dict[str, bytes] = {}
    if not (translated or polished):
        try:
            with zipfile.ZipFile(paths.source) as zin:
                entries = set(zin.namelist())
                for _cid, doc_name, _bytes in doc_items:
                    entry = posixpath.normpath(posixpath.join(opf_base, doc_name))
                    if entry in entries:
                        raw_documents[doc_name] = zin.read(entry)
        except (OSError, zipfile.BadZipFile, KeyError):
            raw_documents = {}

    # What the last run actually did, per chapter. `skipped_chapters` from the
    # run's own production_summary.json is the only artifact that separates "you
    # skipped this" from "it was selected and came back in the source language"
    # (D-232). The saved overrides are consulted only where the run record is
    # silent; the synthesized ones the assess path builds are deliberately NOT
    # used here — they are derived from the same skipped_chapters list, so they
    # can only ever restate step 1 or step 3 of the hierarchy, never change it.
    states = compute_chapter_states(
        doc_items,
        chapters_dir=paths.chapters,
        overrides=_load_persisted_chapter_overrides_for_assess(str(paths.source)),
        skipped_names=_run_record_for_assess(str(paths.source)),
    )

    chapters: list[dict[str, Any]] = []
    for chapter_id, name, content in doc_items:
        sid = safe_id(chapter_id)
        try:
            source_html = raw_documents.get(name, content).decode(
                "utf-8", errors="replace")
        except Exception:  # noqa: BLE001 — a bad byte must not sink the book
            continue

        st = states.get(chapter_id)
        # Letter-bearing source blocks: 0 means a cover, a title-page image or a
        # nav document — nothing to read side by side, whatever the pipeline did
        # with it. Counted from the SOURCE so it is knowable even for chapters
        # that never produced an output file, which is exactly the case the
        # frontend needs it for. `total_blocks` is already this number whenever
        # the two sides lined up, so re-parse only the chapters where it isn't
        # (missing / unaligned) rather than every chapter in the book.
        source_blocks = st.total_blocks if st else None
        if source_blocks is None:
            src_blocks = _blocks(content)
            source_blocks = (
                sum(1 for b in src_blocks if _has_letters(b))
                if src_blocks is not None else None
            )

        translated_html = polished_html = None
        t_path = paths.chapters / f"{sid}.xhtml"
        p_path = paths.polish_chapters / f"{sid}.xhtml"
        try:
            if t_path.exists():
                translated_html = t_path.read_text(encoding="utf-8")
        except OSError:
            pass
        try:
            if p_path.exists():
                polished_html = p_path.read_text(encoding="utf-8")
        except OSError:
            pass

        # Advisory change count from the polish pass's own per-chapter diff.
        changed_blocks: int | None = None
        diff_path = paths.polish_chapters / f"{sid}.polish_diff.json"
        if diff_path.exists():
            try:
                diff = json.loads(diff_path.read_text(encoding="utf-8"))
                cc = diff.get("change_count")
                if isinstance(cc, int):
                    changed_blocks = cc
            except (OSError, json.JSONDecodeError):
                pass

        label = _chapter_label(toc_map.get(name), name, chapter_id, content)
        chapters.append({
            "chapter_id": chapter_id,
            # `safe_id` appends a short hash, so the frontend cannot derive the
            # name this chapter's files (and its edit overlay) live under. It
            # travels with the chapter rather than being guessed.
            "safe_id": sid,
            "name": label,
            # Where the document lives INSIDE the EPUB — the ZIP ENTRY, prefix
            # and all. `name` above is the chapter's human label, which cannot
            # resolve anything; a picture's `src` is relative to the document
            # that references it, so the reading view needs the document's own
            # path to find it, and a path that stops short of the OPF folder
            # resolves every picture to an entry the archive does not have.
            "href": posixpath.normpath(posixpath.join(opf_base, name)),
            "source_html": source_html,
            "source_blocks": source_blocks,
            "translated_html": translated_html,
            "polished_html": polished_html,
            "changed_blocks": changed_blocks,
            "state": st.state if st else None,
            "unchanged_blocks": st.unchanged_blocks if st else None,
            "total_blocks": st.total_blocks if st else None,
        })

    return {
        "ok": True,
        "translated": translated,
        "polished": polished,
        "title": meta.get("title"),
        "author": meta.get("author"),
        "source_language": meta.get("language"),
        "target_language": meta.get("target_language"),
        "run": _run_facts(paths.production_summary),
        "polish_run": _run_facts(paths.polish_summary),
        "chapters": chapters,
        # Human edits already on file, both passes, in ONE payload — the viewer
        # switches pairing without another sidecar spawn and must be able to show
        # which paragraphs are edited the instant it does.
        "edits": _load_edit_overlays(paths),
        # What the import did, and which of its hints the reader has already
        # judged. Both ride this payload because `meta` is read above anyway:
        # Proof & Fix opens on exactly one of these two calls, and a second
        # spawn to fetch two small facts it could have had for free is a spawn
        # the user waits for.
        "receipt": meta.get("import_receipt") or None,
        "dismissed": load_dismissed(meta),
    }


def _load_edit_overlays(paths) -> dict[str, Any]:
    """Every chapter's human-edit overlay, keyed by pass then by safe id.

    Best-effort: a book with no edits gets `{"translate": {}, "polish": {}}`, and
    an unreadable overlay is simply absent rather than an error — the editor's
    job is to show the translation even when a side-car file has gone bad.
    """
    from app.rebuild import PASS_POLISH, PASS_TRANSLATE, load_chapter_edits

    out: dict[str, Any] = {}
    for pass_kind in (PASS_TRANSLATE, PASS_POLISH):
        per_chapter: dict[str, Any] = {}
        directory = paths.edits(pass_kind)
        if directory.is_dir():
            for p in sorted(directory.glob("*.json")):
                ce = load_chapter_edits(paths, pass_kind, p.stem)
                if ce and ce.blocks:
                    per_chapter[p.stem] = {
                        str(i): {"html": b.html, "was": b.was}
                        for i, b in sorted(ce.blocks.items())
                    }
        out[pass_kind] = per_chapter
    return out


# The raw run facts the compare viewer's header line reports. RAW codes only:
# the summaries also carry *_label fields, but those are the COLOPHON labels,
# localised to the READER's language ("Batch (asynkron)", "Stark") — the UI maps
# the stable codes itself (_MODE_LABELS in main.ts). Sending the labels would put
# Swedish in an English UI.
_RUN_FACT_KEYS = (
    "model", "mode", "intensity", "cost_usd", "started_at", "finished_at",
    "total_chapters", "translatable_chapters",
)


def _run_facts(summary_path: Path) -> "dict[str, Any] | None":
    """A run's headline facts from its summary JSON, or None when the run never
    happened (or its record predates the file).

    A key that is absent stays ABSENT rather than becoming 0: a book whose
    summary has no `cost_usd` must be able to say "no figure recorded" instead of
    reporting a free translation (D-230 — null is not zero, all the way through).
    Best-effort; a malformed summary is no record at all, never an error.
    """
    try:
        if not summary_path.exists():
            return None
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        return {k: data[k] for k in _RUN_FACT_KEYS if data.get(k) is not None}
    except (OSError, json.JSONDecodeError):
        return None


def _run_compare_source(root: str) -> int:
    """One-shot: emit the chapter texts of a CONVERSION that is not a book yet.

    `root` is the temp folder `convert-pdf` left behind, holding the EPUB it
    produced as `source.epub`. Nothing there has been registered — a book only
    gets an epub_id when a RUN starts — so `_compare_impl`'s usual lookup has
    nothing to find, and it is given the root instead.

    Offline and free, like `compare`: two file reads and no model. The Rust
    command spawns the sidecar without keys and this path must never need them.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        result = _compare_impl("", root=Path(root))
        payload = json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad book
        logger.exception("compare-source failed for %s", root)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _edit_source_impl(epub_id: str, root: str, ops: Any) -> dict[str, Any]:
    """Correct a book's SOURCE text and report what happened.

    Reached from the reading view, which opens on books that have not been run —
    a just-converted PDF sitting in its temp folder, or a registered book that
    has never been translated. Either way the correction rewrites `source.epub`
    in Libyx's own working copy; there is no third editing PASS here and nothing
    downstream to keep in step, which is the whole reason this is small. See
    `app/source_edit.py` and docs/SOURCE_EDIT_INVESTIGATION.md.

    Returns the same payload `_compare_impl` does, with the receipt folded in,
    so the viewer redraws from the reply instead of spending a second spawn on
    re-reading the book it just changed.

    Offline and free: no model, no key, two file reads and a write.
    """
    from app.source_edit import SourceEditError, edit_source, refuse_reason
    from app.storage import BookPaths, book_paths

    if not isinstance(ops, list) or not ops:
        return {"ok": False, "error": "No corrections were sent."}
    paths = BookPaths(epub_id="", root=Path(root)) if root else book_paths(epub_id)
    if not paths.source.exists():
        return {"ok": False, "error": f"Unknown book (epub_id={epub_id})"}
    # Asked HERE and not only in the UI. The frontend hides the editing controls
    # on a translated book, but a command that trusted the caller for that would
    # be one stale window away from cutting a delivered book's chapters loose
    # from the source they were named after.
    refusal = refuse_reason(paths)
    if refusal:
        return {"ok": False, "error": refusal}

    # "Put it back" is one op and not a list of inverses. Deleting a paragraph
    # has no inverse to undo it with, so what this offers is the book as it was
    # IMPORTED — see `app.source_edit._backup`.
    if len(ops) == 1 and str(ops[0].get("op") or "") == "revert_all":
        from app.source_edit import revert_source

        if not revert_source(paths.root):
            return {"ok": False, "error": "This book has not been corrected."}
        payload = _compare_impl(epub_id, root=Path(root) if root else None)
        payload["edit_applied"] = 0
        payload["edit_failed"] = 0
        payload["edit_detail"] = []
        payload["reverted"] = True
        return payload

    # The structure pass's Undo. Like `revert_all` it is a whole-book restore
    # and not an op list: the pass rewrote every chapter it read.
    if len(ops) == 1 and str(ops[0].get("op") or "") == "undo_structure":
        from app.source_edit import restore_structure_snapshot

        if not restore_structure_snapshot(paths.root):
            return {"ok": False, "error": "There is no structure change to undo."}
        payload = _compare_impl(epub_id, root=Path(root) if root else None)
        payload["edit_applied"] = 1
        payload["edit_failed"] = 0
        payload["edit_detail"] = []
        return payload

    try:
        result = edit_source(paths.root, ops)
    except SourceEditError as exc:
        return {"ok": False, "error": str(exc)}

    payload = _compare_impl(epub_id, root=Path(root) if root else None)
    payload["edit_applied"] = result.applied
    payload["edit_failed"] = result.failed
    payload["edit_detail"] = [r.detail for r in result.reports if not r.ok and r.detail]
    return payload


def _structure_pass_impl(epub_id: str, root: str, model: str,
                         chapter_ids: Any) -> dict[str, Any]:
    """Run the structure pass over a book's source and write the result back.

    The one command on Proof & Fix that SPENDS: every block of every chosen
    chapter goes to the reader's provider, which is why the Rust side injects
    keys here and nowhere else on this view. See `app/structure_pass.py`.

    Reasoning is held at none or low whatever model is chosen. The labels are a
    classification, which is what `_call_json_schema`'s cap is for — and the one
    provider whose level travels with a JOB (DeepSeek, default `high`) is bound
    to `off` here, because there is no job and its default would apply.

    Returns `_compare_impl`'s payload with the receipt folded in, so the view
    redraws from the reply.
    """
    import asyncio

    from app.source_edit import SourceEditError, refuse_reason, write_structured
    from app.storage import BookPaths, book_paths
    from app.structure_pass import restructure_epub
    from app.translator import set_deepseek_effort

    model = (model or "").strip()
    if not model:
        return {"ok": False, "error": "No model was chosen."}
    if chapter_ids is not None and (not isinstance(chapter_ids, list) or not chapter_ids):
        return {"ok": False, "error": "No chapters were chosen."}
    paths = BookPaths(epub_id="", root=Path(root)) if root else book_paths(epub_id)
    if not paths.source.exists():
        return {"ok": False, "error": f"Unknown book (epub_id={epub_id})"}
    refusal = refuse_reason(paths)
    if refusal:
        return {"ok": False, "error": refusal}

    wanted = None if chapter_ids is None else {str(c) for c in chapter_ids}
    report = _emit_convert_progress()

    def tick(done: int, total: int) -> None:
        report(done, total)

    async def go():
        set_deepseek_effort("off")
        return await restructure_epub(paths.source.read_bytes(), model=model,
                                      chapter_ids=wanted, on_progress=tick)

    result = asyncio.run(go())
    receipt = {
        "documents": result.documents,
        "changed": result.changed,
        "blocks": result.blocks,
        "judged": result.judged,
        "failed_windows": result.failed_windows,
        **(result.tally or {}),
    }
    if result.judged == 0:
        return {"ok": False, "structure": receipt,
                "error": result.error or "The model judged nothing."}
    if result.changed:
        try:
            write_structured(paths.root, result.epub_bytes)
        except SourceEditError as exc:
            return {"ok": False, "structure": receipt, "error": str(exc)}
    payload = _compare_impl(epub_id, root=Path(root) if root else None)
    payload["structure"] = receipt
    # A partial run is still a run: what was judged was applied. The first
    # failure goes back with it so the reader learns why the rest was not.
    if result.error:
        payload["structure_warning"] = result.error
    return payload


def _run_structure_pass(epub_id: str, root: str, request_json_path: str) -> int:
    """One-shot: run the structure pass, print the redrawn book, exit.

    Progress goes to stderr with the same prefix `convert-pdf` uses, so the Rust
    side reads it with the same parser.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        raw = json.loads(Path(request_json_path).read_text(encoding="utf-8"))
        result = _structure_pass_impl(epub_id, root, str(raw.get("model") or ""),
                                      raw.get("chapter_ids"))
        payload = json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad run
        logger.exception("structure-pass failed for %s%s", epub_id, root)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _proof_flags_impl(epub_id: str, root: str, payload: Any) -> dict[str, Any]:
    """Record which import hints the reader has judged, and report the list back.

    Proof & Fix's queue asks about paragraph pairs that look torn. "Looks fine"
    is an answer, and an answer that does not survive the dialog closing is not
    worth asking for — so it is kept with the book, in `meta.json`, beside the
    receipt (`app/proof_flags.py` explains the address).

    This is metadata and not an edit: nothing in the EPUB moves. It is gated on
    `refuse_reason` all the same, because the whole view is unreachable once a
    translation exists and a judgement recorded against a book nobody can open
    is a judgement nobody can take back.

    Offline and free, like every other command hanging off this view.
    """
    from app.proof_flags import apply_dismissals
    from app.source_edit import refuse_reason
    from app.storage import BookPaths, book_paths, load_meta, save_meta

    if not isinstance(payload, dict):
        return {"ok": False, "error": "Nothing to record."}
    dismiss = payload.get("dismiss") or []
    restore = payload.get("restore") or []
    if not isinstance(dismiss, list) or not isinstance(restore, list):
        return {"ok": False, "error": "Nothing to record."}

    paths = BookPaths(epub_id="", root=Path(root)) if root else book_paths(epub_id)
    if not paths.source.exists():
        return {"ok": False, "error": f"Unknown book (epub_id={epub_id})"}
    refusal = refuse_reason(paths)
    if refusal:
        return {"ok": False, "error": refusal}

    meta = load_meta(paths)
    keys = apply_dismissals(meta, dismiss, restore)
    save_meta(paths, meta)
    return {"ok": True, "dismissed": keys}


def _run_proof_flags(epub_id: str, root: str, payload_json_path: str) -> int:
    """One-shot: record the reader's answers, print the new list, exit.

    The payload travels in a temp file for the same reason the corrections do:
    it carries the flagged paragraphs' own text as their address.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        raw = json.loads(Path(payload_json_path).read_text(encoding="utf-8"))
        payload = json.dumps(_proof_flags_impl(epub_id, root, raw), ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad answer
        logger.exception("proof-flags failed for %s%s", epub_id, root)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _run_edit_source(epub_id: str, root: str, ops_json_path: str) -> int:
    """One-shot: apply source corrections, print the redrawn book, exit.

    The ops arrive in a temp file rather than argv for the reason every other
    prose-carrying command here does: each one carries the paragraph's own text
    as its address, and a paragraph runs to 3,766 characters in the reference
    library.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        raw = json.loads(Path(ops_json_path).read_text(encoding="utf-8"))
        result = _edit_source_impl(epub_id, root, raw.get("ops"))
        payload = json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad edit
        logger.exception("edit-source failed for %s%s", epub_id, root)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _export_source_impl(root: str, out_path: str) -> dict[str, Any]:
    """Copy a book's working EPUB out to somewhere the reader chose.

    What this is FOR. A PDF import is the expensive half of getting a book into
    Libyx — the conversion, then Detect chapters, then whatever the reader
    corrected in Proof & Fix. All of that lives in `source.epub` inside Libyx's
    own folder, where it is reachable only through Libyx and only for as long as
    the book stays in the library. A reader who wants to translate next month,
    or on another machine, or with something else entirely, had to keep the PDF
    and do the whole import again. This hands them the EPUB instead.

    It is a COPY, never a move or a hard link: `source.epub` shares an inode
    with `{stem}.epub` in a conversion folder (see `source_edit.write_source`),
    and handing the reader one end of that link would make their file change
    under them the next time they corrected a paragraph.

    Offline and free — no LLM, no network, no key. It is a file copy.
    """
    from app.storage import write_bytes_atomic

    source = Path(root) / "source.epub"
    if not source.is_file():
        return {"ok": False, "error": "This book's source could not be found."}
    out = Path(out_path)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        # Atomic, like every other write in the app: a half-copied EPUB from a
        # full disk looks exactly like a whole one in a file picker.
        write_bytes_atomic(out, source.read_bytes())
    except OSError as exc:
        return {"ok": False, "error": f"Could not write the file: {exc}"}
    return {"ok": True, "path": str(out), "bytes": out.stat().st_size}


def _run_export_source(root: str, out_path: str) -> int:
    """One-shot: copy the working EPUB out, print a JSON receipt, exit.

    Same fd-1→stderr discipline as its neighbours — nothing here parses an
    EPUB, but the rule is the channel's, not the operation's.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        payload = json.dumps(_export_source_impl(root, out_path), ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad path
        logger.exception("export-source failed for %s", root)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _run_resplit(root: str, boundaries_json_path: str) -> int:
    """One-shot: cut a converted book at the boundaries the reader confirmed.

    WHY THIS EXISTS AT ALL. The re-split used to be applied at Start, by
    `_read_epub_bytes`, from boundaries the frontend held in memory. Everything
    between Detect chapters and Start therefore saw the book as it was BEFORE
    the cut, and said so:

      * Proof & Fix opened on "1 chapter · 2716 ¶" — accurate about the file,
        and the opposite of what the reader had just confirmed;
      * the scorecard kept the signals it was built with, so a book showing
        "18 of 18" still carried "No chapter divisions — press Detect chapters"
        and a "Large chapters · sent in about 44 pieces" warning about a
        document that was about to stop existing;
      * and a Proof & Fix dismissal is keyed on `chapter_id`. The cut mints new
        ones (`libyxch000`…), so every hint the reader judged in that window was
        orphaned the moment the run started. Verified against a real conversion:
        `chapter_0…` stored, `libyxch000…` looked up, no match.

    Cutting HERE makes all three go away at once, because everything downstream
    then reads a book that really has those chapters.

    Only ever a folder Libyx owns and wrote — a conversion under the system temp
    dir, or a clipping/bound pile under the work dir. The Rust side enforces that
    (`is_editable_root`); the user's own EPUB is never rewritten.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        from app.epub import safe_read_epub, spine_documents_from_book
        from app.epub_resplit import (ResplitFragmentUnreadable,
                                      resplit_uploaded_epub)
        from app.source_edit import write_source

        root_dir = Path(root)
        source = root_dir / "source.epub"
        if not source.is_file():
            raise FileNotFoundError(f"no source.epub in {root}")
        raw = json.loads(Path(boundaries_json_path).read_text(encoding="utf-8"))
        bounds = raw.get("boundaries") or []
        data = source.read_bytes()
        out = resplit_uploaded_epub(data, bounds)
        if out != data:
            # `write_source`, never a bare write: a conversion folder holds the
            # book under TWO names hard-linked to one inode, and an atomic
            # replace breaks the link — leaving the reading view and the run
            # looking at different bytes. See its docstring.
            write_source(root_dir, out)
        docs, *_ = spine_documents_from_book(safe_read_epub(str(source)))
        payload = json.dumps({"ok": True, "chapters": len(docs),
                              "changed": out != data}, ensure_ascii=False)
    except ResplitFragmentUnreadable as exc:
        # Named separately from the hiccups below because it is the one refusal
        # the caller must NOT quietly retry at Start: a fragment the parser
        # rejects will be rejected identically there, and staging the cut only
        # moves an unavoidable failure somewhere less visible. The reason code
        # is what lets the confirm dialog say so instead of closing like a
        # success.
        logger.error("resplit refused for root=%s: %s", root, exc)
        payload = json.dumps({"ok": False, "error": str(exc),
                              "reason": "fragment_unreadable"}, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — a failed cut must not kill the UI
        logger.exception("resplit failed for root=%s", root)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _run_compare(epub_id: str) -> int:
    """One-shot: emit a book's source / translated / polished chapter texts as a
    single JSON object on the real stdout, then exit. Invoked by the Rust
    `get_polish_comparison` Tauri command when the user opens the compare viewer.
    All three texts ship in one payload so switching pairing in the viewer is
    instant instead of costing another sidecar spawn.

    Same fd-1→stderr redirect discipline as `_run_assess` (ebooklib + lxml emit
    stray output while parsing the source EPUB, which would corrupt the JSON
    channel). Always exits 0 with a structured {"ok": bool, ...} payload.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)  # point fd 1 at stderr so stray prints can't corrupt output
    try:
        result = _compare_impl(epub_id)
        payload = json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad book
        logger.exception("compare failed for %s", epub_id)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


#: Which two of the three texts an export pairs. Same three names the compare
#: viewer uses (`ComparePairing` in main.ts) so the export can simply inherit
#: whatever the user is already looking at.
_EXPORT_PAIRINGS = {
    "source_translation": ("source_html", "translated_html"),
    "source_polished": ("source_html", "polished_html"),
    "translation_polished": ("translated_html", "polished_html"),
}


def _export_bilingual_impl(
    epub_id: str,
    out_path: str,
    pairing: str,
    left_label: str,
    right_label: str,
    strings: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Write a book's two-column review export to `out_path`.

    A second consumer of `_compare_impl` — the same call the compare viewer
    makes, whose payload already carries every chapter's source, translated and
    polished XHTML in spine order with human labels. Nothing new is read from
    disk and nothing is computed twice.

    Offline and free: no LLM, no network, no API key. The Rust command spawns
    the sidecar without keys, exactly as `compare` does, and this path must never
    need them.

    The file is written through `write_text_atomic` — a half-written export from
    a full disk or a crash would look like a complete one to the user, and this
    is the app-wide rule for disk writes anyway.

    Pure enough to unit-test directly; the CLI wrapper `_run_export_bilingual`
    owns the fd discipline.
    """
    from app.editor_export import ExportChapter, render_bilingual_html
    from app.storage import safe_id, write_text_atomic

    sides = _EXPORT_PAIRINGS.get(pairing)
    if sides is None:
        return {"ok": False, "error": f"Unknown pairing: {pairing}"}

    data = _compare_impl(epub_id)
    if not data.get("ok"):
        return data
    if not data.get("translated"):
        return {"ok": False, "error": "This book has no translation to export."}

    left_key, right_key = sides
    chapters = [
        ExportChapter(
            chapter_id=safe_id(c.get("chapter_id") or ""),
            label=c.get("name") or c.get("chapter_id") or "",
            left_html=c.get(left_key),
            right_html=c.get(right_key),
        )
        # source_blocks == 0 is a cover, a plate or a nav document: nothing to
        # read on either side, whatever the pipeline did with it. Same filter the
        # viewer applies (main.ts openCompareDialog), for the same reason — and
        # unlike a chapter that was never translated, dropping these hides
        # nothing a reviewer could act on.
        for c in data.get("chapters", [])
        if c.get("source_blocks") != 0
    ]
    if not chapters:
        return {"ok": False, "error": "This book has no readable chapters."}

    doc, stats = render_bilingual_html(
        title=data.get("title") or "",
        author=data.get("author") or "",
        left_label=left_label,
        right_label=right_label,
        chapters=chapters,
        strings=strings,
    )
    write_text_atomic(Path(out_path), doc, encoding="utf-8")

    return {
        "ok": True,
        "path": out_path,
        "bytes": len(doc.encode("utf-8")),
        "rows": stats.rows,
        "identical_rows": stats.identical_rows,
        "chapters_paired": stats.chapters_paired,
        "chapters_unpaired": stats.chapters_unpaired,
        "chapters_one_sided": stats.chapters_one_sided,
    }


#: Which chapter directory an edit belongs to, from the pairing the user is
#: looking at. The RIGHT column is the one being edited, so the pairing decides:
#: on a polished book it is the polished text that ships, and an edit to the
#: draft would never reach a reader.
_PAIRING_EDIT_PASS = {
    "source_translation": "translate",
    "source_polished": "polish",
    "translation_polished": "polish",
}


def _resolve_and_save_chapter(
    paths, pass_kind: str, chapter_id: str, blocks: Any,
) -> dict[str, Any]:
    """Anchor one chapter's edits in the pipeline's own partition and store them.

    Shared by the single-chapter save (the editor's incremental commits) and the
    book-wide one (find-and-replace), so both anchor identically — a replacement
    that resolved blocks differently from a typed edit would be a second, subtly
    different editor.
    """
    from app.rebuild import (
        BlockEdit,
        ChapterEdits,
        EditReport,
        apply_edits_to_chapter,
        normalise_edit_html,
        save_chapter_edits,
    )
    from app.storage import safe_id
    from app.translator import _find_paragraphs, _parse_xhtml

    sid = safe_id(chapter_id)
    chapters_dir = (paths.chapters if pass_kind == "translate"
                    else paths.polish_chapters)
    chapter_file = chapters_dir / f"{sid}.xhtml"
    if not chapter_file.exists():
        return {"ok": False, "chapter_id": chapter_id,
                "error": f"No such chapter in this version: {chapter_id}"}

    raw = chapter_file.read_bytes()
    root = _parse_xhtml(raw)
    if root is None:
        return {"ok": False, "chapter_id": chapter_id,
                "error": "That chapter could not be read."}
    # `include_verbatim=True` because this is a question about the paragraphs the
    # READER can see and point at, not about the ones the translator bills for.
    # An article-mode PDF import stamps the reference list, masthead, DOI and
    # licence line `data-libyx-verbatim`; the compare viewer has no notion of the
    # attribute and draws them as ordinary editable rows. Without this the
    # handler could not see the paragraph the reader had just corrected, and the
    # edit went to `unmatched` and was dropped. `_find_paragraphs`' own docstring
    # makes this argument for `app/source_edit`, which was given the flag for it;
    # this path never got it. The block is in the chapter file and in the
    # delivered EPUB, so the edit is applicable — `apply_edits_to_chapter` reads
    # the same partition, and its stored `was` turns any index shift on an
    # existing overlay into a reported stale rather than a misapplied edit.
    own_blocks = [b for b in _find_paragraphs(root, include_verbatim=True)
                  if not b.xpath("ancestor::*[local-name()='head']")]
    texts = ["".join(b.itertext()).strip() for b in own_blocks]

    parsed: dict[int, "BlockEdit"] = {}
    unmatched: list[str] = []
    # WHICH of the caller's entries were kept, by position. The frontend mirrors
    # this receipt into its overlay, and `unmatched` cannot serve: it carries
    # truncated text with no way back to the entry that produced it, so a
    # dropped edit kept its row mark and both counters.
    accepted: list[int] = []
    for pos, entry in enumerate(blocks or []):
        if not isinstance(entry, dict):
            return {"ok": False, "chapter_id": chapter_id,
                    "error": "Bad edit payload."}
        was = str(entry.get("was") or "").strip()
        if not was:
            unmatched.append("(an edit arrived without the text it replaces)")
            continue
        occurrence = int(entry.get("occurrence") or 0)
        hits = [i for i, t in enumerate(texts) if t == was]
        if not hits:
            unmatched.append(was[:70])
            continue
        idx = hits[occurrence] if occurrence < len(hits) else hits[0]
        accepted.append(pos)
        parsed[idx] = BlockEdit(
            index=idx,
            html=normalise_edit_html(str(entry.get("html") or "")),
            was=was,
            edited_at=entry.get("edited_at"),
        )

    report = EditReport()
    if parsed:
        apply_edits_to_chapter(
            raw, ChapterEdits(chapter_id=chapter_id, blocks=parsed),
            chapter_label=chapter_id, report=report,
        )

    save_chapter_edits(paths, pass_kind, sid, chapter_id, parsed)
    return {
        "ok": True,
        "chapter_id": chapter_id,
        "safe_id": sid,
        "blocks": len(parsed),
        "would_apply": report.applied,
        "stale": report.stale,
        "unparsable": report.unparsable,
        "unmatched": unmatched,
        "accepted": accepted,
        "detail": report.stale_detail[:10],
    }


def _save_book_edits_impl(
    epub_id: str, pass_kind: str, chapters: Any,
) -> dict[str, Any]:
    """Store edits for MANY chapters in one call.

    Find-and-replace across a book touches dozens of chapters, and one sidecar
    spawn per chapter would make a single "replace all" cost tens of process
    starts. This is that operation's shape: everything at once, one receipt.

    Each chapter's overlay is REPLACED by what it is given, exactly as the
    single-chapter save does — so a chapter present in the payload with an empty
    block list is a revert of that chapter, and a chapter absent from the payload
    is left alone.
    """
    from app.rebuild import PASS_POLISH, PASS_TRANSLATE
    from app.storage import book_paths

    if pass_kind not in (PASS_TRANSLATE, PASS_POLISH):
        return {"ok": False, "error": f"Unknown pass: {pass_kind}"}
    paths = book_paths(epub_id)
    if not paths.source.exists():
        return {"ok": False, "error": f"Unknown book (epub_id={epub_id})"}
    if not isinstance(chapters, list):
        return {"ok": False, "error": "Bad payload: expected a list of chapters."}

    results: list[dict[str, Any]] = []
    blocks = would_apply = stale = unparsable = 0
    unmatched: list[str] = []
    failed: list[str] = []
    for item in chapters:
        if not isinstance(item, dict):
            return {"ok": False, "error": "Bad payload: expected chapter objects."}
        res = _resolve_and_save_chapter(
            paths, pass_kind, str(item.get("chapter_id") or ""), item.get("blocks"))
        results.append(res)
        if not res.get("ok"):
            failed.append(res.get("chapter_id") or "?")
            continue
        blocks += res["blocks"]
        would_apply += res["would_apply"]
        stale += res["stale"]
        unparsable += res["unparsable"]
        unmatched.extend(res["unmatched"])

    return {
        "ok": True,
        "epub_id": epub_id,
        "pass": pass_kind,
        "chapters": len(results),
        "chapters_failed": failed,
        "blocks": blocks,
        "would_apply": would_apply,
        "stale": stale,
        "unparsable": unparsable,
        "unmatched": unmatched[:20],
    }


def _save_chapter_edits_impl(
    epub_id: str, pass_kind: str, chapter_id: str, blocks: Any,
) -> dict[str, Any]:
    """Persist the human edits for one chapter, as an overlay.

    `blocks` is a LIST of `{"was": …, "html": …, "occurrence": n}` — the
    paragraph's ORIGINAL TEXT and its replacement, **never a row index**.

    That distinction is the whole design here, and D-404 is why. There are three
    block partitions in this app: the pipeline's `_find_paragraphs`, the compare
    viewer's `COMPARE_BLOCK_SELECTOR`, and `chapter_status`'s. They agree on how
    many blocks a chapter has almost always, but they are NOT the same list —
    `_find_paragraphs` counts `<aside>` and the viewer does not; the viewer
    counts `<dt>`, `<dd>` and `<pre>` and `_find_paragraphs` does not. A row
    index from the viewer therefore does not name the same paragraph on this
    side, and an editor that trusted it would write a person's corrected
    sentence over a neighbouring paragraph.

    So the viewer sends the text it was looking at, and this function anchors it
    in the partition that owns the file — exactly D-404's rule. `occurrence`
    disambiguates a book that repeats a paragraph verbatim.

    Each edit's HTML is normalised from what a contenteditable produced into
    XHTML a chapter can hold, then DRY-RUN against the real file, so the user
    learns while still looking at the paragraph that an edit will not apply.

    An empty list reverts the chapter: the overlay file is removed.
    """
    from app.rebuild import PASS_POLISH, PASS_TRANSLATE
    from app.storage import book_paths

    if pass_kind not in (PASS_TRANSLATE, PASS_POLISH):
        return {"ok": False, "error": f"Unknown pass: {pass_kind}"}
    paths = book_paths(epub_id)
    if not paths.source.exists():
        return {"ok": False, "error": f"Unknown book (epub_id={epub_id})"}

    result = _resolve_and_save_chapter(paths, pass_kind, chapter_id, blocks)
    if not result.get("ok"):
        return result
    return {**result, "epub_id": epub_id, "pass": pass_kind}


def _run_save_chapter_edits(epub_id: str, pass_kind: str, chapter_id: str,
                            edits_json_path: str) -> int:
    """One-shot: persist one chapter's human edits, print a JSON receipt, exit.

    The edits arrive in a temp file rather than argv — a chapter's worth of
    rewritten prose has no bound that argv respects. Same fd discipline as
    `_run_compare`; always exits 0 with a structured payload.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        raw = json.loads(Path(edits_json_path).read_text(encoding="utf-8"))
        result = _save_chapter_edits_impl(
            epub_id, pass_kind, chapter_id, raw.get("blocks"))
        payload = json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad edit
        logger.exception("save-chapter-edits failed for %s", epub_id)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _clear_book_edits_impl(epub_id: str, pass_kind: str) -> dict[str, Any]:
    """Throw away every human edit for one pass of one book.

    The undo a book-wide replacement needs. Per-chapter undo is the right size
    for a paragraph someone typed and the wrong size for a replacement that
    touched forty chapters.
    """
    from app.rebuild import PASS_POLISH, PASS_TRANSLATE, clear_all_edits
    from app.storage import book_paths

    if pass_kind not in (PASS_TRANSLATE, PASS_POLISH):
        return {"ok": False, "error": f"Unknown pass: {pass_kind}"}
    paths = book_paths(epub_id)
    if not paths.source.exists():
        return {"ok": False, "error": f"Unknown book (epub_id={epub_id})"}

    blocks, chapters = clear_all_edits(paths, pass_kind)
    return {"ok": True, "epub_id": epub_id, "pass": pass_kind,
            "blocks": blocks, "chapters": chapters}


def _run_clear_book_edits(epub_id: str, pass_kind: str) -> int:
    """One-shot: discard a book's human edits for one pass, print JSON, exit."""
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        payload = json.dumps(_clear_book_edits_impl(epub_id, pass_kind))
    except Exception as exc:  # noqa: BLE001 — never crash the UI
        logger.exception("clear-book-edits failed for %s", epub_id)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _count_edits_impl(epub_id: str) -> dict[str, Any]:
    """How many paragraphs a person has rewritten in this book, per pass.

    Deliberately its own command rather than a field on `compare`: the caller is
    a pre-flight check before a PAID polish run, and `compare` reads every
    chapter of both versions to answer a question this one answers by listing a
    directory.
    """
    from app.rebuild import PASS_POLISH, PASS_TRANSLATE, count_edits
    from app.storage import book_paths

    paths = book_paths(epub_id)
    if not paths.source.exists():
        return {"ok": False, "error": f"Unknown book (epub_id={epub_id})"}
    out: dict[str, Any] = {"ok": True, "epub_id": epub_id}
    for pass_kind in (PASS_TRANSLATE, PASS_POLISH):
        blocks, chapters = count_edits(paths, pass_kind)
        out[pass_kind] = {"blocks": blocks, "chapters": chapters}
    return out


def _run_count_edits(epub_id: str) -> int:
    """One-shot: print the book's human-edit counts as JSON, exit."""
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        payload = json.dumps(_count_edits_impl(epub_id))
    except Exception as exc:  # noqa: BLE001 — never crash the UI
        logger.exception("count-edits failed for %s", epub_id)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


async def _paragraph_action_impl(epub_id: str, payload: dict) -> dict[str, Any]:
    """Ask a model about one paragraph, and hand back what it said.

    **The one command in the compare view that spends money.** Every other
    surface there is spawned WITHOUT keys and is free by construction; this one
    is spawned with them, deliberately and separately, so that guarantee stays
    true of everything else rather than becoming true of nothing.

    Writes nothing. The suggestion goes back to the UI, and only if the user
    accepts it does it travel the ordinary overlay path — which is what keeps an
    accepted suggestion revertable and counted like any other human edit.
    """
    from app.paragraph_actions import ACTION_TERM_MAP, run_action, term_form_map
    from app.storage import book_paths, existing_valid_glossary

    paths = book_paths(epub_id)
    if not paths.source.exists():
        return {"ok": False, "error": f"Unknown book (epub_id={epub_id})"}

    meta: dict[str, Any] = {}
    try:
        meta = json.loads(paths.meta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass

    # The book's own glossary, because a paragraph re-done in isolation has none
    # of the chapter's context — the glossary is the only thing keeping it using
    # the same name for the same character as the chapters around it.
    #
    # `existing_valid_glossary` and not `load_glossary`: it validates and returns
    # None on a corrupt file, which is the same answer the pipeline gives, rather
    # than raising into a paragraph action the user is standing in front of.
    try:
        glossary = existing_valid_glossary(paths)
    except (OSError, ValueError):
        glossary = None

    target = (payload.get("target_language")
              or meta.get("target_language") or "English")
    source = payload.get("source_language") or meta.get("language") or ""
    action = str(payload.get("action") or "")

    # The one request here that asks about the BOOK rather than one paragraph:
    # which word forms the translation currently uses for a term, and what the
    # matching forms of its replacement are. One call stands in for rewriting
    # every matching paragraph — see `term_form_map`.
    if action == ACTION_TERM_MAP:
        result = await term_form_map(
            source_term=str(payload.get("source_term") or ""),
            target_term=str(payload.get("target_term") or ""),
            samples=payload.get("samples") or [],
            target_language=str(target),
            source_language=str(source),
            model=str(payload.get("model") or ""),
            glossary=glossary,
        )
        return {
            "ok": not result.error,
            "action": ACTION_TERM_MAP,
            "forms": [{"from": k, "to": v} for k, v in result.forms.items()],
            "safe_in_place": result.safe_in_place,
            "note": result.note,
            "cost_usd": result.cost_usd,
            "usage_by_model": result.usage_by_model,
            "error": result.error,
        }

    result = await run_action(
        action=action,
        source_html=str(payload.get("source_html") or ""),
        current_html=str(payload.get("current_html") or ""),
        target_language=str(target),
        source_language=str(source),
        model=str(payload.get("model") or ""),
        glossary=glossary,
        source_term=str(payload.get("source_term") or ""),
        target_term=str(payload.get("target_term") or ""),
    )
    return {
        "ok": not result.error,
        "action": result.action,
        "suggestions": result.suggestions,
        "explanation": result.explanation,
        "cost_usd": result.cost_usd,
        "usage_by_model": result.usage_by_model,
        "error": result.error,
    }


def _run_paragraph_action(epub_id: str, payload_json_path: str) -> int:
    """One-shot: run one paragraph action, print JSON, exit.

    The payload arrives in a temp file rather than argv for the reason every
    other prose-carrying command here does: a paragraph is up to 3766 characters
    in the reference library and argv has a limit.
    """
    import json as _json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        raw = _json.loads(Path(payload_json_path).read_text(encoding="utf-8"))
        result = asyncio.run(_paragraph_action_impl(epub_id, raw))
        payload = _json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the editor on a bad model
        logger.exception("paragraph-action failed for %s", epub_id)
        payload = _json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _run_save_book_edits(epub_id: str, pass_kind: str, edits_json_path: str) -> int:
    """One-shot: store edits across many chapters, print a JSON receipt, exit.

    What a find-and-replace across a whole book commits through — one spawn for
    the entire operation instead of one per affected chapter.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        raw = json.loads(Path(edits_json_path).read_text(encoding="utf-8"))
        result = _save_book_edits_impl(epub_id, pass_kind, raw.get("chapters"))
        payload = json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad edit
        logger.exception("save-book-edits failed for %s", epub_id)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _rebuild_epub_impl(
    epub_id: str, pass_kind: str, out_path: str,
    bilingual: bool = False, bilingual_order: str = "translation_first",
) -> dict[str, Any]:
    """Build the book's EPUB again from disk, with the human edits applied.

    Offline and free: `app.rebuild` never calls the TOC translator, and this is
    spawned without API keys. Before rebuilding, the translated table of contents
    is harvested from an EPUB the book already produced when the cache is missing
    — 65 of the 74 translated books in the reference library predate that cache,
    and without the harvest they would rebuild with a source-language TOC.
    """
    from app.rebuild import (
        PASS_POLISH,
        PASS_TRANSLATE,
        harvest_toc_titles,
        rebuild_output_epub,
    )
    from app.storage import book_paths, load_meta

    if pass_kind not in (PASS_TRANSLATE, PASS_POLISH):
        return {"ok": False, "error": f"Unknown pass: {pass_kind}"}
    paths = book_paths(epub_id)
    if not paths.source.exists():
        return {"ok": False, "error": f"Unknown book (epub_id={epub_id})"}

    chapters_dir = paths.chapters if pass_kind == PASS_TRANSLATE else paths.polish_chapters
    if not chapters_dir.is_dir() or not any(chapters_dir.glob("*.xhtml")):
        return {"ok": False,
                "error": "This book has no chapters for that version yet."}

    meta = load_meta(paths)
    target_language = str(meta.get("target_language") or "")

    if not paths.toc_titles.exists():
        for candidate in sorted(paths.root.glob("*.epub")):
            if candidate.name == "source.epub":
                continue
            if harvest_toc_titles(paths, candidate, target_language):
                break

    result = rebuild_output_epub(
        paths, pass_kind=pass_kind, output_path=Path(out_path),
        target_language=target_language,
        bilingual_mode=bilingual, bilingual_order=bilingual_order,
    )
    return {
        "ok": True,
        "path": str(result.output_path),
        "bytes": (result.output_path.stat().st_size
                  if result.output_path.exists() else 0),
        "pass": pass_kind,
        "chapters_written": result.chapters_written,
        "chapters_missing": result.chapters_missing,
        "toc_applied": result.toc_applied,
        "toc_total": result.toc_total,
        "edits_applied": result.edits.applied,
        "edits_stale": result.edits.stale,
        "edits_unparsable": result.edits.unparsable,
        "edits_detail": result.edits.stale_detail[:10],
    }


def _run_rebuild_epub(epub_id: str, pass_kind: str, out_path: str,
                      bilingual: bool, bilingual_order: str) -> int:
    """One-shot: rebuild the book's EPUB, print a JSON receipt, exit."""
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        result = _rebuild_epub_impl(
            epub_id, pass_kind, out_path, bilingual, bilingual_order)
        payload = json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad book
        logger.exception("rebuild-epub failed for %s", epub_id)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _run_export_bilingual(epub_id: str, out_path: str, pairing: str,
                          labels_json_path: str) -> int:
    """One-shot: write the two-column review export, print a JSON receipt, exit.

    Column headings and the file's chrome arrive in a temp file rather than argv
    for the reason `save-glossary` does: they are localised user-facing strings
    of unbounded length, and argv has a limit.

    Same fd-1→stderr redirect discipline as `_run_compare` — parsing the source
    EPUB makes ebooklib and lxml write to stdout, which would corrupt the JSON
    channel. Always exits 0 with a structured {"ok": bool, ...} payload.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        raw = json.loads(Path(labels_json_path).read_text(encoding="utf-8"))
        result = _export_bilingual_impl(
            epub_id, out_path, pairing,
            left_label=str(raw.get("left") or "Original"),
            right_label=str(raw.get("right") or "Translation"),
            strings=raw.get("strings") if isinstance(raw.get("strings"), dict) else None,
        )
        payload = json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad book
        logger.exception("export-bilingual failed for %s", epub_id)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


async def _detect_chapters_impl(epub_path: str, model: str) -> dict:
    """Detect intra-document chapter boundaries in a monolithic EPUB (D-196).

    Reads the source once, checks whether it's a monolith, extracts heading
    candidates and has the LLM classify the genuine boundaries. Returns a
    structured payload the Rust `get_chapter_detection` command passes to the UI.
    Not a monolith → is_monolith=False with an empty boundary list.
    """
    from pathlib import Path as _Path

    from app import chapter_detect as cd
    from app.epub import _read_spine_documents
    from app.translatability import build_chapter_entries, chapter_is_non_translatable

    p = _Path(epub_path)
    if not p.exists():
        return {"ok": False, "error": f"File not found: {epub_path}"}
    doc_items, lm, tm, _fx = _read_spine_documents(p)
    classifications = [
        chapter_is_non_translatable(c, landmark_type=lm.get(i), filename=n,
                                    toc_title=tm.get(n), skip_boilerplate=True)
        for i, n, c in doc_items]
    entries = build_chapter_entries(doc_items, classifications, toc_map=tm, toc_tree=None)
    rep = cd.detect_monolith(doc_items, entries)
    if not rep.is_monolith:
        return {"ok": True, "is_monolith": False, "boundaries": [], "monolith_ids": []}
    blocks = cd.flatten_content_blocks(cd.monolith_doc_items(doc_items, rep))
    candidates = cd.extract_candidates(blocks)
    bounds = await cd.classify_boundaries_llm(candidates, blocks, model=model, book_title=p.stem)
    sizes = cd.segment_word_counts(bounds, blocks)
    return {
        "ok": True,
        "is_monolith": True,
        "monolith_ids": list(rep.monolith_ids),
        "boundaries": [{"block_index": b.block_index, "title": b.title,
                        "kind": b.kind, "anchor": b.anchor, "words": w}
                       for b, w in zip(bounds, sizes)],
    }


def _run_detect_chapters(epub_path: str, model: str) -> int:
    """One-shot: run LLM chapter detection and print the boundary JSON. Same
    fd-1→stderr discipline as `_run_compare`; wraps the async impl in asyncio.run."""
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        result = asyncio.run(_detect_chapters_impl(epub_path, model))
        payload = json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the UI on a bad book/model
        logger.exception("detect-chapters failed for %s", epub_path)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


def _count_occurrences_impl(epub_id: str) -> dict:
    """Count how often each glossary entry occurs in the book. No model call.

    Backfill for the ranking D-279 built into the review editor. That ranking
    reads a sibling file written during a glossary BUILD
    (`_run_glossary_as_phase`), so every glossary made before it shipped has
    none — measured at 67 of 67 books in one real library
    (docs/GLOSSARY_EDITOR_INVESTIGATION.md §1). Without it the editor shows
    entries in extraction order, which on the widest book means the first
    twelve names are the author, his publisher and his book designer: front
    matter first, because extraction order tracks order of appearance.

    Everything needed is already on disk, so this is pure local work — the book
    is re-parsed and re-counted, nothing is re-extracted and nothing is billed.
    Measured worst case in that library: 3.7 s for 482 entries over 1.1 M
    characters; typical 0.5 s. Paid once — the file persists.
    """
    from app.epub import extract_book_chapters
    from app.glossary_occurrences import (OCCURRENCES_FILENAME,
                                          write_occurrences)
    from app.storage import book_paths

    paths = book_paths(epub_id)
    if not paths.glossary.exists():
        return {"ok": False, "error": f"No glossary for epub_id={epub_id}"}
    if not paths.source.exists():
        # The one genuinely unfixable case: the counts come from the book text,
        # and the book is gone. The editor keeps its unranked list.
        return {"ok": False, "error": "The book file is no longer on disk"}
    glossary = json.loads(paths.glossary.read_text(encoding="utf-8"))
    chapters = extract_book_chapters(paths.source)
    write_occurrences(paths.root, glossary, chapters)
    if not (paths.root / OCCURRENCES_FILENAME).exists():
        # write_occurrences swallows its own errors by design (a display aid
        # must not fail a paid run), so its silence is the only signal there is.
        return {"ok": False, "error": "Could not write the occurrence counts"}
    return {"ok": True, "epub_id": epub_id}


def _run_count_occurrences(epub_id: str) -> int:
    """One-shot: backfill a book's occurrence counts. Same fd-1→stderr
    discipline as `_run_save_glossary`. Always exits 0 with {"ok": bool, …}."""
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        payload = json.dumps(_count_occurrences_impl(epub_id))
    except Exception as exc:  # noqa: BLE001 — never crash the editor on a bad book
        logger.exception("count-occurrences failed for %s", epub_id)
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


async def _audit_glossary_names_impl(names: list, model: str,
                                     book_title: str) -> dict:
    """Ask which glossary names do not belong — and REMOVE NOTHING.

    The editor button's backend. It returns the verdict so the frontend can show
    it and let the user confirm, which is the whole reason this is a separate
    entry point from `build_glossary_fast(audit_exclusions=True)`: three audits
    have to agree before an entry is offered here, but agreement is not consent.
    Deletion happens in the editor DOM and lands on disk through the ordinary
    `save-glossary` path, so an audit the user dislikes costs them nothing.
    """
    from app.glossary_audit import find_excluded_names

    clean = [n.strip() for n in (names or [])
             if isinstance(n, str) and n.strip()]
    if not clean:
        return {"ok": True, "drop": [], "checked": 0, "flagged": 0,
                "reason": "too_few"}
    verdict = await find_excluded_names(clean, model, book_title=book_title)
    return {
        "ok": True,
        "drop": verdict.drop,
        "checked": verdict.checked,
        "flagged": verdict.flagged,
        "reason": verdict.reason,
    }


def _run_audit_glossary_names(names_json_path: str, model: str,
                              book_title: str) -> int:
    """One-shot: audit a names list and print the verdict JSON. Same
    fd-1→stderr discipline as `_run_detect_chapters`.

    Names arrive in a temp file rather than argv for the reason `save-glossary`
    does it: a long book's list is thousands of entries and argv has a limit.
    """
    import json
    import os

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    try:
        names = json.loads(Path(names_json_path).read_text(encoding="utf-8"))
        result = asyncio.run(
            _audit_glossary_names_impl(names, model, book_title))
        payload = json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — never crash the editor on a bad model
        logger.exception("audit-glossary-names failed")
        payload = json.dumps({"ok": False, "error": str(exc)})
    os.write(real_stdout_fd, payload.encode("utf-8"))
    os.close(real_stdout_fd)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Libyx Tauri sidecar")
    parser.add_argument(
        "--db-path",
        default=None,
        help="Override SQLite state DB path (default: app.paths.state_db_path()).",
    )
    sub = parser.add_subparsers(dest="command")
    _assess = sub.add_parser(
        "assess",
        help="One-shot: assess an EPUB's translatability, print JSON, and exit.",
    )
    _assess.add_argument("epub_path", help="Path to the EPUB to assess.")
    _assess.add_argument(
        "--no-skip-boilerplate",
        action="store_true",
        help="Count front/back matter as translatable (matches the UI toggle).",
    )
    _kepub = sub.add_parser(
        "kepub",
        help="One-shot: write a Kobo KEPUB beside an EPUB, print JSON, and exit.",
    )
    _kepub.add_argument("epub_path", help="The finished EPUB to convert.")
    _kepub.add_argument("kepub_path", help="Where to write the .kepub.epub.")
    _convert_pdf = sub.add_parser(
        "convert-pdf",
        help="One-shot: convert a PDF into an EPUB Libyx can open, print JSON, "
             "and exit.",
    )
    _convert_pdf.add_argument("pdf_path", help="Path to the PDF to convert.")
    _convert_pdf.add_argument(
        "--mode", choices=("book", "article", "magazine"), default="book",
        help="book: one document for Detect chapters. article: one document "
             "per top-level section, read off the paper's own typography. "
             "magazine: one document per article, furniture discarded.",
    )
    _resplit = sub.add_parser(
        "resplit",
        help="One-shot: cut a converted book at confirmed chapter boundaries, "
             "print JSON, and exit.",
    )
    _resplit.add_argument("root", help="The folder convert-pdf or bind left.")
    _resplit.add_argument(
        "boundaries_json_path",
        help='Temp file holding {"boundaries": [...]}; see app/chapter_detect.py.')
    _export_src = sub.add_parser(
        "export-source",
        help="One-shot: copy a book's working EPUB to a chosen path, print "
             "JSON, and exit. The imported book as Libyx has it — conversion, "
             "chapter split and corrections included — so the import does not "
             "have to be redone to translate later or elsewhere.",
    )
    _export_src.add_argument("root", help="The book's working folder.")
    _export_src.add_argument("out_path", help="Where to write the EPUB.")
    _compare_source = sub.add_parser(
        "compare-source",
        help="One-shot: emit the chapter texts of a just-converted folder that "
             "is not a registered book, print JSON, and exit.",
    )
    _compare_source.add_argument("root", help="The folder convert-pdf left.")
    _edit_source = sub.add_parser(
        "edit-source",
        help="One-shot: correct a book's source text before it is translated, "
             "print the redrawn chapter payload, and exit.",
    )
    _edit_source.add_argument(
        "--epub-id", default="",
        help="A registered book. Give this or --root, not both.")
    _edit_source.add_argument(
        "--root", default="",
        help="A conversion folder that is not a registered book yet.")
    _edit_source.add_argument(
        "ops_json_path",
        help="Temp file holding {\"ops\": [...]}; see app/source_edit.py.")
    _structure = sub.add_parser(
        "structure-pass",
        help="One-shot: have a model label a book's blocks, rewrite its "
             "structure from the labels, print the redrawn chapter payload, "
             "and exit. Progress on stderr, prefixed like convert-pdf's.",
    )
    _structure.add_argument(
        "--epub-id", default="",
        help="A registered book. Give this or --root, not both.")
    _structure.add_argument(
        "--root", default="",
        help="A conversion folder that is not a registered book yet.")
    _structure.add_argument(
        "request_json_path",
        help='Temp file holding {"model": ..., "chapter_ids": [...] | null}.')
    _proof_flags = sub.add_parser(
        "proof-flags",
        help="One-shot: record which import hints the reader has judged, print "
             "the stored list, and exit.",
    )
    _proof_flags.add_argument(
        "--epub-id", default="",
        help="A registered book. Give this or --root, not both.")
    _proof_flags.add_argument(
        "--root", default="",
        help="A conversion folder that is not a registered book yet.")
    _proof_flags.add_argument(
        "payload_json_path",
        help="Temp file holding {\"dismiss\": [...], \"restore\": [...]}; each "
             "entry is {chapter_id, upper, lower}. See app/proof_flags.py.")
    _convert_pdf.add_argument(
        "--hyphen-model", default=None,
        help="Which model decides them. Must be one of "
             "app.hyphen_repair.SELECTABLE_MODELS and must have its key; "
             "anything else falls back to the automatic choice rather than "
             "failing the import. Omit to let Libyx choose.",
    )
    _convert_pdf.add_argument(
        "--no-hyphen-repair", action="store_true",
        help="Skip the one paid call the conversion makes. About 69 words per "
             "book are broken over a line end in a way the book itself cannot "
             "resolve; without this step the rule guesses, and it is right "
             "64.7%% of the time.",
    )
    _pile = sub.add_parser(
        "pile",
        help="One-shot: the pile of article EPUBs waiting to be bound into one "
             "book. Prints JSON and exits.",
    )
    _pile.add_argument(
        "action", choices=("add", "add-text", "compose", "render", "list",
                           "remove", "rename", "order", "refresh", "keep",
                           "cover", "uncover", "bind"),
        help="add PATH | add-text MD_OR_TXT_PATH | compose HTML_PATH --title T | "
             "render MARKDOWN_PATH | list | remove ID… | rename ID --title T | "
             "order ID… | refresh ID | keep on|off ID… | cover JPEG_PATH | "
             "uncover | bind --title T [ID…]",
    )
    _pile.add_argument(
        "args", nargs="*",
        help="Ids, a path for `add` or `cover`, or the pasted-HTML file for "
             "`compose`.")
    _pile.add_argument(
        "--title", default="",
        help="The chapter's name for `rename` and `compose`, the book's for "
             "`bind`.")
    _pile.add_argument(
        "--language", default="",
        help="Override the bound book's language. Omit to take it from the "
             "articles, which is right whenever they agree.")
    _pile.add_argument(
        "--author", default="",
        help="`compose` only: the byline to record on the pasted article.")
    _pile.add_argument(
        "--source-url", default="",
        help="`compose` only: where the paste came from, recorded as dc:source.")
    _pile.add_argument(
        "--no-pictures", action="store_true",
        help="`compose` only: do not request the pictures the pasted text points "
             "at. They become visible markers instead. See PRIVACY.md — this is "
             "the only outbound call the pile ever makes.")
    _fetch_article = sub.add_parser(
        "fetch-article",
        help="One-shot: fetch one article from its address, print its readable "
             "part as JSON, and exit. Does not touch the pile.",
    )
    _fetch_article.add_argument("url", help="The article's address.")
    _calibre_list = sub.add_parser(
        "calibre-list",
        help="One-shot: read the user's Calibre library READ-ONLY, print it as "
             "JSON, and exit. Never writes to the library.",
    )
    _calibre_list.add_argument(
        "--library", default="",
        help="Path to a library folder. Empty means the one Calibre has open, "
             "read from its own preferences.")
    _assess_polish = sub.add_parser(
        "assess-polish",
        help="One-shot: estimate the densest polish sub-batch's output tokens, "
             "print JSON, and exit.",
    )
    _assess_polish.add_argument(
        "chapters_dir", help="Path to the book's translated chapters/ directory.",
    )
    _save_glossary = sub.add_parser(
        "save-glossary",
        help="One-shot: validate a user-edited glossary and write it to "
             "{epub_id}/glossary.json, print JSON, and exit.",
    )
    _save_glossary.add_argument("epub_id", help="Book id whose glossary to overwrite.")
    _save_glossary.add_argument(
        "glossary_json_path",
        help="Path to a file containing the edited glossary JSON.",
    )
    _compare = sub.add_parser(
        "compare",
        help="One-shot: emit spine-ordered source/translated/polished chapter "
             "texts (for the compare viewer) as JSON, then exit.",
    )
    _compare.add_argument("epub_id", help="Book id to compare.")
    _export_bi = sub.add_parser(
        "export-bilingual",
        help="One-shot: write a two-column source/target review HTML for a "
             "book, print a JSON receipt, and exit. Offline.",
    )
    _export_bi.add_argument("epub_id", help="Book id to export.")
    _export_bi.add_argument("out_path", help="Absolute path of the .html to write.")
    _export_bi.add_argument(
        "pairing",
        choices=sorted(_EXPORT_PAIRINGS),
        help="Which two texts to pair.",
    )
    _export_bi.add_argument(
        "labels_json_path",
        help="Path to a file with the localised column labels and chrome.",
    )
    _save_edits = sub.add_parser(
        "save-chapter-edits",
        help="One-shot: persist a chapter's human edits as an overlay, print "
             "JSON, and exit. Offline; never writes the machine's chapters.",
    )
    _save_edits.add_argument("epub_id", help="Book id whose chapter was edited.")
    _save_edits.add_argument("pass_kind", choices=["translate", "polish"],
                             help="Which version was edited.")
    _save_edits.add_argument("chapter_id", help="Spine id of the edited chapter.")
    _save_edits.add_argument("edits_json_path",
                             help="Path to a file holding the edited blocks.")
    _save_book = sub.add_parser(
        "save-book-edits",
        help="One-shot: persist human edits across MANY chapters in one call "
             "(find-and-replace), print JSON, and exit. Offline.",
    )
    _save_book.add_argument("epub_id", help="Book id whose chapters were edited.")
    _save_book.add_argument("pass_kind", choices=["translate", "polish"],
                            help="Which version was edited.")
    _save_book.add_argument("edits_json_path",
                            help="Path to a file holding {chapters: [...]}.")
    _clear_edits = sub.add_parser(
        "clear-book-edits",
        help="One-shot: discard every human edit for one pass of a book, "
             "print JSON, and exit. Offline; the machine's chapters are "
             "untouched (they never held the edits).",
    )
    _clear_edits.add_argument("epub_id", help="Book id whose edits to discard.")
    _clear_edits.add_argument("pass_kind", choices=["translate", "polish"],
                              help="Which version's edits to discard.")
    _count_edits = sub.add_parser(
        "count-edits",
        help="One-shot: print how many paragraphs a person has rewritten in "
             "this book, per pass, and exit. Offline; reads no chapters.",
    )
    _count_edits.add_argument("epub_id", help="Book id to count edits for.")
    _para = sub.add_parser(
        "paragraph-action",
        help="One-shot: ask a model about ONE paragraph (re-translate, "
             "alternatives, explain), print JSON, and exit. The only compare-"
             "view command that spends money — it needs API keys.",
    )
    _para.add_argument("epub_id", help="Book the paragraph belongs to.")
    _para.add_argument("payload_json_path",
                       help="Path to a file holding the action and the texts.")
    _rebuild = sub.add_parser(
        "rebuild-epub",
        help="One-shot: build the book's EPUB again from disk with the human "
             "edits applied, print JSON, and exit. Offline — no LLM call.",
    )
    _rebuild.add_argument("epub_id", help="Book id to rebuild.")
    _rebuild.add_argument("pass_kind", choices=["translate", "polish"],
                          help="Which version to build.")
    _rebuild.add_argument("out_path", help="Absolute path of the .epub to write.")
    _rebuild.add_argument("--bilingual", action="store_true",
                          help="Pair every paragraph with its source original.")
    _rebuild.add_argument("--bilingual-order", default="translation_first",
                          choices=["translation_first", "original_first"],
                          help="Which of the two comes first.")
    _detect = sub.add_parser(
        "detect-chapters",
        help="One-shot: detect intra-document chapter boundaries in a monolithic "
             "EPUB via LLM, print JSON, and exit.",
    )
    _detect.add_argument("epub_path", help="Path to the EPUB to detect chapters in.")
    _detect.add_argument("--model", default="claude-sonnet-5",
                         help="Model for boundary classification.")
    _count_occ = sub.add_parser(
        "count-occurrences",
        help="One-shot: count how often each glossary entry occurs in the "
             "book and write the sibling file, print JSON, and exit. Offline.",
    )
    _count_occ.add_argument("epub_id", help="Book id whose counts to backfill.")
    _audit_names = sub.add_parser(
        "audit-glossary-names",
        help="One-shot: ask which glossary names are real people or published "
             "works, print the verdict JSON, and exit. Removes nothing.",
    )
    _audit_names.add_argument(
        "names_json_path",
        help="Path to a file containing the names list as a JSON array.",
    )
    _audit_names.add_argument("--model", default="claude-haiku-4-5",
                              help="Model for the three audits.")
    _audit_names.add_argument("--book-title", default="",
                              help="Book title, for context in the prompt.")
    _selftest = sub.add_parser(
        "_selftest-imports",
        help="Diagnostic: stress litellm cold provider imports across threads "
             "to probe the frozen-import race. --warm applies the startup fix first.",
    )
    _selftest.add_argument(
        "--warm", action="store_true",
        help="Run warm_litellm_providers() before the concurrent probe.",
    )
    args = parser.parse_args()

    if args.command == "_selftest-imports":
        sys.exit(_run_selftest_imports(warm=args.warm))

    if args.command == "assess":
        sys.exit(_run_assess(
            args.epub_path,
            skip_boilerplate=not args.no_skip_boilerplate,
        ))

    if args.command == "pile":
        sys.exit(_run_pile(args.action, list(args.args),
                           title=args.title, language=args.language,
                           author=args.author, source_url=args.source_url,
                           fetch_pictures=not args.no_pictures))
    if args.command == "fetch-article":
        sys.exit(_run_fetch_article(args.url))
    if args.command == "calibre-list":
        sys.exit(_run_calibre_list(args.library))
    if args.command == "kepub":
        sys.exit(_run_kepub(args.epub_path, args.kepub_path))
    if args.command == "convert-pdf":
        sys.exit(_run_convert_pdf(args.pdf_path, args.mode,
                                  not args.no_hyphen_repair,
                                  args.hyphen_model))
    if args.command == "assess-polish":
        sys.exit(_run_assess_polish(args.chapters_dir))

    if args.command == "save-glossary":
        sys.exit(_run_save_glossary(args.epub_id, args.glossary_json_path))

    if args.command == "compare":
        sys.exit(_run_compare(args.epub_id))

    if args.command == "compare-source":
        sys.exit(_run_compare_source(args.root))

    if args.command == "edit-source":
        sys.exit(_run_edit_source(args.epub_id, args.root, args.ops_json_path))

    if args.command == "resplit":
        sys.exit(_run_resplit(args.root, args.boundaries_json_path))

    if args.command == "export-source":
        sys.exit(_run_export_source(args.root, args.out_path))

    if args.command == "structure-pass":
        sys.exit(_run_structure_pass(args.epub_id, args.root, args.request_json_path))

    if args.command == "proof-flags":
        sys.exit(_run_proof_flags(args.epub_id, args.root, args.payload_json_path))

    if args.command == "save-chapter-edits":
        sys.exit(_run_save_chapter_edits(
            args.epub_id, args.pass_kind, args.chapter_id, args.edits_json_path))

    if args.command == "save-book-edits":
        sys.exit(_run_save_book_edits(
            args.epub_id, args.pass_kind, args.edits_json_path))

    if args.command == "clear-book-edits":
        sys.exit(_run_clear_book_edits(args.epub_id, args.pass_kind))

    if args.command == "count-edits":
        sys.exit(_run_count_edits(args.epub_id))

    if args.command == "paragraph-action":
        sys.exit(_run_paragraph_action(args.epub_id, args.payload_json_path))

    if args.command == "rebuild-epub":
        sys.exit(_run_rebuild_epub(
            args.epub_id, args.pass_kind, args.out_path,
            args.bilingual, args.bilingual_order))

    if args.command == "export-bilingual":
        sys.exit(_run_export_bilingual(
            args.epub_id, args.out_path, args.pairing, args.labels_json_path))

    if args.command == "detect-chapters":
        sys.exit(_run_detect_chapters(args.epub_path, args.model))

    if args.command == "count-occurrences":
        sys.exit(_run_count_occurrences(args.epub_id))

    if args.command == "audit-glossary-names":
        sys.exit(_run_audit_glossary_names(
            args.names_json_path, args.model, args.book_title))

    sys.exit(asyncio.run(main(db_path=args.db_path)))
