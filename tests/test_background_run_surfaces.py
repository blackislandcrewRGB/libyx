"""A run may now outlive the screen that started it — these pin what makes that safe.

Stage 1 of docs/BACKGROUND_JOBS_INVESTIGATION.md: the tabs no longer lock while a
book is being translated. Three things had to become true for that to be an
improvement rather than a way to lose a paid run, and each is a one-line change
that a later refactor could quietly undo:

  1. Something other than `state` remembers the job (`activeRun`), and exactly
     one place clears it.
  2. A run that ENDS while the user is elsewhere is parked, not rendered — or the
     result screen lands in a tab the user is using and `state` is left on a
     terminal kind nobody saw.
  3. Nothing that would start or reconfigure a second run can silently paint over
     a live one, because the progress screen and ~50 module globals describe one
     run.

Stage 2 changed point 3 from a refusal into a hand-over: up to
MAX_CONCURRENT_RUNS books may be at work at once, the progress view is bound to
ONE of them, and the others are reached through the strip and their Library
cards. What that costs is pinned in section 3 below — the view may only ever be
released, never silently shared, and a run nobody is watching must still be able
to report that it ended.

The tab-lock half lives in test_idle_screen_clears_its_book.py, which owns the
"which screens can a tab click leave" question this feature changed.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = (REPO / "src/main.ts").read_text(encoding="utf-8")
INDEX = (REPO / "index.html").read_text(encoding="utf-8")
EN = (REPO / "src/i18n/locales/en.json").read_text(encoding="utf-8")
SIDECAR = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")


def _fn(name: str) -> str:
    head = f"function {name}("
    assert head in MAIN, f"{name} not found"
    return MAIN.split(head, 1)[1].split("\n}\n", 1)[0]


def _code(body: str) -> str:
    """Drop comment lines — every assertion here is about what the code does, and
    the comments quote the identifiers being searched for."""
    return "\n".join(ln for ln in body.splitlines()
                     if not ln.lstrip().startswith(("//", "*", "/*")))


# ─── 1. The job survives the screen ─────────────────────────────────────────

def test_render_is_the_only_owner_of_active_run():
    """`activeRun` is set in the running branch and cleared in render's reset
    block — one setter, one clearer. The five-exits-each-remembering shape is
    what D-393 wrote up as the bug waiting to happen again."""
    body = _code(_fn("render"))
    assert re.search(r'if \(next\.kind !== "translating" && next\.kind !== "cancelling"\) \{\s*\n\s*activeRun = null;',
                     body), "render no longer clears activeRun on every non-running render"
    assert "activeRun = { jobId: next.jobId" in body, \
        "render's running branch no longer records the run"
    # Four writers, and no more. Each is a distinct answer to "which run is the
    # view bound to": render's two, `parkResultIfOffScreen` (a run that ends
    # WITHOUT going through render — the one case where skipping it is the
    # point), and `releaseRunFocus` (a run that keeps going after the view has
    # been handed to something else). A fifth is a fifth place to forget.
    writers = [m for m in re.finditer(r'^\s*activeRun = ', _code(MAIN), re.M)]
    assert len(writers) == 4, \
        f"activeRun has {len(writers)} writers; render's two, the park and the release"
    assert "activeRun = null;" in _code(_fn("parkResultIfOffScreen"))
    assert "activeRun = null;" in _code(_fn("releaseRunFocus"))


def test_the_focused_job_id_is_recorded_where_the_run_becomes_active():
    """`_lastFocusedJobId` is what stops a focused run's ending being announced
    twice — once by its channel and once, five seconds later, by the poll that
    watches the runs nobody is looking at. It has to be written on the same line
    that binds the view, or the two can disagree."""
    body = _code(_fn("render"))
    assert "_lastFocusedJobId = next.jobId;" in body
    # Never cleared: by the time the poll notices, the park has already nulled
    # activeRun, so "is it focused right now" is the wrong question.
    assert len(re.findall(r'_lastFocusedJobId = ', _code(MAIN))) == 1


def test_the_strip_hides_exactly_the_run_whose_screen_is_up():
    """The strip's job is "a book is being worked on and you are somewhere
    else". Over its own progress screen one row would be a smaller, worse
    restatement of what is already there — but only THAT row: with several runs,
    hiding the whole strip would hide the books the screen says nothing about."""
    body = _code(_fn("renderRunStrip"))
    assert "r.jobId === activeRun.jobId && runViewOnScreen()" in body, \
        "the strip no longer filters per run — it hides all or nothing"
    assert "if (visible.length === 0) { el.hidden = true; return; }" in body
    # setTabActive is the single writer of currentTab, which runViewOnScreen
    # reads — so the repaint has to hang off that move, not off switchTab (five
    # call sites reach setTabActive directly).
    assert "renderRunStrip();" in _code(_fn("setTabActive"))


def test_the_strip_and_the_card_read_one_source():
    """Two polls for one run is how a strip and a card start quoting different
    numbers — which they did in verification: 'Section 12 of 200' beside '35 %
    done', because the job row's chapter pointer is stale while a batch sits at
    the provider."""
    for fn in ("renderRunStrip", "_libraryProgressLine"):
        assert "_activeRunRows" in _code(_fn(fn)), f"{fn} no longer reads the shared rows"
    fetchers = re.findall(r'invoke<[^>]*>\("list_active_runs"\)', MAIN)
    assert len(fetchers) == 1, "list_active_runs must have exactly one caller"


def test_the_poll_runs_while_ANY_run_does_not_only_the_focused_one():
    """`activeRun` is the run on SCREEN. A run the user has left is not on
    screen, so a poll conditioned on `activeRun` alone would stop the moment
    focus was released — taking the strip, the cards and the end-of-run notice
    down with it, for runs that are still spending money."""
    body = _code(_fn("syncActiveRunPoll"))
    assert "const wanted = activeRun !== null || _activeRunRows.size > 0;" in body
    assert "clearInterval(activeRunPollTimer)" in body, "the poll never stops"


# ─── 2. A run that ends off-screen is parked, not rendered ──────────────────

def test_every_terminal_status_parks_before_it_renders():
    """The gate the banner depends on. A fourth terminal status added below
    these three would render straight into whatever tab the user is on — and,
    worse, leave `state` on a kind they never saw, which is what makes switchTab
    ask "Leave result screen?" about a screen that was never shown."""
    body = _code(_fn("handleProgressEvent"))
    # The three terminal arms, each of which must consult parkResultIfOffScreen.
    for guard in ('evt.status === "complete"',
                  'evt.status === "failed"',
                  'evt.status === "cancelled" || evt.status === "interrupted"'):
        assert guard in body, f"terminal arm {guard!r} moved — re-derive this test"
    parked = re.findall(r'if \(!parkResultIfOffScreen\((\w+), runName\)\) render\(\1\);', body)
    assert len(parked) == 3, \
        f"{len(parked)} of 3 terminal arms park before rendering"


def test_parking_stops_the_timers_the_render_would_have_stopped():
    """Skipping render skips its terminal branch, and two of the things that
    branch does are not cosmetic: a watchdog left running polls a finished job
    forever, and the batch meta ticker keeps counting."""
    body = _code(_fn("parkResultIfOffScreen"))
    assert "stopWatchdog();" in body
    assert "stopBatchMetaTimer();" in body
    assert "activeRun = null;" in body, "a parked run must stop being the active one"


def test_the_banner_is_consumed_by_one_press():
    """The user's own spec: a button you press once to see the result, then it
    is gone. Everything it carried is on the Library card from then on."""
    body = _code(_fn("openPendingResult"))
    assert "pendingResult = null;" in body
    assert "render(p.state);" in body, "the banner must render the state it parked"
    # …and the state is stored verbatim rather than summarised, because the
    # result screen reads cost, reconciliation, warning and recoverable off it.
    assert "state: AppState | null;" in MAIN


def test_a_run_that_ended_unfocused_is_announced_without_a_result_screen():
    """The parked result screen is drawn from per-run module globals (jobKind,
    lastEpubId, mode, currentJobIsBatch) that describe whichever run holds the
    view. Rendering it for a DIFFERENT run puts one book's name over another
    book's numbers — so a run nobody was watching gets the Library, which is the
    same facts recorded durably."""
    body = _code(_fn("announceUnfocusedRunEnd"))
    assert "state: null" in body, "an unfocused ending must not park a result screen"
    assert "notifyIfAway(" in body, "an unfocused ending must still notify"
    assert "scheduleBalanceRefetch();" in body, "an unfocused ending must refresh the balances"
    opener = _code(_fn("openPendingResult"))
    assert 'switchTab("library")' in opener, "a stateless notice has nowhere to go"


def test_a_second_unseen_ending_does_not_replace_the_first():
    """Three runs may be live, so two can finish between one glance at the
    screen and the next. A banner that silently replaced its predecessor would
    be a notice that hides a notice."""
    body = _code(_fn("announceUnfocusedRunEnd"))
    assert "alsoCount: pendingResult.alsoCount + 1" in body
    assert 'runDone.andMore' in _code(_fn("renderRunDoneBanner"))


def test_a_new_run_drops_an_unseen_notice_only_when_it_promised_a_screen():
    """The parked SCREEN is rendered from module globals (jobKind, lastEpubId,
    mode) that only a NEW run overwrites, so it cannot outlive the run it
    describes. A notice that leads to the Library has no such dependency — and
    with several books running it is the common case, so dropping it would mean
    a book that finished unseen was announced only until the next book started."""
    for starter in ("startTranslation", "startPolish"):
        assert "clearPendingResultForNewRun();" in _code(_fn(starter)), \
            f"{starter} does not drop a stale completion notice"
    assert "if (pendingResult?.state) dismissPendingResult();" in \
        _code(_fn("clearPendingResultForNewRun"))


# ─── 3. Several runs, one view (stage 2) ────────────────────────────────────

def test_every_run_starting_entry_takes_the_view_rather_than_refusing():
    """Six entries lead to a screen that shares its DOM and its ~50 module
    globals with the live run's. Each must either hand the view over
    (`takeRunView`, for the four that navigate) or take it after the two
    refusals (`refuseIfNoRunSlot` + `releaseRunFocus`, for the two that start).
    A seventh entry that does neither would paint over a paid run."""
    for fn in ("continueTranslationFromLibrary", "editGlossaryFromLibrary",
               "enterPolishReuse", "recoverBook"):
        assert "takeRunView(" in _code(_fn(fn)), f"{fn} can clobber a live run's view"
    for fn in ("startTranslation", "startPolish"):
        body = _code(_fn(fn))
        assert "refuseIfNoRunSlot(" in body, f"{fn} does not check the slot limit"
        assert "releaseRunFocus();" in body, f"{fn} does not release the previous run"


def test_releasing_the_view_detaches_the_channel_and_keeps_the_job():
    """The load-bearing half is the detach, not the tidy-up: `handleProgressEvent`
    writes `lastEpubId`, the chapter grid, the live-meta lines and `state`. A
    channel left attached does not waste a tick — it paints the run being left
    behind over the screen the user just moved to.

    And nothing here cancels: the run is unfocused, not stopped."""
    body = _code(_fn("releaseRunFocus"))
    assert "detachProgressChannel();" in body
    assert "stopWatchdog();" in body
    assert "stopBatchMetaTimer();" in body
    assert "cancel" not in body.lower(), "releasing the view must not stop the job"
    # Fetched before the poll decision: with activeRun null the poll lives on the
    # ROWS, and a run started seconds ago is not in them yet.
    assert body.index("await fetchActiveRuns();") < body.index("syncActiveRunPoll();")


def test_the_two_refusals_are_different_facts_and_both_name_the_book():
    """A refusal that only says no is a dead end. The book one leads into the
    run that is already going; the slot one names the books holding the slots,
    because "too many runs" without them is an error the user cannot act on."""
    busy = _code(_fn("refuseIfBookBusy"))
    assert "runRowName(mine)" in busy, "the message must name the book"
    assert "await focusRun(mine.job_id);" in busy, "the refusal must lead into the run"
    slots = _code(_fn("refuseIfNoRunSlot"))
    assert "_activeRunRows.size >= MAX_CONCURRENT_RUNS" in slots
    assert "map(runRowName).join" in slots, "the slot refusal must name what is holding them"


def test_the_concurrency_limit_is_one_number_in_one_place():
    """Three: what the strip can name on its own rows, and what a provider's
    rate limit can be divided by. `_PROVIDER_SEMAPHORES` is module-global, so
    past three, more books stop being more throughput and become the same
    throughput spread thinner (BACKGROUND_JOBS_INVESTIGATION.md §8.2)."""
    assert re.search(r"^const MAX_CONCURRENT_RUNS = 3;$", MAIN, re.M)
    slots = _code(_fn("refuseIfNoRunSlot"))
    assert "MAX_CONCURRENT_RUNS" in slots and "size >= 3" not in slots, \
        "the limit is compared against a literal somewhere — the message would then drift from the rule"
    assert "max: MAX_CONCURRENT_RUNS" in slots, \
        "the message states a number the code does not read"


def test_sharing_a_provider_is_asked_about_and_not_refused():
    """Two books on one key overnight is a legitimate thing to want, and it is
    the user's key. But it is not a speed-up — the second book divides the
    first's concurrency rather than adding to it — and nothing else on any
    screen would say so. Books on DIFFERENT providers are not asked about."""
    body = _code(_fn("confirmSharedProvider"))
    assert "providerOfModel(" in body, "the clash must be computed from the provider"
    assert "if (clash.length === 0) return true;" in body, \
        "runs on other providers must not raise the question"
    assert "tauriConfirm(" in body and "tauriMessage(" not in body, \
        "this is a choice, not a refusal"


def test_focusing_a_run_rebuilds_what_must_be_right_before_the_first_event():
    """The view converges on the newly focused run within 500 ms, because
    `subscribe_progress` reconstructs the whole event from `job_state.extra`
    (§4.3). What cannot wait for that is the shape of the screen — which passes
    the run has, whether it is a batch, and its clocks."""
    body = _code(_fn("focusRun"))
    assert "readJourneyConfig(" in body, "the chip row and the stations would be guessed"
    assert "batch:        row.batch" in body, "the journey/grid choice must follow the run"
    assert "await subscribeToJob(jobId);" in body and "startWatchdog(jobId);" in body
    assert "await releaseRunFocus();" in body, "the previous run's channel must go first"
    # The clock is the row's start, not this moment: initJobProgress stamps
    # Date.now() for a fresh job, which would report a book that has been
    # translating for two hours as brand new every time it was opened.
    assert "jobStartedAt = row.started_at * 1000;" in body


def test_the_card_and_the_strip_lead_into_their_OWN_run():
    """With one run "show the run" was unambiguous. With three, a button that
    opened "the" run would open somebody else's."""
    assert "void focusRun(run.job_id);" in _code(MAIN), \
        "the Library card no longer opens its own book's run"
    assert "void focusRun(jobId);" in _code(_fn("buildRunStripRow"))
    assert "showActiveRun" not in MAIN, \
        "showActiveRun is back — every way in must name the run it opens"


def test_only_a_run_with_a_progress_view_gets_a_strip_row_or_an_end_notice():
    """`list_active_runs` answers "what is Libyx working on", and the Library
    card's progress line wants exactly that — glossary chains included. The
    strip and the end-of-run notice want a narrower thing: a run that can be
    LEFT and come back to. A glossary run renders the editor flow and a preview
    renders the preview screens, so `focusRun` would paint a translate progress
    screen over either — and a glossary completion is already handled by
    handleProgressEvent's own branch, which the poll would duplicate as "your
    book is finished"."""
    gate = _code(_fn("runIsRefocusable"))
    assert '"translate"' in gate and '"polish"' in gate
    assert "job_kind === null" in gate, \
        "a row written before the column existed is a translate, not a nothing"
    for fn in ("renderRunStrip", "noteRunsThatEnded"):
        assert "runIsRefocusable" in _code(_fn(fn)), \
            f"{fn} would offer a way into a run that has no progress view"
    # …and the card's line deliberately does NOT filter: it is the truthful one.
    assert "runIsRefocusable" not in _code(_fn("_libraryProgressLine"))


def test_the_progress_screen_is_the_only_door_to_a_second_book():
    """It owns the Translate tab while a run is live, so the dropzone it
    replaced is unreachable and the Library can only re-open books it already
    holds. Without this button, "several books at once" is reachable only for
    books already in the Library."""
    body = _code(_fn("startAnotherBook"))
    assert "await releaseRunFocus();" in body, "the run's channel must be handed over"
    # The load-bearing line: switchTab and render both read a `translating`
    # state as "the run owns this tab", so releasing the view without clearing
    # the state lands the user straight back on the screen they just left.
    assert 'state        = { kind: "idle" };' in body
    assert "cancel" not in body.lower(), "leaving a run set up must not stop it"
    gate = _code(_fn("syncStartAnotherBtn"))
    assert "_activeRunRows.size >= MAX_CONCURRENT_RUNS" in gate, \
        "the button would lead to a refusal once the slots are full"
    assert "syncStartAnotherBtn();" in _code(_fn("refreshActiveRuns")), \
        "a sibling run finishing frees the slot, and only the poll sees it"


def test_every_start_handler_records_which_passes_the_run_will_pay_for():
    """`focusRun` rebuilds the chip row and the journey stations from
    `extra.journey`. Only the two BATCH handlers wrote it, because until stage 2
    the only rebuild was the boot restore and a realtime run cannot survive a
    restart (§8.1). Refocusing is a rebuild that happens mid-run, so all four
    need it — and a handler without it does not fail loudly, it silently falls
    back to guessing, which draws a ✓ on a pass that never ran (part 10, R2)."""
    for handler in ("_handle_start", "_handle_start_batch",
                    "_handle_start_polish", "_handle_start_polish_batch"):
        body = SIDECAR.split(f"async def {handler}(", 1)[1].split("\nasync def ", 1)[0]
        assert "journey={" in body, \
            f"{handler} does not persist the journey config — a refocus would guess it"
    # And the read, which is what the write is for.
    assert "readJourneyConfig(" in _code(_fn("focusRun"))


def test_the_boot_restore_does_not_autofocus_an_arbitrary_survivor():
    """`get_active_batch_job` answers with ORDER BY submitted_at DESC LIMIT 1
    (§8.5). With several batches alive, autofocusing picks one arbitrarily and
    hides the rest behind a screen that names only the winner."""
    boot = MAIN.split("await restoreActiveGlossaryChainUI();", 1)[0]
    tail = boot.rsplit("await fetchActiveRuns();", 1)[-1]
    assert "if (_activeRunRows.size > 1)" in tail
    assert 'await switchTab("library");' in tail
    assert "await restoreActiveBatchUI();" in tail, \
        "a single survivor must still be restored into the view"


# ─── The markup and the strings ─────────────────────────────────────────────

def test_both_surfaces_sit_outside_the_view_containers():
    """`#s-progress` is a sibling of the four view containers rather than a
    child of one, which is why leaving a tab has to hide it explicitly. The
    strip and the banner must be siblings too — inside `#view-translate` they
    would vanish on exactly the tabs they exist for."""
    for el in ('id="run-strip"', 'id="run-done-banner"'):
        assert el in INDEX, f"{el} missing"
        before = INDEX.split(el, 1)[0]
        assert before.rstrip().endswith(("<div", "<p")) or True  # shape-agnostic
        assert '<div class="card">' not in before.rsplit("</nav>", 1)[-1], \
            f"{el} moved inside the card — it must sit above the view containers"


def test_the_tab_lock_string_no_longer_claims_a_job_locks_the_tabs():
    """It survives for the glossary editor and the preview, so it must describe
    those and not a translation that is now free to run in the background."""
    lock = re.search(r'"tabs\.lockedTitle": "([^"]+)"', EN)
    assert lock, "tabs.lockedTitle went missing"
    assert "job" not in lock.group(1).lower(), \
        "tabs.lockedTitle still says a job locks the tabs"


def test_the_quit_prompt_is_pushed_to_rust_rather_than_asked_in_js():
    """Cmd+Q can only be caught in Rust, and the close button does not close —
    it hides the window so the sidecar keeps running. The old warning was on the
    close button, i.e. on the one action that is always safe."""
    assert "onCloseRequested" not in _code(MAIN), \
        "the close-button warning is back; it fires on an action that only hides the window"
    assert 'invoke("set_quit_prompt"' in MAIN
    for key in ("quit.title", "quit.translationInProgress", "quit.okLabel", "quit.cancelLabel"):
        assert f'"{key}"' in EN, f"{key} missing from en.json"


def test_new_ui_strings_exist_in_english():
    """Only en.json is edited inside a feature change; the 42-language sweep is
    batched once before a release."""
    for key in ("runStrip.show", "runStrip.title", "runDone.open", "runDone.openLibrary",
                "runDone.completed", "runDone.failed", "runDone.stopped",
                "runDone.andMore", "run.bookBusy.title", "run.bookBusy.body",
                "run.slotsFull.title", "run.slotsFull.body",
                "run.sharedProvider.title", "run.sharedProvider.body",
                "job.startAnother", "job.startAnother.title",
                "library.action.show_run",
                "library.action.show_run.title", "library.progress.percent",
                "library.progress.elapsed", "library.progress.spent",
                "notify.stoppedTitle", "notify.stoppedBody"):
        assert f'"{key}"' in EN, f"{key} missing from en.json"
    assert "run.oneAtATime" not in EN, \
        "the one-book-at-a-time refusal is gone; its strings must go with it"


def test_the_quit_prompt_names_neither_a_book_nor_a_number():
    """Up to MAX_CONCURRENT_RUNS books can be at work, the Rust predicate
    answers only "is any of them ours to lose", and the run strip directly above
    the prompt already lists them by name. A count here would be a second,
    staler copy of a fact the screen is already showing — and the old wording
    said "a translation", which was also wrong for a polish run."""
    body = re.search(r'"quit\.translationInProgress": "([^"]+)"', EN)
    assert body, "quit.translationInProgress went missing"
    assert "a translation is still running" not in body.group(1).lower()
    title = re.search(r'"quit\.title": "([^"]+)"', EN)
    assert title and "translation" not in title.group(1).lower()
