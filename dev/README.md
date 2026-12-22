# Browser harness

Run the Libyx frontend in a plain Chrome tab, with Tauri's IPC served from
fixtures. Made for fast visual iteration on the UI — and for a coding agent
driving the page through Chrome DevTools — without building or launching the
Tauri shell.

It is a development tool and has no effect on the shipped app. See
[Production safety](#production-safety).

```bash
npm run dev:harness
```

Then open <http://localhost:1420>. The console prints a banner naming the
active scenario.

`npm run dev` is the same server; the harness installs itself in either, because
what it keys off is the *absence* of a Tauri host, not the script name. The
separate script exists so the intent is visible in `package.json` and in shell
history.

## How it decides to install

Both conditions, in `index.html`:

```js
import.meta.env.DEV && !("__TAURI_INTERNALS__" in window)
```

`DEV` alone would leave `npm run tauri dev` talking to fixtures instead of the
real sidecar. The absence check alone would ship the import.

Vite replaces `import.meta.env.DEV` with `false` in a production build, so the
whole block — and the dynamic `import()` inside it — is dead code the bundler
drops. Module scripts evaluate in document order, and this one's top-level
`await` completes before the next begins, so `src/main.ts` always finds the
internals already installed.

## What it actually does

It installs a fake `window.__TAURI_INTERNALS__`. The entire `@tauri-apps`
surface — `invoke`, `Channel`, all four plugins, `path`, `app`, `event` and
`getCurrentWebview()` — bottoms out in five members of that one global, so
supplying them means the app runs **completely unmodified** and believes it is
under Tauri. No Vite alias, no wrapper module, no rewritten call sites.

The reasoning, and the measurements behind it, are in
[`docs/investigations/browser-harness.md`](../docs/investigations/browser-harness.md).

**A command with no fixture warns once and returns `null`.** The warning names
the command and the scenario file to add it to. This is the expected way to
grow the harness: open the view you are working on, read the warnings, add what
it asks for.

## Scenarios

| Name | What it is |
|---|---|
| `first-run` | Empty library, empty stats, and **no UI flag ever written** — so every section sits at its own default. Boots into the terms gate, which is the honest first-run experience. |
| `library` | The ordinary working state: twelve books, populated stats, nothing running. **Default.** |
| `collapsed` | Same data, every foldable section closed. This is where layout breaks; an all-expanded default hides it. |
| `running` | A translate job mid-run, chapter 6 of 12, three chapters at once. Boot opens a progress channel, so the emitter has somewhere to push. |
| `completed` | A finished job with output path, final cost and per-chapter states. |
| `failed` | Stopped by a provider rate-limit seven chapters in, paid chapters intact. |
| `broken` | An unreadable EPUB and an empty glossary — the error paths in one place. |
| `stats-empty` | Nothing translated, gates passed — the bare Stats empty state without `first-run`'s dialogs over it. |
| `stats-one` | One book, ever: every Stats distribution is one row, the chart one column, cheapest = priciest. |
| `stats-big` | 100 books, $12 345.67, thirty models, a billion tokens, fourteen months — digit width and capped lists. |
| `stats-long` | A 200-character title, an unnameable OpenRouter id, the widest language label. |
| `stats-failed` | Nine of twelve books failed or interrupted; Stats can count only the two that finished (see `failedHeavyStats`). |
| `stats-error` | `get_stats` throws — the load-error state. |
| `translate-ready` | A book picked and assessed: the commit screen with real figures, and the scenario `start()` runs from. |
| `translate-review` | Start stops in the glossary editor ("Review glossary before translating" left on), and its Translate resumes by the new epub_id. The save dialog answers after 800 ms, like a person. Finish the glossary job with `fail({status: "complete", error: null, error_key: null, job_id: "job-gl-1", epub_id: "bk-review"})`. |
| `translate-custom` | Your own endpoint saved, with two of its six overrides set. Choose **Your own** to see the Translate page's advanced section, which exists only while an endpoint is saved. `save_custom_endpoint` writes back into the scenario, so a change survives the section's own re-read. |
| `translate-long` | A 200-section book with a 140-character filename — the chapter strip's cap, a grid six rows deep, "Section 140 of 200" in a 148px column. |
| `translate-big` | 5.2M characters and a balance of $12.40 — three-figure quotes, and the "more than your account has left" branch. |
| `translate-blocked` | A book in hand and no API key anywhere: Start's blocker line, the one branch that quotes no figure. |
| `translate-quotes` | Every key, Google on the free tier — the two branches that quote no dollar figure. Pick a Gemini model for "free on your Google plan", an OpenRouter one for "cost varies by model". |
| `translate-failed` | Startable, and `get_book_details` answers with a `run_failure` receipt — the failure debrief, which nothing else in the harness reaches. |
| `proof-tidy` | Proof & Fix on the library's draft book, with the AI structure pass answering. Open the draft book, choose **Structure**, and press **Choose chapters and model…**. DeepSeek has no key, so its rows show the locked state. |
| `library-empty` | No books at all, and no dialog over the top of it. `stats-empty` answers the same world; this one is named for the view whose empty state you are looking at. |
| `library-big` | **300 books.** Twenty-four months of headings, every status, the eleven-chip maximum, 15 % without a jacket, a 123-character title (the reference library's real longest) and one unbreakable 44-character word. The size the view has to survive, and the only scenario that shows the cover sweep doing anything. |
| `library-running` | One book actually `in_progress`, with a matching `list_active_runs` row — the progress bar, the elapsed/spent line and "Show run". |
| `library-batch` | The same as a batch: `percent: null`, so the bar is indeterminate and the chip reads "Batch running". |
| `library-slow` | `list_library` answers 2.5 s late — the only way to see the loading state at all. |
| `library-slow-covers` | 300 books whose jackets each answer 0.8–2 s late, so the generated ones are on screen beside the real ones. |

The twelve-book shelf deliberately includes a 140-character title, a book with
no cover, a Japanese title and a Russian one, plus every `status` the Library
renders a different chip for.

Stats is reachable in every scenario except `running`, whose live job locks the
tab bar (`main.ts:28411`).

Scenarios live in [`fixtures/index.ts`](fixtures/index.ts); the data they draw
on is in `fixtures/library.ts`, `jobs.ts`, `glossary.ts`, `assess.ts` and
`stats.ts`.

### UI flags

A scenario's `flags` map answers `ui_flag_get`. It is deliberately **partial**:
anything a scenario does not name falls through to `null`, which is what the
real command returns for a name never written. Requiring all thirty per
scenario would rot on the first flag anyone adds.

## `window.__libyxHarness`

| Method | What it does |
|---|---|
| `.scenarios()` | Every scenario name with its one-line description. |
| `.current()` | The active scenario's name. |
| `.use(name)` | Switch scenario and reload. The choice survives the reload via `sessionStorage`. |
| `.use(name, {reload: false})` | Swap the answers under the live page instead. Useful for watching one view re-render; misleading for anything that cached a value at boot. |
| `.progress(n, total = 12)` | Push one progress message for chapter `n` into every open channel. Returns how many channels received it. |
| `.stage(name \| index)` | Advance a **batch** run one station. `progress()` cannot move a batch timeline: that timeline is driven by the phase alone, and `progress()` only ever sends the translating one. |
| `.batch({everyMs = 900})` | Walk the whole batch journey, station by station. |
| `.start({mode = "realtime"})` | Pick the scenario's book and press Start. The only route to a **realtime** run — nothing restores one at boot. Unticks "review glossary before translating" if it is on, and says so, because that pause leads to the editor rather than to a running job. |
| `.fail(overrides = {})` | Push a job-failed message. Defaults to the fixture's provider rate-limit; pass overrides to change the error. |
| `.run({from = 1, to = 12, everyMs = 900})` | Walk the chapters at an interval, so cost accumulates on screen at a watchable speed. Returns immediately. |
| `.stop()` | Interrupt a `run()`. |
| `.reset()` | Back to the current scenario's boot state. |
| `.channels()` | How many progress channels are open. **Zero means `progress()` has nowhere to push** — open a run view first, or use the `running` scenario. |
| `.help()` | The same table, in the console. |

### A worked example

```js
__libyxHarness.use("running")            // reloads, boot opens a channel
__libyxHarness.channels()                // 1
__libyxHarness.run({everyMs: 150})       // watch the cost readout climb
__libyxHarness.stop()
__libyxHarness.fail()                    // drop it into the failed state
__libyxHarness.use("collapsed")          // the state that breaks layout
```

## Reaching the Translate view's two modes

Both were unreachable until the `translate-*` scenarios existed, and the reasons
are worth knowing before you add a scenario of your own.

**The configuration screen needs a file dialog that answers.** The base harness
returns null from every dialog, which is honestly "the user cancelled" — and
which means `#pick-btn` did nothing and the whole file-picked state, where every
money surface on the view lives, could not be seen. A scenario that answers
`plugin:dialog|open` gets the rest for free: the pick path is ordinary app code
from there (`acceptEpubPath`), and the assess fixture supplies the book.

`read_epub_language` and `read_epub_stats` are answered too, and the paragraph
that used to stand here said they were deliberately left out because
`Promise.allSettled` would treat the null as "unknown". It does not. The promise
is FULFILLED with null, and `currentEpubStats.chapter_count` on the very next
line throws — so every file pick ended in an unhandled rejection partway through
`acceptEpubPath`. `invoke` is typed `EpubStats`, so null was never an answer the
real command could give. Both now live in `runnableDialogs`.

**A realtime run only exists as the consequence of pressing Start.** The boot
restore (`restoreActiveBatchUI`) knows batch rows and nothing else, so no
scenario can boot into `is-runlive`. `.start()` drives the form instead: pick,
choose the speed, wait for `get_key_statuses` to land (it arrives after boot, so
Start is briefly disabled with "Add an API key" even on a scenario that has
every key), and press.

**A batch run's timeline moves on phases, not chapters.** `progress(n)` sends
the translating phase, which is no batch station's phase — so twelve calls to it
leave all seven stations pending. `stage()` sends the phase each station is
listening for.

**The batch box is polled, not pushed.** `startBatchMetaTimer` re-reads the
provider every thirtieth beat of a one-second heartbeat, so a `stage()` call
shows up in the box within thirty seconds, not at once. That is the app's real
cadence and the harness does not fake it. What the harness does do is answer
`get_batch_progress` from the same stage the timeline is on, so the two cannot
disagree; a scenario that boots into a live batch declares its position with
`batchStage`.

## Limits worth knowing

- **`localStorage` is real.** Zoom level and UI language are not IPC and are not
  reset by `.reset()`. Clear site data if one of them is in your way.
- **Nothing is persisted anywhere else.** Every write (`ui_flag_set`,
  `save_book_edits`, …) lives in the page and dies with it.
- **File dialogs answer `null`**, i.e. "the user cancelled". Dropping a real
  file will not work — there is no sidecar to parse it. Use a scenario whose
  `assess_book` already describes the book you want to look at.
- **Only the commands a scenario names are answered.** Of the 91 the frontend
  can call, the scenarios cover the measured boot set plus the views most worth
  iterating on. The rest warn.

## Two things about the Library the fixtures had to fix

**No scenario had an `in_progress` book.** `running` answered `list_active_runs`
for `bk-01` while `bk-01`'s own status stayed `completed`, and the card's
progress line needs both (`_libraryProgressLine`, `main.ts`). So the shelf
showed "Done · Rated: Very good" directly under a strip reading "50 % done ·
$0.61", and the bar, the elapsed line, the "Show run" action and the "Batch
running" chip had never rendered in the harness. `running` now uses
`runningShelf`, and `library-running` / `library-batch` exist for the two
shapes.

**The scenario map is not live from the page.** `import("/dev/fixtures/index.ts")`
from the console returns a module instance whose `scenarios` object the harness
does not read: wrapping `list_library` in a delay and counting the calls gave
zero, and the app went on answering from the original array. Do not iterate by
mutating fixtures from the console — add a scenario. (The trick reads as though
it works, because assigning a longer `list_library` and pressing Refresh does
render more rows; what it renders is the previous scenario's data being
re-filtered, not the array you assigned.)

## Screenshots as evidence

```bash
node dev/shoot-stats.mjs docs/investigations/stats-redesign library library:dark stats-big
node dev/shoot-translate.mjs docs/investigations/translate-redesign picked running-batch:dark
node dev/shoot-library.mjs docs/investigations/library-redesign big shelf:dark
```

`shoot-library.mjs` names its files `library--<shot>`; set
`LIBRARY_SHOT_PREFIX=before` to take the same set against a checkout of the old
view, which is what makes a pair comparable. A shot with `maxH` is clipped to
that height and captured as a viewport: a 25,000px page carrying three hundred
data-URL jackets never answers `captureBeyondViewport`, and the first version of
that script hung there.

Full-page JPEGs of the Stats view, one per scenario given, `:dark` for the dark
theme, with the dev server running. Headless Chrome over raw CDP — no extra
dependency. The script boots the harness fresh per shot, clears every
`libyx.*` localStorage key (the Stats fold mirrors outlive a scenario switch),
mirrors the gates a returning user has passed, sets the theme *before* the
reload, and waits past the tab transition before capturing. Both of those
last two are the artefact classes the DESIGN.md audit measured
(`docs/investigations/design-md-audit.md` §1).

## Production safety

`npm run check:prod-safety` builds the app and fails if any harness or fixture
symbol reaches the bundle. It runs as part of `npm run build`.

The mechanism: Vite replaces `import.meta.env.DEV` with `false`, so the guarded
block in `index.html` — and the dynamic `import()` inside it — is dead code the
bundler drops. Every import from `src/main.ts` into `dev/fixtures/` is
`import type`, which the compiler erases, so no fixture module has a runtime
edge to the app either.

Both of those are assumptions until something checks them, which is what the
script is for.

## Type safety

`tsconfig.json` includes `dev`, so `tsc` checks every fixture against the real
interfaces it claims to model — `LibraryEntry`, `StatsSummary`, `ProgressEvent`,
`AssessResponse`. That check is the fixtures' whole value: without it a fixture
can drift from the command it stands in for and nothing fells.

If you change one of those interfaces in `src/main.ts` and the build breaks in
`dev/fixtures/`, the fixture is telling you it no longer matches reality. Fix
the fixture; do not loosen the type.
