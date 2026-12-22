// Dev-only harness page for UI work: index.html with a Tauri IPC stub injected
// ahead of main.ts, so the vite dev server can finish booting and render the
// app's real states.
//
// WHY IT EXISTS. Without it the dev server shows markup and CSS but no
// behaviour: boot awaits `getCurrentWebview().onDragDropEvent(...)`, which
// rejects outside Tauri and takes every listener registered after it down with
// it — no change handlers, no restores, no render(). Verifying a UI change then
// means estimating, and session 226 shipped a layout recommendation off an
// estimate that turned out to be 400px wrong.
//
// USAGE
//   1. node scripts/dev-harness.mjs <report.json> [glossary-bundle.json]
//                                                     → writes dev-harness.html
//   2. start the vite server (preview_start "libyx-vite", or npm run dev)
//   3. open http://localhost:1420/dev-harness.html
//
//   <report.json> is a real assessment, so the file-picked panels render real
//   content. Produce one with:
//
//     .venv/bin/python -c "
//     import json, dataclasses; from pathlib import Path
//     from app.translatability import assess_epub
//     r = dataclasses.asdict(assess_epub(Path('SOME.epub')))
//     r.pop('cover_data_url', None)
//     print(json.dumps(r, default=str))" > report.json
//
//   Clicking #pick-btn in the harness resolves the file dialog to a canned path
//   and returns this report, so the whole file-picked state renders. The save
//   dialog is answered too, so Start runs all the way to the start_* invoke.
//
// PAYLOAD CAPTURE. `window.__CALLS` collects every {cmd, args} the page sends,
// so "does this configuration still submit the same thing?" can be answered by
// driving the form and diffing the array — no job, no provider, no spend. That
// is how the restructure proved it changed presentation only.
//
// GLOSSARY EDITOR. Pass a second argument to make the editor reachable:
//
//     .venv/bin/python -c "
//     import json, pathlib
//     d = pathlib.Path('$HOME/Library/Application Support/Libyx/<epub_id>')
//     occ = d / 'glossary_occurrences.json'
//     print(json.dumps({
//         'epub_id': d.name, 'title': 'Harness book',
//         'glossary': json.loads((d / 'glossary.json').read_text()),
//         'occurrences': json.loads(occ.read_text()) if occ.exists() else None,
//     }))" > glossary-bundle.json
//
// The stub then answers get_glossary / get_glossary_occurrences /
// get_series_merge and puts one book in the Library, so Library → Edit glossary
// opens the real editor on real data. Added in D-347: the editor is the densest
// screen in the app (median 149 text inputs, p90 279) and was the one screen
// this harness could not show, which is why its layout regressions were only
// ever found by eye in the built .app.
//
// LIMITS. The stub answers a handful of commands and returns null for the rest,
// which most call sites treat as "nothing there". It is a layout and wiring
// harness, not a substitute for the built .app — anything that depends on live
// sidecar work (estimates from live rates, running jobs, the occurrence
// backfill) still needs the real thing. dev-harness.html is gitignored;
// regenerate it whenever index.html changes.
import { readFileSync, writeFileSync } from "node:fs";
const html = readFileSync("index.html", "utf8");
const stub = `
    <script>
      // Minimal Tauri v2 IPC stub. Boot awaits getCurrentWebview().onDragDropEvent,
      // which rejects without this and takes every later listener with it.
      (function () {
        const REPORT = JSON.parse(document.getElementById("harness-report").textContent);
        const GLOS = document.getElementById("harness-glossary")
          ? JSON.parse(document.getElementById("harness-glossary").textContent) : null;
        const RESTORE = __HARNESS_RESTORE__;
        // One Library card, only when a glossary bundle was supplied. Fields
        // the card reads must all be present — a missing one renders as
        // "undefined" rather than throwing, which is worse to debug.
        // The status field decides which buttons the card offers: "glossary"
        // alone hides Compare versions (CHAPTERS_HIDDEN), so a bundle carrying
        // a compare payload has to present as a finished book, or the dialog is
        // unreachable and the harness silently tests nothing.
        // (No backticks in here — this whole stub is a template literal.)
        const LIB = GLOS ? [{
          epub_id: GLOS.epub_id, title: GLOS.title || "Harness book",
          author: "Harness", language: "English", uploaded_at: null,
          status: GLOS.compare ? "completed" : "glossary",
          recoverable: false, output_path: GLOS.compare ? "/tmp/harness.epub" : null,
          target_language: "Swedish", error: null, provider: "openai",
          model: "gpt-4.1-mini",
          polished: Boolean(GLOS.compare && GLOS.compare.polished),
          polish_count: GLOS.compare && GLOS.compare.polished ? 1 : 0,
          polish_output_path: null, reusable_chapters: null, total_chapters: null,
          recover_kind: null, has_glossary: true,
          glossary_voice_style: Boolean(GLOS.glossary && GLOS.glossary.voice_profile),
          // Derived the same way db.rs does, so the harness can show the
          // voice-only badge state (D-349) instead of always claiming terms.
          glossary_terms: Boolean(GLOS.glossary && (
            (GLOS.glossary.names || []).length ||
            (GLOS.glossary.terms || []).length ||
            (GLOS.glossary.idiomatic_phrases || []).length)),
          untranslated_blocks: null, updated_at: Date.now(),
        }] : [];
        const answers = {
          "plugin:event|listen": 1,
          "plugin:event|unlisten": null,
          // The ENVELOPE, not the bare map. get_key_statuses grew
          // {statuses, unreadable} when the unreadable-store notice landed and
          // this stub was not moved with it, so every reader of res.statuses
          // got undefined and keyStatuses became undefined — harmless until
          // something indexed it, which is a crash inside the boot promise that
          // takes the rest of the boot down with it silently.
          // (No backticks in here: this object is inside a template literal.)
          "get_key_statuses": {
            statuses: { anthropic: true, openai: true, gemini: true, mistral: true, deepseek: true, openrouter: true },
            unreadable: null,
          },
          "get_gemini_tier": null,
          "ensure_gemini_tier": null,
          "save_key": { saved: true, restarted: false, job_running: false },
          "ui_flag_get": false,
          "ui_flag_set": null,
          "get_custom_endpoint": null,
          "list_library": RESTORE ? LIB.concat([{
            epub_id: "harness-book", title: "Harness book", author: "Harness",
            language: "English", uploaded_at: null, status: "in_progress",
            recoverable: false, output_path: null, target_language: "Swedish",
            error: null, provider: "anthropic", model: "claude-opus-4-8",
            polished: false, polish_count: 0, polish_output_path: null,
            reusable_chapters: null, total_chapters: null, recover_kind: null,
            continue_kind: null, has_glossary: false, glossary_terms: false,
            glossary_voice_style: false, untranslated_blocks: null,
            updated_at: Date.now() / 1000,
            translate_cost_usd: null, translate_cost_eur: null,
            glossary_cost_usd: null, translate_model: null,
            translate_model_label: null, polish_cost_usd: null,
            polish_cost_eur: null, polish_model: null, polish_model_label: null,
            glossary_only_cost_usd: null, glossary_only_model: null,
            rating: null, polish_rating: null,
          }]) : LIB,
          // The running-job strip and the in-progress card read this. Shaped
          // exactly like db::ActiveRun; without it a restored run shows a card
          // with no progress line, which is the pre-D-4xx state rather than the
          // one being verified.
          "list_active_runs": RESTORE ? [{
            job_id: "harness-job", epub_id: "harness-book",
            title: "Harness book", job_kind: "translate", batch: true,
            phase: RESTORE, phase_label: null,
            phase_label_key: "phase.translatingChapters",
            current_chapter: 12, total_chapters: 200, percent: 34.5,
            cost_usd: 1.23,
            started_at: (Date.now() - 47 * 60 * 1000) / 1000,
            target_language: "Swedish", model: "claude-opus-4-8",
          }] : [],
          "set_quit_prompt": null,
          // The editor's three reads. Strings, not objects — the real commands
          // hand back raw JSON and main.ts parses it.
          "get_glossary": GLOS ? JSON.stringify(GLOS.glossary) : null,
          "get_glossary_occurrences":
            GLOS && GLOS.occurrences ? JSON.stringify(GLOS.occurrences) : null,
          "get_series_merge": null,
          // The Details modal. Fed from the bundle's "details" key when it has
          // one, so the panel renders a REAL book's summaries and receipts
          // rather than a hand-written shape that can drift from what Rust
          // actually sends. Null without one — the modal then says it has no
          // summary, which is a real state and not a broken harness.
          // (No backticks in here either — see the note above LIB.)
          "get_book_details": GLOS && GLOS.details ? GLOS.details : null,
          // The compare viewer, when the bundle carries one. Its payload is an
          // object (not a JSON string, unlike the three above) — the shapes
          // differ per command and copying the wrong one produces an empty
          // dialog with no error.
          "get_polish_comparison": GLOS && GLOS.compare ? GLOS.compare : null,
          // Proof & Fix opens on the same payload when it carries
          // translated:false — the compare viewer hands the book over rather
          // than degrading into a half-empty comparison. These three are what
          // the view asks for once it is open; without them the rail comes up
          // at its minimum width and every answer in the review queue reports
          // itself as refused, which looks like a broken view rather than a
          // harness that cannot write to disk.
          "ui_pref_get_num": 260,
          // Compare & Edit's editor. Without these the mode can be turned ON
          // and never OFF: leaving edit mode goes through compareGuardExit,
          // which flushes first and refuses to proceed when the save comes back
          // falsy — so a stub that answers null for the save makes the Read
          // half of the mode segment look like a dead button. Accepting is the
          // honest stub here: the harness has no disk, and "the save worked" is
          // what a working app reports. (No backticks in here — see LIB above.)
          "save_chapter_edits": { ok: true, blocks: 0 },
          "save_book_edits": { ok: true, blocks: 0 },
          "read_chapter_images": { images: {}, skipped: 0 },
          "proof_dismiss_flags": { ok: true, dismissed: [] },
          "list_series_seeds": [],
          "get_interrupted_jobs": [],
          "get_finalized_batches": [],
          "get_active_batch_job": null,
          "get_recent_job_id": null,
          "get_gemini_tier": "paid",
          "get_stats": null,
          // Quit-and-reopen restore. Set LIBYX_HARNESS_RESTORE=<phase> to make
          // the harness come up on a live batch instead of the picker — the
          // only way to SEE the restored journey, which is otherwise reachable
          // solely by quitting the built .app mid-batch. Part 10 (R2) found two
          // false stations and a wrong clock on this screen precisely because
          // nothing could render it. The journey blob is what the engine now
          // writes at start; edit it here to check a different configuration.
          "get_active_batch_job": RESTORE ? {
            job_id: "harness-job", epub_id: "harness-book", kind: "translate",
            provider: "anthropic", submitted_at: (Date.now() - 3 * 3600 * 1000) / 1000,
            output_path: "/tmp/Harness book (Swedish).epub",
          } : null,
          "get_job_status": RESTORE ? {
            job_id: "harness-job", status: "running", phase: RESTORE,
            phase_label: null, current_chapter: 12, total_chapters: 200,
            model: "claude-opus-4-8", target_language: "Swedish",
            error: null, output_path: null, epub_id: "harness-book",
            cost_usd: 1.23,
            extra: JSON.stringify({ journey: {
              glossary: false, voice: true, series: false,
              reviewer: true, bilingual: false,
            } }),
          } : null,
          "plugin:app|version": "0.3.1",
          // The boot-time update check MUST answer null, which is what the
          // default fallback already does — listing it here is a note, not a
          // change. runUpdateCheck truthiness-tests the result, so any object
          // (even one saying available:false) opens the "Update available"
          // dialog on top of everything the harness exists to look at.
          "plugin:updater|check": null,
          "plugin:dialog|open": "/books/harness-book.epub",
          "plugin:dialog|save": "/books/harness-book (Swedish).epub",
          // Yes to every confirmation. Unanswered it resolves null, which every
          // caller reads as "the user said no" — so every destructive flow in
          // the app looked like a dead button here and could not be exercised
          // at all. Safe in the harness precisely because nothing behind those
          // prompts touches a disk: the backends they call are stubbed above.
          //
          // It is the message command and NOT a confirm one: the dialog
          // plugin routes both through this single command and tells them apart
          // by the buttons it passes (dist-js/index.js:117). A key named for
          // confirm is never invoked at all, so answering that one looks right
          // and does nothing.
          //
          // And the answer is the OK BUTTON'S LABEL, not true: confirm resolves
          // by comparing what comes back against okLabel (:209), so a boolean
          // reads as Cancel however true it is. Ok is the default label, which
          // covers every confirm in the app except the quit prompt — that one
          // passes its own labels, and Cancel is the right harness answer to a
          // dialog asking whether to quit. The plain message dialogs share the
          // key and ignore the answer. (No backticks in here — see LIB above.)
          "plugin:dialog|message": "Ok",
          // The intake's URL branch. Canned rather than absent: without it the
          // command answers null and the branch cannot be walked at all.
          // Set LIBYX_HARNESS_FETCH_FAIL=1 to see the refusal instead.
          "fetch_article": __HARNESS_FETCH_FAIL__
            ? { ok: false, refused: true,
                error: "That site will not hand the page to Libyx. Open it in your browser and paste the article instead." }
            : { ok: true, url: "https://example.test/a-fetched-piece",
                title: "What the Fetcher Brought Back", author: "A Writer",
                language: "en", words: 2410, pictures: 3,
                html: "<h1>What the Fetcher Brought Back</h1><p>Prose.</p>" },
          // Any real picture will do — the harness only has to prove the
          // decode → crop → re-encode → store → show round trip.
          "read_picture_data_url": { data_url: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAADCAYAAAC56t6BAAAAFUlEQVR4nGP8z8DAwMDAxAADRDEAj+cD/f34hlAAAAAASUVORK5CYII=" },
          "read_epub_language": "English",
          "read_epub_stats": { chapter_count: REPORT.n_chapters, total_chapter_chars: REPORT.total_bytes },
          "assess_epub": { ok: true, report: REPORT },
          "assess_book": { ok: true, report: REPORT },
        };
        // The Collect pile. One command with an ACTION argument rather than a
        // command per verb, so it cannot be a flat entry in the answers map — and the
        // view holds no truth of its own (every action returns the whole pile
        // and main.ts replaces its copy with it), so the stub has to be a real
        // little store or nothing on that tab moves. Ordering, removal and
        // renaming all work here; add/compose/bind answer without touching disk.
        let PILE = [
          { id: "h1", filename: "friction.epub",
            title: "What the Night Ferry Taught Me About Friction",
            author: "Mira Sennet", language: "en", words: 3649, chars: 24800,
            chapters: 1, source_url: "https://mira.example.com/p/friction", origin: "fetch",
            dropped: ["title.xhtml"], warnings: [], position: 0,
            added_at: "2026-08-14T09:12:00+00:00",
            bound_at: "2026-08-19T11:05:00+00:00", root: "/tmp/h1" },
          { id: "h2", filename: "ozempic.epub",
            title: "The Medicalization of the Economy",
            author: "Mira Sennet", language: "en", words: 4456, chars: 30150,
            chapters: 1, source_url: "https://kyla.substack.com/p/ozempic", origin: "fetch",
            dropped: ["title.xhtml"], warnings: [], position: 1,
            added_at: "2026-08-18T17:40:00+00:00", bound_at: "", root: "/tmp/h2" },
          { id: "h3", filename: "open-web.epub",
            title: "Notes on the Death of the Open Web",
            author: "", language: "en", words: 3120, chars: 21400,
            chapters: 1, source_url: "", origin: "epub", dropped: [], warnings: [],
            position: 2, added_at: "2026-08-20T08:03:00+00:00", bound_at: "",
            root: "/tmp/h3" },
          // Already in Swedish, from a dropped Markdown file — the row that shows
          // the keep-as-is suggestion against the harness's Swedish target (D-683).
          { id: "h4", filename: "anteckningar.epub",
            title: "Anteckningar om att samla artiklar",
            author: "", language: "sv", words: 1850, chars: 12600,
            chapters: 1, source_url: "", origin: "text", dropped: [], warnings: [],
            position: 3, added_at: "2026-09-10T10:15:00+00:00", bound_at: "",
            root: "/tmp/h4" },
        ].map(function (c) { return Object.assign({ keep_original: false }, c); });
        let pileSeq = 5;
        let HARNESS_COVER = null;
        function pileAnswer(a) {
          const args = a && a.args ? a.args : [];
          if (a.action === "cover") { HARNESS_COVER = "/tmp/pile-cover.jpg"; }
          if (a.action === "uncover") { HARNESS_COVER = null; }
          // Pasted Markdown for the paste dialog. A token rendering: the real
          // renderer is the sidecar's, and the harness only proves the wiring.
          if (a.action === "render") {
            return { ok: true, html: "<h1>Rendered Markdown</h1><p>" + String(a.html || "").length + " characters.</p>" };
          }
          if (a.action === "compose" || a.action === "add" || a.action === "add-text") {
            const id = "h" + pileSeq++;
            const added = {
              id: id, filename: id + ".epub",
              title: (a.title || "").trim() || "An untitled article",
              author: a.author || "", language: a.language || "en",
              words: 1200 + pileSeq * 137, chars: 8200 + pileSeq * 940,
              chapters: 1, source_url: a.sourceUrl || "",
              origin: a.action === "add" ? "epub" : a.action === "add-text" ? "text"
                : (a.sourceUrl ? "fetch" : "paste"),
              dropped: [], warnings: [], position: PILE.length,
              added_at: "2026-08-21T12:00:00+00:00", bound_at: "", root: "/tmp/" + id,
              keep_original: false,
            };
            PILE = PILE.concat([added]);
            return { ok: true, pile: PILE, added: added, cover: HARNESS_COVER };
          }
          // keep on|off ID... - several at once, like the real dispatch.
          if (a.action === "keep") {
            const on = args[0] === "on";
            const ids = args.slice(1);
            PILE = PILE.map(function (c) {
              return ids.indexOf(c.id) === -1 ? c : Object.assign({}, c, { keep_original: on }); });
          }
          // Every id, like the real dispatch — a stub that removed only the
          // first would make a bulk remove look half-broken here and fine in
          // the app, which is the worst way round.
          if (a.action === "bind") {
            const chosen = args.length ? args : PILE.map(function (c) { return c.id; });
            const when = "2026-08-22T09:30:00+00:00";
            PILE = PILE.map(function (c) {
              return chosen.indexOf(c.id) === -1 ? c : Object.assign({}, c, { bound_at: when }); });
            PILE.forEach(function (c, n) { c.position = n; });
            return { ok: true, pile: PILE, cover: HARNESS_COVER,
                     epub_path: "/tmp/harness-bound/harness-book.epub",
                     folder: "/tmp/harness-bound", preview_root: null,
                     title: a.title || "Collected articles", language: a.language || "en",
                     chapters: chosen.length, words: 9000, warnings: [], sources: [] };
          }
          if (a.action === "remove") PILE = PILE.filter(function (c) { return args.indexOf(c.id) === -1; });
          if (a.action === "rename") PILE = PILE.map(function (c) {
            return c.id === args[0] ? Object.assign({}, c, { title: a.title }) : c; });
          if (a.action === "order") {
            const rank = {};
            args.forEach(function (id, n) { rank[id] = n; });
            PILE = PILE.slice().sort(function (x, y) {
              return (rank[x.id] === undefined ? 99 : rank[x.id])
                   - (rank[y.id] === undefined ? 99 : rank[y.id]); });
          }
          PILE.forEach(function (c, n) { c.position = n; });
          return { ok: true, pile: PILE, cover: HARNESS_COVER };
        }

        // Every invoke is recorded, so a test can assert on the payload a
        // configuration would actually submit without running a job.
        window.__CALLS = [];
        window.__TAURI_INTERNALS__ = {
          metadata: {
            currentWindow: { label: "main" },
            currentWebview: { windowLabel: "main", label: "main" },
          },
          transformCallback(cb) { const id = "_cb" + Math.random().toString(36).slice(2); window[id] = cb; return id; },
          invoke(cmd, args) {
            window.__CALLS.push({ cmd, args });
            if (cmd === "pile") return Promise.resolve(pileAnswer(args || {}));
            if (cmd in answers) return Promise.resolve(answers[cmd]);
            return Promise.resolve(null);
          },
        };
        window.__TAURI_HARNESS__ = true;
      })();
    <\/script>`;
const report = readFileSync(process.argv[2], "utf8");
const glossary = process.argv[3] ? readFileSync(process.argv[3], "utf8") : null;
const payload =
  `<script type="application/json" id="harness-report">${report}<\/script>` +
  (glossary
    ? `\n    <script type="application/json" id="harness-glossary">${glossary}<\/script>`
    : "");
// The restore phase is baked in rather than read at runtime: the stub is a
// plain <script>, so it has no access to the shell's environment.
const restore = process.env.LIBYX_HARNESS_RESTORE || "";
const fetchFail = process.env.LIBYX_HARNESS_FETCH_FAIL === "1";
let out = html.replace(
  '<script type="module" src="/src/main.ts" defer></script>',
  `${payload}${stub.replace("__HARNESS_RESTORE__", JSON.stringify(restore || null))
                   .replace("__HARNESS_FETCH_FAIL__", JSON.stringify(fetchFail))}` +
  `\n    <script type="module" src="/src/main.ts" defer><\/script>`);
writeFileSync("dev-harness.html", out);
console.log(
  `dev-harness.html written${glossary ? " (with glossary bundle)" : ""}` +
  (restore ? ` (restored batch at phase "${restore}")` : ""));
