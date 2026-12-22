# Libyx — design language

What the app looks like, and why. Descriptive throughout except where a line is
marked **Rule** — those are binding on new work.

Companions, which this document defers to rather than duplicating:
[`docs/ui-design-patterns.md`](docs/ui-design-patterns.md) owns help patterns,
the spacing scale in use and the italic/tint/weight semantics;
[`docs/ui-copy-style.md`](docs/ui-copy-style.md) owns the words. This document
owns colour, elevation, typography, motion, icons and component chrome.

Everything below was read out of `src/styles.css`, `index.html` and
`src/main.ts`, then measured against the running app through the browser
harness. The audits that produced it, with counts, line references and
screenshots, are in
[`docs/investigations/design-md-audit.md`](docs/investigations/design-md-audit.md).

---

## 0. How to read the values in this file

**The root font size is 14px, not 16.**

```css
:root { font-size: 14px; line-height: 1.5; }   /* styles.css:271-273 */
```

Every `rem` below — and every `rem` in `styles.css` — is therefore **14px**, and
a reader who assumes the browser default lands 12.5% off on every one of them.
Measured, so that the arithmetic is on the page rather than in your head:

| Written | Actually renders as |
|---|---|
| `1rem` | **14px** |
| `1.75rem` (the card's padding) | **24.5px** |
| `23rem` (the Library detail panel) | **322px** |
| `0.5rem` (a sticky offset) | **7px** |

Prefer px for anything that must land on an exact value, and read every `rem`
here as `× 14`.

---

## 1. What the app is trying to look like

**The overriding rule: Libyx should be good-looking, functional and easy to use
— in that combination.** Everything below serves those three, and where a rule
in this document would make a screen worse on any of them, the screen wins.

**The second rule follows from the first: the app as it looks today is the
specification.** This is not an ideal the code is measured against; it is a
description of a surface that already works, written down so that new work
matches it. A rule here earns its place by describing something the app already
does well. When a rule and the code disagree, that is a question — not
automatically a defect in the code. Two rules in this document were narrowed for
exactly that reason (§5.2, §4), and the reasoning is kept where it applies.

A warm paper ground with ink on it. Not a dashboard. The app spends a user's
own money on their own books, on their own machine, and the surface is meant to
read like a page rather than a console — which is why the state palette is
deliberately desaturated (`styles.css:166–171`: a saturated palette over warm
paper reads as an error state even when it is reporting good news).

Three consequences that run through everything:

- **Border-diet.** The outer card is a quiet ground; things on it are raised by
  a soft shadow, not fenced by a frame inside a frame (`styles.css:657–660`).
- **Meaning before colour.** A marker is named for what it means, not what
  colour it happens to be — `--ok`, `--attention`, `--problem`, `--edited`,
  `--neutral` (`styles.css:166–192`).
- **The app owns its typography offline.** Both families ship as local variable
  woff2 with `unicode-range` splits; no CDN (`styles.css:1–84`, OFL texts in
  `src/assets/fonts/`).

**Rule.** New user-facing text goes in `src/i18n/locales/en.json` and reaches
the DOM through `t()` or `data-i18n`. Never a literal. `node scripts/i18n-audit.mjs`
must stay at 0.

---

## 2. Colour tokens

All defined in `:root` at `styles.css:87–279`, with the dark variants in a
single `@media (prefers-color-scheme: dark)` block at `styles.css:281–367`.
There is no manual theme switch and no high-contrast variant — the app follows
the OS.

**Rule.** No raw colour outside those two blocks. A new colour is a new token,
or it is one of the existing ones.

### 2.1 Ground and ink

| Token | Light | Dark | What it is |
|---|---|---|---|
| `--bg` | `#F5EFE4` | `#1B1810` | the page |
| `--surface` | `#FAF6EC` | `#221E15` | card ground |
| `--surface-2` | `#FFFCF5` | `#2A2419` | raised tile, and every input |
| `--text` | `#1F1A14` | `#EBE5D4` | body ink |
| `--muted` | `#574E42` | `#B5AC9C` | secondary ink — 7.6:1 on `--surface` |
| `--hint` | `#756B5F` | `#9C9384` | tertiary ink — ≥4.5:1 on all three grounds |
| `--border` | `#D9D0BE` | `#3A3328` | every edge |

`--muted` and `--hint` were both darkened from earlier values that failed
contrast, and `--hint` twice — the second time because a value tuned for
`--surface-2` alone still missed on the page itself. Every ink token now clears
4.5:1 on all three grounds of its own theme; the history is in the comments at
`styles.css:93–107`.

### 2.2 Accent

| Token | Light | Dark | Use |
|---|---|---|---|
| `--accent` | `#846839` | `#C9A463` | the marking colour — see §4 |
| `--accent-soft` | `#EFE4CC` | `#3D331E` | selected card fill |
| `--accent-soft-2` | `#F6EDD8` | `#322A1A` | lighter selected fill |
| `--accent-hover` | `#6F562D` | `#B8923F` | hover on accent fills |

### 2.3 State palette

Named for meaning (`styles.css:166–192`). `--problem` and `--edited` are
*references*, not copies — they move when their referents move in dark mode.

| Token | Light | Dark | Means |
|---|---|---|---|
| `--ok` | `#2D5A3A` | `#87A96B` | went as it should |
| `--attention` | `#9C5E00` | `#E0A461` | worth a look — not a fault |
| `--problem` | `var(--danger)` | — | a fault |
| `--edited` | `var(--accent)` | — | a human changed this |
| `--neutral` | `var(--muted)` | — | no verdict |
| `--danger` | `#8B3A3A` | `#CB7468` | destructive, or failed |

`--attention` had to be invented: `var(--warn, …)` was in use at 21 places with
`--warn` defined nowhere, so every one fell back to a literal — and to two
different literals. The token unified them on the value that had the majority.

### 2.4 Action ramps

Two colours that exist because the accent was already busy.

| Token | Light | Dark | For |
|---|---|---|---|
| `--action` / `--action-ink` / `--action-hover` / `--action-active` | `#5A4326` / `#FFFCF5` / `#6E5330` / `#47341D` | `#C9A463` / `#1B1810` / `#D9B878` / `#B8923F` | the heaviest action on a screen — the one that writes a file |
| `--paid` / `--paid-ink` / `--paid-border` / `--paid-hover` | `#D7E6CD` / `#1F3A1B` / `#A9C79A` / `#CADEBC` | `#33452F` / `#C8DEBB` / `#4E6B45` / `#3D5238` | "this one spends money" |

The reasoning is at `styles.css:194–205` and is worth keeping: a desaturated
green was tried and would have been the only green in the app, spent on one
button; and cream on the accent is 5.10:1 — past AA since the accent darkened,
but still slim for a filled control against 9.05:1 here.

### 2.5 Everything else

- **Chips:** twelve tokens — `--chip-good-bg` / `--chip-good-fg` / `--chip-good-bd`,
  `--chip-bad-bg` / `--chip-bad-fg` / `--chip-bad-bd`,
  `--chip-info-bg` / `--chip-info-fg` / `--chip-info-bd`,
  `--chip-gold-bg` / `--chip-gold-fg` / `--chip-gold-bd`
  (`styles.css:161–164`, dark `350–353`). Tokenised so dark mode can lift them —
  the earlier raw rgba fills were near-invisible on the dark ground.
- **Skipped chapters:** `--skipped-bg` / `--skipped-fg` / `--skipped-border`, plus a fourth,
  `--skipped-text`, for the words on the page background. Its own trio rather
  than a `color-mix`, because a mix that reads well in light comes out either
  invisible or unreadable in dark (`styles.css:129–141`).
- **Reasoning badge:** `--reasoning-fg` / `--reasoning-bg`, a muted indigo.
- **Generated jackets:** `--cover-sat`, `--cover-lum`, `--cover-lum-2`,
  `--cover-ink`. The hue comes from a rolling hash of the title, set per element
  from JS as `--lib-hue`.
- **Stats bars:** `--stats-track`, `--stats-cost`. **Rule.** `--stats-cost` is a
  bar colour only — never text, never a state. `--stats-track` exists because
  `--track` sits within a hair of the card surface.
- **Chrome:** `--card-shadow`, `--modal-shadow`, `--scrim`.
- **Status pill:** `--status-set-bg` / `--status-set-fg` / `--status-set-border`.

### 2.6 Legacy aliases

`styles.css:115–128` maps old names onto the current palette. They were meant
to be replaced by direct references and were not — `--text-muted` alone has 110
call sites, more than most canonical tokens.

**Rule.** Treat them as live; do not use them in new code.

`--card-bg` → `--surface-2` · `--track` → `--accent-soft` ·
`--text-muted` → `--muted` · `--accent-text` → `--accent` ·
`--success` → `--status-set-fg`. Three more in that block are not aliases at all
but colours of their own: `--warning`, `--temp-rec`, `--temp-norec`.

One token in the block is dead: `--accent-text-hover` has no callers. See
§12.

### 2.7 View-local tokens

Compare and Proof each define their own scale on their root element. These are
legitimate — they express a metaphor that does not exist elsewhere.

**Rule.** They stay scoped.

- Compare: `--cmp-r-mark` 3px, `--cmp-r-control` 7px, `--cmp-strip-w` 15px,
  `--cmp-row-gap`, `--cmp-row-pad`, `--cmp-page-y` 26px, `--cmp-page-x` 30px,
  `--cmp-gutter-w`, `--cmp-rail-w` 260px.
- Proof: `--proof-desk`, `--proof-sheet`, `--proof-sheet-pad` 64px (34px on
  narrow), `--proof-sheet-line`, `--proof-sheet-shadow`.

---

## 3. Elevation

Three **colours**, and four depths — which is not the same thing, and the
difference is the part worth knowing. Measured down the real parent chain in
Translate:

```
body            #F5EFE4  --bg         the page
 .card          #FAF6EC  --surface    0.5px border · radius 8px · --card-shadow · padding 1.75rem (24.5px)
  .form-section #FFFCF5  --surface-2  no border   · radius 8px · --card-shadow · padding 0.85/0.95rem (11.9/13.3px)
   .dropzone    #FAF6EC  --surface    a RECESS inside the raised tile
```

**Rule.** `--surface-2` is always **raised**, never a recess. It is the
lightest of the three in light mode (`#FFFCF5` vs `#FAF6EC` vs `#F5EFE4`), the
lightest in dark (`#2A2419` vs `#221E15` vs `#1B1810`), and it always carries a
shadow.

**`--surface` does two jobs.** It is the card's ground, and it is also the
recess *inside* a raised tile — the drop zone, and inputs that read as sunken.
That is not a fault: a recess in a raised tile should return to the ground
colour, and reusing the token is how it stays consistent. But it means the model
is not a ladder where each step is lighter than the last, and reading it as one
will mislead you. **What is monotonic is the tile, not the token**: a
`.form-section` is always lighter than what it sits on; `--surface` tells you
nothing about depth on its own.

Library is the extreme case: it paints `--surface-2` and nothing else, so the
card ground never appears there at all.

Two shadow tokens carry the whole model:

| Token | Light | Dark |
|---|---|---|
| `--card-shadow` | `0 1px 6px rgba(80, 60, 30, 0.08)` | `0 1px 4px rgba(0, 0, 0, 0.40)` |
| `--modal-shadow` | `0 8px 32px rgba(40, 30, 15, 0.18)` | `0 8px 32px rgba(0, 0, 0, 0.55)` |

**Rule.** Two elevation levels, two tokens. A raised thing takes
`--card-shadow`; a thing that floats over the page takes `--modal-shadow`. Do
not write a shadow literal. (~35 exist; see §12.)

---

## 4. The accent

The accent is **the marking colour**, not a button colour. It says *this one,
here* — selection, active tab, focus ring, the pencil in Compare's gutter,
`--edited`. That is why it appears at 301 call sites and why that is not, by
itself, a fault.

The consequence is the rule:

**Rule.** Because the accent already means something, the heaviest action on a
screen does not take it — it takes `--action`. Inside Compare in particular, a
solid accent button competes with a live signal (`styles.css:194–205`). An
action that spends money takes `--paid`.

**Rule.** The accent is never the only carrier of meaning. Anything it marks
must also be legible from text, position or shape.

**Rule.** A read-only view with no actions on it may give the accent to **the
single most important figure on that view** — one figure, not a class of them.
This is the third and last sanctioned role, and it exists because a view with
nothing to act on has no other way to say where to look first. It is not a
licence to accent every number: a screen where ten figures share the accent has
told the reader nothing, which is a hierarchy problem in that view rather than a
reason to widen this rule.

**Stats is the reference case.** The total cost leads at `--text-xl` / 700 in
the accent (`.stats-lead-value`), on the one raised tile of the first screen;
every other figure on the view is `--text` at `--text-md` / 500, and scale
(chapters, tokens, time) is one `--hint` line beneath. Measured, light and
dark: exactly one accent-painted figure. Until 2026-09-03 the same view was
the counter-example — ten figures sharing the accent — and the reasoning that
picked the total is in
[`docs/investigations/stats-redesign.md`](docs/investigations/stats-redesign.md)
§0.2 and §0.4 (§12.4 records the closure).

**Rule.** A figure is not a selection. A number the user reads — a price, a
count, a total — takes ink; the accent is for what is chosen, active or live.
Translate is where this was learned: eight money figures on the configuration
screen were accent text, against sixteen things the accent was genuinely
marking on the same screen — the checked Speed card, the selected model card,
the chosen chapters — and two of the eight sat *inside* the tinted card they
were competing with, at 4.14:1. The partial-cost family D-321 built survives on
what actually made it a family (mono, `tabular-nums`, weight 600); the colour
was never doing that work.

The exception is the one §4 already names: a read-only view with nothing to act
on may accent its single most important figure. Translate is not that view.

**Rule.** A grade is not a selection either. A judgement the user recorded — a
star rating, a quality grade — takes ink or the state palette, never the
accent, for the same reason a figure does not: on a shelf of a hundred rows it
competes with the mark that says which row is *chosen*. `.model-card-stars`
went to `--muted` on Translate; `.rating-badge.rating-good` followed on Library,
which left a three-step scale reading `--danger` / `--muted` / `--ok` — and the
neutral middle is where "no strong verdict" belongs anyway.

Where it lands today: `color` 68 · `background` 61 · `border-color` 56 ·
`border` 13 · `outline` 12 · `box-shadow` 11 · `accent-color` 4 — counted at the
audit, before the five `color` sites the Translate money figures gave up.

It is safe as text: 4.56:1 on `--bg`, 4.84 on `--surface`, 5.10 on
`--surface-2`, and 7.10 or better throughout dark mode. That was not true until
the token was darkened — as `color` at 68 places it had been under AA on two of
the three light grounds.

---

## 5. Typography

Two families, both bundled:

- `--font-serif` — `'Fraunces', Georgia, 'Times New Roman', serif`
- `--font-sans` — `'Schibsted Grotesk', system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`
- `--font-mono` — `ui-monospace, "SF Mono", Menlo, monospace`

Root: `font-family: var(--font-sans)`, `font-size: 14px`, `line-height: 1.5`,
`-webkit-font-smoothing: antialiased` (`styles.css:272–279`).

### 5.1 Where serif is used

28 places, and the pattern holds: **titles and the book's own words.**
The wordmark (`h1`), view and modal titles, book titles in Library and Proof,
the quoted source and translation text in Compare, and the onboarding display
moments. Everything else inherits the sans.

**Rule.** Serif for titles and for text that came out of the book. Sans for the
app talking about itself.

### 5.2 The scale

| Token | Value | Role |
|---|---|---|
| `--text-sm` | 13px | secondary UI text |
| `--text-md` | 15px | primary body; also the figure step outside display — Stats' secondary figures (`.stats-figure-value`) and Translate's commit figure (`.start-hint-figure`) |
| `--text-lg` | 18px | section & modal titles (serif voice) |
| `--text-xl` | 26px | display — wordmark, onboarding, terminal moments |

**These four steps carry the hierarchy. They do not cover everything, and are
not meant to.** Utility micro-text sits below the scale by design
(`styles.css:265–266`). The three sizes that actually carry it in the code are
**11px** (uppercase labels, chips), **12px** (dense secondary text, the single
most common size in the app at 185 declarations) and **12.5px**. Body text is
13–15px; serif titles run 18–26px.

**Rule.** Body copy and titles take a `--text-*` token. Micro-text — labels,
chips, dense tabular UI — uses 11px or 12px directly and does not invent a
fourth value between them.

This is deliberately narrower than "every font-size comes from the scale". The
spacing scale learned the same lesson once and the conclusion is recorded at
`styles.css:241–248`: *a scale wide enough to express every one of them is not a
scale.* The current gap between token and code is large — 571 literal sizes —
and is tracked in §12 rather than papered over here.

### 5.3 The uppercase label

There are **two**, and they are not the same size. Measured:

| Where | Size / weight | Colour |
|---|---|---|
| **Column and section headers** — `.compare-col-head` (`styles.css:8073`), `.csp-section` (`9332`), `.live-col-head` (`11291`) | **12px / 600** | `--text-muted` |
| **Step and field labels** — `.section-label`, the numbered steps in Translate | **11px / 700** | `--text` inside a `.form-section` |

Both carry `letter-spacing: 0.04em; text-transform: uppercase`. The second is
the one a reader meets first, on the Translate view, and it is smaller and
heavier than the first. Pick by role, not by look: a header over a column or a
scrolling region takes 12/600; a label naming one control takes 11/700.

### 5.4 Numerals

Digits that update in place or line up in a column must not shift sideways. The
app achieves that **two different ways**, and knowing which is where matters,
because they are not interchangeable.

| Mechanism | Where | Example |
|---|---|---|
| `font-variant-numeric: tabular-nums` on the sans | ~40 elements: token counts, countdowns, progress figures, table columns | `.journey-stamp` |
| **`--font-mono`** — the monospace family, with `font-variant-numeric: normal` | figures set as printed matter: the receipt's value column, a filename, a column of amounts down a list | `.cr-value`, `.library-amount` |
| **both** | the figures rewritten in place while the reader is looking at them | `.run-stat-v`, `.start-hint-figure` |

The second one is easy to miss and easy to break: with `font-variant-numeric`
computing to `normal`, the stability comes entirely from the family, and
swapping `--font-mono` for a proportional stack starts the digits jumping with
nothing underneath to catch them.

Measured during `run({from:1, to:12})`, the inked width of `.run-stat-v` is
**39.14px at every value** from `$0.12` to `$1.42`.

**A correction, because the evidence this section used to cite was wrong.** It
named `#progress-cost` and reported "105.13px at every value". 105.13px is the
width of the *label*: the string is "Spent so far: $1.42", it was in a 148px
column, and it wrapped — so the amount was on a second line and the measurement
had caught only the first. The digits were stable and the conclusion held, but
the number never described them. Both readings are moot now; that element is
hidden in both run layouts and the spend is in the full-width strip.

The lesson is the method. `Range.getClientRects()` returns one rect **per
line**, so measuring the width of text means measuring every rect — or knowing
first that the text cannot wrap.

**Rule.** Any figure that updates in place or aligns in a column takes one of
the two — and whichever it takes, say so at the rule, because the other is not
a fallback for it.

**Rule.** Tabular numerals only where digits align or update — never globally.
Schibsted Grotesk's tnum widens `.` and `,` to digit width, which reads as
"4 . 5" in prose (`styles.css:275–277`).

---

## 6. Space, radius, edges

**Spacing** — five steps on a 4px base, and the full story is in
[`ui-design-patterns.md`](docs/ui-design-patterns.md) §2:
`--space-1` 4px · `--space-2` 8px · `--space-3` 12px · `--space-4` 16px ·
`--space-6` 24px. Nine tokens shipped originally and none was ever referenced;
the four off-scale steps were removed rather than deprecated.

That same scope rule applies to these values, and it binds in
[`ui-design-patterns.md`](docs/ui-design-patterns.md) §2 rather than here: a
surface adopts them when a change touches it. Untouched surfaces keep their
hand-tuned values — re-gridding them wholesale shifts rhythm with no visual
gain and real regression risk.

**Radius** — `--radius-badge` 2px · `--radius` 4px · `--radius-modal` 8px.
Beyond the scale, two shapes are idiomatic and need no token: `999px` for pills
(31 uses) and `50%` for circles (18).

**Edges** — the house edge is **`0.5px solid var(--border)`**, not 1px. It is
what cards, dialogs, buttons and inputs use.

**Rule.** A spacing step, radius or edge width outside these values is a
proposal, not a judgement call — see §13. `999px` and `50%` are the standing
exceptions.

---

## 7. Motion

There are no motion tokens. The house values, by usage:

| Value | Where |
|---|---|
| **`0.15s ease`** | the default — hover, colour, border transitions (43 uses) |
| `0.12s ease` | tighter variant on small controls (23) |
| `220ms ease` | panel open/close (Proof's context panel) |
| `180ms ease-out` | toast entry |
| `1.6s ease-in-out`, infinite | the loading breath (§9.3) — the only looping animation in the app, and the only one reduced motion must *cancel* rather than shorten |

**Rule.** A duration outside this table is a proposal, not a judgement call —
see §13. That there are no motion tokens does not make the values open.

**Rule.** Every animation and transition has a `prefers-reduced-motion` answer.
A global reset zeroes durations at `styles.css:463–469`, and 25 local blocks
handle the cases the reset cannot (animations that must be *cancelled* rather
than sped up, transitions carrying `visibility`). This rule is currently met in
full — keep it that way.

**Rule.** Motion reports state; it does not decorate. A thing that moves is a
thing that changed.

---

## 8. Icons

The app's iconography is **glyph-based**: Unicode dingbats set in the text font,
not an icon library. 33 `<svg>` elements exist in the entire app.

| Glyph | Means |
|---|---|
| `★` / `☆` | rating, filled / empty |
| `→` `←` `↑` `↓` | navigation and direction |
| `✕` | close, remove |
| `✓` | done |
| `⚠` | warning |
| `⇄` | swap, compare |
| `⚙` | settings |
| `✎` | edited by hand |
| `✦` `❦` | ornament — see the rule below |

**Rule.** A glyph is set in the text font and inherits `currentColor`. Colour
emoji are not iconography — they render in the system emoji font, outside the
app's typography, and ignore the palette. Two are still in the codebase; see §12.

**Rule.** Reach for `<svg>` only when a glyph cannot carry the meaning (the
list/grid toggle is the existing precedent, `styles.css:13149`).

**Rule.** `✦` and `❦` are decorative only, never load-bearing.

---

## 9. States

### 9.1 Focus

Global, `styles.css:458–461`:

```css
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
```

Some controls replace the outline with a ring — cards with a hidden radio use
`:has(input:focus-visible)` and a `box-shadow` ring (`styles.css:2603–2611`),
chips use `:focus-within` (`9640`).

**Rule.** Keyboard focus is always visible. A rule that replaces the outline
sets `outline: none` itself and draws an equivalent ring — it never simply
removes it.

### 9.2 Disabled

`button:disabled { opacity: 0.45; cursor: default; }` (`styles.css:682`) is the
house treatment, and 55 rules extend it.

**Rule.** A disabled control that is not self-explanatory carries an
`.enable-hint` naming what would enable it — see
[`ui-design-patterns.md`](docs/ui-design-patterns.md) §1. Not a `.sub-hint`.

### 9.3 Empty, error, loading

Empty states are per-view and plentiful (16 dedicated classes:
`.library-empty`, `.collect-empty`, `.compare-empty`, `.ge-empty`,
`.calibre-empty`, `.live-empty`, `.proof-card-empty`, and others). Several carry
a call to action (`.library-empty-cta`).

**Rule.** An empty state must be **earned** — a view says "nothing here" only
once it has actually looked. The three-state distinction (not asked yet /
genuinely empty / could not ask) is the pattern, the News panel is the worked
example, and this rule is enforced in the suite by
`tests/test_news_empty_state_is_earned.py`.

Error text is per-view (`.library-error-note`, `.preview-error`,
`.error-user-hint`).

**The loading convention.** There was none until 2026-09-03 — no `aria-busy`
anywhere, no skeleton, no shared spinner — and the Library is where it was
written, because that is where the wait is longest: `list_library` reads three
JSON files per book, and the tab sat empty for the duration.

It is two states, and which one a surface shows depends on whether it has
anything worth keeping.

| | |
|---|---|
| **Reloading** | Keep what is on screen and dim it (`opacity: 0.5`, 0.15s). The content is still true, only stale; replacing it with placeholders is a downgrade dressed as feedback. |
| **First load** | Draw the shape of what is coming — the row's own geometry in `--track`: a block where the jacket goes, ruled lines where the text goes. |

**Rule.** The container carries `aria-busy` for as long as it is working, on
both paths — the success one and the failure one. A view that sets it and then
throws leaves a screen reader waiting forever.

**Rule.** A placeholder is built from the geometry of the thing it stands in
for, so the real content does not move when it lands. What may still move is
anything the view cannot draw before it knows what it holds: the Library's
filter bar hides itself under eight books, so a first load shifts the list down
by 114px when the count arrives, and reserving that space would mean guessing
which way to be wrong.

The motion is the smallest that reads as working rather than broken — a 1.6s
opacity breath between 1 and 0.4, cancelled under `prefers-reduced-motion`,
which holds the placeholders still at 0.7 instead (§7's rule: an animation that
must be *cancelled* rather than sped up needs its own block).

`.library-row.is-placeholder`, `.load-block`, `.load-line` are the first
implementation; the class names are deliberately not Library-specific.

### 9.4 Form controls

Native checkboxes and radios inherit the brand via
`accent-color: var(--accent)` (`styles.css:475–477`) rather than falling back to
the OS blue. Inputs sit on `--surface-2` with the 0.5px border. Textareas and
selects take `font-family: inherit`.

The card-with-hidden-radio pattern (`.speed-card`, `.model-card`,
`.intensity-card`) hides the input visually, keeps it focusable, and moves the
focus ring to the card.

### 9.5 Scrollbars

Not styled anywhere — the OS scrollbar is used as-is. The one related rule is
`scrollbar-gutter: stable` (`styles.css:4557`), reserving the gutter so an
appearing scrollbar does not re-wrap card text. Load-bearing on Windows, a
no-op on macOS overlay scrollbars.

---

## 10. Components

### 10.1 Buttons

| Class | Treatment |
|---|---|
| `.btn-primary` | accent fill, cream ink (dark ink in dark mode — cream on the lifted gold was 2.28:1) |
| `.btn-secondary` | `--surface-2`, 0.5px border; hover swaps text and border to accent and fills `--accent-soft` |
| `.btn-danger` | transparent, `--danger` text; hover reveals border and an 8% fill |
| `.btn-paid` | the `--paid` ramp — "this one spends money" |
| `.btn-back`, `.btn-gear`, `.btn-link` | chromeless variants |

Base: `border-radius: var(--radius)`, `font: inherit`, `font-weight: 500`,
`padding: 0.5rem 1.2rem`, `transition: … 0.15s`.

**Rule.** One filled action per screen, and it is the thing the screen is for.
A row of two filled buttons has told the reader nothing about which to press,
and where the screen also carries a sentence naming a next step — every terminal
screen does, by `ui-copy-style.md` §3 — the second fill contradicts the words.
Translate's three result screens are the worked example (`setResultPrimary`):
the file on a finished run, Recover on a recoverable failure, Try again on an
ordinary one, and "Start over" — the action that throws the result away — takes
the fill only when nothing else is offered. The glossary editor does the same
thing by hand for its two exits.

### 10.2 Cards and tiles

`.card` is the view ground (§3). `.form-section` is the raised tile inside it,
and its `.section-label` goes `font-weight: 700; color: var(--text)`.

### 10.3 Dialogs

Native `<dialog>` + `showModal()` — 40 dialogs, 17 call sites, no non-modal
`.show()` anywhere. Chrome: 0.5px border, `--radius-modal`, `--surface-2`,
`--modal-shadow`; backdrop is `--scrim` plus `backdrop-filter: blur(2px)`.
Dialogs without their own sizing rule cap at `min(640px, calc(100vw - 2rem))`.

**Rule.** Two lines in that block are load-bearing and must not be removed
(`styles.css:400–442`):

- `position: fixed` — this engine's UA stylesheet leaves an open modal at
  `position: absolute`, so `showModal()` focusing the first control scrolls the
  page to 0. Measured: 31 dialogs, 31 jumps before the line and 0 after.
- `dialog:not([open]) { display: none }` — an engine that does not know
  `<dialog>` hides nothing, and the rule above has just given every dialog a
  background and `position: fixed`.

### 10.4 Popovers

`.info-popover` (`styles.css:2808`) is an in-flow explanation block: `--surface`,
0.5px border, `--radius`, 12px/1.55. `.info-popover-anchored` is the header
variant — absolutely positioned, `width: min(30rem, calc(100vw - 3rem))`,
`z-index: 30` (page content is 1, dialogs are 10000).
`.info-popover-warn` is the caution note inside one.

The `?` next to a section header opens a **help modal**, not a popover, and is
wired through `registerHelpModal` — see
[`ui-design-patterns.md`](docs/ui-design-patterns.md) §1 for when each of the
three help levels applies.

### 10.5 Toasts

Two exist and share one rule (`styles.css:12360–12405`): `.proof-toast` and
`.collect-toast`. Inverse ground — `background: var(--text)`, `color: var(--bg)`
— 13px, radius 8px, entering with a 180ms ease-out rise that is cancelled under
reduced motion. The undo link takes the accent mixed 62% toward the page it is
*not* on, so it lifts in both themes.

A refusal (`.is-problem`) carries an inset `--danger` rail and stays until read:
it reports that a correction did *not* happen.

### 10.6 Chips

Six independent families — `.library-chip*` and `.lib-chip-*` (status),
`.config-chip`, `.compare-chip*` (which uses the state palette by name:
`-ok`, `-attention`, `-problem`, `-edited`), `.ge-name-chip`,
`.model-choice-chip`, `.calibre-chip`. Containers are `flex-wrap: wrap` with no
height cap; chips are pills (`999px`) at 11–12px.

**No container needs a cap, and only one of them could ever want one.** The
distinction is whether the vocabulary is closed. The Library's filter row is
built from the statuses the shelf actually holds, and there are nine of those
plus "All" plus two flag chips — **twelve at most, by construction, whatever the
size of the collection**; measured at three hundred books it reaches eleven, on
two rows. The Calibre picker's shelf is the other kind: its chips are the
library's own *tags*, so its vocabulary grows with the collection, and that is
the one with a derived two-row shape (`calibreDeriveShelf`, D-514). A cap on the
Library's row would be guarding against something its data cannot do.

### 10.7 Segmented toggles

Two shapes, and they are not the same control:

- **`.view-toggle`** (`styles.css:4604`) — loose pills with a gap, active state
  is `--accent-soft-2` fill with accent text. Used for grouping preferences
  (models by provider / by tier). A `--compact` variant sits in a label row.
- **`.library-view-toggle`** (`10381`) and **`.calibre-view-toggle`** (`13128`)
  — two buttons in one bordered well, "so it reads as one control with two
  positions rather than two things that happen to be adjacent". The Calibre
  one's active state is a solid accent fill; the Library one's is an
  `--accent-soft` tint with `--text` ink, changed 2026-09-03 so that the solid
  fill on that view belongs to its one primary action (§4). The two should
  agree, and the tint is the answer that agrees with §4.

Both list-shaped toggles default to **list**: Library offers List ⇄ Shelf
(`main.ts:28714`), the Calibre picker list ⇄ grid (`main.ts:21691`).

### 10.8 Side panels

Four views put a secondary column beside the main one. They are **not** one
component today — mechanism, width and breakpoint all differ:

Widths are given as declared **and as measured** at a 1440px window, because
`rem` here is 14px (§0) and `23rem` is 322px, not the 368 a 16px root would give:

| View | Selector | Declared | **Measured** | Sticky | Collapses at |
|---|---|---|---|---|---|
| Library | `.library-detail` | `23rem` grid track | **322px** | yes, `top: 0.5rem` = **7px** | own query |
| Collect | `.collect-right` | `340px` | **340px** | yes, `top: 1rem` = **14px** | 900px |
| Translate | `.source-grid-side` | `1fr` of `1.9fr 1fr` | **358px** | **no** | 1040px |
| Proof & Fix | `.proof-panel` | `var(--proof-panel-w)` = `320px` | not measured — no harness scenario | no — animates its own width, 220ms | — |

Three reachable widths inside 36px of each other (322 / 340 / 358) and two
different sticky offsets (7px and 14px), for what reads as one pattern.

Proof animates `width` rather than a grid track deliberately:
`grid-template-columns` does not interpolate on the oldest Safari the app
supports (macOS 12.3, D-441), and a panel that jumps looks broken. `visibility`
rides the same transition so a closed panel leaves the accessibility tree.

The divergence is tracked in §12.

### 10.9 Sticky bars

Both a sticky header and a sticky footer bar are established patterns
(`.ge-tabs`, `.glossary-edit-actions`, `.start-row.is-committing`,
`.compare-col-head`, `.live-col-head`, `.csp-section`).

**Rule.** Two things are required of every one of them: an **opaque
background**, because rows must not show through, and a negative inline margin
that bleeds the bar to the card's edges so it spans the card rather than
floating as an island.

A **group heading inside a long list** is the same mechanism at a smaller size
and takes the same opaque background — `.library-month` is the worked example,
and the bleed does not apply to it because it is a heading within one column of
a two-column sheet, not a bar across the card. What it buys is the reason to
have it: at three hundred books the list is twenty-odd screens, and a heading
that stays says which group you are inside without costing a second line.

---

## 11. Reference implementations

Three views express the language most completely. Read these before adding a
fourth.

1. **Translate** (`index.html:98`) — the elevation model with all three grounds
   visible at once, ramless tiles lifted by shadow exactly as the border-diet
   asks, and the most worked-through sticky bar in the app
   (`.start-row.is-committing`, which releases at the bottom of the layout so it
   never covers the recap it summarises).

   **It is also the reference case for a commit point.** The bar is a label, a
   figure and two quiet lines: what the run costs, how firm that is and how long
   it takes, then what a stop keeps. The shape came out of asking what a person
   needs before spending money and hours and finding that only the first of the
   four was answered — cost six ways, and time, failure and irreversibility not
   at all. Two properties are worth copying rather than the layout. The lines
   are hidden by *emptiness*, so a branch that can answer only one of them says
   only that; and the figure's own branch is the single condition that also
   governs the caret, the "?" and the label, so a screen cannot end up labelling
   a refusal as a price. The reasoning is in
   [`docs/investigations/translate-redesign.md`](docs/investigations/translate-redesign.md)
   §0.2 and §0.5.
2. **Compare & Edit** (`styles.css:6048–8272`) — the only view that uses the
   semantic state palette as *meanings* rather than colours, and the view that
   forced `--action` into existence. Also the model for view-local tokens.
3. **Proof & Fix** (`styles.css:11648–11929`) — the serif voice on the book's
   own words, a sheet metaphor with its own scoped tokens, the toast pattern,
   and a panel animation written for the oldest engine the app supports. That
   last part is the design language's technical floor, documented in place.

4. **Library** (`index.html:2421`) — the most data-dense surface in the app,
   and the one view whose central problem is **scale**: it has to hold at zero
   books, at twelve and at three hundred, and a layout that reads well at twelve
   and collapses at three hundred has failed at the thing the view is for.

   **It is the reference case for a collection.** Four things there are worth
   copying rather than the layout. A **state column** — status and amount,
   right-aligned, in the same place on every row — turns a list of sentences of
   different lengths into something a reader answers "which of these needs me"
   from by looking down one edge. **Every order has landmarks**: the heading is
   computed from whatever the list is sorted by (a month, a letter, an author),
   which is also what stops it repeating itself, and it sticks. **The dense mode
   carries state**: the shelf was three and a half times denser than the list
   and said nothing at all about a book, which made the only mode that could
   hold three hundred books the only one that could not answer the question the
   tab exists for. And **nothing is fetched because it was drawn** — jackets
   come in as they near the screen, on a geometry sweep that polls the scroll
   position rather than waiting for an event this webview does not send.

   It is also where the chip system does its real work, where the loading
   convention (§9.3) was written, and where five of the seven contrast findings
   in §12.1 live. The reasoning is in
   [`docs/investigations/library-redesign.md`](docs/investigations/library-redesign.md).

**Two of these four are measured; two are not.** Translate and Library are
reachable as tabs, have harness scenarios and have each been checked element by
element against the running app. Compare & Edit and Proof & Fix have no scenario
and no tab, so every claim about them here — and in §10.8 — still rests on the
stylesheet rather than on a rendered surface. Read those two as informed, not
verified.

---

## 12. Known deviations

Places where the code and the rules above disagree. **This is a backlog, not a
list of exceptions** — nothing here is sanctioned, and nothing here should be
fixed by a sweep. Entries are cleared under the scope rule, which binds in
[`ui-design-patterns.md`](docs/ui-design-patterns.md) §2 and is restated at §6:
a surface is brought into line when a change touches it.

Counts are from `docs/investigations/design-md-audit.md`, re-measured
2026-09-03 against comment-stripped CSS. Entries 12.1–12.4 come from measuring
the **rendered** app; the rest from reading the stylesheet.

### 12.1 🔴 Contrast: ink on its own soft tone — 7 sites left, light mode only

Text/background pairs that fall under 4.5:1, all between **4.06 and 4.48**, all
at **10–11px**, and all one shape: **ink painted on its own soft tone, where
that soft tone is darker than any base surface.** Dark mode passes throughout.

**One closed by the Library redesign, and not by a colour change.**
`.library-chip-n` — the count inside a pressed filter chip — was
`--accent-soft` on `--accent` at 4.14:1. The pressed chip is a STATE, and §4
keeps the solid accent fill for the one action a screen is for, so it went to
an `--accent-soft` tint with `--text` ink and an accent border: the pairing that
failed no longer exists on the view. Measured after: 13.68 for the label, 6.47
for the count. The same change to `.library-view-btn.is-on` for the same
reason. Where a deviation is a symptom of a rule not being applied, applying
the rule is the fix.

**Three closed by the Translate redesign, and two of them were never on this
list.** `.model-card-stars` (4.14) went to `--muted` — it is a rating, and in
the accent it was also competing with the accent border that says which card is
*chosen*. `.speed-card-total` (4.14) and `.config-chip` (4.48) are the same
shape and were found by measuring the two surfaces this list had never been run
against; both went to ink under §4's figure rule. The eight below are what is
left.

| Element | File | Pair | Ratio |
|---|---|---|---|
| `.speed-card-recommended` | `styles.css:2634` | `--accent` on `--accent-soft-2` | **4.48** |
| `.speed-card-discount` | `styles.css:2646` | `--accent` on `--accent-soft-2` | **4.48** |
| `.view-toggle-btn.active` | `styles.css:4636` | `--accent` on `--accent-soft-2` | **4.48** |
| `.lib-chip-polished` | `styles.css:10501` | `--accent-text` on `--accent-soft-2` | **4.48** |
| `.lib-chip-done` | `styles.css:10493` | `--chip-good-fg` on `--chip-good-bg` | **4.20** |
| `.lib-chip-interrupted` | `styles.css:10498` | `--chip-gold-fg` on `--chip-gold-bg` | **4.06** |
| `.lib-chip-preview` | `styles.css:10499` | `--chip-gold-fg` on `--chip-gold-bg` | **4.06** |

**Why the previous audit could not see these.** It checked every ink token
against the three base surfaces — `--bg`, `--surface`, `--surface-2` — and moved
five token values until all of them cleared 4.56. But `--accent-soft` `#EFE4CC`
is *darker* than all three, so the same ink loses contrast on it, and that is
the pairing chips and selected cards actually use. The `--chip-*-bg` tokens
compound it further: they are `rgba()` tints that only acquire a colour by
compositing onto whatever is behind them, so their effective contrast does not
exist as a token pair at all. A token-pair audit cannot
find this class at all; only a measurement of composed, rendered styles can.
The method is in `docs/investigations/design-md-audit.md` §1.

**And the probe has one more trap in it, met while measuring Translate.** A
`color-mix` background computes to `color(srgb 0.98 0.95 0.88)` — fractions,
not 0–255 — so a probe that pulls the numbers out of the string with a regex
reads them as near-black and reports a failure that is not there. The chapter
strip's skipped tile was recorded at 4.00:1 in Phase 0 on exactly that error;
it is 4.74. Normalise `color()` before computing luminance, or this list grows
entries that a fix would make worse.

Effort: low per site if the fix is to lighten the soft tones; but they are
shared, so moving one moves every chip that uses it. Needs an eye on both
themes, and it is a different decision from the ink adjustment already made —
do not assume the same answer.

### 12.2 🔴 `.btn-primary` takes the accent, where §4 assigns `--action`

`styles.css:684` paints `.btn-primary { background: var(--accent) }`. §4 says
the heaviest action on a screen does not take the accent — it takes `--action`
— precisely because the accent already means something. Measured in Collect:
`.book-bind-btn` renders `rgb(132, 104, 57)`, the accent.

`--action` exists and is used at only 2 sites (`styles.css:203`), so the rule is
in force almost nowhere. Either `.btn-primary` moves to `--action`, or §4's rule
is describing an intention the codebase never adopted — that is a decision, not
a cleanup. Effort: low to change; the judgement is the work.

### 12.3 🔴 A hardcoded English string `i18n-audit` structurally cannot see

```
src/main.ts:27095   showCollectMsg(result.error ?? "unknown error", true);
```

`en.json` already has `common.unknownError` for exactly this (`en.json:1285`).
The string reaches the user — measured rendering in the Collect view — yet
`node scripts/i18n-audit.mjs` reports **TOTAL: 0**, because it scans element
text, attributes and `t()` sinks, not literals sitting in a `??` fallback.

**The count is therefore not 1; it is "at least 1, and unaudited."** Five more
of the same shape exist at `main.ts:19282`, `20564`, `27096`, `27968`, `28181`
— those go to `log()` and are developer-facing, so they are not violations, but
nothing distinguishes the two cases automatically. Until the audit learns this
pattern, the 0 it reports covers only the shapes it knows.

Effort: one line for this site; the real work is teaching `i18n-audit.mjs` the
`??`-fallback shape so the number means what it claims.

### 12.4 🟢 Stats gave ten figures the same accent — closed 2026-09-03

Was: **21 accent-painted elements, of which 10 were `.stats-card-value`** —
every KPI figure, all identically accented (rendered evidence in
`docs/investigations/design-md-audit/stats--library.jpg`). §4's third rule
allows a read-only view to accent *the single most important figure*; ten
sharing it was the rule not being applied.

Closed by the Stats redesign: the total cost is the one accented figure, the
other money figures are ink beside it, and four scale cards became a line. The
decision — why the total and not the rate, and what was cut — is in
`docs/investigations/stats-redesign.md` §0.2–0.4; §4 above now cites the view
as the reference case. Measured after: one `.stats-lead-value` in the accent,
light and dark, across eight scenarios (`stats-redesign/`). The count bars
(`--accent` as data ink) and the chart's current-month column (a state marker)
were left as they are, deliberately.

### 12.5 🔴 The type scale is out of use — 571 literal sizes

583 `font-size` declarations; **12 used a `--text-*` token** at the audit,
the Stats first screen added four (`--text-xl`, `--text-sm`, `--text-md`) — the
first callers `--text-md` (15px, "primary body") has ever had — and Translate's
commit figure added a fifth on the same step.

Note the §5.2 rule was narrowed to match reality — 11px and 12px micro-text is
sanctioned. What remains a deviation is body copy and titles written as
literals, and the ~20 rem-valued sizes (0.68rem–0.95rem) that belong to no
scale at all.

Effort: high, and unsuitable for a sweep. One surface at a time.

### 12.6 🟠 Shadow literals — 54 of 73 are hand-written

**73** `box-shadow` declarations; **19** use `--card-shadow`, `--modal-shadow`
or the scoped `--proof-sheet-shadow`, and the remaining **54** are hand-written
(`0 8px 28px rgba(40,30,15,0.16)`, `0 6px 18px rgba(80,60,30,0.22)`,
`0 4px 16px rgb(0 0 0 / 0.5)`, …). Inset rails using a state colour
(`inset 3px 0 0 var(--edited)`) are *not* in scope — they are markers, not
elevation.

Rule: §3. Effort: medium — requires first deciding whether the two levels are
genuinely enough.

### 12.7 🔴 Hardcoded colours — 38 sites, plus 14 dead fallbacks

**38** raw hex outside token definitions (down from 43 — five went when the
dangling and contrast tokens were fixed): `.btn-primary`'s four values
(`styles.css:684–692`), `.tp-detect-btn`'s identical four (`8388–8401`),
`.btn-link:hover` (`4418`), `#d64545` (`8101–8103`), `#1f7a3d` / `#9a6a00` /
`#d4a017` (`8326–8331`), `#f5e6b8` / `#3a2f10` / `#4a3f1a` / `#f3e3ad`
(`11088–11093`), `#fff` (`8388`, `10846`), `#F7F2E2` (`12853`, `12898`), the
cover gradient (`12841`). Plus 80 raw `rgb()`/`rgba()`, mostly inside shadows.

**The worse subset — 14 fallbacks from a palette that no longer exists.**
`var(--accent, #6a8caf)` at `13007` is a *blue*. Also `var(--accent, #7a5c3e)`
(`11119`), `var(--danger, #b3261e)` (`7852`), `var(--danger, #c0392b)`
(`12514`), `var(--text-muted, #6b7280)` (`2304`, `3358`), `#777` (`11102`,
`11129`), `#888` (`13011`, `13036`, `13044`), `var(--warning, #c8891b)` ×5
(`1870`, `3333`, `3342`, `3362`, `3364`). Harmless while the tokens exist, but
they misdescribe the app's colours to anyone reading the file.

Rule: §2. Effort: low and mechanical for the fallbacks; low per site for the
rest, except `.btn-primary`, whose dark-mode pair is deliberately written as
literals and should be read at `styles.css:690–700` before being touched.

### 12.8 🟠 Radius literals — 184 of 287

45 of them write out an existing token's exact value (`8px` ×25, `4px` ×12,
`2px` ×8). Those are free to convert. The remaining ~120 (`6px` ×21, `3px` ×17,
`5px`, `10px`) sit between the scale's steps and need a decision, not a
find-and-replace. `999px` and `50%` are idiomatic and out of scope (§6).

### 12.9 🟠 Colour emoji as iconography — 2 glyphs

`🔒` (`styles.css:4495`, `4504`, plus 5 sites in `main.ts`) and `🖼`
(`styles.css:13041`). These render in the system emoji font, outside the app's
typography, and ignore the palette in both themes.

The remaining ~460 glyphs (`★ ☆ → ← ✕ ✓ ⚠ ⇄ ✦ ❦ ⚙ ✎`) are Unicode dingbats in
the text font and are *not* deviations — they are the icon system (§8).

Effort: low. `🔒` wants a dingbat or a small `<svg>`; `🖼` likewise.

### 12.10 🟠 Four side panels, four implementations

§10.8 describes them as they are, because no rule was written to prefer one.
The divergence is nonetheless real: widths `23rem` / `340px` / `320px` / `1fr`,
two sticky and two not, and three different collapse breakpoints (900px,
1040px, and Library's own).

Proof's animated-width approach has a documented reason (D-441, Safari 12.3
cannot interpolate a grid track) and should not be normalised away. The open
question is whether the other three should agree on a width.

Effort: low to unify widths; medium to unify breakpoints. Needs a design
decision first.

### 12.11 🟡 No loading state anywhere — designed 2026-09-03, adopted in one view

Was: zero `aria-busy`, no skeleton class, no shared spinner, in any of the four
views. The one entry here that was a *gap* rather than a *drift* — nothing to
bring into line, only something to design.

The pattern now exists and is written down in §9.3: dim what you have on a
reload, draw the row's geometry on a first load, `aria-busy` on both paths, a
1.6s breath that reduced motion cancels. **The Library is the only view that
has it.** Translate, Collect and Stats still go blank between a click and a
paint — Stats most visibly, since `get_stats` scans every summary in the work
directory.

What remains is adoption, one surface at a time under the scope rule, and it is
now a small change per view rather than a decision.

### 12.12 🟢 One dead token

`--accent-text-hover` (`styles.css:124`, `334`) has no callers. `--text-md`
was the second until the Stats redesign gave it its first
(`.stats-figure-value`, 2026-09-03), and Translate's commit figure
(`.start-hint-figure`) its second — the "primary body" step of the scale is no
longer unused, though it is still not used for body, and both of its callers are
figures. Effort: trivial.

### What is not on this list

`prefers-reduced-motion` (§7) is met in full — a global reset plus **24** local
blocks. `backdrop-filter` is used 13 times and every one is a modal backdrop,
which is functional, not decorative; of the 16 gradients only the body grain is
decorative. Font families are effectively clean: the only two offenders
referenced a `--mono` token that was never defined, and both were resolved along
with the other dangling references. **No token is referenced without being
defined**, and every token resolves to its intended value — checked against
computed styles in the running app, not just read.

### Two lines that used to be here, and why they are gone

Both were true of what they measured and false of the app, and both are now
entries above. They are kept here as a note on method rather than deleted
silently.

**"Hardcoded user-facing strings are at zero."** `i18n-audit` still reports
TOTAL: 0, and that is still correct for the shapes it scans. It does not scan
`??` fallbacks, and one of those reaches the user (§12.3). A green number from a
tool that does not look at a shape is not evidence about that shape.

**"Contrast is at AA throughout."** This was derived from ink tokens against the
three base surfaces, and it was right about those. Every failure found by
measuring the rendered page is on a pairing that audit never formed — ink on its
own soft tone (§12.1). The old paragraph even ended by saying it was the one
line that should be re-derived rather than trusted; it was, and it did not
survive. Re-derive this class from rendered styles, not token pairs, whenever a
palette value moves.

---

## 13. Extending the system

DESIGN.md is a closed system for *values* and an open one for *ideas*.

**Rule.** Never introduce a token, font, radius, or motion value on your own
judgment — nor any other value the system defines. This line binds on its own
and does not rest on the rules above: it is broader than §2, which governs raw
colour, and it holds for the values no other section names.

But a proposal to add one is welcome. If an interaction genuinely needs a
duration, a surface, or a state style the system lacks, propose the addition
with its rationale. Stopping to ask is the correct move; declining to imagine
it is not.

§12 is a backlog of deviations, not evidence that the system is finished.
