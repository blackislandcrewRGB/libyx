# Measuring whether the app's own UI mirrors in RTL

`src/i18n/index.ts:273` sets `document.documentElement.dir = "rtl"` for the four
RTL interface languages, so the whole app flips. The question is which parts
*don't* follow, and counting physical CSS declarations answers it badly: 219 of
them are authored in `src/styles.css`, and almost none of them matter, because
flexbox and grid mirror on their own.

The measurement that does answer it compares each element's box in both
directions. A correctly mirrored element satisfies `x_rtl == W - x_ltr - width`.

## Method

1. `npm run build`, then `preview_start` the `libyx-dist` launch entry (a static
   server on `dist/`, port 8788).
2. In the page: `localStorage.setItem("libyx.uiLanguage", "ar")`, reload.
3. Snapshot every visible element's box; flip `documentElement.dir` to `ltr`
   **without changing the language** so direction is the only variable;
   snapshot again; compare.

The Browser pane runs `requestAnimationFrame` only while visible — force layout
with `void document.body.offsetHeight` instead, or the call hangs.

## Two false positives to filter

* **Off-screen elements.** A closed `<dialog>` parks its contents past the
  viewport in both directions; 13 of 16 initial "failures" were one such dialog.
  Filter on `0 <= x < W` in both snapshots.
* **Inline runs.** A `<strong>` or `<em>` inside a paragraph of Arabic sits at a
  different x because the *text* reflows, which is correct. The formula is a
  block-level test; check `display` before believing an inline element.

## Result (session 358)

Before: 3 of 190 on-screen elements on the translate tab did not mirror — all
three were `#glossary-disclosure-btn` and its children, held by
`margin-left: auto`, the "push me to the far end of this flex row" idiom
written physically.

Fixed by converting all 26 single-sided auto margins to
`margin-inline-start` / `margin-inline-end` (`margin: 0 auto` is symmetric and
was left alone). After: 0 of 190 on translate, 0 real on collect, library and
stats.
