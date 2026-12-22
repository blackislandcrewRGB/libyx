// Glossary adherence — did the target form the glossary specifies actually reach
// the page?
//
// Pure and DOM-free on purpose. The compare viewer owns parsing chapters into
// aligned blocks; this module owns the matching and the scoring, so both can be
// checked against the Python measurement that designed them
// (docs/GLOSSARY_ADHERENCE_IN_COMPARE_INVESTIGATION.md) without a browser.
//
// FOUR FILTERS, and they are the whole difference between this and
// app/glossary_check.py — which is gated off (app/jobs.py:1914) because it has
// none of them. Each was measured over a 52-book library, not assumed:
//
//   1. Only entries that name a target form — `terms`, `name_renderings` and
//      `idiomatic_phrases` — never the bare `names` list. A bare name says "this
//      is a name", not what it should become, so there is nothing to check it
//      against; and names the target language localises (India→Indien,
//      Socrates→Sokrates) are the largest false-positive class in the old check.
//   2. Only entries whose target form DIFFERS from the source form. A
//      preserve-exactly entry demands the source word inside the target text and
//      scored 99.8% library-wide: it cannot fail, so it only dilutes.
//   3. Only chapters the run actually translated — enforced by the caller, which
//      already scopes its cross-language rollup the same way. Without it The
//      Gamble reads 45% adherence and 55% "kept the English"; with it, 100% and
//      0%. The entire difference was an inline TOC nobody translated on purpose.
//   4. At least GLOSS_MIN_BLOCKS paragraphs. Below that the share is one or two
//      paragraphs and a percentage overstates what was seen.
//
// The unit is the PARAGRAPH, not the word: a row means "in the 46 paragraphs
// whose source says Shadowthrone, the translated paragraph carries Skuggtronet".
// Counting word instances per side instead was tried and is worse — the counts
// agree exactly in only 37% of entries, because Swedish repeats a noun where
// English takes a pronoun, and a stricter count reports that as drift.

export const GLOSS_MIN_BLOCKS = 5;

// What counts as a finding worth putting in the headline. Below half its
// paragraphs, an entry is not "mostly followed with a few exceptions" — the book
// has settled on a different word, and that is the thing worth a sentence.
//
// Sized by measurement, not feel. Counting every imperfect row instead puts 33
// of Orchards of the Moon's 108 entries in the headline, most of them 68/69 and
// 41/42 — a number that says "look at 33 things" about a book with three real
// findings. At this threshold the reference library gives a median of ONE flag
// per flagged book (max 6), and 20 of 52 books flag anything at all. Everything
// below 100% is still in the table, sorted worst first; the threshold only
// decides what the collapsed sentence claims.
export const GLOSS_FLAG_MAX_SHARE = 0.5;

// At or above this share of its paragraphs carrying ONE rendering, an entry the
// book renders differently is not a translation problem — the book has settled
// on its own word and kept to it, which is what the glossary exists to produce.
// Those are glossary errors to fix, not drift to chase. Measured over the
// library: of 34 entries below the flag threshold, 14 are steady at this level
// (brittle diabetes -> 0% adherence, 100% consistency) and 20 genuinely wander
// (robant 0%/44%, chisel 0%/54%).
export const GLOSS_STEADY_MIN = 0.7;

// Index key length. Held at 4 because it is the stem floor below: a stem is
// always at least 4 characters and always a prefix of the word it came from, so
// the first 4 characters of a stem and of its word are identical. That makes a
// lookup a guaranteed SUPERSET of the true matches — the exact test still runs
// on every candidate, the key only decides which blocks are worth testing.
export const GLOSS_KEY_LEN = 4;

const GLOSS_WORD = /[\p{L}\p{M}]+/gu;
const GLOSS_WORDCHAR = /[\p{L}\p{N}_]/u;

// Function words must not drive a match on their own: "The Coin" would otherwise
// count as present in any paragraph containing "the". Deliberately short and
// Latin-script — it only ever REMOVES a requirement, so an unlisted language
// gets the stricter test rather than a wrong one.
const GLOSS_STOP = new Set([
  "the", "a", "an", "of", "och", "en", "ett", "den", "det", "de", "i", "av",
  "la", "le", "les", "der", "die", "das", "el", "los", "il", "un", "une",
]);

// Scripts written without spaces between words. A 75%-prefix stem is meaningless
// there — and unverified: the reference library is 57 Swedish books, 3 Slovenian
// and 1 Russian, so nothing measured says how this behaves on CJK or Thai. For a
// form in one of these the whole form is required instead, which is the strictly
// more conservative reading and cannot invent an adherence it did not see.
const GLOSS_UNSTEMMED = /[぀-ヿ㐀-䶿一-鿿豈-﫿฀-๿가-힯]/u;

/** Leading 75% of a word, floor 4 — Swedish and German inflect by suffix, so a
 *  literal match would miss `Brobrännarna` against `Brobrännare`. Left whole for
 *  the unspaced scripts above. */
export function glossStem(word: string): string {
  const w = word.toLowerCase();
  if (GLOSS_UNSTEMMED.test(w)) return w;
  return w.slice(0, Math.max(4, Math.floor(w.length * 0.75)));
}

export function glossWords(s: string): string[] {
  return (s.match(GLOSS_WORD) || []).map((w) => w.toLowerCase());
}

export function glossContentWords(s: string): string[] {
  return glossWords(s).filter((w) => !GLOSS_STOP.has(w));
}

/** Is every content word of `form` present in `hayLower` as its stem? Order-
 *  independent on purpose: a multi-word term the target language reorders or
 *  compounds is still the same term, and demanding the whole string in sequence
 *  is false-positive cause (C) in the old check. */
export function glossFormPresent(hayLower: string, form: string): boolean {
  const words = glossContentWords(form);
  if (!words.length) return false;
  return words.every((w) => hayLower.includes(glossStem(w)));
}

/** Does `needleLower` occur in `hayLower` as a whole word?
 *
 *  Hand-rolled rather than a regex: `\b` in JS is defined over ASCII `\w`, so
 *  `\bCandrakīrti\b` does not mean what it reads as, and Unicode lookbehind is a
 *  newer WKWebView guarantee than this app assumes. indexOf plus two character
 *  tests is also the faster of the two. */
export function glossWholeWord(hayLower: string, needleLower: string): boolean {
  if (!needleLower) return false;
  let i = hayLower.indexOf(needleLower);
  while (i >= 0) {
    const before = i === 0 ? "" : hayLower[i - 1];
    const end = i + needleLower.length;
    const after = end >= hayLower.length ? "" : hayLower[end];
    if (!GLOSS_WORDCHAR.test(before) && !GLOSS_WORDCHAR.test(after)) return true;
    i = hayLower.indexOf(needleLower, i + 1);
  }
  return false;
}

/** WHERE in `hay` this form was matched, as character spans.
 *
 *  The positional twin of `glossFormPresent`, and deliberately built on the same
 *  two pieces — content words and stems — so what gets marked on screen is what
 *  the score was actually computed from. A panel that highlighted something the
 *  scorer did not look at would be evidence for a different claim.
 *
 *  Widened to whole words: a stem is a PREFIX (`kupol` of `kupolen`), and
 *  marking the prefix alone underlines half a word, which reads as a typo rather
 *  than as a finding. Overlapping spans are merged, because a two-word form can
 *  match twice inside one compound. */
export function glossFormRanges(hay: string, form: string): Array<[number, number]> {
  const words = glossContentWords(form);
  if (!words.length) return [];
  const low = hay.toLowerCase();
  const spans: Array<[number, number]> = [];
  for (const w of words) {
    const stem = glossStem(w);
    if (!stem) continue;
    let i = low.indexOf(stem);
    while (i >= 0) {
      let s = i;
      while (s > 0 && GLOSS_WORDCHAR.test(low[s - 1])) s--;
      let e = i + stem.length;
      while (e < low.length && GLOSS_WORDCHAR.test(low[e])) e++;
      spans.push([s, e]);
      // Past the stem, not past its start: overlapping starts inside one word
      // would produce the same span over and over.
      i = low.indexOf(stem, i + stem.length);
    }
  }
  if (spans.length < 2) return spans;
  spans.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const merged: Array<[number, number]> = [spans[0]];
  for (const [s, e] of spans.slice(1)) {
    const last = merged[merged.length - 1];
    if (s <= last[1]) last[1] = Math.max(last[1], e);
    else merged.push([s, e]);
  }
  return merged;
}

// ── Column scroll geometry ───────────────────────────────────────────────────
// Not about the glossary, but it lives here for the same reason the scoring
// does: it is arithmetic with a correctness property worth testing, and the
// viewer's copy would need a browser to exercise.

/** Index of the last row starting at or above `y`. Binary search — this runs on
 *  every scroll event. */
export function glossRowAt(tops: number[], y: number): number {
  let lo = 0, hi = tops.length - 1, best = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (tops[mid] <= y) { best = mid; lo = mid + 1; } else hi = mid - 1;
  }
  return best;
}

/** Where the other column should sit so the SAME paragraph is at the top.
 *
 *  The two columns hold the same paragraphs in the same order at different
 *  heights — Swedish runs longer here, shorter there. Scrolling by ratio
 *  (`from.scrollTop / fromMax * toMax`) therefore agrees only at the very top
 *  and the very bottom and drifts by whole paragraphs in between: measured on
 *  a 40-paragraph pair with IDENTICAL total heights — the best case for ratio —
 *  it still put paragraph 5 against paragraph 4.
 *
 *  Interpolating inside the row rather than snapping to its top keeps the motion
 *  continuous, so a slow scroll does not jump. `fromEnd`/`toEnd` are the two
 *  scrollHeights, used as the implicit top of a row past the last one. */
export function glossSyncTarget(
  fromTops: number[], toTops: number[], y: number,
  fromEnd: number, toEnd: number,
): number {
  const i = glossRowAt(fromTops, y);
  const fA = fromTops[i], fB = fromTops[i + 1] ?? fromEnd;
  const tA = toTops[i], tB = toTops[i + 1] ?? toEnd;
  const frac = fB > fA ? (y - fA) / (fB - fA) : 0;
  return tA + frac * (tB - tA);
}

/** Scroll offset that centres row `i` in a column `viewport` tall. */
export function glossCentreOn(tops: number[], i: number, end: number, viewport: number): number {
  const top = tops[i];
  const height = (tops[i + 1] ?? end) - top;
  return Math.max(0, top - (viewport - height) / 2);
}

/** One scoreable glossary entry: a source string and the target form the list
 *  says it should become. `told` is whether the recorded prompt actually carried
 *  it — null when the book has no prompt record, which is a different thing from
 *  "it was withheld" and must not be reported as one. */
export interface GlossProbe {
  kind: "term" | "name" | "phrase";
  source: string;
  target: string;
  told: boolean | null;
}

export interface GlossRow {
  probe: GlossProbe;
  hits: number;
  total: number;
  chapters: number;
  firstMiss: { ch: number; block: number } | null;
  firstHit: { ch: number; block: number } | null;
  /** Share of this entry's paragraphs carrying its single most common rendering
   *  — the glossary's own form, or whatever the book settled on instead.
   *
   *  This is the question the glossary actually exists to answer, and it is NOT
   *  the same as adherence. `The Crimson Guard` scores 0/24 against the
   *  suggested `Det karmosinröda gardet` while reading `Scharlakansgardet` in
   *  92% of those paragraphs: a correct, perfectly steady rendering that
   *  adherence alone calls a total failure. Always >= hits/total, because the
   *  glossary's own form is one of the candidates. */
  consistency: number;
  /** The word the BOOK settled on instead, when it settled on one that beats the
   *  glossary's form. Empty when the glossary's own form is the dominant one —
   *  there is no "instead" then.
   *
   *  The most frequent surface form, not the stem the scoring works in: a stem
   *  is truncated (`kupolerna` → `kupole`) and is neither showable to a reader
   *  nor writable into a glossary. */
  ownWord: string;
  /** Where the book's own word for this entry stopped being used, when it did.
   *  Null on almost every row by design — see the block above `glossDrift`. */
  drift: GlossDrift | null;
}

export interface GlossReport {
  rows: GlossRow[];        // worst first — every scoreable entry, not just flags
  hits: number;
  total: number;
  /** Entries below GLOSS_FLAG_MAX_SHARE that the model was actually shown: the
   *  headline count. */
  flagged: number;
  /** Same, but for entries the recorded prompt shows were never sent. Those are
   *  a disagreement with the LIST, not with the model, and saying otherwise
   *  blames a model that never saw the entry. */
  untold: number;
  /** Entries scoring below 100% but at or above the flag threshold — in the
   *  table, deliberately not in the sentence. */
  imperfect: number;
  /** Paragraphs carrying the dominant rendering, summed across entries and
   *  weighted by how many paragraphs each entry occupies. Divided by `total` it
   *  gives the book-level consistency share, the counterpart to hits/total.
   *
   *  Weighted by paragraphs, not averaged per entry, because a five-paragraph
   *  entry should not count as much as a three-hundred-paragraph one — the
   *  per-entry mean reads 100% on any book whose only two scoreable entries
   *  happen to be clean, which measures the sample and not the translation. */
  consistencySum: number;
  /** Of the flagged entries, how many the book renders STEADILY under its own
   *  word (consistency >= GLOSS_STEADY_MIN). Those say the glossary is wrong,
   *  not that the translation drifted, and the sentence must not conflate the
   *  two — it is the distinction adherence alone cannot make. */
  steady: number;
  /** Entries that carry a target form but appear in fewer than GLOSS_MIN_BLOCKS
   *  paragraphs, so no share could honestly be reported. On a real book this is
   *  the LARGEST bucket by far — We Can Make You has 80 checkable terms of
   *  which 71 land here — and leaving it unsaid makes the table's row count read
   *  as the size of the glossary. */
  notEnough: number;
  chaptersScored: number;
  chaptersSkipped: number;
}

/** What the glossary holds that could never be scored, so the panel can account
 *  for every entry rather than silently showing a fraction of them.
 *
 *  `bareNames` are `names` with no matching `name_renderings` entry: a name on
 *  its own says "this is a name", not what it should become, so there is no
 *  target form to check. `preserveExactly` are entries whose target equals their
 *  source — the check would be "is the English word in the Swedish text", which
 *  measured 99.8% and means nothing. */
export function glossCensus(doc: Record<string, unknown> | null):
    { bareNames: number; preserveExactly: number } {
  if (!doc) return { bareNames: 0, preserveExactly: 0 };
  const rendered = new Set<string>();
  for (const e of (doc.name_renderings as unknown[]) || []) {
    if (e && typeof e === "object") {
      const s = (e as Record<string, unknown>).source;
      if (typeof s === "string" && s.trim()) rendered.add(s.trim().toLowerCase());
    }
  }
  let bareNames = 0;
  for (const n of (doc.names as unknown[]) || []) {
    if (typeof n === "string" && n.trim() && !rendered.has(n.trim().toLowerCase())) bareNames++;
  }
  let preserveExactly = 0;
  const same = (a: unknown, b: unknown): boolean =>
    typeof a === "string" && typeof b === "string" && !!a.trim() && !!b.trim()
    && a.trim().toLowerCase() === b.trim().toLowerCase();
  for (const e of (doc.terms as unknown[]) || []) {
    if (e && typeof e === "object") {
      const o = e as Record<string, unknown>;
      // A term with NO suggested_translation is the same statement as one whose
      // suggestion repeats it: keep this word as it stands.
      if (same(o.term, o.suggested_translation)
          || (typeof o.term === "string" && o.term.trim()
              && !(typeof o.suggested_translation === "string"
                   && o.suggested_translation.trim()))) preserveExactly++;
    }
  }
  for (const e of (doc.idiomatic_phrases as unknown[]) || []) {
    if (e && typeof e === "object") {
      const o = e as Record<string, unknown>;
      if (same(o.phrase, o.suggested_translation)) preserveExactly++;
    }
  }
  return { bareNames, preserveExactly };
}

/** The aligned text the score is computed over: one entry per block pair, in
 *  book order, already lowercased. `chapterOf`/`blockOf` are what let a row
 *  point at the paragraph behind it. */
export interface GlossBlocks {
  leftLower: string[];
  rightLower: string[];
  chapterOf: number[];
  blockOf: number[];
  chaptersScored: number;
  chaptersSkipped: number;
}

/** Scoreable entries from a glossary document: `terms` carrying a distinct
 *  `suggested_translation`, plus `name_renderings` carrying a distinct
 *  `target_rendering` — the same source→target shape, and on the reference book
 *  16 of 108 rows including its heaviest (`Adjunct → Adjunkt`, 297/297).
 *
 *  `promptLower` is the recorded system prompt, lowercased, or null when the
 *  book has none. */
export function glossProbes(
  doc: Record<string, unknown> | null,
  promptLower: string | null,
): GlossProbe[] {
  if (!doc) return [];
  // Whole-word, not a bare includes(): a three-letter entry like `Now` occurs
  // inside `know` in any prompt ever written, and a false "the model was told"
  // silently removes the one marker that explains a low score.
  const told = (s: string): boolean | null =>
    promptLower === null ? null : glossWholeWord(promptLower, s.toLowerCase());

  const out: GlossProbe[] = [];
  const seen = new Set<string>();
  const add = (kind: GlossProbe["kind"], source: unknown, target: unknown): void => {
    if (typeof source !== "string" || typeof target !== "string") return;
    const s = source.trim(), tg = target.trim();
    if (!s || !tg || s.toLowerCase() === tg.toLowerCase()) return;   // filter 2
    const key = `${s.toLowerCase()} ${tg.toLowerCase()}`;
    if (seen.has(key)) return;
    seen.add(key);
    out.push({ kind, source: s, target: tg, told: told(s) });
  };
  for (const e of (doc.terms as unknown[]) || []) {
    if (e && typeof e === "object") {
      const o = e as Record<string, unknown>;
      add("term", o.term, o.suggested_translation);
    }
  }
  for (const e of (doc.name_renderings as unknown[]) || []) {
    if (e && typeof e === "object") {
      const o = e as Record<string, unknown>;
      add("name", o.source, o.target_rendering);
    }
  }
  // Idioms carry the same source→target shape and belong here. Held back at
  // first because app/glossary_check.py calls them its most false-positive-prone
  // class — but that check matched the whole phrase literally in the target,
  // which is what failed. Measured under THIS matcher (word-boundary gate on the
  // source, order-independent stem match on the target): 89.3% over 90 scoreable
  // entries library-wide, level with terms at 93%. Leaving them out meant a book
  // like We Can Make You silently skipped all 15 of its phrases.
  for (const e of (doc.idiomatic_phrases as unknown[]) || []) {
    if (e && typeof e === "object") {
      const o = e as Record<string, unknown>;
      add("phrase", o.phrase, o.suggested_translation);
    }
  }
  return out;
}

// A candidate rendering must be this many times rarer in the book at large than
// inside the entry's own paragraphs. Lift against background frequency is what
// kills ordinary words without a hand-built stopword list — and none would be
// trustworthy across 40 target languages. Taken from
// scripts/measure_glossary_consistency.py, which this reimplements.
const GLOSS_MIN_LIFT = 5;

/** Blocks containing each stem, over the whole target side. Built once per
 *  report; the per-entry lift test reads it. */
function glossDocFreq(rightLower: string[]): Map<string, number> {
  const df = new Map<string, number>();
  for (const text of rightLower) {
    const seen = new Set<string>();
    for (const w of glossWords(text)) {
      if (w.length < 4) continue;
      const s = glossStem(w);
      if (seen.has(s)) continue;      // per BLOCK, not per occurrence
      seen.add(s);
      df.set(s, (df.get(s) ?? 0) + 1);
    }
  }
  return df;
}

// ── Drift: where the book STOPPED using its own word ─────────────────────────
//
// Consistency above is a book-wide share, and a share cannot say *when*. A term
// rendered correctly for twenty chapters and then abandoned still reads as a
// respectable percentage — while "a character's name changes half-way through"
// is the most retold complaint in the community corpus (S1).
//
// THE RULE THAT DOES NOT WORK, measured first over 30 books so the one that
// ships is the survivor and not the first idea: split the occurrences at every
// chapter boundary and ask each side for ITS dominant token. It returns 2.6
// findings per book of which inspection put 2-4 in 20 as genuine — because
// splitting destroys the rendering's volume advantage, so whatever topical noun
// runs through those chapters wins instead. It reported `Quality` drifting from
// "från" to "göra" (two ordinary Swedish words) and `preschool` drifting from
// "mcmart" (the McMartin case the book is about) to "presch".
//
// THE RULE THAT SHIPS: let the WHOLE book choose the token — the same
// computation `glossDominantShare` already does and the panel already trusts —
// then find where that token stops appearing. It cannot be hijacked by a
// topical noun, because the candidate is fixed before any split is considered,
// and the finding states itself in one sentence: this word was used in 39
// paragraphs and then not at all.
//
// Measured over the same 30 books: 0.33 findings per book, 7 books flagging
// anything, and 9 of 10 read as genuine (`the movement` -> rörelsen for 39
// paragraphs then nothing; `man-of-war` -> örlogsfartyg for 27 then nothing).
// For scale, the adherence panel beside it flags a median of ONE entry per
// flagged book. The one false positive in ten is the known limit of the lift
// heuristic — a token that merely co-occurs (a character called Fred inside the
// `wizard` paragraphs) — and `ownWord` already carries the same exposure.

/** Occurrences on each side of the cut, at minimum. Below four, "used it then
 *  stopped" is three paragraphs and a coincidence. Measured: three gives 0.57
 *  findings per book, five gives 0.23, and the examples at three start
 *  including entries whose tail is an index entry rather than prose. */
export const GLOSS_DRIFT_MIN_SIDE = 4;

/** The word has to have been the book's answer before the cut... */
export const GLOSS_DRIFT_HI = 0.8;
/** ...and effectively absent after it. Both are deliberately far apart: a
 *  gradual decline is not what this reports, and a rule that fires on one would
 *  turn every long book into a list. */
export const GLOSS_DRIFT_LO = 0.2;

/** One entry's abandoned rendering. */
export interface GlossDrift {
  /** Chapter index where the word stops — the first chapter of the "after". */
  cut: number;
  /** The surface form the book used, not the stem it was matched by. */
  word: string;
  shareBefore: number;
  shareAfter: number;
  nBefore: number;
  nAfter: number;
}

/** Lift-passing token sets per block, plus the surface form behind each stem.
 *  Built once per entry and read by both the dominant share and the drift
 *  scan — tokenising twice over the same blocks is the whole cost of this
 *  feature, and it is avoidable. */
function glossTokenSets(
  blocks: string[],
): { sets: Set<string>[]; surface: Map<string, string> } {
  const sets: Set<string>[] = [];
  const forms = new Map<string, Map<string, number>>();
  for (const text of blocks) {
    const seen = new Set<string>();
    for (const w of glossWords(text)) {
      if (w.length < 4) continue;
      const s = glossStem(w);
      const f = forms.get(s) ?? new Map<string, number>();
      f.set(w, (f.get(w) ?? 0) + 1);
      forms.set(s, f);
      seen.add(s);
    }
    sets.push(seen);
  }
  const surface = new Map<string, string>();
  for (const [s, f] of forms) {
    let best = "", n = 0;
    for (const [form, cnt] of f) if (cnt > n) { n = cnt; best = form; }
    surface.set(s, best);
  }
  return { sets, surface };
}

/** Where the book's own word for this entry stopped being used, or null.
 *
 *  `chapters` runs parallel to `sets` — one entry per occurrence, in book
 *  order. The token is chosen by the caller from the whole entry, never from a
 *  side of the split; that is the difference between this and the rule that was
 *  measured and rejected above. */
export function glossDrift(
  sets: Set<string>[], chapters: number[], token: string, surface: Map<string, string>,
): GlossDrift | null {
  if (!token || sets.length < GLOSS_DRIFT_MIN_SIDE * 2) return null;
  const distinct = [...new Set(chapters)].sort((a, b) => a - b);
  if (distinct.length < 2) return null;
  let best: GlossDrift | null = null;
  let bestGap = 0;
  for (const cut of distinct.slice(1)) {
    let nb = 0, na = 0, hb = 0, ha = 0;
    for (let i = 0; i < sets.length; i++) {
      const has = sets[i].has(token);
      if (chapters[i] < cut) { nb++; if (has) hb++; } else { na++; if (has) ha++; }
    }
    if (nb < GLOSS_DRIFT_MIN_SIDE || na < GLOSS_DRIFT_MIN_SIDE) continue;
    const sb = hb / nb, sa = ha / na;
    if (sb < GLOSS_DRIFT_HI || sa > GLOSS_DRIFT_LO) continue;
    if (sb - sa > bestGap) {
      bestGap = sb - sa;
      best = { cut, word: surface.get(token) || token,
               shareBefore: sb, shareAfter: sa, nBefore: nb, nAfter: na };
    }
  }
  return best;
}

/** Largest share of `blocks` carrying one distinctive token — the book's own
 *  dominant rendering for this entry, whatever word it is. Only tokens rarer in
 *  the book at large than here count, which is what excludes ordinary words. */
function glossDominantShare(
  sets: Set<string>[], surface: Map<string, string>,
  df: Map<string, number>, nAll: number,
): { share: number; word: string; token: string } {
  if (!sets.length) return { share: 0, word: "", token: "" };
  const local = new Map<string, number>();
  for (const seen of sets) {
    for (const s of seen) local.set(s, (local.get(s) ?? 0) + 1);
  }
  let best = 0;
  let bestTok = "";
  for (const [tok, cnt] of local) {
    const share = cnt / sets.length;
    if (share <= best) continue;
    const bg = (df.get(tok) ?? 0) / nAll;
    if (bg === 0 || share / bg >= GLOSS_MIN_LIFT) { best = share; bestTok = tok; }
  }
  // The winning token is a STEM — truncated to 75% — so it cannot be shown to a
  // reader or written into a glossary as-is: `kupolerna` stems to `kupole`. The
  // most frequent SURFACE form behind it is a real word and the one the book
  // actually uses most.
  return { share: best, word: surface.get(bestTok) || "", token: bestTok };
}

/** Score every probe over the aligned blocks.
 *
 *  `sameLang` picks which side the gate reads. Cross-language: gate on the
 *  SOURCE form appearing as a whole word on the left, then look for the target
 *  form on the right. Same-language (translation⇄polished): gate on the TARGET
 *  form already being in the translation, then ask whether polish still has it.
 *  The second question needs no source matching at all, which is why it has no
 *  "the term is also an ordinary word" failure mode. */
export function scoreGlossary(
  blocks: GlossBlocks,
  probes: GlossProbe[],
  sameLang: boolean,
): GlossReport {
  const { leftLower, rightLower, chapterOf, blockOf } = blocks;
  const empty: GlossReport = {
    rows: [], hits: 0, total: 0, flagged: 0, untold: 0, imperfect: 0, notEnough: 0,
    steady: 0, consistencySum: 0,
    chaptersScored: blocks.chaptersScored, chaptersSkipped: blocks.chaptersSkipped,
  };
  if (!leftLower.length || !probes.length) return empty;

  // Inverted index over the LEFT side. Without it this is probes × blocks: 492 ×
  // 6400 on the reference library's largest book, measured at 8.7 s in Python
  // against 0.09 s with the index, for byte-identical results. (A single regex
  // alternation over all terms was also tried and is worse still, at 16 s — the
  // obvious optimisation is the wrong one here.)
  const index = new Map<string, number[]>();
  for (let b = 0; b < leftLower.length; b++) {
    for (const w of glossWords(leftLower[b])) {
      const k = w.slice(0, GLOSS_KEY_LEN);
      let list = index.get(k);
      if (!list) { list = []; index.set(k, list); }
      if (list[list.length - 1] !== b) list.push(b);
    }
  }

  const df = glossDocFreq(rightLower);
  const rows: GlossRow[] = [];
  let hits = 0, total = 0, flagged = 0, untold = 0, imperfect = 0, notEnough = 0;
  let steady = 0, consistencySum = 0;
  for (const probe of probes) {
    const gateForm = sameLang ? probe.target : probe.source;
    const words = glossContentWords(gateForm);
    if (!words.length) continue;
    // Rarest key decides how many blocks are worth testing. A word with no
    // posting list at all means the form cannot occur, so the probe is skipped
    // outright rather than scanned.
    let cand: number[] | undefined;
    let missing = false;
    for (const w of words) {
      const list = index.get(glossStem(w).slice(0, GLOSS_KEY_LEN));
      if (!list) { missing = true; break; }
      if (!cand || list.length < cand.length) cand = list;
    }
    if (missing || !cand) { notEnough++; continue; }

    const gateLower = gateForm.toLowerCase();
    let hit = 0, tot = 0;
    let firstMiss: GlossRow["firstMiss"] = null;
    let firstHit: GlossRow["firstHit"] = null;
    const chapters = new Set<number>();
    const seenTargets: string[] = [];
    // Parallel to `seenTargets`, in book order — the drift scan needs to know
    // which chapter each occurrence came from, and a Set cannot say that.
    const seenChapters: number[] = [];
    for (const b of cand) {
      const present = sameLang
        ? glossFormPresent(leftLower[b], probe.target)
        : glossWholeWord(leftLower[b], gateLower);
      if (!present) continue;
      tot++;
      chapters.add(chapterOf[b]);
      seenTargets.push(rightLower[b]);
      seenChapters.push(chapterOf[b]);
      if (glossFormPresent(rightLower[b], probe.target)) {
        hit++;
        if (!firstHit) firstHit = { ch: chapterOf[b], block: blockOf[b] };
      } else if (!firstMiss) {
        firstMiss = { ch: chapterOf[b], block: blockOf[b] };
      }
    }
    if (tot < GLOSS_MIN_BLOCKS) { notEnough++; continue; }   // filter 4
    // The glossary's own form is one of the candidates, so consistency can never
    // read lower than adherence — an entry followed everywhere is by definition
    // rendered the same way everywhere.
    const { sets, surface } = glossTokenSets(seenTargets);
    const dominant = glossDominantShare(sets, surface, df, rightLower.length);
    const consistency = Math.max(hit / tot, dominant.share);
    rows.push({ probe, hits: hit, total: tot, chapters: chapters.size,
                firstMiss, firstHit, consistency,
                // Only meaningful where the book beat the glossary's own form;
                // where adherence wins, the dominant word IS the glossary's.
                ownWord: dominant.share > hit / tot ? dominant.word : "",
                // The token comes from the WHOLE entry, never from a side of the
                // split — that is the whole difference between the rule that
                // ships and the one the measurement rejected.
                drift: glossDrift(sets, seenChapters, dominant.token, surface) });
    hits += hit; total += tot; consistencySum += consistency * tot;
    if (hit / tot < GLOSS_FLAG_MAX_SHARE) {
      if (consistency >= GLOSS_STEADY_MIN) steady++;
      if (probe.told === false) untold++;
      else flagged++;
    } else if (hit < tot) {
      imperfect++;
    }
  }

  // Worst first, and among equals the one seen most often — a 0/24 is a bigger
  // finding than a 0/5 even though both round to the same share.
  rows.sort((a, b) => (a.hits / a.total) - (b.hits / b.total) || b.total - a.total);
  return {
    rows, hits, total, flagged, untold, imperfect, notEnough, steady, consistencySum,
    chaptersScored: blocks.chaptersScored, chaptersSkipped: blocks.chaptersSkipped,
  };
}
