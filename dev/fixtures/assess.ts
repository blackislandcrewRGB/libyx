// Translatability scorecard — what `assess_book` / `assess_epub` return.
import type { AssessResponse } from "./types.ts";
import { coverDataUrl } from "./library.ts";

/** A yellow verdict: nothing blocking, two things worth a look. Yellow is the
 *  interesting case — green renders almost nothing and red is a dead end, so
 *  this is the one that actually exercises the panel. */
export const scorecardYellow: AssessResponse = {
  ok: true,
  report: {
    verdict: "yellow",
    n_chapters: 12,
    n_translatable: 8,
    total_bytes: 412_880,
    required_output_tokens: 128_400,
    proper_noun_estimate: 46,
    glossary_coverage: 0.82,
    cover_data_url: coverDataUrl,
    author: "H. Sørensen",
    term_pass_slices: 4,
    signals: [
      {
        key: "mixed_language",
        severity: "yellow",
        title: "Two chapters are mostly in another language",
        detail:
          "Chapter 9 and Appendix A read as Latin rather than Norwegian. They " +
          "will be sent anyway; the result may be left in the source language.",
        title_key: "assess.mixedLanguage.title",
        detail_key: "assess.mixedLanguage.detail",
        params: { count: 2 },
        chapters: [
          { chapter_id: "ch008", name: "5. The Return", detail: "83% Latin by character count" },
          { chapter_id: "ch010", name: "Appendix A", detail: "91% Latin by character count" },
        ],
      },
      {
        key: "short_chapters",
        severity: "yellow",
        title: "Four chapters are very short",
        detail:
          "Under 400 characters each. Usually front matter — check the chapter " +
          "list before starting so you are not paying to translate a title page.",
        title_key: "assess.shortChapters.title",
        detail_key: "assess.shortChapters.detail",
        params: { count: 4 },
        chapters: [
          { chapter_id: "ch000", name: "Cover", detail: "18 characters" },
          { chapter_id: "ch001", name: "Title Page", detail: "94 characters" },
          { chapter_id: "ch002", name: "Contents", detail: "312 characters" },
          { chapter_id: "ch011", name: "Colophon", detail: "205 characters" },
        ],
      },
    ],
    chapters: [
      mkChapter(0, "Cover", "front", { skip: true, reason: "too_short", chars: 18, words: 3 }),
      mkChapter(1, "Title Page", "front", { skip: true, reason: "too_short", chars: 94, words: 14 }),
      mkChapter(2, "Contents", "front", { skip: true, reason: "apparatus", chars: 312, words: 48 }),
      mkChapter(3, "Preface", "front", { chars: 4_120, words: 690 }),
      mkChapter(4, "1. The Landing", "body", { chars: 41_200, words: 6_900 }),
      mkChapter(5, "2. Winter Quarters", "body", { chars: 52_400, words: 8_800 }),
      mkChapter(6, "3. The Sledge Party", "body", { chars: 48_900, words: 8_150 }),
      mkChapter(7, "4. Open Water", "body", { chars: 44_300, words: 7_400 }),
      mkChapter(8, "5. The Return", "body", { chars: 39_800, words: 6_650 }),
      mkChapter(9, "6. Reckoning", "body", { chars: 36_100, words: 6_020 }),
      mkChapter(10, "Appendix A", "back", { chars: 12_400, words: 2_060 }),
      mkChapter(11, "Colophon", "back", { skip: true, reason: "apparatus", chars: 205, words: 31 }),
    ],
  },
};

/** Clean bill of health — no signals at all. */
export const scorecardGreen: AssessResponse = {
  ok: true,
  report: {
    ...scorecardYellow.report!,
    verdict: "green",
    signals: [],
  },
};

/** The book could not be read at all. `ok: false` with no report — the shape a
 *  view must survive without a `report` to reach into. */
export const scorecardError: AssessResponse = {
  ok: false,
  error: "Could not parse the EPUB: content.opf names a spine item that is not in the archive.",
};

// ── Books that stress the numbers rather than the prose ────────────────────
//
// Both are built rather than written out, because what they are FOR is a size:
// one has more sections than the Book tile can draw, the other has more
// characters than any figure on the screen was laid out for. Spelling either
// out by hand would be 200 near-identical literals and an invitation to tune
// the shape while tuning the size.

/** `n` body chapters of `charsEach`, with the usual four pieces of apparatus
 *  around them, as one green scorecard. */
function mkBulkReport(n: number, charsEach: number, title: string) {
  const chapters = [
    mkChapter(0, "Cover", "front", { skip: true, reason: "too_short", chars: 18, words: 3 }),
    mkChapter(1, "Title Page", "front", { skip: true, reason: "too_short", chars: 94, words: 14 }),
    mkChapter(2, "Contents", "front", { skip: true, reason: "apparatus", chars: 312, words: 48 }),
    ...Array.from({ length: n }, (_, i) =>
      mkChapter(i + 3, `${i + 1}. ${title}`, "body",
                { chars: charsEach, words: Math.round(charsEach / 5.9) })),
    mkChapter(n + 3, "Colophon", "back", { skip: true, reason: "apparatus", chars: 205, words: 31 }),
  ];
  const total = chapters.reduce((sum, c) => sum + c.chars, 0);
  return {
    ...scorecardYellow.report!,
    verdict: "green" as const,
    signals: [],
    n_chapters: chapters.length,
    n_translatable: n,
    total_bytes: total,
    // Kept below every model's cap on purpose: the ⚠ advisor is the yellow
    // scorecard's job, and a long book that also warns about truncation would
    // make it impossible to tell which of the two the layout was reacting to.
    required_output_tokens: Math.round(charsEach / 2.6),
    chapters,
  };
}

/** 200 sections — past the chapter strip's cap of 72, past one row of grid
 *  tiles, and into "Section 140 of 200" in a 148px column. The section count a
 *  magazine or an omnibus really has (D-378); the library's own p95 is 132. */
export const scorecardLong: AssessResponse = {
  ok: true,
  report: mkBulkReport(200, 21_400, "The Ice Rebuilt"),
};

/** A five-figure book: 5.2M characters of body text, which on a frontier model
 *  quotes past $100. Every money figure on the view is laid out for four
 *  characters and two decimals; this is the one that asks for seven. */
export const scorecardBig: AssessResponse = {
  ok: true,
  report: mkBulkReport(64, 81_000, "The Whole Expedition"),
};

type ChapterOpts = {
  skip?: boolean;
  reason?: string;
  chars: number;
  words: number;
};

function mkChapter(
  order: number,
  label: string,
  section: "front" | "body" | "back",
  o: ChapterOpts,
) {
  return {
    ids: [`ch${String(order).padStart(3, "0")}`],
    label,
    order,
    default_skip: o.skip ?? false,
    skip_reason: o.reason ?? null,
    section,
    part: null,
    chars: o.chars,
    preview: `${label} — ${"the ice held through the night, and by morning ".repeat(2)}`.slice(0, 160),
    words: o.words,
    prior_state: null,
    unchanged_blocks: null,
    total_blocks: null,
  };
}
