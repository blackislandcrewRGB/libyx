// Library fixtures: an empty shelf, and one with enough shapes to break layout.
import type { LibraryEntry } from "./types.ts";

/** Every field of a real row, at its quietest. Spread this and override the
 *  handful of fields a case is actually about — a fixture that restates all
 *  forty fields hides which three of them the case exists to exercise. */
const base: LibraryEntry = {
  epub_id: "fixture-000",
  title: "Untitled",
  author: null,
  language: "en",
  uploaded_at: "2026-08-01T09:14:00Z",
  status: "completed",
  recoverable: false,
  output_path: "/fixtures/out/untitled.epub",
  target_language: "Swedish",
  error: null,
  provider: "anthropic",
  model: "claude-sonnet-5",
  polished: false,
  polish_count: 0,
  polish_output_path: null,
  reusable_chapters: null,
  total_chapters: 24,
  recover_kind: null,
  continue_kind: null,
  has_glossary: true,
  glossary_terms: true,
  glossary_voice_style: true,
  untranslated_blocks: 0,
  updated_at: 1_788_000_000,
  translate_cost_usd: 1.42,
  translate_cost_eur: 1.31,
  glossary_cost_usd: 0.11,
  translate_model: "claude-sonnet-5",
  translate_model_label: "Claude Sonnet 5",
  polish_cost_usd: null,
  polish_cost_eur: null,
  polish_model: null,
  polish_model_label: null,
  glossary_only_cost_usd: null,
  glossary_only_model: null,
  rating: null,
  polish_rating: null,
};

export const emptyLibrary: LibraryEntry[] = [];

/** 140 characters exactly. Long titles are where the Library row's grid gives
 *  up: the title track takes all the slack, so this is the case that proves the
 *  four controls beside it keep their width. */
const LONG_TITLE =
  "A Complete and Unabridged Account of the Northern Expedition, Together With " +
  "Such Observations on Weather, Ice and Provision as May Be Useful";

export const twelveBooks: LibraryEntry[] = [
  { ...base, epub_id: "bk-01", title: "The Quiet Hours", author: "M. Alvarez",
    rating: "very_good", updated_at: 1_788_100_000 },

  // The long-title case. 140 chars, counted.
  { ...base, epub_id: "bk-02", title: LONG_TITLE, author: "H. Sørensen",
    total_chapters: 61, translate_cost_usd: 4.87, updated_at: 1_788_090_000 },

  // No cover: `get_book_cover` answers null for this id (see index.ts), which
  // is the common case — most books in a library have no cover of their own and
  // the generated jacket has to carry them.
  { ...base, epub_id: "bk-03-nocover", title: "Salt and Iron", author: "R. Whitfield",
    updated_at: 1_788_080_000 },

  // Non-Latin title. Exercises the serif stack's fallback and the row's
  // measurement, which cannot assume a Latin advance width.
  { ...base, epub_id: "bk-04", title: "夜の図書館と失われた手紙", author: "村上 千尋",
    language: "ja", target_language: "English", updated_at: 1_788_070_000 },

  { ...base, epub_id: "bk-05", title: "Причина и следствие", author: "А. Волков",
    language: "ru", target_language: "Swedish", rating: "good",
    updated_at: 1_788_060_000 },

  { ...base, epub_id: "bk-06", title: "The Weight of Small Things",
    author: "J. Okonkwo", status: "completed_with_gaps", untranslated_blocks: 37,
    updated_at: 1_788_050_000 },

  { ...base, epub_id: "bk-07", title: "Winter Term", author: "E. Lindqvist",
    status: "failed", error: "Provider returned 429 after 6 retries",
    translate_cost_usd: 0.08, updated_at: 1_788_040_000 },

  { ...base, epub_id: "bk-08", title: "The Cartographer's Apprentice",
    author: "D. Ferreira", status: "interrupted", recoverable: true,
    recover_kind: "translate", continue_kind: "translate",
    reusable_chapters: 18, total_chapters: 44, updated_at: 1_788_030_000 },

  { ...base, epub_id: "bk-09", title: "Nine Letters Home", author: "P. Nagy",
    polished: true, polish_count: 2, polish_cost_usd: 0.63,
    polish_model: "claude-opus-4-8", polish_model_label: "Claude Opus 4.8",
    polish_output_path: "/fixtures/out/nine-letters.polished.epub",
    polish_rating: "very_good", rating: "good", updated_at: 1_788_020_000 },

  // Glossary-only card: never translated, so the glossary spend has no other
  // home on disk and lands in `glossary_only_cost_usd`.
  { ...base, epub_id: "bk-10", title: "Fragments of a Coastline",
    author: "L. Marchetti", status: "glossary", output_path: null,
    translate_cost_usd: null, translate_cost_eur: null, glossary_cost_usd: null,
    translate_model: null, translate_model_label: null, total_chapters: null,
    glossary_only_cost_usd: 0.19, glossary_only_model: "gemini-3.6-flash",
    updated_at: 1_788_010_000 },

  { ...base, epub_id: "bk-11", title: "Draft: untitled manuscript",
    author: null, status: "draft", output_path: null, target_language: null,
    has_glossary: false, glossary_terms: false, glossary_voice_style: false,
    untranslated_blocks: null, total_chapters: null,
    translate_cost_usd: null, translate_cost_eur: null, glossary_cost_usd: null,
    translate_model: null, translate_model_label: null,
    updated_at: 1_788_005_000 },

  { ...base, epub_id: "bk-12", title: "The Orchard at Dusk", author: "S. Bhatt",
    status: "preview", output_path: null, total_chapters: 3,
    translate_cost_usd: 0.02, updated_at: 1_788_000_500 },
];

/** A 1x1 transparent PNG. Enough for the cover slot to have something real to
 *  lay out without shipping an image file into the repo. */
export const coverDataUrl =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

/** A shelf that mostly went wrong: nine of twelve failed, were interrupted or
 *  never got past the glossary, and only two finished. Paired with
 *  `failedHeavyStats`, which sees exactly those two — the point of the pair is
 *  the gap between what the Library shows and what Stats can count. */
export const mostlyFailedBooks: LibraryEntry[] = [
  { ...base, epub_id: "fb-01", title: "The Quiet Hours", author: "M. Alvarez",
    provider: "openai", model: "gpt-5.6", translate_model: "gpt-5.6",
    translate_model_label: "GPT-5.6", translate_cost_usd: 3.01, glossary_cost_usd: 0.4,
    updated_at: 1_788_100_000 },
  { ...base, epub_id: "fb-02", title: "Nine Letters Home", author: "P. Nagy",
    provider: "openrouter", model: "openrouter/free/model",
    translate_model: "openrouter/free/model", translate_model_label: "Free Model",
    translate_cost_usd: null, translate_cost_eur: null, glossary_cost_usd: null,
    updated_at: 1_788_090_000 },
  ...Array.from({ length: 7 }, (_, i): LibraryEntry => ({
    ...base, epub_id: `fb-1${i}`,
    title: ["Winter Term", "The Cartographer's Apprentice", "Causeway", "Salt and Iron",
      "A Minor Chord", "The Last Ferry", "Harbour Lights"][i]!,
    author: "E. Lindqvist", status: "failed",
    error: i % 2 ? "Provider returned 429 after 6 retries" : "Insufficient credits (402)",
    translate_cost_usd: 0.08 + i * 0.05, output_path: null,
    updated_at: 1_788_080_000 - i * 10_000 }),
  ),
  { ...base, epub_id: "fb-20", title: "Fragments of a Coastline", author: "L. Marchetti",
    status: "interrupted", recoverable: true, recover_kind: "translate",
    continue_kind: "translate", reusable_chapters: 5, total_chapters: 30,
    output_path: null, updated_at: 1_788_000_000 },
  { ...base, epub_id: "fb-21", title: "The Orchard at Dusk", author: "S. Bhatt",
    status: "interrupted", recoverable: true, recover_kind: "translate",
    continue_kind: "translate", reusable_chapters: 0, total_chapters: 12,
    output_path: null, updated_at: 1_787_990_000 },
  { ...base, epub_id: "fb-22", title: "Draft: untitled manuscript", author: null,
    status: "draft", output_path: null, target_language: null,
    has_glossary: false, glossary_terms: false, glossary_voice_style: false,
    untranslated_blocks: null, total_chapters: null,
    translate_cost_usd: null, translate_cost_eur: null, glossary_cost_usd: null,
    translate_model: null, translate_model_label: null, updated_at: 1_787_980_000 },
];

// ── The shapes twelve books cannot hold ──────────────────────────────────────
//
// `twelveBooks` is the reference "at twelve" shelf and stays as it is: every
// other scenario's Library reads it, and a book added there changes a shot
// taken for a different view. Everything below is additive.

/** The twelve, with the first book actually RUNNING.
 *
 *  The `running` scenario has always answered `list_active_runs` for `bk-01`
 *  while `bk-01`'s own status stayed `completed` — and `_libraryProgressLine`
 *  needs BOTH (`main.ts:30659`). So the shelf showed "Done · Rated: Very good"
 *  under a strip reading "50% done", and the progress bar, the elapsed/spent
 *  line and the "Show run" action had never rendered in the harness at all. */
export const runningShelf: LibraryEntry[] = twelveBooks.map((b, i) =>
  i === 0
    ? { ...b, status: "in_progress" as const, output_path: null,
        translate_cost_usd: null, translate_cost_eur: null,
        glossary_cost_usd: null, rating: null }
    : b);

/** One book, mid-run, as the active-runs poll reports it. `percent: null` is
 *  the batch case: the provider has accepted the book and reports no
 *  numerator, which is what drives the indeterminate bar. */
export const activeRun = (batch: boolean) => [{
  job_id: batch ? "job-bt-1" : "job-rt-1",
  epub_id: "bk-01",
  title: "The Quiet Hours",
  job_kind: "translate",
  batch,
  phase: batch ? "batch_polling" : "translate",
  phase_label: null,
  phase_label_key: batch ? "phase.batch_polling" : "phase.translating",
  current_chapter: batch ? null : 7,
  total_chapters: 24,
  percent: batch ? null : 29,
  cost_usd: batch ? 0 : 0.42,
  // Relative to now: the row renders an ELAPSED time, and a frozen epoch makes
  // a fresh run report that it has been going for eighteen months.
  started_at: Math.floor(Date.now() / 1000) - (batch ? 95 * 60 : 22 * 60),
  target_language: "Swedish",
  model: "claude-sonnet-5",
}];

/** 123 characters — the longest title in the reference library, measured. */
const REAL_LONGEST =
  "Grey Pill: How I Watched the Furthest Corners of the Internet Come to " +
  "Life, Sour the Public, and Seize a Country's Politics";

/** One word, no spaces, 44 characters. The clamp handles a long TITLE; this is
 *  the case where there is nothing to break on, which is a different question
 *  and the one that pushes a column wider than its track. */
const UNBREAKABLE = "Kraftwerkbetriebsingenieurausbildungsverordnung";

/** A shelf at the size the view has to survive rather than the size it was
 *  drawn at.
 *
 *  Three hundred, because the reference machine holds 115 after four months and
 *  adds about 28 a month. Proportions are taken from that library rather than
 *  invented: 85 % have a cover, the p90 title is 60 characters, and one book in
 *  four has never been run.
 */
export const threeHundredBooks: LibraryEntry[] = (() => {
  const statuses: Array<LibraryEntry["status"]> = [
    "completed", "completed", "completed", "completed", "completed", "completed",
    "completed", "completed", "completed_with_gaps", "failed", "cancelled",
    "interrupted", "draft", "preview", "glossary",
  ];
  const nouns = ["Harbour", "Winter", "Salt", "Orchard", "Quiet", "Cartographer",
    "Ferry", "Chord", "Lantern", "Causeway", "Meridian", "Archive", "Ledger",
    "Kestrel", "Almanac"];
  const tails = ["Lights", "Term", "and Iron", "at Dusk", "Hours", "Apprentice",
    "Crossing", "in Winter", "Street", "Road", "Passage", "of Small Things"];
  // Twelve authors over three hundred books: the reference library has 59 over
  // 115, with the top one holding 13, so a name is a real group rather than a
  // one-book heading.
  const authors = ["M. Alvarez", "H. Sørensen", "R. Whitfield", "村上 千尋",
    "А. Волков", "J. Okonkwo", "E. Lindqvist", "D. Ferreira", "P. Nagy",
    "L. Marchetti", "S. Bhatt", "T. Oyelaran"];
  const models: Array<[string, string]> = [
    ["mistral/mistral-large-latest", "Mistral Large"],
    ["deepseek/deepseek-v4-pro", "DeepSeek V4 Pro"],
    ["claude-sonnet-5", "Claude Sonnet 5"],
    ["gpt-5.6-terra", "GPT-5.6 Terra"],
    ["gemini/gemini-3.6-flash", "Gemini 3.6 Flash"],
  ];
  const langs = ["Swedish", "Swedish", "Swedish", "Swedish", "English",
    "Slovenian", "Russian"];

  return Array.from({ length: 300 }, (_, i): LibraryEntry => {
    const status = statuses[i % statuses.length]!;
    const ran = status !== "draft" && status !== "glossary";
    const [model, label] = models[i % models.length]!;
    // Every seventh book has no jacket: the fixture answers null for an id
    // carrying "nocover", so 15 % of the shelf carries the generated one — the
    // proportion measured on the reference library.
    const nocover = i % 7 === 3;
    const long = i % 5 === 2;
    const title = i === 17 ? REAL_LONGEST
      : i === 41 ? UNBREAKABLE
        : i === 63 ? "夜の図書館と失われた手紙"
          : i === 88 ? "Причина и следствие"
            : long
              ? `${nouns[i % nouns.length]} ${tails[i % tails.length]}: A Complete Account of the ${nouns[(i * 5) % nouns.length]} Expedition`
              : `${nouns[i % nouns.length]} ${tails[(i * 3) % tails.length]}`;
    const month = new Date(Date.UTC(2026, 8 - Math.floor(i / 13), 27 - (i % 13)));
    return {
      ...base,
      epub_id: `big-${String(i).padStart(3, "0")}${nocover ? "-nocover" : ""}`,
      title,
      author: i % 23 === 5 ? null : authors[i % authors.length]!,
      status,
      // Every thirteenth book is recoverable, and the one in three of those
      // that is `cancelled` is the only shape that renders the choice note.
      recoverable: i % 13 === 4 && (status === "interrupted" || status === "cancelled"
        || status === "failed" || status === "completed_with_gaps"),
      recover_kind: "translate",
      continue_kind: "translate",
      reusable_chapters: 18,
      output_path: ran ? `/fixtures/out/${i}.epub` : null,
      target_language: status === "draft" ? null : langs[i % langs.length]!,
      error: status === "failed"
        ? (i % 2 ? "Provider returned 429 after 6 retries" : "Insufficient credits (402)")
        : null,
      untranslated_blocks: status === "completed_with_gaps" ? 12 + (i % 40) : 0,
      polished: i % 9 === 0 && status === "completed",
      polish_count: i % 27 === 0 ? 2 : 1,
      polish_cost_usd: i % 9 === 0 && status === "completed" ? 0.41 + (i % 7) / 20 : null,
      polish_model: "claude-opus-4-8",
      polish_model_label: "Claude Opus 4.8",
      polish_output_path: i % 9 === 0 && status === "completed" ? `/fixtures/out/${i}.pol.epub` : null,
      translate_cost_usd: ran ? +(0.08 + (i % 47) / 6).toFixed(2) : null,
      translate_cost_eur: null,
      glossary_cost_usd: ran ? 0.11 : null,
      translate_model: ran ? model : null,
      translate_model_label: ran ? label : null,
      glossary_only_cost_usd: status === "glossary" ? 0.19 : null,
      glossary_only_model: status === "glossary" ? "gemini-3.6-flash" : null,
      // Three grades over the rated fifth, so the Bad badge — which no fixture
      // has ever rendered — is on the shelf.
      rating: i % 5 === 0 && status === "completed"
        ? (["good", "very_good", "bad"][(i / 5) % 3] ?? null) : null,
      uploaded_at: month.toISOString(),
      updated_at: Math.floor(month.getTime() / 1000),
    };
  });
})();

/** A book from before the USD switch: its translation is priced in euros and
 *  its polish in dollars, so `_libTotalSpend` refuses to invent a total. The
 *  per-pass figures still stand — that is the branch. */
export const legacyEurBook: LibraryEntry = {
  ...base,
  epub_id: "bk-eur",
  title: "The Wind Off the Sound",
  author: "K. Halvorsen",
  translate_cost_usd: null,
  translate_cost_eur: 1.18,
  glossary_cost_usd: null,
  polished: true,
  polish_count: 1,
  polish_cost_usd: 0.44,
  polish_model: "claude-opus-4-8",
  polish_model_label: "Claude Opus 4.8",
  polish_output_path: "/fixtures/out/wind.polished.epub",
  updated_at: 1_788_110_000,
};
