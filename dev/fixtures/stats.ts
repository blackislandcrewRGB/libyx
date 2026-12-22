// Stats fixture — one summary with every distribution non-empty, because an
// empty array renders as an absent section and proves nothing about layout.
import type { StatsSummary } from "./types.ts";

export const stats: StatsSummary = {
  books_translated: 11,
  total_cost_usd: 18.94,
  books_unpriced: 1,
  books_partly_unpriced: 2,
  avg_cost_usd: 1.72,
  cheapest_book: { title: "The Orchard at Dusk", cost_usd: 0.02 },
  priciest_book: {
    title: "A Complete and Unabridged Account of the Northern Expedition",
    cost_usd: 4.87,
  },
  total_cache_savings_usd: 3.11,
  cost_by_model: [
    { model: "claude-sonnet-5", books: 6, total_usd: 9.84, avg_usd: 1.64 },
    { model: "gemini-3.6-flash", books: 3, total_usd: 1.27, avg_usd: 0.42 },
    { model: "deepseek-chat", books: 2, total_usd: 0.71, avg_usd: 0.36 },
  ],
  polish_cost_by_model: [
    { model: "claude-opus-4-8", books: 2, total_usd: 1.26, avg_usd: 0.63 },
  ],
  estimate_error_by_model: [
    { model: "claude-sonnet-5", books: 6, median_pct: -4.2 },
    { model: "gemini-3.6-flash", books: 3, median_pct: 11.8 },
  ],
  polish_estimate_error_by_model: [
    { model: "claude-opus-4-8", books: 2, median_pct: 2.9 },
  ],
  model_labels: [
    { model: "claude-sonnet-5", label: "Claude Sonnet 5" },
    { model: "claude-opus-4-8", label: "Claude Opus 4.8" },
    { model: "gemini-3.6-flash", label: "Gemini 3.6 Flash" },
    { model: "deepseek-chat", label: "DeepSeek Chat" },
  ],
  batch_translate_cost_usd: 6.02,
  batch_books: 4,
  cost_by_month: [
    { month: "2026-06", cost_usd: 3.11, books: 2 },
    { month: "2026-07", cost_usd: 7.42, books: 4 },
    { month: "2026-08", cost_usd: 8.41, books: 5 },
  ],
  total_glossary_cost_usd: 1.38,
  total_chapters: 284,
  total_prompt_tokens: 8_412_990,
  total_completion_tokens: 6_880_140,
  total_translate_seconds: 41_820,
  time_by_mode: [
    { mode: "batch", books: 4, total_seconds: 28_400, avg_seconds: 7_100 },
    { mode: "realtime", books: 7, total_seconds: 13_420, avg_seconds: 1_917 },
  ],
  total_polish_seconds: 4_260,
  polish_time_by_mode: [
    { mode: "realtime", books: 2, total_seconds: 4_260, avg_seconds: 2_130 },
  ],
  books_polished: 2,
  by_language: [
    { key: "Swedish", count: 7 }, { key: "English", count: 3 }, { key: "German", count: 1 },
  ],
  by_model: [
    { key: "claude-sonnet-5", count: 6 }, { key: "gemini-3.6-flash", count: 3 },
    { key: "deepseek-chat", count: 2 },
  ],
  by_provider: [
    { key: "anthropic", count: 6 }, { key: "google", count: 3 }, { key: "deepseek", count: 2 },
  ],
  by_mode: [{ key: "batch", count: 4 }, { key: "realtime", count: 7 }],
  by_intensity: [{ key: "standard", count: 9 }, { key: "thorough", count: 2 }],
  by_month: [
    { key: "2026-06", count: 2 }, { key: "2026-07", count: 4 }, { key: "2026-08", count: 5 },
  ],
  translate_quality: [
    { model: "claude-sonnet-5", language: "Swedish", bad: 0, good: 2, very_good: 3, rated: 5, avg: 2.6 },
    { model: "gemini-3.6-flash", language: "Swedish", bad: 1, good: 1, very_good: 0, rated: 2, avg: 1.5 },
  ],
  polish_quality: [
    { model: "claude-opus-4-8", language: "Swedish", bad: 0, good: 0, very_good: 2, rated: 2, avg: 3.0 },
  ],
  books_rated: 7,
};

/** Nothing translated yet — the state a first run is actually in. */
export const emptyStats: StatsSummary = {
  ...stats,
  books_translated: 0,
  total_cost_usd: 0,
  books_unpriced: 0,
  books_partly_unpriced: 0,
  avg_cost_usd: 0,
  cheapest_book: null,
  priciest_book: null,
  total_cache_savings_usd: 0,
  cost_by_model: [], polish_cost_by_model: [],
  estimate_error_by_model: [], polish_estimate_error_by_model: [],
  model_labels: [], cost_by_month: [],
  total_glossary_cost_usd: 0, total_chapters: 0,
  total_prompt_tokens: 0, total_completion_tokens: 0,
  total_translate_seconds: 0, time_by_mode: [],
  total_polish_seconds: 0, polish_time_by_mode: [], books_polished: 0,
  batch_translate_cost_usd: 0, batch_books: 0,
  by_language: [], by_model: [], by_provider: [], by_mode: [],
  by_intensity: [], by_month: [],
  translate_quality: [], polish_quality: [], books_rated: 0,
};

// ── The states a read-only view is untested without ────────────────────────
//
// One populated fixture and one empty one prove nothing about the shapes in
// between and past them (docs/investigations/stats-redesign.md §0.3). Each
// summary below exists to break one thing.

/** One book, ever. Every distribution is a single row, the chart a single
 *  column, and the cheapest and priciest book are the same book. */
export const oneBookStats: StatsSummary = {
  ...emptyStats,
  books_translated: 1,
  total_cost_usd: 0.87,
  avg_cost_usd: 0.87,
  cheapest_book: { title: "The Quiet Hours", cost_usd: 0.87 },
  priciest_book: { title: "The Quiet Hours", cost_usd: 0.87 },
  cost_by_model: [{ model: "claude-sonnet-5", books: 1, total_usd: 0.87, avg_usd: 0.87 }],
  // One run: the row must read as the coin toss it is (dim).
  estimate_error_by_model: [{ model: "claude-sonnet-5", books: 1, median_pct: 7.4 }],
  model_labels: [{ model: "claude-sonnet-5", label: "Claude Sonnet 5" }],
  cost_by_month: [{ month: "2026-08", cost_usd: 0.87, books: 1 }],
  total_glossary_cost_usd: 0.09,
  total_chapters: 24,
  total_prompt_tokens: 612_400,
  total_completion_tokens: 498_100,
  total_translate_seconds: 1_917,
  time_by_mode: [{ mode: "realtime", books: 1, total_seconds: 1_917, avg_seconds: 1_917 }],
  by_language: [{ key: "Swedish", count: 1 }],
  by_model: [{ key: "claude-sonnet-5", count: 1 }],
  by_provider: [{ key: "anthropic", count: 1 }],
  by_mode: [{ key: "realtime", count: 1 }],
  by_month: [{ key: "2026-08", count: 1 }],
};

/** Thirty model ids, so every capped section has to offer "Show all (30)". */
const MANY_MODELS = Array.from({ length: 30 }, (_, i) =>
  i % 3 === 0 ? `claude-model-${i}` : i % 3 === 1 ? `gemini/gemini-model-${i}` : `openrouter/vendor/model-${i}`);

/** A hundred books and a five-figure bill. The digits are the test: the
 *  display figure, the value column, the tokens card past a billion, the
 *  month axis at fourteen columns. */
export const bigStats: StatsSummary = {
  ...stats,
  books_translated: 100,
  total_cost_usd: 12_345.67,
  books_unpriced: 3,
  books_partly_unpriced: 2,
  avg_cost_usd: 127.28,
  cheapest_book: { title: "A Pamphlet", cost_usd: 0.0034 },
  priciest_book: { title: "The Collected Correspondence, Volume IV", cost_usd: 1_234.56 },
  total_cache_savings_usd: 412.5,
  cost_by_model: MANY_MODELS.map((model, i) => ({
    model, books: 1 + (i % 7), total_usd: 40 + i * 13.7, avg_usd: (40 + i * 13.7) / (1 + (i % 7)),
  })),
  polish_cost_by_model: MANY_MODELS.slice(0, 12).map((model, i) => ({
    model, books: 1 + (i % 4), total_usd: 90 + i * 21.3, avg_usd: (90 + i * 21.3) / (1 + (i % 4)),
  })),
  estimate_error_by_model: MANY_MODELS.slice(0, 10).map((model, i) => ({
    model, books: 3 + i, median_pct: (i % 2 ? -1 : 1) * (2.5 + i * 11.3),
  })),
  polish_estimate_error_by_model: [],
  model_labels: MANY_MODELS.filter((_, i) => i % 3 === 0).map(model => ({
    model, label: `Claude Model ${model.split("-").pop()}`,
  })),
  batch_translate_cost_usd: 6_172.8,
  batch_books: 61,
  cost_by_month: Array.from({ length: 14 }, (_, i) => ({
    month: `${2025 + Math.floor((6 + i) / 12)}-${String(((6 + i) % 12) + 1).padStart(2, "0")}`,
    cost_usd: 300 + ((i * 397) % 1_100),
    books: 3 + (i % 9),
  })),
  total_glossary_cost_usd: 1_806.4,
  total_chapters: 4_812,
  total_prompt_tokens: 1_234_567_890,
  total_completion_tokens: 987_654_321,
  total_translate_seconds: 1_483_200,
  time_by_mode: [
    { mode: "batch", books: 61, total_seconds: 1_098_000, avg_seconds: 18_000 },
    { mode: "realtime", books: 39, total_seconds: 385_200, avg_seconds: 9_877 },
  ],
  total_polish_seconds: 402_300,
  polish_time_by_mode: [
    { mode: "batch", books: 20, total_seconds: 240_000, avg_seconds: 12_000 },
    { mode: "realtime", books: 13, total_seconds: 162_300, avg_seconds: 12_485 },
  ],
  books_polished: 33,
  by_language: [
    { key: "Swedish", count: 41 }, { key: "German", count: 17 }, { key: "French", count: 12 },
    { key: "Spanish", count: 9 }, { key: "Finnish", count: 7 }, { key: "Polish", count: 5 },
    { key: "Dutch", count: 4 }, { key: "Italian", count: 3 }, { key: "Portuguese (Brazil)", count: 1 },
    { key: "Mandarin (Traditional)", count: 1 },
  ],
  by_model: MANY_MODELS.map((key, i) => ({ key, count: 1 + (i % 7) })),
  by_provider: [
    { key: "anthropic", count: 40 }, { key: "google", count: 30 }, { key: "openrouter", count: 30 },
  ],
  by_mode: [{ key: "batch", count: 61 }, { key: "realtime", count: 39 }],
  by_intensity: [{ key: "standard", count: 20 }, { key: "thorough", count: 9 }, { key: "light", count: 4 }],
  by_month: Array.from({ length: 14 }, (_, i) => ({
    key: `${2025 + Math.floor((6 + i) / 12)}-${String(((6 + i) % 12) + 1).padStart(2, "0")}`,
    count: 3 + (i % 9),
  })),
  translate_quality: MANY_MODELS.slice(0, 12).map((model, i) => ({
    model, language: i % 2 ? "Swedish" : "German",
    bad: i % 3, good: 2 + (i % 4), very_good: 1 + (i % 5),
    rated: (i % 3) + 2 + (i % 4) + 1 + (i % 5),
    avg: 1 + ((i * 7) % 20) / 10,
  })),
  books_rated: 60,
};

/** 200 characters, counted. Longer than any title on the reference library
 *  (123) and than the Library fixture's own long title (140). */
const VERY_LONG_TITLE =
  "The Complete and Unabridged Journals of the Second Northern Expedition, " +
  "Comprising the Daily Record, the Meteorological Tables, the Inventory of " +
  "Provisions, and Certain Private Letters Never Before Printed";

/** Every label at its longest: a serif book title that must wrap, a model id
 *  nothing can name (no `model_labels` entry, so the prettifier and the
 *  "via OpenRouter" sub-line both fire), the widest language label, and a
 *  model → language quality label past its fixed column. */
export const longTitleStats: StatsSummary = {
  ...stats,
  priciest_book: { title: VERY_LONG_TITLE, cost_usd: 4.87 },
  cheapest_book: { title: "夜の図書館と失われた手紙 — 完全版・注釈付き・全三巻合本", cost_usd: 0.02 },
  cost_by_model: [
    ...stats.cost_by_model,
    { model: "openrouter/some-vendor/a-very-long-model-name-v2-instruct-32k-preview-2026",
      books: 1, total_usd: 0.58, avg_usd: 0.58 },
  ],
  estimate_error_by_model: [
    ...stats.estimate_error_by_model,
    { model: "openrouter/some-vendor/a-very-long-model-name-v2-instruct-32k-preview-2026",
      books: 1, median_pct: -38.2 },
  ],
  by_language: [
    ...stats.by_language,
    { key: "Mandarin (Traditional)", count: 1 }, { key: "Portuguese (Brazil)", count: 1 },
  ],
  by_model: [
    ...stats.by_model,
    { key: "openrouter/some-vendor/a-very-long-model-name-v2-instruct-32k-preview-2026", count: 1 },
  ],
  translate_quality: [
    ...stats.translate_quality,
    { model: "openrouter/some-vendor/a-very-long-model-name-v2-instruct-32k-preview-2026",
      language: "Mandarin (Traditional)", bad: 0, good: 1, very_good: 0, rated: 1, avg: 2.0 },
  ],
  books_rated: 8,
};

/** What Stats can see of a bad history — which is almost nothing. A failed
 *  or cancelled job writes no `production_summary.json`, so `compute_stats`
 *  never counts it (db.rs:2728); the shelf beside this summary has twelve
 *  books, and this sees two. What it CAN show of a bad run: caching that cost
 *  money, a model quoting far under the bill, and a book nothing could price. */
export const failedHeavyStats: StatsSummary = {
  ...emptyStats,
  books_translated: 2,
  total_cost_usd: 3.41,
  books_unpriced: 1,
  avg_cost_usd: 3.41,
  cheapest_book: { title: "The Quiet Hours", cost_usd: 3.41 },
  priciest_book: { title: "The Quiet Hours", cost_usd: 3.41 },
  total_cache_savings_usd: -0.68,
  cost_by_model: [{ model: "gpt-5.6", books: 1, total_usd: 3.41, avg_usd: 3.41 }],
  estimate_error_by_model: [{ model: "gpt-5.6", books: 4, median_pct: 140.3 }],
  model_labels: [{ model: "gpt-5.6", label: "GPT-5.6" }],
  cost_by_month: [{ month: "2026-08", cost_usd: 3.41, books: 2 }],
  total_glossary_cost_usd: 0.4,
  total_chapters: 31,
  total_prompt_tokens: 1_900_000,
  total_completion_tokens: 1_420_000,
  total_translate_seconds: 5_100,
  time_by_mode: [{ mode: "realtime", books: 2, total_seconds: 5_100, avg_seconds: 2_550 }],
  by_language: [{ key: "Swedish", count: 2 }],
  by_model: [{ key: "gpt-5.6", count: 1 }, { key: "openrouter/free/model", count: 1 }],
  by_provider: [{ key: "openai", count: 1 }, { key: "openrouter", count: 1 }],
  by_mode: [{ key: "realtime", count: 2 }],
  by_month: [{ key: "2026-08", count: 2 }],
};
