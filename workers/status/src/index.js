/**
 * libyx.app/status.json — one file, six providers, no user ever touches a
 * vendor's status page.
 *
 * WHY A WORKER AND NOT A SCHEDULED ACTION. Measured, not preferred:
 * `.github/workflows/cf-measure.yml` ran on `cron: "17 3 * * *"` and its last
 * two runs landed at 08:01 and 14:43 — 4h44m and 11h26m late. GitHub's
 * scheduled runners are best-effort. That is fine for a daily CSV and
 * disqualifying for a status feed, where an hours-old value is a lie told
 * confidently.
 *
 * WHY THE APP DOES NOT FETCH THE VENDORS DIRECTLY. Three reasons, and the
 * third is the one that decided it:
 *   1. a direct fetch leaks the user's IP to providers they may hold no key
 *      for, and the PATTERN of which pages they fetch reveals which keys they
 *      have;
 *   2. five vendor schemas parsed inside a signed binary cannot be hotfixed;
 *   3. three of the five need HTML scraping. A Tailwind-class matcher for a
 *      page we do not control does not belong in a shipped desktop app. Here
 *      it is a redeploy.
 *
 * THE ONE RULE. A provider is `unknown` unless an explicitly recognised
 * pattern says otherwise. Never carry the previous value forward as if
 * current; never synthesise `operational` from silence. A stale `operational`
 * is the worst thing this file can emit — it is the app telling someone their
 * provider is fine while it is down.
 *
 * Findings behind every matcher below: docs/PROVIDER_STATUS_INVESTIGATION.md
 */

const SCHEMA = 1;

/** Our four states. Everything a vendor says maps into one of these. */
const OPERATIONAL = "operational";
const DEGRADED = "degraded";
const OUTAGE = "outage";
const UNKNOWN = "unknown";

const TIMEOUT_MS = 8000;
const MAX_BYTES = 2 * 1024 * 1024;

/** Statuspage's vocabulary → ours. Anything unlisted is `unknown` on purpose:
 *  a word we have not seen must not be guessed into a colour. */
const STATUSPAGE_STATES = {
  operational: OPERATIONAL,
  degraded_performance: DEGRADED,
  under_maintenance: DEGRADED,
  partial_outage: OUTAGE,
  major_outage: OUTAGE,
};

async function getText(url) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      headers: { "user-agent": "Libyx-status-aggregator (+https://libyx.app)" },
      cf: { cacheTtl: 30, cacheEverything: true },
    });
    if (!res.ok) return null;
    const text = await res.text();
    return text.length > MAX_BYTES ? null : text;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function getJson(url) {
  const text = await getText(url);
  if (text === null) return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

/** The component whose `name` matches exactly.
 *
 *  Exact, because OpenAI's feed is FLAT — the "APIs / ChatGPT / Codex" grouping
 *  on the HTML page is absent from the JSON, every `group_id` is unset, and
 *  `Login` appears twice with nothing to tell the API one from the ChatGPT one.
 *  A substring match would be a coin flip on that pair. */
function componentState(components, name) {
  if (!Array.isArray(components)) return UNKNOWN;
  const hit = components.find((c) => c && c.name === name);
  if (!hit) return UNKNOWN;
  return STATUSPAGE_STATES[hit.status] ?? UNKNOWN;
}

// ── Anthropic ───────────────────────────────────────────────────────────────
//
// Full Statuspage v2. ONE component covers the API, so realtime and batch get
// the same answer and `combined` says so — the app must not imply it read them
// independently. That is the pairing we would most have wanted separately,
// since Anthropic is the provider whose batch reports no progress at all
// (D-566), and it is the one we cannot have.
/** The first open incident's name, from a Statuspage summary. */
function statuspageIncident(summary) {
  const open = (summary?.incidents ?? []).find((i) => i && i.name);
  return open ? String(open.name).slice(0, 140) : null;
}

async function anthropic() {
  const d = await getJson("https://status.claude.com/api/v2/summary.json");
  if (!d) return null;
  const s = componentState(d.components, "Claude API (api.anthropic.com)");
  return { realtime: s, batch: s, combined: true, incident: statuspageIncident(d) };
}

// ── OpenAI ──────────────────────────────────────────────────────────────────
//
// The good case: `Batch` and `Chat Completions` are separate components.
async function openai() {
  const d = await getJson("https://status.openai.com/api/v2/summary.json");
  if (!d) return null;
  return {
    realtime: componentState(d.components, "Chat Completions"),
    batch: componentState(d.components, "Batch"),
    incident: statuspageIncident(d),
  };
}

// ── Mistral ─────────────────────────────────────────────────────────────────
//
// No JSON at all: every /api/v2/* path returns the SPA shell with HTTP 200, so
// a "did it 200?" probe would report a full Statuspage API where there is none.
// The page is Nuxt SSR, so the names are in the HTML — `aria-label="Service
// Batch API"` — but the STATE is a Tailwind class on the dot beside it.
//
// This is the most fragile matcher here and it fails the right way: no
// recognised colour within the window → `unknown`, never a guess. A restyle
// turns the row grey, not green.
// Red is DEGRADED here, not OUTAGE, and that is a correction rather than a
// preference. Observed during a live incident 2026-09-04: the whole page uses
// exactly two dot colours — `bg-green-500` and `bg-red-400` — with no third
// state anywhere in 322 KB of markup. Mistral's own words for the red one are
// "N services experiencing issues".
//
// So mapping it to "down" claims something the source never said. It did, once:
// their free tier was disabled for high load while the paid API kept serving,
// and Libyx told a paying user their provider was down. A source with two
// states cannot distinguish degraded from dead, and between over- and
// under-stating it, the one that keeps a user from starting a run that would
// have worked is the worse error. The incident headline below carries the
// detail that the colour cannot.
const MISTRAL_COLOURS = [
  [/\bbg-green-\d/, OPERATIONAL],
  [/\bbg-(?:yellow|amber|orange)-\d/, DEGRADED],
  [/\bbg-red-\d/, DEGRADED],
];

function mistralComponent(html, name) {
  const anchor = `aria-label="Service ${name}"`;
  const at = html.indexOf(anchor);
  if (at < 0) return UNKNOWN;
  // The dot is the first element inside the row; 400 chars covers it with room
  // to spare and stops well short of the next component.
  const window_ = html.slice(at, at + 400);
  for (const [re, state] of MISTRAL_COLOURS) {
    if (re.test(window_)) return state;
  }
  return UNKNOWN;
}

/** The headline of an open incident, in the provider's own words.
 *
 *  Worth more than any of our four states, and this is why the field exists:
 *  "Free Tier Temporarily Disabled" answers the user's real question in five
 *  words, where a red dot mapped to "down" answered it wrongly. A colour says
 *  something is off; only the vendor's sentence says what. */
function mistralIncident(html) {
  const m = html.match(/aria-label="View details for incident:\s*([^"]{3,140})"/);
  return m ? m[1].trim() : null;
}

async function mistral() {
  const html = await getText("https://status.mistral.ai/");
  if (!html) return null;
  return {
    realtime: mistralComponent(html, "Chat Completions API"),
    batch: mistralComponent(html, "Batch API"),
    incident: mistralIncident(html),
  };
}

// ── OpenRouter ──────────────────────────────────────────────────────────────
//
// SSR'd too, but the state is a literal word in a <span> rather than a colour,
// which makes it the sturdiest of the three scrapes. No batch component, and
// correctly so: `supports_batch` in app/batch_providers.py excludes OpenRouter.
const OR_WORDS = {
  operational: OPERATIONAL,
  degraded: DEGRADED,
  "degraded performance": DEGRADED,
  "partial outage": OUTAGE,
  "major outage": OUTAGE,
  down: OUTAGE,
};

async function openrouter() {
  const html = await getText("https://status.openrouter.ai/");
  if (!html) return null;
  const at = html.indexOf("Chat (/api/v1/chat/completions)");
  if (at < 0) return { realtime: UNKNOWN, batch: null };
  const m = html.slice(at, at + 900).match(/>([a-z][a-z ]{3,24})<\/span>/i);
  const word = m ? m[1].trim().toLowerCase() : "";
  return { realtime: OR_WORDS[word] ?? UNKNOWN, batch: null };
}

// ── DeepSeek ────────────────────────────────────────────────────────────────
//
// No components at all — the page renders one global line plus a calendar, and
// the RSS carries incident titles rather than current state. So one reading
// for the whole provider, and only the phrase we have actually observed counts
// as healthy. Every other rendering is `unknown` rather than a guess: the
// degraded wording has never been seen here, and inventing it is how a matcher
// reports green for an outage.
async function deepseek() {
  const html = await getText("https://status.deepseek.com/");
  if (!html) return null;
  // BOTH phrases, not either. The healthy page carries a heading and a
  // subtitle that say the same thing, and requiring both is the difference
  // between "the page still looks like the one we calibrated on" and "one of
  // two sentences survived a partial rewrite". Erring toward `unknown` costs a
  // grey row; erring the other way reports green during an outage.
  const healthy = /Everything is running smoothly/i.test(html)
    && /All systems are operating as expected/i.test(html);
  return { realtime: healthy ? OPERATIONAL : UNKNOWN, batch: null };
}

// ── Google (keyed `gemini`, see PROVIDERS below) ──────────────────────────────────────────────────────────────────
//
// There is nothing to read, and this function exists to say so rather than to
// leave a hole. `aistudio.google.com/status` serves an empty Angular shell to
// anything that is not a browser (curl: 32 KB, zero occurrences of "All
// Systems Operational"). `status.cloud.google.com` has real JSON and covers
// VERTEX — searching its whole incident feed for `generativelanguage`,
// `ai studio` or `gemini developer` returns 0 each. Vertex is a different
// product on a different endpoint with different billing; using it as a proxy
// would produce a banner that is confidently wrong.
async function google() {
  return { realtime: UNKNOWN, batch: UNKNOWN, readable: false };
}

// `batch: false` means the provider has no batch path in Libyx at all
// (`supports_batch`, app/batch_providers.py) — not that we failed to read one.
// Declared here rather than inferred from the reader's return value, so a
// provider that is unreachable still renders no batch row instead of an
// `unknown` one for a mode it does not have.
const PROVIDERS = {
  anthropic: { fn: anthropic, source: "https://status.claude.com", batch: true },
  openai: { fn: openai, source: "https://status.openai.com", batch: true },
  mistral: { fn: mistral, source: "https://status.mistral.ai", batch: true },
  openrouter: { fn: openrouter, source: "https://status.openrouter.ai", batch: false },
  deepseek: { fn: deepseek, source: "https://status.deepseek.com", batch: false },
  // `gemini`, not `google`. These keys are matched against the ACCOUNT names in
  // the app's key store (`PROVIDERS` in src-tauri/src/keychain.rs), and that
  // namespace calls Google "gemini" — while the Python side calls the same
  // provider "google". keychain.rs's own comment says not to fix either side
  // into agreement. A `google` key here would simply never match a user, and
  // the row would silently never appear.
  gemini: { fn: google, source: "https://aistudio.google.com/status", batch: true },
};

/** Assemble the file. One provider failing may never fail the others. */
export async function build(nowIso) {
  const names = Object.keys(PROVIDERS);
  const settled = await Promise.all(
    names.map(async (name) => {
      try {
        return await PROVIDERS[name].fn();
      } catch {
        return null;
      }
    }),
  );
  const providers = {};
  names.forEach((name, i) => {
    const got = settled[i];
    providers[name] = {
      // Stamped per provider, not once for the file: one unreachable vendor
      // must not make the other five look stale, and the client ages each row
      // on its own.
      checked_at: nowIso,
      source: PROVIDERS[name].source,
      realtime: got?.realtime ?? UNKNOWN,
      batch: PROVIDERS[name].batch ? got?.batch ?? UNKNOWN : null,
      ...(got?.combined ? { combined: true } : {}),
      ...(got?.incident ? { incident: got.incident } : {}),
      ...(got?.readable === false ? { readable: false } : {}),
    };
  });
  return { schema: SCHEMA, generated_at: nowIso, providers };
}

/** The gate. `check_news_json.py` works because CI sits between an author and
 *  production; here the only author is this file, so the check has to run
 *  before the write and refuse it. A file that fails its own schema is not
 *  published — the previous one ages visibly instead, which the client shows
 *  as "last confirmed N ago". */
export function validate(doc) {
  const states = new Set([OPERATIONAL, DEGRADED, OUTAGE, UNKNOWN]);
  if (!doc || doc.schema !== SCHEMA) return "schema";
  if (typeof doc.generated_at !== "string") return "generated_at";
  const names = Object.keys(doc.providers ?? {});
  if (names.length !== Object.keys(PROVIDERS).length) return "provider count";
  for (const name of names) {
    const p = doc.providers[name];
    if (!p || typeof p.checked_at !== "string") return `${name}.checked_at`;
    if (!states.has(p.realtime)) return `${name}.realtime`;
    if (p.batch !== null && !states.has(p.batch)) return `${name}.batch`;
    if ("incident" in p && typeof p.incident !== "string") return `${name}.incident`;
  }
  return null;
}

const KV_KEY = "status.json";

/** How old the stored file may be before a READ rebuilds it.
 *
 *  This is the ONLY writer. It began as a fallback behind a five-minute cron
 *  and became the whole mechanism, because Cloudflare never delivered a single
 *  scheduled event to this Worker — not at five minutes, not at one, with the
 *  schedule confirmed registered throughout. The evidence is in
 *  `../wrangler.toml`, where the cron line used to be.
 *
 *  It suits the job better than the clock would have. A read happens about once
 *  per app launch, so the file is rebuilt when somebody actually wants an
 *  answer, rather than 288 times a day whether or not anyone is asking. The ten
 *  minutes is also its own rate limit: a second reader inside the window does
 *  nothing at all. */
const STALE_AFTER_SECONDS = 10 * 60;

function parseOrNull(text) {
  if (text === null) return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

function ageSeconds(doc) {
  const t = Date.parse(doc?.generated_at ?? "");
  return Number.isFinite(t) ? (Date.now() - t) / 1000 : Infinity;
}

async function refresh(env) {
  const doc = await build(new Date().toISOString().replace(/\.\d+Z$/, "Z"));
  const bad = validate(doc);
  if (bad) {
    console.error(`status.json failed its own check at ${bad} — not writing`);
    return { ok: false, reason: bad };
  }
  await env.LIBYX_STATUS.put(KV_KEY, JSON.stringify(doc));
  return { ok: true };
}

function json(body) {
  return new Response(body, {
    headers: {
      "content-type": "application/json",
      // Half the refresh interval. A client can never be handed something older
      // than one missed cycle without the age being visible in the file itself.
      "cache-control": "public, max-age=150",
    },
  });
}

export default {
  // Kept although nothing currently triggers it: the handler is correct, costs
  // nothing dormant, and is what a re-added cron would need. Its absence would
  // make re-adding one a silent no-op.
  async scheduled(_event, env, ctx) {
    ctx.waitUntil(refresh(env));
  },

  // A read serves what is stored, and rebuilds it when it has gone stale.
  //
  // NOT an on-demand refresh endpoint — an earlier draft had one of those, an
  // unauthenticated `/__refresh` that anyone could use to make six outbound
  // fetches, and it was removed. This is gated on the stored file's own age, so
  // a flood of readers produces exactly one rebuild per window and a fresh file
  // produces none at all.
  async fetch(_request, env, ctx) {
    const stored = parseOrNull(await env.LIBYX_STATUS.get(KV_KEY));

    if (stored === null) {
      // Nothing stored at all. Rebuild inline rather than serving an empty
      // object and hoping the next reader is luckier — this is the very first
      // read after a deploy, and it is the one a person is watching.
      await refresh(env);
      const fresh = await env.LIBYX_STATUS.get(KV_KEY);
      return json(fresh ?? JSON.stringify({ schema: SCHEMA, providers: {} }));
    }

    if (ageSeconds(stored) > STALE_AFTER_SECONDS) {
      // Serve what we have and rebuild behind the response. Stale-but-stamped
      // is honest — every provider row carries its own `checked_at`, and the
      // app renders the age — whereas making the reader wait is not.
      ctx.waitUntil(refresh(env));
    }
    return json(JSON.stringify(stored));
  },
};
