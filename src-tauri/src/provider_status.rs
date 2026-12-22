//! What each provider says about itself, for the providers this user has keys
//! for.
//!
//! One file, `https://libyx.app/status.json`, written every five minutes by a
//! Cloudflare Worker (`workers/status/`). The app never contacts a vendor's
//! status page: a direct fetch would leak the user's IP to providers they may
//! hold no key for, and the pattern of which pages they fetch would reveal
//! which keys they have. Same shape and same reason as `news.rs`, whose
//! module docstring carries the longer argument.
//!
//! Filtering happens HERE, after the whole file is downloaded, so the server
//! never learns which providers were kept. That is what keeps this outside the
//! telemetry promise in `PRIVACY.md`.
//!
//! WHAT THIS IS FOR, and what it is not. It answers "is it just me?" — nothing
//! more. `docs/PROVIDER_STATUS_INVESTIGATION.md` §0g measured the limit: the
//! OpenAI batch failure that has blocked a measurement here since 2026-09-01
//! never appeared on status.openai.com, and the most recent batch mention in
//! that page's 81-item history is five weeks older than the failure. A human
//! writing a `news.json` entry remains the higher-value channel, and this does
//! not replace it.
//!
//! `unknown` is a first-class answer and appears more often than the others.
//! Google publishes nothing a machine can read at all (§0c), so its row is
//! permanently unknown, and every scraped provider degrades to unknown the day
//! a vendor restyles a page. That is by design: the Worker never carries a
//! previous value forward as if current, and never turns silence into
//! `operational`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::net_cache::{fetch_text, now_secs, read_cache, write_cache};

const STATUS_URL: &str = "https://libyx.app/status.json";
const CACHE_FILE: &str = "status_cache.json";

/// Highest `schema` this build understands. A newer one is ignored rather than
/// half-read — same rule as the news feed, for the same reason: a future
/// schema may change what a field means, and a wrong status is worse than none.
const SUPPORTED_SCHEMA: u32 = 1;

const MAX_BYTES: usize = 64 * 1024;
const TIMEOUT_SECS: u64 = 10;

/// One provider's two readings.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProviderStatus {
    /// ISO-8601 UTC of the attempt that produced these values — the attempt,
    /// not the last success, so the client can age each row on its own and one
    /// unreachable vendor does not make the other five look stale.
    pub checked_at: String,
    /// The vendor's own page, for the link out. Always present, including for
    /// Google, where it is the only thing we have.
    pub source: String,
    /// `operational` | `degraded` | `outage` | `unknown`.
    pub realtime: String,
    /// Same, or `None` when the provider has no batch path in Libyx at all
    /// (OpenRouter, DeepSeek) — which is not the same as "we could not read
    /// it", and must not render as a row.
    #[serde(default)]
    pub batch: Option<String>,
    /// True when one vendor component covers both modes, so the two readings
    /// above are one reading shown twice. Anthropic only. The UI has to say so
    /// rather than imply it read them independently.
    #[serde(default)]
    pub combined: bool,
    /// False when the vendor publishes nothing machine-readable. Google only.
    #[serde(default = "default_true")]
    pub readable: bool,
    /// The headline of an open incident, in the vendor's own words, when they
    /// publish one.
    ///
    /// Worth more than any of the four states above, and the reason it exists:
    /// Mistral's page marks a component red and the actual incident was "Free
    /// Tier Temporarily Disabled" — their paid API was serving fine. A colour
    /// says something is off; only the sentence says what, and only the
    /// sentence lets a paying user see the notice does not concern them.
    #[serde(default)]
    pub incident: Option<String>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
struct StatusFeed {
    #[serde(default)]
    schema: u32,
    #[serde(default)]
    generated_at: String,
    #[serde(default)]
    providers: HashMap<String, ProviderStatus>,
}

/// What the panel renders.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct StatusResult {
    /// Only the providers this user holds a key for, sorted by name so the
    /// list does not reshuffle between launches.
    pub providers: Vec<(String, ProviderStatus)>,
    /// When the Worker assembled the file — distinct from `fetched_at`, which
    /// is when this machine last managed to download it. Both matter: a fresh
    /// download of a stale file is still stale.
    pub generated_at: String,
    /// True when the network failed and this came off disk.
    pub from_cache: bool,
    /// Epoch seconds of this fetch, or of the cached copy. 0 when neither.
    pub fetched_at: f64,
}

impl StatusResult {
    fn empty() -> Self {
        StatusResult {
            providers: Vec::new(),
            generated_at: String::new(),
            from_cache: true,
            fetched_at: 0.0,
        }
    }
}

/// The four words the UI knows. Anything else the file might carry is coerced
/// to `unknown` rather than passed through — the frontend picks an i18n key off
/// this string, and an unrecognised one would render as the key itself.
fn sane_state(s: &str) -> String {
    match s {
        "operational" | "degraded" | "outage" => s.to_string(),
        _ => "unknown".to_string(),
    }
}

pub fn parse_and_filter(raw: &str, keyed_providers: &[String]) -> Option<(Vec<(String, ProviderStatus)>, String)> {
    let feed: StatusFeed = serde_json::from_str(raw).ok()?;
    if feed.schema == 0 || feed.schema > SUPPORTED_SCHEMA {
        return None;
    }
    let mut out: Vec<(String, ProviderStatus)> = feed
        .providers
        .into_iter()
        .filter(|(name, _)| keyed_providers.iter().any(|k| k == name))
        .map(|(name, mut p)| {
            p.realtime = sane_state(&p.realtime);
            p.batch = p.batch.as_deref().map(sane_state);
            // The link is rendered and opened, so it gets the same treatment
            // `news.rs` gives its own: not https, not shown.
            if !p.source.starts_with("https://") {
                p.source = String::new();
            }
            (name, p)
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Some((out, feed.generated_at))
}

/// Download, cache, filter. Never `Err`: an unreachable server falls back to
/// the cached copy and an absent cache to an empty list, because a launch may
/// not fail on this.
pub async fn fetch(app_version: &str, keyed_providers: &[String]) -> StatusResult {
    let fetched = fetch_text(STATUS_URL, app_version, TIMEOUT_SECS, MAX_BYTES).await;
    let now = now_secs();

    if let Some(raw) = fetched {
        if let Some((providers, generated_at)) = parse_and_filter(&raw, keyed_providers) {
            // Only cache something that parsed, so a bad deploy cannot evict a
            // good cache.
            write_cache(CACHE_FILE, &raw);
            return StatusResult { providers, generated_at, from_cache: false, fetched_at: now };
        }
    }
    match read_cache(CACHE_FILE) {
        Some(c) => match parse_and_filter(&c.raw, keyed_providers) {
            Some((providers, generated_at)) => StatusResult {
                providers,
                generated_at,
                from_cache: true,
                fetched_at: c.fetched_at,
            },
            None => StatusResult::empty(),
        },
        None => StatusResult::empty(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FEED: &str = r#"{
      "schema": 1,
      "generated_at": "2026-09-04T13:00:00Z",
      "providers": {
        "openai":    {"checked_at":"2026-09-04T13:00:00Z","source":"https://status.openai.com","realtime":"operational","batch":"outage"},
        "anthropic": {"checked_at":"2026-09-04T13:00:00Z","source":"https://status.claude.com","realtime":"degraded","batch":"degraded","combined":true},
        "openrouter":{"checked_at":"2026-09-04T13:00:00Z","source":"https://status.openrouter.ai","realtime":"operational","batch":null},
        "google":    {"checked_at":"2026-09-04T13:00:00Z","source":"https://aistudio.google.com/status","realtime":"unknown","batch":"unknown","readable":false}
      }
    }"#;

    fn keys(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn only_providers_the_user_has_keys_for_come_back() {
        let (got, _) = parse_and_filter(FEED, &keys(&["openai", "google"])).unwrap();
        let names: Vec<&str> = got.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, vec!["google", "openai"], "and sorted, so the list is stable");
    }

    #[test]
    fn a_user_with_no_keys_gets_an_empty_list_not_the_whole_file() {
        let (got, _) = parse_and_filter(FEED, &[]).unwrap();
        assert!(got.is_empty());
    }

    #[test]
    fn batch_and_realtime_are_read_separately_where_the_vendor_separates_them() {
        let (got, _) = parse_and_filter(FEED, &keys(&["openai"])).unwrap();
        let p = &got[0].1;
        assert_eq!(p.realtime, "operational");
        assert_eq!(p.batch.as_deref(), Some("outage"));
        assert!(!p.combined);
    }

    #[test]
    fn one_component_covering_both_modes_is_flagged() {
        // Anthropic. The UI must not imply it read the two independently.
        let (got, _) = parse_and_filter(FEED, &keys(&["anthropic"])).unwrap();
        assert!(got[0].1.combined);
    }

    #[test]
    fn a_provider_with_no_batch_path_has_no_batch_row() {
        // Not "unknown" — OpenRouter has no batch path in Libyx at all, and a
        // row saying we could not read one would be inventing a mode.
        let (got, _) = parse_and_filter(FEED, &keys(&["openrouter"])).unwrap();
        assert_eq!(got[0].1.batch, None);
    }

    #[test]
    fn google_is_marked_unreadable_rather_than_green() {
        let (got, _) = parse_and_filter(FEED, &keys(&["google"])).unwrap();
        assert!(!got[0].1.readable);
        assert_eq!(got[0].1.realtime, "unknown");
    }

    #[test]
    fn a_vendors_own_incident_headline_survives() {
        // Mistral, 2026-09-04: the component was red and the incident was
        // "Free Tier Temporarily Disabled" — their paid API served fine. The
        // colour alone said "down", which was a claim they never made.
        let feed = FEED.replace(
            r#""realtime":"degraded","batch":"degraded","combined":true"#,
            r#""realtime":"degraded","batch":"degraded","combined":true,"incident":"Free Tier Temporarily Disabled""#,
        );
        let (got, _) = parse_and_filter(&feed, &keys(&["anthropic"])).unwrap();
        assert_eq!(got[0].1.incident.as_deref(), Some("Free Tier Temporarily Disabled"));
    }

    #[test]
    fn a_feed_without_incidents_still_parses() {
        // Every provider is silent most of the time; the field is optional and
        // an older feed has none at all.
        let (got, _) = parse_and_filter(FEED, &keys(&["openai"])).unwrap();
        assert_eq!(got[0].1.incident, None);
    }

    #[test]
    fn a_state_we_do_not_recognise_becomes_unknown() {
        // The frontend picks an i18n key off this string; an unrecognised one
        // would render as the key itself in front of the user.
        let feed = FEED.replace(r#""realtime":"operational""#, r#""realtime":"catastrophe""#);
        let (got, _) = parse_and_filter(&feed, &keys(&["openai"])).unwrap();
        assert_eq!(got[0].1.realtime, "unknown");
    }

    #[test]
    fn a_newer_schema_is_refused_whole() {
        let feed = FEED.replace(r#""schema": 1"#, r#""schema": 2"#);
        assert!(parse_and_filter(&feed, &keys(&["openai"])).is_none());
    }

    #[test]
    fn a_missing_schema_is_refused_too() {
        let feed = FEED.replace(r#""schema": 1,"#, "");
        assert!(parse_and_filter(&feed, &keys(&["openai"])).is_none());
    }

    #[test]
    fn junk_is_refused_rather_than_half_read() {
        assert!(parse_and_filter("not json", &keys(&["openai"])).is_none());
        assert!(parse_and_filter("{}", &keys(&["openai"])).is_none());
    }

    #[test]
    fn a_non_https_source_is_dropped_before_it_can_be_opened() {
        let feed = FEED.replace("https://status.openai.com", "javascript:alert(1)");
        let (got, _) = parse_and_filter(&feed, &keys(&["openai"])).unwrap();
        assert_eq!(got[0].1.source, "");
    }

    #[test]
    fn an_unknown_provider_in_the_file_is_ignored_not_shown() {
        // A Worker that starts publishing a provider this build has never
        // heard of must not put an unlabelled row on screen.
        let feed = FEED.replace(
            r#""providers": {"#,
            r#""providers": {"someNewVendor":{"checked_at":"x","source":"https://x","realtime":"operational"},"#,
        );
        let (got, _) = parse_and_filter(&feed, &keys(&["openai", "someNewVendor"])).unwrap();
        // It IS returned when the user has a key by that name — the filter is
        // the key list, not an allow-list — but with no key it never appears.
        let (none, _) = parse_and_filter(&feed, &keys(&["openai"])).unwrap();
        assert_eq!(none.len(), 1);
        assert_eq!(got.len(), 2);
    }
}
