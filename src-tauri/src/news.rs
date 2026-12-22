//! In-app news feed for Libyx.
//!
//! A one-way, read-only channel: the app downloads `https://libyx.app/news.json`
//! once per launch and shows what is in it. Nothing about the user is ever sent
//! — the request is an unauthenticated GET of a static file. Every filter
//! (which providers the user has keys for, which app version is running) is
//! applied HERE, after the download, so the server never learns what was
//! filtered out. That is what keeps this outside the telemetry promise in
//! `PRIVACY.md`.
//!
//! Why a separate file from `updates/latest.json`: that one is the updater's
//! manifest, is regenerated from scratch by the release workflow, and a
//! malformed copy breaks auto-update for every user on that platform
//! (`.github/workflows/release.yml`). A typo in a news item must not be able to
//! do that. The worst a broken `news.json` can do is show no news.
//!
//! Publishing is `website/news.json` → commit → push → `deploy-website.yml`.
//! No app release needed, which is the whole point.
//!
//! Storage: `{user_data_dir}/news_cache.json`, written atomically (temp +
//! rename), same directory and pattern as `ui_flags.rs` / `keychain.rs`. The
//! cache is what the panel shows when the machine is offline.
//!
//! SECURITY: every string in a feed item is attacker-controlled in the sense
//! that it comes off the network. The webview runs with `withGlobalTauri` and
//! no CSP, so the frontend renders these with `textContent` only — never
//! `innerHTML`. `link` is validated to `https://` here as well, so an
//! unvalidated one cannot reach `openUrl`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::net_cache::{fetch_text, now_secs, read_cache, write_cache};

/// Where the feed lives. Static file on the same Cloudflare Pages site that
/// serves the updater manifest.
const NEWS_URL: &str = "https://libyx.app/news.json";

/// Highest `schema` this build understands. A feed declaring more is ignored
/// rather than half-parsed — a future schema may change what a field means.
const SUPPORTED_SCHEMA: u32 = 1;

/// Refuse anything larger. The real file is a few kB; this is a floor under
/// "the endpoint got replaced by something enormous", not a content limit.
const MAX_BYTES: usize = 256 * 1024;

/// Network budget. Short on purpose — this runs at launch and must never be
/// something the user waits on.
const TIMEOUT_SECS: u64 = 10;

/// One published item. Every optional field defaults, so an older app reading
/// a newer feed degrades to "shows the item" rather than to a parse failure.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NewsItem {
    /// Stable key. Never reused — it is what "already read" is measured against.
    pub id: String,
    /// ISO-8601 UTC, `YYYY-MM-DDTHH:MM:SSZ`. Sort order and unread cutoff.
    pub published_at: String,
    /// When to stop showing it. A resolved outage that stays up is worse than
    /// no notice at all, so this is how an item retires without anyone
    /// remembering to delete it.
    #[serde(default)]
    pub expires_at: Option<String>,
    /// "issue" | "notice" | "release". Styling only; an unknown value renders
    /// as "notice" rather than being dropped.
    #[serde(default = "default_severity")]
    pub severity: String,
    /// Provider accounts this concerns (`keychain::PROVIDERS` names). Empty =
    /// everyone. Matched against locally stored key statuses, never sent.
    #[serde(default)]
    pub providers: Vec<String>,
    /// Inclusive app-version bounds. `None` = unbounded on that side.
    #[serde(default)]
    pub min_app_version: Option<String>,
    #[serde(default)]
    pub max_app_version: Option<String>,
    /// Language → text. `"en"` is required and is the fallback.
    pub title: HashMap<String, String>,
    pub body: HashMap<String, String>,
    /// Optional `https://` link. Anything else is dropped on parse.
    #[serde(default)]
    pub link: Option<String>,
    /// Computed on the way out so the frontend can compare against the stored
    /// "last seen" preference without parsing dates itself.
    #[serde(default)]
    pub published_epoch: f64,
}

fn default_severity() -> String {
    "notice".to_string()
}

/// The file as published.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewsFeed {
    #[serde(default)]
    pub schema: u32,
    #[serde(default)]
    pub items: Vec<NewsItem>,
}

/// What the frontend gets back.
#[derive(Debug, Clone, Serialize)]
pub struct NewsResult {
    pub items: Vec<NewsItem>,
    /// True when the network failed and this came off disk. The panel says so.
    pub from_cache: bool,
    /// Epoch seconds of the cached copy, or of this fetch. 0 when neither.
    pub fetched_at: f64,
}

/// The cache's file name. The fetch, the atomic write and the read live in
/// `net_cache` — shared with `provider_status.rs`, which needs the identical
/// four behaviours and would otherwise have copied them.
const CACHE_FILE: &str = "news_cache.json";

// ── Date handling ──────────────────────────────────────────────────────────
//
// Deliberately no `chrono`. The only shape that ever appears in the feed is
// `YYYY-MM-DDTHH:MM:SSZ` (or a bare `YYYY-MM-DD`), and the validator in
// `scripts/check_news_json.py` refuses to publish anything else. Twenty lines
// of civil-date arithmetic is cheaper than a dependency, and it is testable.

/// Days from 1970-01-01 for a civil date (Howard Hinnant's `days_from_civil`).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Parse `YYYY-MM-DD[THH:MM:SS[Z]]` to epoch seconds. `None` on anything else.
pub fn iso_to_epoch(s: &str) -> Option<f64> {
    let s = s.trim();
    let bytes = s.as_bytes();
    if bytes.len() < 10 {
        return None;
    }
    let y: i64 = s.get(0..4)?.parse().ok()?;
    if bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    let m: i64 = s.get(5..7)?.parse().ok()?;
    let d: i64 = s.get(8..10)?.parse().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let (mut hh, mut mm, mut ss) = (0i64, 0i64, 0i64);
    if bytes.len() >= 19 {
        if bytes[10] != b'T' && bytes[10] != b' ' {
            return None;
        }
        hh = s.get(11..13)?.parse().ok()?;
        mm = s.get(14..16)?.parse().ok()?;
        ss = s.get(17..19)?.parse().ok()?;
        if hh > 23 || mm > 59 || ss > 60 {
            return None;
        }
    } else if bytes.len() != 10 {
        return None;
    }
    Some((days_from_civil(y, m, d) * 86_400 + hh * 3600 + mm * 60 + ss) as f64)
}

/// Compare dotted numeric versions ("0.3.8"). Missing components read as 0, so
/// "0.4" < "0.4.1". Non-numeric components make the comparison unavailable,
/// which callers treat as "no bound" rather than as "excluded".
fn version_parts(v: &str) -> Option<Vec<u64>> {
    // Tolerate a trailing pre-release/build suffix by cutting at the first
    // character that cannot be part of a dotted number.
    let core: String = v
        .trim()
        .trim_start_matches('v')
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    if core.is_empty() {
        return None;
    }
    core.split('.')
        .map(|p| if p.is_empty() { Some(0) } else { p.parse::<u64>().ok() })
        .collect()
}

fn version_cmp(a: &str, b: &str) -> Option<std::cmp::Ordering> {
    let (pa, pb) = (version_parts(a)?, version_parts(b)?);
    let n = pa.len().max(pb.len());
    for i in 0..n {
        let x = pa.get(i).copied().unwrap_or(0);
        let y = pb.get(i).copied().unwrap_or(0);
        if x != y {
            return Some(x.cmp(&y));
        }
    }
    Some(std::cmp::Ordering::Equal)
}

/// Decide whether one item should be shown.
///
/// `now` is epoch seconds, `app_version` the running build, `providers_set` the
/// provider accounts that currently have a key. All three are passed in rather
/// than read here so this is a pure function and the tests can drive it.
pub fn item_is_visible(
    item: &NewsItem,
    now: f64,
    app_version: &str,
    providers_set: &[String],
) -> bool {
    // Unparseable or missing id/date → not shown. A malformed item is a
    // publishing bug, and showing half of one is worse than showing none.
    if item.id.trim().is_empty() {
        return false;
    }
    let Some(published) = iso_to_epoch(&item.published_at) else {
        return false;
    };
    // Not yet published (allows scheduling an item ahead of time).
    if published > now {
        return false;
    }
    if let Some(exp) = item.expires_at.as_deref() {
        match iso_to_epoch(exp) {
            // A present-but-unparseable expiry is treated as EXPIRED, not as
            // "no expiry": the failure mode of a stuck outage notice is worse
            // than that of a missing one.
            None => return false,
            Some(e) if e <= now => return false,
            Some(_) => {}
        }
    }
    if item.title.get("en").map(|s| s.trim().is_empty()).unwrap_or(true) {
        return false;
    }
    if let Some(min) = item.min_app_version.as_deref() {
        if version_cmp(app_version, min) == Some(std::cmp::Ordering::Less) {
            return false;
        }
    }
    if let Some(max) = item.max_app_version.as_deref() {
        if version_cmp(app_version, max) == Some(std::cmp::Ordering::Greater) {
            return false;
        }
    }
    if !item.providers.is_empty()
        && !item.providers.iter().any(|p| providers_set.iter().any(|q| q == p))
    {
        return false;
    }
    true
}

/// Parse a raw feed body and return the items this app should show, newest
/// first. An unsupported schema yields nothing (see `SUPPORTED_SCHEMA`).
pub fn parse_and_filter(
    raw: &str,
    now: f64,
    app_version: &str,
    providers_set: &[String],
) -> Vec<NewsItem> {
    let feed: NewsFeed = match serde_json::from_str(raw) {
        Ok(f) => f,
        Err(_) => return Vec::new(),
    };
    if feed.schema == 0 || feed.schema > SUPPORTED_SCHEMA {
        return Vec::new();
    }
    let mut out: Vec<NewsItem> = feed
        .items
        .into_iter()
        .filter(|it| item_is_visible(it, now, app_version, providers_set))
        .map(|mut it| {
            it.published_epoch = iso_to_epoch(&it.published_at).unwrap_or(0.0);
            // Drop anything that is not a plain https URL before it can reach
            // `openUrl` in the frontend.
            if let Some(link) = it.link.take() {
                if link.starts_with("https://") {
                    it.link = Some(link);
                }
            }
            it
        })
        .collect();
    out.sort_by(|a, b| {
        b.published_epoch
            .partial_cmp(&a.published_epoch)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

/// Download the feed, cache it, and return what this app should show.
///
/// Never returns `Err` for an unreachable server: a failed fetch falls back to
/// the cached copy, and an absent cache to an empty list. News is not something
/// a launch should be able to fail on.
pub async fn fetch(app_version: &str, providers_set: &[String]) -> NewsResult {
    let fetched = fetch_text(NEWS_URL, app_version, TIMEOUT_SECS, MAX_BYTES).await;

    let now = now_secs();
    match fetched {
        Some(raw) => {
            // Only cache something that actually parses — otherwise a bad
            // deploy would evict a good cache.
            if serde_json::from_str::<NewsFeed>(&raw).is_ok() {
                write_cache(CACHE_FILE, &raw);
            }
            NewsResult {
                items: parse_and_filter(&raw, now, app_version, providers_set),
                from_cache: false,
                fetched_at: now,
            }
        }
        None => match read_cache(CACHE_FILE) {
            Some(c) => NewsResult {
                items: parse_and_filter(&c.raw, now, app_version, providers_set),
                from_cache: true,
                fetched_at: c.fetched_at,
            },
            None => NewsResult { items: Vec::new(), from_cache: true, fetched_at: 0.0 },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(id: &str, published: &str) -> NewsItem {
        NewsItem {
            id: id.to_string(),
            published_at: published.to_string(),
            expires_at: None,
            severity: "notice".to_string(),
            providers: Vec::new(),
            min_app_version: None,
            max_app_version: None,
            title: HashMap::from([("en".to_string(), "T".to_string())]),
            body: HashMap::from([("en".to_string(), "B".to_string())]),
            link: None,
            published_epoch: 0.0,
        }
    }

    const T2026_09_01: f64 = 1_788_220_800.0; // 2026-09-01T00:00:00Z

    #[test]
    fn iso_epoch_known_points() {
        assert_eq!(iso_to_epoch("1970-01-01T00:00:00Z"), Some(0.0));
        assert_eq!(iso_to_epoch("2000-01-01T00:00:00Z"), Some(946_684_800.0));
        assert_eq!(iso_to_epoch("2026-09-01T00:00:00Z"), Some(T2026_09_01));
        assert_eq!(iso_to_epoch("2026-09-01"), Some(T2026_09_01));
        assert_eq!(iso_to_epoch("2026-09-01T12:30:45Z"), Some(T2026_09_01 + 45_045.0));
    }

    #[test]
    fn iso_epoch_rejects_junk() {
        for bad in ["", "not a date", "2026-13-01", "2026-09-32", "2026/09/01", "20260901"] {
            assert_eq!(iso_to_epoch(bad), None, "should reject {bad:?}");
        }
    }

    #[test]
    fn version_ordering() {
        use std::cmp::Ordering::*;
        assert_eq!(version_cmp("0.3.8", "0.3.8"), Some(Equal));
        assert_eq!(version_cmp("0.3.8", "0.3.9"), Some(Less));
        assert_eq!(version_cmp("0.4", "0.3.99"), Some(Greater));
        assert_eq!(version_cmp("0.4", "0.4.0"), Some(Equal));
        assert_eq!(version_cmp("1.0.0-beta", "1.0.0"), Some(Equal));
    }

    #[test]
    fn expired_item_is_hidden() {
        let mut it = item("a", "2026-08-01T00:00:00Z");
        it.expires_at = Some("2026-08-15T00:00:00Z".to_string());
        assert!(!item_is_visible(&it, T2026_09_01, "0.3.8", &[]));
        it.expires_at = Some("2026-10-01T00:00:00Z".to_string());
        assert!(item_is_visible(&it, T2026_09_01, "0.3.8", &[]));
    }

    /// An expiry that cannot be parsed must read as expired, not as "forever".
    #[test]
    fn unparseable_expiry_hides_the_item() {
        let mut it = item("a", "2026-08-01T00:00:00Z");
        it.expires_at = Some("soon".to_string());
        assert!(!item_is_visible(&it, T2026_09_01, "0.3.8", &[]));
    }

    #[test]
    fn future_item_is_hidden_until_its_date() {
        let it = item("a", "2026-09-20T00:00:00Z");
        assert!(!item_is_visible(&it, T2026_09_01, "0.3.8", &[]));
    }

    #[test]
    fn version_bounds() {
        let mut it = item("a", "2026-08-01T00:00:00Z");
        it.min_app_version = Some("0.3.6".to_string());
        it.max_app_version = Some("0.3.8".to_string());
        assert!(item_is_visible(&it, T2026_09_01, "0.3.8", &[]));
        assert!(item_is_visible(&it, T2026_09_01, "0.3.6", &[]));
        assert!(!item_is_visible(&it, T2026_09_01, "0.3.5", &[]));
        assert!(!item_is_visible(&it, T2026_09_01, "0.3.9", &[]));
    }

    #[test]
    fn provider_scoping() {
        let mut it = item("a", "2026-08-01T00:00:00Z");
        it.providers = vec!["openai".to_string()];
        assert!(item_is_visible(&it, T2026_09_01, "0.3.8", &["openai".to_string()]));
        assert!(!item_is_visible(&it, T2026_09_01, "0.3.8", &["gemini".to_string()]));
        assert!(!item_is_visible(&it, T2026_09_01, "0.3.8", &[]));
        // Empty list means everyone, including a user with no keys at all.
        it.providers = Vec::new();
        assert!(item_is_visible(&it, T2026_09_01, "0.3.8", &[]));
    }

    #[test]
    fn missing_english_title_hides_the_item() {
        let mut it = item("a", "2026-08-01T00:00:00Z");
        it.title = HashMap::from([("sv".to_string(), "Rubrik".to_string())]);
        assert!(!item_is_visible(&it, T2026_09_01, "0.3.8", &[]));
    }

    #[test]
    fn unsupported_schema_yields_nothing() {
        let raw = r#"{"schema": 99, "items": [
            {"id":"a","published_at":"2026-08-01T00:00:00Z",
             "title":{"en":"T"},"body":{"en":"B"}}]}"#;
        assert!(parse_and_filter(raw, T2026_09_01, "0.3.8", &[]).is_empty());
    }

    #[test]
    fn garbage_body_yields_nothing_and_does_not_panic() {
        for raw in ["", "not json", "{}", "[]", r#"{"schema":1}"#] {
            assert!(parse_and_filter(raw, T2026_09_01, "0.3.8", &[]).is_empty());
        }
    }

    /// An older build reading a feed written for a newer one must not choke on
    /// fields it has never heard of.
    #[test]
    fn unknown_fields_are_ignored() {
        let raw = r#"{"schema":1,"generated_by":"x","items":[
            {"id":"a","published_at":"2026-08-01T00:00:00Z","title":{"en":"T"},
             "body":{"en":"B"},"future_field":{"nested":true}}]}"#;
        let out = parse_and_filter(raw, T2026_09_01, "0.3.8", &[]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].severity, "notice", "severity must default");
    }

    #[test]
    fn non_https_links_are_dropped() {
        let raw = r#"{"schema":1,"items":[
            {"id":"a","published_at":"2026-08-01T00:00:00Z","title":{"en":"T"},
             "body":{"en":"B"},"link":"javascript:alert(1)"},
            {"id":"b","published_at":"2026-08-02T00:00:00Z","title":{"en":"T"},
             "body":{"en":"B"},"link":"https://libyx.app/guide"}]}"#;
        let out = parse_and_filter(raw, T2026_09_01, "0.3.8", &[]);
        assert_eq!(out.len(), 2);
        // Newest first: "b" leads.
        assert_eq!(out[0].id, "b");
        assert_eq!(out[0].link.as_deref(), Some("https://libyx.app/guide"));
        assert_eq!(out[1].link, None, "javascript: URL must not survive parsing");
    }

    #[test]
    fn newest_first_and_epoch_is_filled_in() {
        let raw = r#"{"schema":1,"items":[
            {"id":"old","published_at":"2026-07-01T00:00:00Z","title":{"en":"T"},"body":{"en":"B"}},
            {"id":"new","published_at":"2026-08-20T00:00:00Z","title":{"en":"T"},"body":{"en":"B"}}]}"#;
        let out = parse_and_filter(raw, T2026_09_01, "0.3.8", &[]);
        assert_eq!(out.iter().map(|i| i.id.as_str()).collect::<Vec<_>>(), ["new", "old"]);
        assert_eq!(out[0].published_epoch, iso_to_epoch("2026-08-20T00:00:00Z").unwrap());
    }
}
