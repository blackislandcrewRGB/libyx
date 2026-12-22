//! One-shot download of a small public file, and the disk copy that stands in
//! for it offline.
//!
//! Carved out of `news.rs` when `provider_status.rs` arrived needing the same
//! four things: a bounded GET, an atomic cache write, a cache read, and the
//! rule that neither of them may ever fail the caller. Copying fifty lines
//! would have been the cheaper edit and the wrong one — the parts worth
//! sharing are exactly the parts whose behaviour is a promise:
//!
//! * the `Libyx/{version}` User-Agent, which is the only thing about the user
//!   that any of these requests carries, and which `PRIVACY.md` names;
//! * the size cap, so an endpoint replaced by something enormous is refused
//!   rather than parsed;
//! * temp-file + rename, so a half-written cache cannot exist;
//! * never `Err`. A launch may not fail on a file that only makes the UI
//!   nicer.
//!
//! What is NOT here, deliberately: parsing, filtering, and schema versioning.
//! Those differ per feed and each caller owns its own — a shared `parse` would
//! be the seam where one feed's rules leaked into the other's.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// A cached copy of whatever was last downloaded, and when.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheFile {
    pub fetched_at: f64,
    pub raw: String,
}

pub fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// `{user_data_dir}/Libyx/{file_name}` — the same directory `ui_flags.rs` and
/// `keychain.rs` use.
pub fn cache_path(file_name: &str) -> PathBuf {
    directories::BaseDirs::new()
        .map(|b| b.data_local_dir().join("Libyx").join(file_name))
        .unwrap_or_else(|| PathBuf::from(file_name))
}

pub fn read_cache(file_name: &str) -> Option<CacheFile> {
    let text = std::fs::read_to_string(cache_path(file_name)).ok()?;
    serde_json::from_str::<CacheFile>(&text).ok()
}

/// Write atomically. Silent on every failure: a cache that cannot be written is
/// a slower next launch, not an error the user should meet.
pub fn write_cache(file_name: &str, raw: &str) {
    let path = cache_path(file_name);
    if let Some(parent) = path.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    let payload = CacheFile { fetched_at: now_secs(), raw: raw.to_string() };
    let Ok(json) = serde_json::to_string(&payload) else { return };
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, &json).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

/// GET a small public file. `None` for every failure — unreachable, non-200,
/// oversized, or not UTF-8 — because the caller's answer to all four is the
/// same: fall back to the cache.
pub async fn fetch_text(
    url: &str,
    app_version: &str,
    timeout_secs: u64,
    max_bytes: usize,
) -> Option<String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(timeout_secs))
        .user_agent(format!("Libyx/{app_version}"))
        .build()
        .ok()?;
    let resp = client.get(url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let bytes = resp.bytes().await.ok()?;
    if bytes.len() > max_bytes {
        return None;
    }
    String::from_utf8(bytes.to_vec()).ok()
}
