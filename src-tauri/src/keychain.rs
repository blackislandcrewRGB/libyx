//! API key storage for Libyx provider keys.
//!
//! Keys are stored in `{user_data_dir}/api_keys.json` with mode 0600 on Unix.
//! This avoids macOS Keychain ACL prompts entirely — no entitlements, no
//! CDHash invalidation on rebuilds, no "Allow Always" dance.
//!
//! Accounts: "anthropic", "openai", "gemini", "mistral", "openrouter", "custom".
//! Windows: same file, %LOCALAPPDATA%\Libyx\. NTFS inherits the per-user ACL
//! on %LOCALAPPDATA% (Users\<name>\AppData\Local) so the file is restricted
//! to the user account by default — no explicit chmod needed.
//!
//! The custom endpoint stores three flat sibling values in the same map — the
//! key under "custom" (a secret, and optional: local servers need none) plus
//! "custom_base_url" and "custom_mode", which are configuration rather than
//! secrets. Flat keys were chosen over nesting because `read_all` filters the
//! map down to string values, so a nested object under a provider key would be
//! silently dropped rather than rejected.

use std::collections::HashMap;
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::PathBuf;

use serde_json::Value;
use tauri_plugin_shell::process::Command;

pub const SERVICE: &str = "libyx";

/// Mapping of account name → LiteLLM environment variable name.
///
/// The **env var** column is the part that must match `app/api_key_storage.py`
/// (`PROVIDERS[*].env_var`) and `sidecar.rs`. The **account** column is this
/// file's own namespace and deliberately does not match it: Google's account is
/// `"gemini"` here (D-011, and it is what the JSON keys in api_keys.json are
/// named) while the Python side calls that provider `"google"` — which is also
/// what `batch_providers.get_api_key` and `models._provider_of_model` answer.
/// The frontend bridges the two with `normalizeProvider` (src/main.ts), and
/// main.ts's own comment there explains the split. Do not "fix" either side into
/// agreement without changing all three.
const PROVIDERS: &[(&str, &str)] = &[
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("openai", "OPENAI_API_KEY"),
    ("gemini", "GEMINI_API_KEY"),
    ("mistral", "MISTRAL_API_KEY"),
    // DeepSeek is one of the providers whose account name and Python provider
    // name DO agree ("deepseek" both sides), unlike gemini/google above.
    ("deepseek", "DEEPSEEK_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"),
    // The custom endpoint's key rides the same storage, status and restart
    // machinery as every other provider. LIBYX_* rather than OPENAI_* is
    // deliberate and load-bearing: litellm honours OPENAI_API_KEY and
    // OPENAI_BASE_URL as fallbacks for its openai route, so naming these after
    // OpenAI would let a custom endpoint capture real OpenAI traffic — and
    // would send the user's real OpenAI key to a third-party host.
    ("custom", "LIBYX_CUSTOM_API_KEY"),
];

/// Non-secret custom-endpoint configuration: `json key → env var`.
///
/// Stored beside the keys because it is the same per-user, per-machine,
/// never-synced file and needs the same "restart the sidecar so it takes
/// effect" handling. Injected the same way, so the sidecar reads its endpoint
/// config exactly like it reads a key.
const CUSTOM_CONFIG: &[(&str, &str)] = &[
    ("custom_base_url", "LIBYX_CUSTOM_BASE_URL"),
    ("custom_mode", "LIBYX_CUSTOM_MODE"),
    // The user's overrides of the mode (D-690); absent = the mode's default.
    ("custom_timeout_s", "LIBYX_CUSTOM_TIMEOUT_S"),
    ("custom_parallel", "LIBYX_CUSTOM_PARALLEL"),
    // D-691: the rest of the transport overrides; absent = automatic.
    ("custom_max_blocks", "LIBYX_CUSTOM_MAX_BLOCKS"),
    ("custom_retries", "LIBYX_CUSTOM_RETRIES"),
    ("custom_min_wait_s", "LIBYX_CUSTOM_MIN_WAIT_S"),
    // D-693: "on" or absent.
    ("custom_stream", "LIBYX_CUSTOM_STREAM"),
    // D-697: the longest reply in tokens, and the thinking level.
    ("custom_max_tokens", "LIBYX_CUSTOM_MAX_TOKENS"),
    ("custom_reasoning", "LIBYX_CUSTOM_REASONING"),
];

fn account_for(provider: &str) -> Result<&'static str, String> {
    PROVIDERS
        .iter()
        .find_map(|(acct, _)| if *acct == provider { Some(*acct) } else { None })
        .ok_or_else(|| format!("Unknown provider: {provider:?}"))
}

// Test-only redirection of `keys_path`, one store per thread.
//
// Without this the only test in this file had to be `#[ignore]`d, because it
// read, overwrote and then restored the developer's own `api_keys.json` — six
// real provider keys — and a panic between the overwrite and the restore would
// have destroyed them. Thread-local rather than a global so the storage tests
// still run in parallel with everything else, like any other test.
#[cfg(test)]
thread_local! {
    static KEYS_PATH_OVERRIDE: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// Path to `{user_data_dir}/api_keys.json`.
fn keys_path() -> PathBuf {
    #[cfg(test)]
    if let Some(p) = KEYS_PATH_OVERRIDE.with(|c| c.borrow().clone()) {
        return p;
    }
    directories::BaseDirs::new()
        .map(|b| b.data_local_dir().join("Libyx").join("api_keys.json"))
        .unwrap_or_else(|| PathBuf::from("api_keys.json"))
}

// ── The read/write trust rule ──────────────────────────────────────────────
//
// A parse failure is NEVER an empty map (D-586). "The file is not there" and
// "the file is there and I cannot read it" are different answers about the
// user's own data, and the second one still has six API keys in it. Collapsing
// them was a silent-destruction bug: `read_all` swallowed both errors, Settings
// painted every provider "Key not set", and the obvious remedy — paste one key
// back and press Save — did read (empty) + insert one + write, deleting the
// other five permanently. Measured on a truncated store: 6 keys in, `["openai"]`
// out, one click.
//
// So reads that can only mislead are separated from writes that can destroy.
// Every mutation goes through `update_store`, which refuses to write when the
// read did not succeed, and carries values it does not understand across
// untouched rather than dropping them.

/// Why the store could not be read. Absent file is not an error — it is the
/// first-run state, and the only state in which writing a fresh map is safe.
fn read_store() -> Result<serde_json::Map<String, Value>, String> {
    let path = keys_path();
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(serde_json::Map::new())
        }
        // The path, never the contents: this string reaches the UI and a log.
        Err(e) => return Err(format!("{} could not be read ({e}).", path.display())),
    };
    // A zero-byte file lands here too, via serde's "EOF while parsing". That is
    // deliberate: `write_all` is tmp+rename and never produces one, so an empty
    // store is evidence of a truncation, not of a user with no keys.
    match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(map)) => Ok(map),
        Ok(_) => Err(format!(
            "{} is valid JSON but not an object, so it is not a key store.",
            path.display()
        )),
        Err(e) => Err(format!(
            "{} could not be parsed ({e}). Your keys are still in the file — \
             Libyx will not overwrite it.",
            path.display()
        )),
    }
}

/// String-valued entries only — what every consumer in this file wants.
///
/// Lossy by design (the module doc explains why the store is flat), and lossy
/// again on failure: an unreadable store reads as empty here. That is safe for
/// the callers that only *read*, and it is why no caller that *writes* may use
/// this function. Writers use `update_store`.
fn read_all() -> HashMap<String, String> {
    match read_store() {
        Ok(map) => string_values(map),
        Err(detail) => {
            // The finding this fixes noted the absence of exactly this line.
            eprintln!("[keychain] {detail}");
            HashMap::new()
        }
    }
}

fn string_values(map: serde_json::Map<String, Value>) -> HashMap<String, String> {
    map.into_iter()
        .filter_map(|(k, v)| v.as_str().map(|s| (k, s.to_owned())))
        .collect()
}

/// Read → mutate → write, atomically, refusing to write when the read failed.
///
/// The refusal is the point. Every other write path in this module is a
/// read-modify-write, so without it a store that cannot be parsed is replaced
/// by whatever the caller happened to be setting.
fn update_store<F>(mutate: F) -> Result<(), String>
where
    F: FnOnce(&mut serde_json::Map<String, Value>),
{
    let mut map = read_store()?;
    mutate(&mut map);
    write_store(&map)
}

/// Write the full map back to disk atomically with mode 0600.
fn write_store(map: &serde_json::Map<String, Value>) -> Result<(), String> {
    let path = keys_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(map).map_err(|e| e.to_string())?;

    // Write to a temp file then rename for atomicity.
    //
    // The temp file is CREATED owner-only rather than tightened afterwards.
    // `std::fs::write` creates at the umask — measured 0644 on macOS — so the
    // previous order (write, then chmod) published every key in this file, in
    // full, at 0644 for the length of one syscall on every single save. Small
    // window, real exposure: any process able to list the data directory could
    // read `api_keys.json.tmp` during it.
    //
    // A stale temp file from an interrupted earlier write is removed first,
    // because `OpenOptions::mode` applies only when the file is created — it is
    // silently ignored for one that already exists, which would put the window
    // straight back.
    let tmp = path.with_extension("json.tmp");
    let _ = std::fs::remove_file(&tmp);
    {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        opts.mode(0o600);
        let mut f = opts.open(&tmp).map_err(|e| e.to_string())?;
        std::io::Write::write_all(&mut f, json.as_bytes()).map_err(|e| e.to_string())?;
    }
    // Belt and braces, and not redundant: `mode` is masked by the umask, so an
    // exotic one (0200, say) would leave the store unreadable to its own owner.
    // This pins it to exactly 0600 whatever the umask was.
    #[cfg(unix)]
    std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))
        .map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
}

/// Inject API keys into a sidecar `Command` via environment variables.
/// Missing keys are silently skipped — the sidecar surfaces the error at LLM
/// invocation time, which is the right place to show it.
pub fn inject_keychain_keys(mut cmd: Command) -> Command {
    let map = read_all();
    for (account, env_var) in PROVIDERS.iter().chain(CUSTOM_CONFIG.iter()) {
        if let Some(key) = map.get(*account) {
            if !key.is_empty() {
                cmd = cmd.env(env_var, key);
            }
        }
    }
    cmd
}

/// What the settings UI is allowed to say about the key store.
///
/// Three states, not two. "Every provider is unset" and "I could not read the
/// file that says which providers are set" must not render the same way: the
/// second one invites the user to paste a key back over six that are still
/// there, which is the destruction this type exists to prevent (D-586).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct KeyStatuses {
    /// `{ provider_account → is_set }`. Empty when `unreadable` is set — in
    /// that case it is not an answer, and must not be painted as one.
    pub statuses: HashMap<String, bool>,
    /// `Some(detail)` when `api_keys.json` exists but could not be read or
    /// parsed. Never `Some` merely because the file is absent.
    pub unreadable: Option<String>,
}

/// Return `{ provider_account → is_set }` for all providers, or the reason the
/// store could not be read.
/// Every stored key, as a plain list of values, for redaction only.
///
/// The bug report promises that API keys are removed from it, and the surest
/// way to keep that promise is to search for the secrets themselves rather than
/// for what a secret is supposed to look like — a custom endpoint's key can be
/// any string its server accepts, so no pattern covers the set.
///
/// Only the entries in `PROVIDERS`, so `custom_base_url` and `custom_mode` are
/// left out: they are configuration, they are already in the report on purpose,
/// and masking them would delete the one field that says which endpoint a
/// failing run was talking to.
///
/// Never log, return over IPC, or otherwise route this anywhere but a redactor.
pub fn stored_secret_values() -> Vec<String> {
    let map = read_all();
    PROVIDERS
        .iter()
        .filter_map(|(account, _)| map.get(*account).cloned())
        .filter(|v| !v.trim().is_empty())
        .collect()
}

pub fn get_key_statuses() -> KeyStatuses {
    let map = match read_store() {
        Ok(map) => string_values(map),
        Err(detail) => {
            eprintln!("[keychain] {detail}");
            return KeyStatuses { statuses: HashMap::new(), unreadable: Some(detail) };
        }
    };
    KeyStatuses {
        statuses: PROVIDERS
            .iter()
            .map(|(account, _)| {
                let is_set = map.get(*account).map(|v| !v.is_empty()).unwrap_or(false);
                (account.to_string(), is_set)
            })
            .collect(),
        unreadable: None,
    }
}

/// Read the stored key for `provider`, if any. `None` for an unknown provider
/// or an unset/empty key.
///
/// SECRECY CONTRACT: this returns a plaintext secret. It exists so a Tauri
/// command can *use* a stored key inside this process — never so one can be
/// handed back to the webview. Everything the frontend needs is covered by
/// `get_key_statuses`, which reports only whether a key is set. Do not add a
/// `#[tauri::command]` that returns this value, and do not format it into an
/// error string.
pub fn get_key(provider: &str) -> Option<String> {
    let account = account_for(provider).ok()?;
    read_all().get(account).filter(|v| !v.is_empty()).cloned()
}

/// Write `key` for `provider`. Returns `Err` on unknown provider or I/O failure.
pub fn save_key(provider: &str, key: &str) -> Result<(), String> {
    let account = account_for(provider)?;
    update_store(|map| {
        map.insert(account.to_string(), Value::String(key.to_string()));
    })
}

/// Delete the key for `provider`. Returns `Ok` if it did not exist (idempotent).
pub fn clear_key(provider: &str) -> Result<(), String> {
    let account = account_for(provider)?;
    update_store(|map| {
        map.remove(account);
    })
}

/// The custom endpoint's non-secret configuration, for the settings UI.
#[derive(Debug, serde::Serialize, serde::Deserialize, Default)]
pub struct CustomEndpointConfig {
    pub base_url: String,
    /// "local" or "cloud" — drives concurrency, timeouts and the quality
    /// acknowledgement. Empty when nothing has been saved yet.
    pub mode: String,
    /// Seconds one request may run, as the user set it (D-690). Empty = the
    /// mode's default. A string like every value in this file.
    pub timeout_s: String,
    /// Requests in flight at once to this endpoint. Empty = the mode's default.
    pub parallel: String,
    /// Blocks per translation request (D-691). Empty = automatic: the mode's
    /// size, lowered for the rest of a run by a gateway timeout.
    pub max_blocks: String,
    /// Retries per request after the first attempt. Empty = automatic (3).
    pub retries: String,
    /// The least Libyx waits before a retry, in seconds. Empty = automatic.
    pub min_wait_s: String,
    /// "on" to ask for the reply as a stream (D-693); empty = off.
    pub stream: String,
    /// The longest reply one request may write, in tokens (D-697). Empty = automatic.
    pub max_tokens: String,
    /// "none", "low", "medium" or "high" (D-697). Empty = send nothing.
    pub reasoning: String,
}

/// Read the saved custom endpoint. Absent values come back as empty strings so
/// the frontend can treat "" as "not configured" without an Option dance.
pub fn get_custom_endpoint() -> CustomEndpointConfig {
    let map = read_all();
    let field = |key: &str| map.get(key).cloned().unwrap_or_default();
    CustomEndpointConfig {
        base_url: field("custom_base_url"),
        mode: field("custom_mode"),
        timeout_s: field("custom_timeout_s"),
        parallel: field("custom_parallel"),
        max_blocks: field("custom_max_blocks"),
        retries: field("custom_retries"),
        min_wait_s: field("custom_min_wait_s"),
        stream: field("custom_stream"),
        max_tokens: field("custom_max_tokens"),
        reasoning: field("custom_reasoning"),
    }
}

/// The user's overrides of the mode, as typed in Settings. "" means automatic
/// (for `stream`: off).
#[derive(Debug, Default, Clone, Copy)]
pub struct CustomOverrides<'a> {
    pub timeout_s: &'a str,
    pub parallel: &'a str,
    pub max_blocks: &'a str,
    pub retries: &'a str,
    pub min_wait_s: &'a str,
    pub stream: &'a str,
    pub max_tokens: &'a str,
    pub reasoning: &'a str,
}

/// The thinking levels a store may hold (D-697) — `REASONING_LEVELS` in
/// custom_endpoint.py and the Translate page's menu, test-pinned to agree.
pub const CUSTOM_REASONING_LEVELS: [&str; 4] = ["none", "low", "medium", "high"];

/// A numeric setting held to `[low, high]`, or None when empty or not a number.
///
/// Out of range is clamped rather than refused: the settings card validates
/// before saving, so a value that gets here out of range came from somewhere
/// else, and the nearest allowed number is a better reading of it than nothing.
/// Same bounds as `custom_endpoint.py`, which applies them again on read.
fn bounded_setting(raw: &str, low: u32, high: u32) -> Option<u32> {
    raw.trim().parse::<u32>().ok().map(|v| v.clamp(low, high))
}

pub const CUSTOM_TIMEOUT_RANGE: (u32, u32) = (30, 7200);
pub const CUSTOM_MAX_TOKENS_RANGE: (u32, u32) = (4000, 128000);
pub const CUSTOM_PARALLEL_RANGE: (u32, u32) = (1, 8);
pub const CUSTOM_BLOCKS_RANGE: (u32, u32) = (4, 32);
pub const CUSTOM_RETRIES_RANGE: (u32, u32) = (0, 3);
pub const CUSTOM_MIN_WAIT_RANGE: (u32, u32) = (0, 300);

/// Persist the custom endpoint's address and mode.
///
/// The URL is stored exactly as given — the frontend normalises it (one `/v1`,
/// no trailing slash) and shows the user the normalised form before saving, so
/// what is stored is what was shown. Python normalises again defensively on
/// read, because a hand-edited file must not be able to produce a bad request.
///
/// An empty `base_url` clears the endpoint, which is how the UI removes it.
///
/// `overrides` are the user's own numbers (D-690, D-691). An empty or
/// non-numeric value removes that override, so automatic applies again; a
/// number is held to its range.
pub fn save_custom_endpoint(
    base_url: &str,
    mode: &str,
    overrides: CustomOverrides,
) -> Result<(), String> {
    let settings = [
        ("custom_timeout_s", overrides.timeout_s, CUSTOM_TIMEOUT_RANGE),
        ("custom_parallel", overrides.parallel, CUSTOM_PARALLEL_RANGE),
        ("custom_max_blocks", overrides.max_blocks, CUSTOM_BLOCKS_RANGE),
        ("custom_retries", overrides.retries, CUSTOM_RETRIES_RANGE),
        ("custom_min_wait_s", overrides.min_wait_s, CUSTOM_MIN_WAIT_RANGE),
        ("custom_max_tokens", overrides.max_tokens, CUSTOM_MAX_TOKENS_RANGE),
    ];
    update_store(|map| {
        if base_url.trim().is_empty() {
            map.remove("custom_base_url");
            map.remove("custom_mode");
            for (key, _, _) in settings {
                map.remove(key);
            }
            map.remove("custom_stream");
            map.remove("custom_reasoning");
            map.remove("custom");
        } else {
            map.insert("custom_base_url".into(),
                       Value::String(base_url.trim().to_string()));
            let mode = if mode == "cloud" { "cloud" } else { "local" };
            map.insert("custom_mode".into(), Value::String(mode.to_string()));
            for (key, raw, (low, high)) in settings {
                match bounded_setting(raw, low, high) {
                    Some(v) => {
                        map.insert(key.into(), Value::String(v.to_string()));
                    }
                    None => {
                        map.remove(key);
                    }
                }
            }
            // Not a number, so not in the table: "on" or absent (D-693).
            if overrides.stream.trim() == "on" {
                map.insert("custom_stream".into(), Value::String("on".into()));
            } else {
                map.remove("custom_stream");
            }
            // A known level or absent (D-697): an unknown word would be sent to
            // the endpoint as it is, and Python drops it again on read anyway.
            let level = overrides.reasoning.trim();
            if CUSTOM_REASONING_LEVELS.contains(&level) {
                map.insert("custom_reasoning".into(), Value::String(level.to_string()));
            } else {
                map.remove("custom_reasoning");
            }
        }
    })
}

/// Probe a custom endpoint: `GET {base_url}/models`.
///
/// Returns the model ids the server advertises, so the settings UI can populate
/// the picker instead of making the user type an id that has to match exactly.
///
/// Honest about what it proves: a 200 with an OpenAI-shaped list means an
/// OpenAI-compatible server is listening and willing to enumerate models. It
/// does NOT prove the model is loaded or that generation works — the sidecar's
/// pre-flight covers that with a real 1-token completion when a job starts.
/// An empty list is a valid answer from a server that does not implement the
/// endpoint; that is reported as reachable-but-unknown, never as failure.
pub async fn test_custom_endpoint(
    base_url: &str,
    api_key: &str,
) -> Result<Vec<String>, String> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .map_err(|e| e.to_string())?;

    let mut req = client.get(&url);
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }
    // The URL is user-supplied, so it appears in reqwest's error Display. That
    // is fine and useful here (unlike a key in a query string) — it is the
    // address they typed, and seeing it is how they spot the typo.
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Could not reach {url}: {e}"))?;

    let status = resp.status();
    if status == reqwest::StatusCode::UNAUTHORIZED
        || status == reqwest::StatusCode::FORBIDDEN
    {
        return Err("The server rejected the API key.".to_string());
    }
    if !status.is_success() {
        return Err(format!(
            "The server answered HTTP {status} at {url}. If this is an \
             OpenAI-compatible server, check that the address ends in /v1."
        ));
    }

    let body: Value = resp.json().await.map_err(|_| {
        "The server answered, but not with an OpenAI-style model list. \
         Check that the address points at the API root (usually ending in /v1)."
            .to_string()
    })?;
    let ids = body
        .get("data")
        .and_then(|d| d.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|it| it.get("id").and_then(|i| i.as_str()))
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Points `keys_path()` at a fresh temp file for the lifetime of the guard,
    /// so a storage test exercises the real read/write code without going
    /// anywhere near the user's own key file.
    struct TempStore {
        _dir: tempfile::TempDir,
        path: PathBuf,
    }

    impl TempStore {
        fn new() -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("api_keys.json");
            KEYS_PATH_OVERRIDE.with(|c| *c.borrow_mut() = Some(path.clone()));
            Self { _dir: dir, path }
        }

        /// Put arbitrary bytes in the store — including bytes that are not
        /// valid JSON, which is the whole point of having this.
        fn write_raw(&self, text: &str) {
            std::fs::write(&self.path, text).expect("write store");
        }

        fn read_raw(&self) -> String {
            std::fs::read_to_string(&self.path).expect("read store")
        }

        fn exists(&self) -> bool {
            self.path.exists()
        }
    }

    impl Drop for TempStore {
        fn drop(&mut self) {
            KEYS_PATH_OVERRIDE.with(|c| *c.borrow_mut() = None);
        }
    }

    #[test]
    fn the_override_actually_redirects_the_store() {
        // The guard is the safety property every other test here rests on: if
        // it ever stopped taking effect, the suite would start writing to the
        // real api_keys.json instead of failing.
        let real = {
            let _no_store: Option<TempStore> = None;
            keys_path()
        };
        let store = TempStore::new();
        assert_eq!(keys_path(), store.path);
        assert_ne!(keys_path(), real);
        drop(store);
        assert_eq!(keys_path(), real, "the override must not outlive the guard");
    }

    /// Roundtrip: write → status=true → clear → status=false.
    #[test]
    fn keychain_roundtrip() {
        let store = TempStore::new();
        let provider = "openai";
        let test_val = "sk-ROUNDTRIP-TEST-DO-NOT-USE";

        assert!(!store.exists(), "a fresh store starts with no file");
        assert!(
            !get_key_statuses().statuses.get(provider).copied().unwrap(),
            "expected openai status=false before anything is saved"
        );

        save_key(provider, test_val).expect("save_key failed");

        assert!(
            get_key_statuses().statuses.get(provider).copied().unwrap_or(false),
            "expected openai status=true after save_key"
        );
        assert_eq!(get_key(provider).as_deref(), Some(test_val));

        clear_key(provider).expect("clear_key failed");

        assert!(
            !get_key_statuses().statuses.get(provider).copied().unwrap_or(true),
            "expected openai status=false after clear_key"
        );
        assert_eq!(get_key(provider), None);

        clear_key(provider).expect("second clear_key must be Ok");
    }

    #[test]
    fn saving_one_key_leaves_the_others_alone() {
        let _store = TempStore::new();
        save_key("anthropic", "sk-ant-A").unwrap();
        save_key("openai", "sk-oai-B").unwrap();
        save_key("gemini", "gem-C").unwrap();

        save_key("openai", "sk-oai-B2").unwrap();

        assert_eq!(get_key("anthropic").as_deref(), Some("sk-ant-A"));
        assert_eq!(get_key("openai").as_deref(), Some("sk-oai-B2"));
        assert_eq!(get_key("gemini").as_deref(), Some("gem-C"));
    }

    #[test]
    fn the_store_is_written_as_a_flat_string_map() {
        // read_all filters the file down to string values, so anything nested
        // would be dropped on read rather than rejected (see the module doc).
        let store = TempStore::new();
        save_key("mistral", "m-1").unwrap();
        save_custom_endpoint("http://localhost:1234/v1", "local", CustomOverrides {
            timeout_s: "240", parallel: "2", ..Default::default()
        }).unwrap();

        let v: Value = serde_json::from_str(&store.read_raw()).expect("valid JSON");
        let obj = v.as_object().expect("a JSON object");
        assert!(obj.values().all(|x| x.is_string()), "every value is a string");
        assert_eq!(obj.get("custom_base_url").unwrap(), "http://localhost:1234/v1");
        assert_eq!(obj.get("custom_mode").unwrap(), "local");
        assert_eq!(obj.get("custom_timeout_s").unwrap(), "240");
        assert_eq!(obj.get("custom_parallel").unwrap(), "2");
    }

    #[test]
    fn custom_endpoint_overrides_are_bounded_and_removable() {
        fn set<'a>(t: &'a str, p: &'a str, b: &'a str, r: &'a str, w: &'a str)
            -> CustomOverrides<'a>
        {
            CustomOverrides {
                timeout_s: t, parallel: p, max_blocks: b, retries: r, min_wait_s: w,
                ..Default::default()
            }
        }
        // D-697: the longest reply is bounded like the rest; the thinking level
        // is a known word or absent.
        {
            let _d697_store = TempStore::new();
            let big = CustomOverrides { max_tokens: "999999", reasoning: "high", ..Default::default() };
            save_custom_endpoint("https://gw.example/v1", "cloud", big).unwrap();
            assert_eq!(get_custom_endpoint().max_tokens, "128000");
            assert_eq!(get_custom_endpoint().reasoning, "high");
            let odd = CustomOverrides { max_tokens: "10", reasoning: "max", timeout_s: "99999", ..Default::default() };
            save_custom_endpoint("https://gw.example/v1", "cloud", odd).unwrap();
            assert_eq!(get_custom_endpoint().max_tokens, "4000");
            assert_eq!(get_custom_endpoint().reasoning, "");
            assert_eq!(get_custom_endpoint().timeout_s, "7200");
            save_custom_endpoint("", "local", CustomOverrides::default()).unwrap();
            assert_eq!(get_custom_endpoint().max_tokens, "");
        }
        // Streaming is "on" or absent — anything else is off (D-693).
        {
            let _stream_store = TempStore::new();
            let on = CustomOverrides { stream: "on", ..Default::default() };
            save_custom_endpoint("https://gw.example/v1", "cloud", on).unwrap();
            assert_eq!(get_custom_endpoint().stream, "on");
            let other = CustomOverrides { stream: "yes", ..Default::default() };
            save_custom_endpoint("https://gw.example/v1", "cloud", other).unwrap();
            assert_eq!(get_custom_endpoint().stream, "");
        }
        fn saved() -> [String; 5] {
            let c = get_custom_endpoint();
            [c.timeout_s, c.parallel, c.max_blocks, c.retries, c.min_wait_s]
        }
        const URL: &str = "https://gw.example/v1";
        let _store = TempStore::new();

        save_custom_endpoint(URL, "cloud", set("90", "2", "8", "0", "60")).unwrap();
        assert_eq!(saved(), ["90", "2", "8", "0", "60"]);

        // Out of range is held to the range, the same bounds Python applies.
        save_custom_endpoint(URL, "cloud", set("5", "50", "1", "9", "900")).unwrap();
        assert_eq!(saved(), ["30", "8", "4", "3", "300"]);

        // Empty or not a number: the override goes and automatic applies again.
        save_custom_endpoint(URL, "cloud", set("", "many", "", "x", "")).unwrap();
        assert_eq!(saved(), ["", "", "", "", ""]);

        // Removing the endpoint removes its overrides with it.
        save_custom_endpoint(URL, "cloud", set("90", "2", "8", "0", "60")).unwrap();
        save_custom_endpoint("", "local", CustomOverrides::default()).unwrap();
        assert_eq!(get_custom_endpoint().base_url, "");
        assert_eq!(saved(), ["", "", "", "", ""]);
    }


    // ── How the store reaches disk ────────────────────────────────────────
    //
    // Two properties the module doc states and nothing tested: mode 0600, and
    // tmp+rename. Both survived a mutation sweep — deleting the
    // `set_permissions` call, and writing straight to the destination, each
    // left all 262 tests green. They are the file's entire security and
    // durability story, so they are asserted here rather than trusted.

    #[cfg(unix)]
    fn mode_of(p: &std::path::Path) -> u32 {
        std::fs::metadata(p).expect("metadata").permissions().mode() & 0o777
    }

    #[cfg(unix)]
    #[test]
    fn the_store_is_owner_only_on_disk() {
        let store = TempStore::new();
        save_key("openai", "sk-secret").unwrap();
        assert_eq!(mode_of(&store.path), 0o600,
                   "the key store must not be readable by anyone but its owner");
    }

    #[cfg(unix)]
    #[test]
    fn a_store_left_world_readable_is_tightened_by_the_next_write() {
        // Not hypothetical: a pre-0600 build, a restore from a backup, or a
        // hand-edit through an editor that rewrites in place all leave 0644
        // behind. Because the write is tmp+rename the destination inode is
        // REPLACED, so the new file carries the tmp's mode and the loose one
        // goes away by itself — provided the chmod is still there.
        let store = TempStore::new();
        save_key("openai", "sk-one").unwrap();
        std::fs::set_permissions(&store.path, std::fs::Permissions::from_mode(0o644))
            .expect("loosen");
        save_key("anthropic", "sk-two").unwrap();
        assert_eq!(mode_of(&store.path), 0o600);
        // …and the tightening must not have cost the earlier key.
        assert_eq!(read_all().get("openai").map(String::as_str), Some("sk-one"));
    }

    #[test]
    fn a_stale_tmp_from_an_interrupted_write_does_not_brick_the_next_save() {
        // The temp file is now created with `create_new`, so that leftovers
        // cannot be written into at whatever mode they already carry. That
        // makes an abandoned .tmp — a crash or a power loss between write and
        // rename — fatal to every future save unless it is removed first.
        // Worth more than the window it closes: this one would be permanent.
        let store = TempStore::new();
        save_key("openai", "sk-one").unwrap();
        std::fs::write(store.path.with_extension("json.tmp"), "leftover garbage")
            .expect("plant a stale tmp");

        save_key("anthropic", "sk-two").expect("a stale tmp must not fail the save");

        assert_eq!(read_all().get("openai").map(String::as_str), Some("sk-one"));
        assert_eq!(read_all().get("anthropic").map(String::as_str), Some("sk-two"));
        assert!(!store.path.with_extension("json.tmp").exists());
    }

    // NOTE: the creation mode itself has no test, deliberately. `set_permissions`
    // still runs after the write, so the end state on disk is 0600 either way —
    // no assertion can tell the fixed order from the old one, and a test that
    // passes against both is the thing D-597 forbids. It was verified by
    // measurement instead: 644 at creation under `fs::write`, 600 under
    // `OpenOptions::mode`. See D-598.

    #[test]
    fn a_successful_write_leaves_no_tmp_sibling() {
        // A surviving .tmp means the rename step is gone — and it is a second
        // copy of every key, at whatever mode it was created with.
        let store = TempStore::new();
        save_key("openai", "sk-secret").unwrap();
        assert!(!store.path.with_extension("json.tmp").exists(),
                "the temp file must be renamed into place, not copied");
    }

    #[cfg(unix)]
    #[test]
    fn a_rewrite_replaces_the_store_rather_than_truncating_it() {
        // The property that makes the write atomic, and the only one that
        // distinguishes tmp+rename from a plain write to the destination: a
        // reader either sees the whole old file or the whole new one, never a
        // half-filled one. `rename` swaps the inode; truncate-and-write does
        // not. Asserting "no .tmp survives" alone does NOT catch a direct
        // write — that mutation leaves no .tmp either.
        use std::os::unix::fs::MetadataExt;
        let store = TempStore::new();
        save_key("openai", "sk-one").unwrap();
        let first = std::fs::metadata(&store.path).unwrap().ino();
        save_key("anthropic", "sk-two").unwrap();
        let second = std::fs::metadata(&store.path).unwrap().ino();
        assert_ne!(first, second,
                   "the store was written in place — a crash mid-write would \
                    truncate it instead of leaving the previous file intact");
    }

    /// The store as a user has it, and the bytes of it.
    fn six_keys(store: &TempStore) -> String {
        for (p, k) in [
            ("anthropic", "sk-ant-A"), ("openai", "sk-oai-B"),
            ("gemini", "gem-C"), ("mistral", "m-D"),
            ("deepseek", "ds-E"), ("openrouter", "or-F"),
        ] {
            save_key(p, k).unwrap();
        }
        store.read_raw()
    }

    /// R4, the whole finding in one test: six keys, one corrupted file, one
    /// Save. Before the fix this left `["openai"]` on disk and the other five
    /// were gone for good — measured, not inferred.
    #[test]
    fn a_corrupt_store_is_never_overwritten_by_a_save() {
        let store = TempStore::new();
        let intact = six_keys(&store);

        // Truncated mid-write, as a power loss or a hand edit would leave it.
        let corrupt = intact[..intact.len() / 2].to_string();
        store.write_raw(&corrupt);

        let err = save_key("openai", "sk-oai-B").expect_err(
            "save_key must refuse to write over a store it could not read",
        );
        assert!(err.contains("could not be parsed"), "unhelpful error: {err}");
        assert_eq!(store.read_raw(), corrupt,
                   "the damaged file must be left exactly as it was found");

        // Every other write path is the same read-modify-write and must refuse
        // too — otherwise the destruction just moves to a different button.
        assert!(clear_key("openai").is_err(), "clear_key must refuse");
        assert!(save_custom_endpoint("http://x/v1", "local", CustomOverrides::default()).is_err(),
                "save_custom_endpoint must refuse");
        assert!(set_gemini_tier(Some(TIER_PAID)).is_err(),
                "set_gemini_tier must refuse");
        assert_eq!(store.read_raw(), corrupt, "still untouched");

        // And the file is still repairable, which is the point of refusing.
        store.write_raw(&intact);
        assert_eq!(get_key("openrouter").as_deref(), Some("or-F"));
    }

    /// The other half: Settings must not paint an unreadable store as six
    /// unset providers, because that is the screen that invites the Save.
    #[test]
    fn an_unreadable_store_is_reported_as_unreadable_not_as_unset() {
        let store = TempStore::new();
        six_keys(&store);
        let intact = store.read_raw();
        store.write_raw(&intact[..intact.len() / 2]);

        let st = get_key_statuses();
        let detail = st.unreadable.expect("must report why, not report nothing");
        assert!(detail.contains("api_keys.json"), "must name the file: {detail}");
        assert!(!detail.contains("sk-ant-A"), "must never carry key material");
        assert!(st.statuses.is_empty(),
                "an unreadable store has no statuses to paint");
    }

    #[test]
    fn an_absent_store_is_the_first_run_state_not_an_error() {
        let store = TempStore::new();
        assert!(!store.exists());

        let st = get_key_statuses();
        assert!(st.unreadable.is_none(), "a missing file is not a failure");
        assert!(st.statuses.values().all(|v| !*v));
        assert_eq!(st.statuses.len(), PROVIDERS.len());

        // …and writing a fresh store is exactly what is allowed here.
        save_key("openai", "sk-first").unwrap();
        assert_eq!(get_key("openai").as_deref(), Some("sk-first"));
    }

    #[test]
    fn a_zero_byte_store_counts_as_damaged() {
        // write_all is tmp+rename and never produces an empty file, so an
        // empty one is evidence of a truncation, not of a user with no keys.
        let store = TempStore::new();
        six_keys(&store);
        store.write_raw("");

        assert!(get_key_statuses().unreadable.is_some());
        assert!(save_key("openai", "x").is_err());
        assert_eq!(store.read_raw(), "");
    }

    #[test]
    fn json_that_is_not_an_object_is_not_a_key_store() {
        let store = TempStore::new();
        for body in ["[]", "\"just a string\"", "42", "null"] {
            store.write_raw(body);
            assert!(get_key_statuses().unreadable.is_some(), "accepted {body}");
            assert!(save_key("openai", "x").is_err(), "wrote over {body}");
            assert_eq!(store.read_raw(), body);
        }
    }

    #[test]
    fn values_the_store_does_not_understand_survive_a_write() {
        // read_all filters the map down to string values. It used to be the
        // map that got written back, so anything else in the file — a
        // hand-edited nested value, a field a newer version wrote — was
        // dropped on the next Save. Same destruction, narrower blast radius.
        let store = TempStore::new();
        save_key("anthropic", "sk-ant-A").unwrap();
        let mut raw: serde_json::Map<String, Value> =
            serde_json::from_str(&store.read_raw()).unwrap();
        raw.insert("future_field".into(), serde_json::json!({"nested": [1, 2]}));
        store.write_raw(&serde_json::to_string_pretty(&raw).unwrap());

        save_key("openai", "sk-oai-B").unwrap();

        let after: serde_json::Map<String, Value> =
            serde_json::from_str(&store.read_raw()).unwrap();
        assert_eq!(after.get("future_field"), raw.get("future_field"),
                   "an unrecognised value must be carried across, not dropped");
        assert_eq!(after.get("anthropic").unwrap(), "sk-ant-A");
        assert_eq!(after.get("openai").unwrap(), "sk-oai-B");
    }

    #[test]
    fn an_unknown_provider_is_rejected_without_touching_the_file() {
        let store = TempStore::new();
        save_key("anthropic", "sk-ant-A").unwrap();
        let before = store.read_raw();

        assert!(save_key("not-a-provider", "x").is_err());
        assert!(clear_key("not-a-provider").is_err());
        assert_eq!(store.read_raw(), before);
    }
}

/// Validate `key` against the provider's API with a minimal authenticated request.
/// Timeout: 10 seconds.
///
/// Returns `Ok(())` on 2xx, `Err("Invalid key")` on 401/403,
/// `Err("Network error: …")` on all other failures.
pub async fn test_key(provider: &str, key: &str) -> Result<(), String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .map_err(|e| format!("Network error: {e}"))?;

    let status = match provider {
        "anthropic" => {
            let body = serde_json::json!({
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "hi"}],
            });
            client
                .post("https://api.anthropic.com/v1/messages")
                .header("x-api-key", key)
                .header("anthropic-version", "2023-06-01")
                .json(&body)
                .send()
                .await
                .map_err(|e| format!("Network error: {e}"))?
                .status()
        }
        "openai" => {
            client
                .get("https://api.openai.com/v1/models")
                .bearer_auth(key)
                .send()
                .await
                .map_err(|e| format!("Network error: {e}"))?
                .status()
        }
        "mistral" => {
            client
                .get("https://api.mistral.ai/v1/models")
                .bearer_auth(key)
                .send()
                .await
                .map_err(|e| format!("Network error: {e}"))?
                .status()
        }
        "gemini" => {
            // Pass the key in a header, NOT the query string. reqwest embeds the
            // request URL in its error Display, so a `?key=<secret>` URL would
            // leak the API key into the "Network error: ..." string surfaced in
            // the settings UI on any network-level failure (timeout, DNS, TLS).
            client
                .get("https://generativelanguage.googleapis.com/v1beta/models")
                .header("x-goog-api-key", key)
                .send()
                .await
                .map_err(|e| format!("Network error: {e}"))?
                .status()
        }
        "deepseek" => {
            // A GET, like OpenAI/Mistral — DeepSeek's /models is Bearer-auth and
            // costs nothing, so the "Test" button stays free here. (/user/balance
            // also works and would additionally prove the account is funded, but
            // a key test should answer one question.)
            client
                .get("https://api.deepseek.com/models")
                .bearer_auth(key)
                .send()
                .await
                .map_err(|e| format!("Network error: {e}"))?
                .status()
        }
        "openrouter" => {
            // NOT /api/v1/models, which is what this used to probe: that
            // catalogue is PUBLIC. Measured 2026-09-05 — no Authorization
            // header at all answers HTTP 200, and so does a bearer token of
            // "sk-or-v1-NOT-A-REAL-KEY". The one control whose entire purpose
            // is to tell the user their key works could not fail, so every
            // typo was confirmed as good and surfaced later as a job error.
            //
            // /api/v1/key is Bearer-auth and free: 401 without a token, 401
            // with a bad one, 200 with a real one (all three measured the same
            // day). It describes the KEY, which is exactly the question this
            // button asks — unlike `fetch_balance`, which must use /credits
            // because it asks about the ACCOUNT's money and this endpoint
            // answers that one with the key's spending cap instead.
            client
                .get("https://openrouter.ai/api/v1/key")
                .bearer_auth(key)
                .send()
                .await
                .map_err(|e| format!("Network error: {e}"))?
                .status()
        }
        _ => return Err(format!("Unknown provider: {provider:?}")),
    };

    if status.is_success() {
        Ok(())
    } else if status == reqwest::StatusCode::UNAUTHORIZED
        || status == reqwest::StatusCode::FORBIDDEN
    {
        Err("Invalid key".to_string())
    } else {
        Err(format!("Network error: HTTP {status}"))
    }
}

// ── Account balance ────────────────────────────────────────────────────────
//
// Two of the six providers will tell a PLAIN inference key how much money is
// left; the other four put that behind a console page or an admin credential
// that Libyx does not hold, and all four were measured refusing this key
// (docs/ACCOUNT_STATUS_INVESTIGATION.md §3.1). So this is deliberately not a
// per-provider trait with four "unsupported" arms — it is two endpoints.
//
// Fail-open throughout, matching `model_preflight.fetch_catalog`: any failure
// (network, auth, unexpected shape) is `None`, meaning "no information". A
// balance readout must never be able to interrupt or fail a translation, and
// an expired key is the real submit's business to report, not this probe's.

/// What a provider will say about the money behind a key.
#[derive(serde::Serialize, Clone, Debug, PartialEq)]
pub struct AccountBalance {
    pub provider: String,
    /// Currency code as the provider reports it. DeepSeek accounts settle in
    /// USD or CNY depending on where the account was opened, so this is read,
    /// never assumed.
    pub currency: String,
    /// Money left. `None` on an OpenRouter key with no spending cap set —
    /// which is "unlimited", not "zero", and must not render as a number.
    pub remaining: Option<f64>,
    /// Total ever spent on this key. OpenRouter only; DeepSeek does not say.
    pub used: Option<f64>,
    /// DeepSeek's own verdict on whether the account can fund a call. Worth
    /// carrying separately from `remaining`: it accounts for grants and credit
    /// terms we would otherwise have to infer from an amount.
    pub is_available: Option<bool>,
}

/// Read a JSON number that may be encoded as a string — DeepSeek quotes its
/// amounts ("3.09"), OpenRouter sends bare numbers.
fn loose_f64(v: Option<&serde_json::Value>) -> Option<f64> {
    match v? {
        serde_json::Value::Number(n) => n.as_f64(),
        serde_json::Value::String(s) => s.parse::<f64>().ok(),
        _ => None,
    }
}

/// Shape DeepSeek's `/user/balance` body into an `AccountBalance`.
///
/// Split from the HTTP call so the wire shape is testable without a key or a
/// network — the parsing is where this can silently go wrong, not the GET.
pub fn parse_deepseek_balance(v: &serde_json::Value) -> Option<AccountBalance> {
    // `balance_infos` is an array because an account can hold more than one
    // currency. Take the first: it is the settlement currency, and summing
    // across currencies would produce a number that means nothing.
    let info = v.get("balance_infos")?.as_array()?.first()?;
    Some(AccountBalance {
        provider: "deepseek".to_string(),
        currency: info
            .get("currency")
            .and_then(|c| c.as_str())
            .unwrap_or("USD")
            .to_string(),
        remaining: loose_f64(info.get("total_balance")),
        used: None,
        is_available: v.get("is_available").and_then(|b| b.as_bool()),
    })
}

/// Shape OpenRouter's `/api/v1/credits` body into an `AccountBalance`.
///
/// THE ENDPOINT MATTERS, and the first version used the wrong one.
/// `/api/v1/key` describes the KEY's spending cap; `/api/v1/credits` describes
/// the ACCOUNT's money. They are unrelated numbers, and on a key with no cap
/// set — the default — the first one reports `limit_remaining: null` and
/// `usage: 0`, which the UI faithfully rendered as "No spending cap set ·
/// $0.00 used all time" while the dashboard showed $3.94. Measured on a real
/// key: `{total_credits: 5, total_usage: 1.065}` → 3.935, matching the
/// dashboard to the cent.
///
/// Reads the payload with or without the `data` envelope; the real response
/// has it.
pub fn parse_openrouter_balance(v: &serde_json::Value) -> Option<AccountBalance> {
    let d = v.get("data").unwrap_or(v);
    if !d.is_object() {
        return None;
    }
    let credits = loose_f64(d.get("total_credits"));
    let used = loose_f64(d.get("total_usage"));
    // Both halves are needed: the balance is a subtraction, and reporting
    // `total_credits` alone would show the money ever added rather than the
    // money left — wrong in the flattering direction.
    let remaining = match (credits, used) {
        (Some(c), Some(u)) => Some(c - u),
        _ => None,
    };
    Some(AccountBalance {
        provider: "openrouter".to_string(),
        currency: "USD".to_string(), // OpenRouter credits are USD-only
        remaining,
        used,
        is_available: None,
    })
}

/// Money remaining on `key`, or `None` when the provider will not say.
///
/// Free: neither endpoint is a billed inference call.
pub async fn fetch_balance(provider: &str, key: &str) -> Option<AccountBalance> {
    let url = match provider {
        "deepseek" => "https://api.deepseek.com/user/balance",
        // NOT /api/v1/key — that is the key's spending cap, not the account's
        // money. See parse_openrouter_balance.
        "openrouter" => "https://openrouter.ai/api/v1/credits",
        // Measured refusing a normal key: Anthropic, OpenAI, Mistral, Google.
        _ => return None,
    };

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .ok()?;
    let v: serde_json::Value = client
        .get(url)
        .bearer_auth(key)
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?
        .json()
        .await
        .ok()?;

    match provider {
        "deepseek" => parse_deepseek_balance(&v),
        "openrouter" => parse_openrouter_balance(&v),
        _ => None,
    }
}

/// Flat, non-secret key in the same map: "free" | "paid". Absent = not known.
///
/// Flat rather than nested because `read_all` filters the file down to string
/// values — a nested object under "gemini" would be silently dropped. Same
/// reasoning that put `custom_base_url` beside the keys. It is NOT in
/// `PROVIDERS`/`CUSTOM_CONFIG`, so `inject_keychain_keys` never passes it to
/// the sidecar: it is a UI hint, not configuration.
pub const GEMINI_TIER_FIELD: &str = "gemini_tier";

pub const TIER_FREE: &str = "free";
pub const TIER_PAID: &str = "paid";

/// Which Google tier `key` is on, or `None` when the answer is not certain.
///
/// Asks for one token from Gemini 3.1 Pro, which is **0 RPM / 0 TPM / 0 RPD**
/// on the free tier — not throttled, absent. Measured on both a real free and
/// a real paid key (session 204): paid answers 200, free answers 429 with
/// `limit: 0`. Costs about $0.0001 on a paid key and nothing on a free one.
///
/// `None` on anything ambiguous, and every caller must treat `None` as "assume
/// nothing" — a wrong "free" would hide models the user is paying for. In
/// particular a 429 *without* a zero limit is an ordinary rate limit on a paid
/// key, never evidence of the free tier.
///
/// Fragility worth knowing: if Google ever puts Pro on the free tier this
/// probe goes quiet (everything reads "paid"). That degrades to today's
/// behaviour rather than to a wrong answer, which is why the zero-limit string
/// is checked instead of trusting the status code alone.
pub async fn probe_gemini_tier(key: &str) -> Option<&'static str> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .ok()?;

    let body = serde_json::json!({
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "generationConfig": {"maxOutputTokens": 1},
    });

    // Key in a header, never the query string — reqwest puts the request URL in
    // its error Display, so `?key=<secret>` would leak the key into any error
    // string. Same contract as test_key above.
    let resp = client
        .post("https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-pro-preview:generateContent")
        .header("x-goog-api-key", key)
        .json(&body)
        .send()
        .await
        .ok()?;

    if resp.status().is_success() {
        return Some(TIER_PAID);
    }
    if resp.status() != reqwest::StatusCode::TOO_MANY_REQUESTS {
        return None;
    }
    // 429 alone is not enough: a paid key hits ordinary rate limits too. Only a
    // quota whose *limit* is zero means the model is not on this plan.
    let text = resp.text().await.ok()?;
    if quota_limit_is_zero(&text) {
        Some(TIER_FREE)
    } else {
        None
    }
}

/// True when the body states a zero quota limit (`limit: 0` / `limit=0`).
///
/// Both separators are real: Google writes `limit: 0` on the model-absent
/// refusal and `limit=0` on the cached-content refusal. A leading zero
/// (`limit: 05`) is a different number and must not match.
pub fn quota_limit_is_zero(body: &str) -> bool {
    let bytes = body.as_bytes();
    let mut from = 0usize;
    while let Some(hit) = body[from..].find("limit") {
        let mut i = from + hit + "limit".len();
        while i < bytes.len() && bytes[i] == b' ' {
            i += 1;
        }
        if i < bytes.len() && (bytes[i] == b':' || bytes[i] == b'=') {
            i += 1;
            while i < bytes.len() && bytes[i] == b' ' {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'0' {
                let next = bytes.get(i + 1).copied();
                let continues = matches!(next, Some(c) if c.is_ascii_digit() || c == b'.');
                if !continues {
                    return true;
                }
            }
        }
        from = from + hit + "limit".len();
    }
    false
}

/// Store the probed tier (or clear it when the probe was inconclusive).
pub fn set_gemini_tier(tier: Option<&str>) -> Result<(), String> {
    update_store(|map| match tier {
        Some(t) => {
            map.insert(GEMINI_TIER_FIELD.to_string(), Value::String(t.to_string()));
        }
        None => {
            map.remove(GEMINI_TIER_FIELD);
        }
    })
}

/// The stored tier, if one was ever determined. Not a secret — safe to hand to
/// the webview, unlike `get_key`.
pub fn get_gemini_tier() -> Option<String> {
    read_all()
        .get(GEMINI_TIER_FIELD)
        .filter(|v| !v.is_empty())
        .cloned()
}

#[cfg(test)]
mod tier_tests {
    use super::quota_limit_is_zero;

    #[test]
    fn recognises_both_real_zero_limit_strings() {
        // Verbatim from a real free-tier key (session 204).
        assert!(quota_limit_is_zero(
            "generate_content_free_tier_requests, limit: 0, model: gemini-3.1-pro"
        ));
        assert!(quota_limit_is_zero(
            "TotalCachedContentStorageTokensPerModelFreeTier ... limit=0, requested=2548"
        ));
    }

    #[test]
    fn an_exhausted_quota_is_not_a_zero_one() {
        // A paid key hitting an ordinary limit must never read as free tier.
        assert!(!quota_limit_is_zero("limit: 20, model: gemini-3.6-flash"));
        assert!(!quota_limit_is_zero("limit=1000, requested=2548"));
        assert!(!quota_limit_is_zero("Resource has been exhausted"));
    }

    #[test]
    fn a_leading_zero_is_a_different_number() {
        assert!(!quota_limit_is_zero("limit: 05"));
        assert!(!quota_limit_is_zero("limit=0.5"));
    }

    #[test]
    fn scans_past_a_non_zero_limit_to_a_later_zero_one() {
        // Google returns several quota lines in one body.
        assert!(quota_limit_is_zero("limit: 300, foo\nlimit: 0, model: x"));
    }

    #[test]
    fn the_tier_field_is_never_shipped_to_the_sidecar() {
        // It shares api_keys.json with the keys, but it is a UI hint, not
        // configuration. inject_keychain_keys walks these two tables only, so
        // membership here is exactly what would turn it into an env var.
        assert!(
            !super::PROVIDERS.iter().any(|(a, _)| *a == super::GEMINI_TIER_FIELD),
            "tier field must not be a provider account"
        );
        assert!(
            !super::CUSTOM_CONFIG.iter().any(|(a, _)| *a == super::GEMINI_TIER_FIELD),
            "tier field must not be injected as custom config"
        );
    }
}

#[cfg(test)]
mod balance_tests {
    use super::{parse_deepseek_balance, parse_openrouter_balance};

    /// Verbatim shape from a real call to api.deepseek.com/user/balance
    /// (session 285). Amounts changed; structure is the measured one.
    fn deepseek_body() -> serde_json::Value {
        serde_json::json!({
            "is_available": true,
            "balance_infos": [{
                "currency": "USD",
                "total_balance": "3.09",
                "granted_balance": "0.00",
                "topped_up_balance": "3.09"
            }]
        })
    }

    #[test]
    fn deepseek_quotes_its_amounts_as_strings() {
        // The trap: every DeepSeek amount arrives as a JSON *string*. Reading
        // them with as_f64() returns None and the balance silently vanishes.
        let b = parse_deepseek_balance(&deepseek_body()).expect("should parse");
        assert_eq!(b.remaining, Some(3.09));
        assert_eq!(b.currency, "USD");
        assert_eq!(b.is_available, Some(true));
        assert_eq!(b.provider, "deepseek");
    }

    #[test]
    fn deepseek_currency_is_read_not_assumed() {
        // Accounts opened in China settle in CNY. Labelling that "$" would
        // misstate the balance by roughly a factor of seven.
        let mut body = deepseek_body();
        body["balance_infos"][0]["currency"] = serde_json::json!("CNY");
        let b = parse_deepseek_balance(&body).unwrap();
        assert_eq!(b.currency, "CNY");
    }

    #[test]
    fn deepseek_unfunded_account_is_carried_separately() {
        let mut body = deepseek_body();
        body["is_available"] = serde_json::json!(false);
        body["balance_infos"][0]["total_balance"] = serde_json::json!("0.00");
        let b = parse_deepseek_balance(&body).unwrap();
        assert_eq!(b.is_available, Some(false));
        assert_eq!(b.remaining, Some(0.0));
    }

    #[test]
    fn deepseek_missing_or_empty_shape_is_none_not_a_zero() {
        // Fail-open: "we could not read it" must never render as "$0.00",
        // which reads as an empty account.
        assert!(parse_deepseek_balance(&serde_json::json!({})).is_none());
        assert!(parse_deepseek_balance(
            &serde_json::json!({"balance_infos": []})).is_none());
        assert!(parse_deepseek_balance(
            &serde_json::json!({"balance_infos": "nope"})).is_none());
    }

    #[test]
    fn openrouter_balance_is_credits_minus_usage() {
        // Verbatim shape from a real call to /api/v1/credits (session 285).
        // The account showed $3.94 in the dashboard at the same moment.
        let body = serde_json::json!({
            "data": {"total_credits": 5, "total_usage": 1.065084638}
        });
        let b = parse_openrouter_balance(&body).expect("should parse");
        assert!((b.remaining.unwrap() - 3.934915362).abs() < 1e-6,
                "remaining={:?}", b.remaining);
        assert!((b.used.unwrap() - 1.065084638).abs() < 1e-9);
        assert_eq!(b.currency, "USD");
    }

    #[test]
    fn openrouter_does_not_report_credits_added_as_money_left() {
        // The flattering failure: showing total_credits alone would say $5.00
        // on an account with $3.93 on it.
        let b = parse_openrouter_balance(&serde_json::json!({
            "data": {"total_credits": 5, "total_usage": 1.065084638}
        })).unwrap();
        assert!(b.remaining.unwrap() < 5.0);
    }

    #[test]
    fn openrouter_key_cap_fields_are_not_mistaken_for_a_balance() {
        // This is the bug that shipped. /api/v1/key answers a different
        // question and, on a key with no cap, answers it with nulls and a
        // zero — which rendered as "No spending cap set, $0.00 used" while the
        // account held $3.94. If this parser ever reads those fields again, it
        // must not produce a number from them.
        let key_body = serde_json::json!({
            "data": {"limit": serde_json::Value::Null,
                     "limit_remaining": serde_json::Value::Null,
                     "usage": 0, "is_free_tier": false}
        });
        let b = parse_openrouter_balance(&key_body).unwrap();
        assert_eq!(b.remaining, None,
                   "the key-cap body must not yield a balance");
        assert_eq!(b.used, None);
    }

    #[test]
    fn openrouter_reads_either_envelope() {
        let inner = serde_json::json!({"total_credits": 10.0, "total_usage": 2.5});
        let wrapped = serde_json::json!({"data": inner.clone()});
        for body in [inner, wrapped] {
            let b = parse_openrouter_balance(&body).expect("should parse");
            assert_eq!(b.remaining, Some(7.5));
            assert_eq!(b.used, Some(2.5));
        }
    }

    #[test]
    fn openrouter_non_object_body_is_none() {
        assert!(parse_openrouter_balance(&serde_json::json!("nope")).is_none());
        assert!(parse_openrouter_balance(&serde_json::json!([1, 2])).is_none());
    }

    #[test]
    fn numbers_are_accepted_in_both_encodings() {
        // DeepSeek quotes its amounts, OpenRouter sends bare numbers. One
        // reader handles both, so a provider that starts quoting (or stops)
        // does not silently drop to "no balance".
        let quoted = serde_json::json!({
            "data": {"total_credits": "10.00", "total_usage": "5.75"}
        });
        assert_eq!(parse_openrouter_balance(&quoted).unwrap().remaining, Some(4.25));
    }
}


#[cfg(test)]
mod test_key_endpoint_tests {
    //! What the "Test" button probes.
    //!
    //! Sending the key is not the property — the OpenRouter arm always sent it
    //! and the endpoint simply ignored it. The property is that the endpoint
    //! REJECTS a request without a valid key, and nothing in a unit test can
    //! establish that: it is a fact about six third-party services. So the URLs
    //! are pinned here with the measurement that justifies each one, and a
    //! change to any probe has to come with a fresh one.
    //!
    //! Measured with curl on 2026-09-05:
    //!   openrouter.ai/api/v1/models   no auth 200 · bad key 200  ← unusable
    //!   openrouter.ai/api/v1/key      no auth 401 · bad key 401 · real key 200

    const SOURCE: &str = include_str!("keychain.rs");

    /// Every `https://…` literal inside `pub async fn test_key`.
    fn probe_urls() -> Vec<String> {
        let start = SOURCE
            .find("pub async fn test_key(")
            .expect("test_key moved");
        let end = SOURCE[start..]
            .find("\n// ── Account balance")
            .map(|i| start + i)
            .expect("the section after test_key moved");
        let body = &SOURCE[start..end];

        let mut urls = Vec::new();
        for (i, _) in body.match_indices("https://") {
            let rest = &body[i..];
            let len = rest.find('"').expect("unterminated URL literal");
            urls.push(rest[..len].to_string());
        }
        urls.sort();
        urls
    }

    #[test]
    fn every_arm_probes_an_endpoint_measured_to_require_the_key() {
        let expected = vec![
            // POST, one token, x-api-key header.
            "https://api.anthropic.com/v1/messages".to_string(),
            "https://api.deepseek.com/models".to_string(),
            "https://api.mistral.ai/v1/models".to_string(),
            "https://api.openai.com/v1/models".to_string(),
            // x-goog-api-key header, never the query string.
            "https://generativelanguage.googleapis.com/v1beta/models".to_string(),
            "https://openrouter.ai/api/v1/key".to_string(),
        ];
        assert_eq!(
            probe_urls(),
            expected,
            "a Test-button probe changed. Confirm with curl that the new \
             endpoint answers 401/403 without a key BEFORE updating this list — \
             an endpoint that answers 200 to anyone makes the button unable to \
             fail, which is what it did for OpenRouter until 2026-09-05."
        );
    }

    #[test]
    fn the_public_openrouter_catalogue_is_not_a_key_test() {
        assert!(
            !probe_urls().iter().any(|u| u == "https://openrouter.ai/api/v1/models"),
            "openrouter.ai/api/v1/models is unauthenticated — measured 200 with \
             no header and 200 with a made-up key — so probing it reports every \
             string the user types as a valid key"
        );
    }

    #[test]
    fn one_probe_per_provider_and_none_missing() {
        // A provider with no arm returns "Unknown provider" from the Test
        // button, which reads as a broken app rather than a missing feature.
        assert_eq!(probe_urls().len(), super::PROVIDERS.len() - 1,
                   "every provider but `custom` has exactly one probe \
                    (custom has its own, test_custom_endpoint)");
    }
}
