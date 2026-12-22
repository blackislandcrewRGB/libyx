//! Durable UI flags for Libyx.
//!
//! Small one-shot booleans (e.g. "the Library intro popup has been seen") that
//! must survive an app restart. These used to live in WebView2 `localStorage`,
//! but on Windows an unclean exit (a `tao` shutdown panic) can leave the
//! localStorage leveldb write-ahead log with a corrupt trailing record, which
//! gets dropped on the next launch — silently losing the most recently written
//! values. See `docs/WINDOWS_EXIT_LOCALSTORAGE_INVESTIGATION.md`.
//!
//! Storage: `{user_data_dir}/ui_flags.json`, written atomically (temp + rename)
//! so a crash mid-write never corrupts the file. Same directory + pattern as
//! `keychain.rs` (`api_keys.json`).

use std::collections::HashMap;
use std::path::PathBuf;

// Test-only redirection of `flags_path`, one store per thread. Ported verbatim
// from `keychain.rs`, where it exists for the same reason: without it the only
// test in this file had to be `#[ignore]`d, because it read, overwrote and then
// restored the developer's own `ui_flags.json` — which holds `termsAcceptedV<N>`,
// the flag gating the Terms of Use. An `#[ignore]`d test does not run under
// `npm run verify`, so the whole set/get path shipped uncovered: gutting `set`
// to `Ok(())` left all 262 Rust tests passing.
//
// Thread-local rather than a global so these tests still run in parallel with
// everything else, like any other test.
#[cfg(test)]
thread_local! {
    static FLAGS_PATH_OVERRIDE: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// Path to `{user_data_dir}/ui_flags.json`.
fn flags_path() -> PathBuf {
    #[cfg(test)]
    if let Some(p) = FLAGS_PATH_OVERRIDE.with(|c| c.borrow().clone()) {
        return p;
    }
    directories::BaseDirs::new()
        .map(|b| b.data_local_dir().join("Libyx").join("ui_flags.json"))
        .unwrap_or_else(|| PathBuf::from("ui_flags.json"))
}

/// Read the flags map. Returns an empty map on any error (missing file, bad JSON).
fn read_all() -> HashMap<String, bool> {
    let path = flags_path();
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(_) => return HashMap::new(),
    };
    serde_json::from_str::<HashMap<String, bool>>(&text).unwrap_or_default()
}

/// Write the full map back to disk atomically (temp file + rename).
fn write_all(map: &HashMap<String, bool>) -> Result<(), String> {
    let path = flags_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(map).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, &json).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
}

/// Read one flag. Absent → `false`.
pub fn get(name: &str) -> bool {
    read_all().get(name).copied().unwrap_or(false)
}

/// Set one flag and persist. Idempotent.
pub fn set(name: &str, value: bool) -> Result<(), String> {
    let mut map = read_all();
    map.insert(name.to_string(), value);
    write_all(&map)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Points `flags_path()` at a fresh temp file for the lifetime of the
    /// guard, so a storage test exercises the real read/write code without
    /// going anywhere near the user's own flags — `termsAcceptedV<N>` included.
    struct TempStore {
        _dir: tempfile::TempDir,
        path: PathBuf,
    }

    impl TempStore {
        fn new() -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("ui_flags.json");
            FLAGS_PATH_OVERRIDE.with(|c| *c.borrow_mut() = Some(path.clone()));
            Self { _dir: dir, path }
        }

        /// Arbitrary bytes, including bytes that are not valid JSON — which is
        /// the whole point of having this.
        fn write_raw(&self, text: &str) {
            std::fs::write(&self.path, text).expect("write store");
        }
    }

    impl Drop for TempStore {
        fn drop(&mut self) {
            FLAGS_PATH_OVERRIDE.with(|c| *c.borrow_mut() = None);
        }
    }

    #[test]
    fn the_override_actually_redirects_the_store() {
        // The safety property every other test here rests on: if the guard ever
        // stopped taking effect, the suite would start writing to the real
        // ui_flags.json instead of failing.
        let real = {
            let _no_store: Option<TempStore> = None;
            flags_path()
        };
        let store = TempStore::new();
        assert_eq!(flags_path(), store.path);
        assert_ne!(flags_path(), real);
        drop(store);
        assert_eq!(flags_path(), real, "the override must not outlive the guard");
    }

    /// Was `#[ignore]`d — the reason (it touched the real file) is gone.
    #[test]
    fn ui_flags_roundtrip() {
        let _store = TempStore::new();
        let key = "termsAcceptedV1";
        assert!(!get(key), "unset flag must read false");
        set(key, true).expect("set true failed");
        assert!(get(key), "flag must read true after set");
        set(key, false).expect("set false failed");
        assert!(!get(key), "flag must read false after unset");
    }

    #[test]
    fn a_set_flag_survives_a_cold_read_from_disk() {
        // `get` going through `read_all` every time is what makes the flag
        // durable across a restart. Asserting only on `set` + `get` in one
        // process would still pass if the value never reached the file.
        let store = TempStore::new();
        set("termsAcceptedV1", true).expect("set failed");
        let raw = std::fs::read_to_string(&store.path).expect("store must exist");
        assert!(raw.contains("termsAcceptedV1"), "flag never reached disk: {raw}");
        assert_eq!(
            serde_json::from_str::<HashMap<String, bool>>(&raw).expect("valid json")
                .get("termsAcceptedV1"),
            Some(&true),
        );
    }

    #[test]
    fn setting_one_flag_leaves_the_others_alone() {
        // `set` is a read-modify-write. Without the read half it would replace
        // the file with a single-entry map, silently re-gating Terms.
        let _store = TempStore::new();
        set("termsAcceptedV1", true).expect("set terms");
        set("librarySeen", true).expect("set other");
        assert!(get("termsAcceptedV1"), "the earlier flag must survive a later set");
        assert!(get("librarySeen"));
    }

    #[test]
    fn a_successful_write_leaves_no_tmp_sibling() {
        // tmp + rename is how a crash mid-write is kept from corrupting the
        // file. A surviving .tmp means the rename step is gone.
        let store = TempStore::new();
        set("termsAcceptedV1", true).expect("set failed");
        assert!(!store.path.with_extension("json.tmp").exists());
    }

    #[test]
    fn an_absent_store_reads_as_no_flags_rather_than_an_error() {
        let _store = TempStore::new(); // tempdir exists, the json does not
        assert!(!get("termsAcceptedV1"));
    }

    #[test]
    fn a_corrupt_store_reads_as_no_flags() {
        // Deliberate, and the opposite of `keychain.rs`: re-showing the Terms
        // popup costs a click, whereas a keychain that guesses "no keys" from a
        // bad parse destroys them (D-586). Pinned so the two cannot be
        // "harmonised" into one rule by someone reading only the other file.
        let store = TempStore::new();
        store.write_raw("{not json");
        assert!(!get("termsAcceptedV1"));
    }
}
