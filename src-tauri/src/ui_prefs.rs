//! Durable numeric UI preferences for Libyx.
//!
//! The sibling of `ui_flags.rs`, and deliberately a SEPARATE file rather than a
//! widening of it. `ui_flags.json` is typed `HashMap<String, bool>` and holds
//! `termsAcceptedV<N>` — the flag that gates the Terms of Use. Loosening that
//! map to accept numbers means changing how the file parses, and a parse that
//! goes wrong there re-gates every user on Terms. A second file cannot do that
//! to the first one.
//!
//! Storage: `{user_data_dir}/ui_prefs.json`, written atomically (temp + rename)
//! so a crash mid-write never corrupts the file. Same directory and the same
//! pattern as `ui_flags.rs` and `keychain.rs`.
//!
//! Numbers only, and `f64` because that is what the frontend has: a dragged
//! pane width arrives as a JS number. Callers clamp — this layer stores what it
//! is given and answers with the caller's own default when there is nothing.

use std::collections::HashMap;
use std::path::PathBuf;

// Test-only redirection of `prefs_path`, one store per thread. See the same
// block in `ui_flags.rs` and `keychain.rs` — three files, one reason: without it
// the roundtrip had to be `#[ignore]`d because it wrote to the developer's own
// preferences, and an `#[ignore]`d test does not run under `npm run verify`.
// The three tests that did run here covered only the refusals (absent key,
// non-finite value); gutting `set_num` to `Ok(())` left all 262 passing.
#[cfg(test)]
thread_local! {
    static PREFS_PATH_OVERRIDE: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// Path to `{user_data_dir}/ui_prefs.json`.
fn prefs_path() -> PathBuf {
    #[cfg(test)]
    if let Some(p) = PREFS_PATH_OVERRIDE.with(|c| c.borrow().clone()) {
        return p;
    }
    directories::BaseDirs::new()
        .map(|b| b.data_local_dir().join("Libyx").join("ui_prefs.json"))
        .unwrap_or_else(|| PathBuf::from("ui_prefs.json"))
}

/// Read the map. Empty on any error (missing file, bad JSON) — a preference is
/// never worth failing a launch over.
fn read_all() -> HashMap<String, f64> {
    let path = prefs_path();
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(_) => return HashMap::new(),
    };
    serde_json::from_str::<HashMap<String, f64>>(&text).unwrap_or_default()
}

/// Write the full map back atomically (temp file + rename).
fn write_all(map: &HashMap<String, f64>) -> Result<(), String> {
    let path = prefs_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(map).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, &json).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
}

/// Read one preference, or `fallback` when it has never been set.
///
/// Non-finite stored values are treated as absent: NaN reaching a CSS width
/// would collapse the pane it sizes, and there is no sensible way for a caller
/// to notice that in a layout value.
pub fn get_num(name: &str, fallback: f64) -> f64 {
    match read_all().get(name) {
        Some(v) if v.is_finite() => *v,
        _ => fallback,
    }
}

/// Set one preference and persist. Refuses non-finite values at the door rather
/// than writing a number nothing can read back.
pub fn set_num(name: &str, value: f64) -> Result<(), String> {
    if !value.is_finite() {
        return Err("refusing to store a non-finite preference".into());
    }
    let mut map = read_all();
    map.insert(name.to_string(), value);
    write_all(&map)
}

/// Remove one preference so it reads back as never-set.
///
/// A real delete rather than a sentinel value: `set_num` refuses non-finite
/// input, so "clear" cannot be expressed as NaN, and any in-band marker a
/// caller picks instead (-1) is a number the next reader has to know about.
/// No-op when the key was already absent.
pub fn clear_num(name: &str) -> Result<(), String> {
    let mut map = read_all();
    if map.remove(name).is_none() {
        return Ok(());
    }
    write_all(&map)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Points `prefs_path()` at a fresh temp file for the lifetime of the guard.
    struct TempStore {
        _dir: tempfile::TempDir,
        path: PathBuf,
    }

    impl TempStore {
        fn new() -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("ui_prefs.json");
            PREFS_PATH_OVERRIDE.with(|c| *c.borrow_mut() = Some(path.clone()));
            Self { _dir: dir, path }
        }

        fn write_raw(&self, text: &str) {
            std::fs::write(&self.path, text).expect("write store");
        }
    }

    impl Drop for TempStore {
        fn drop(&mut self) {
            PREFS_PATH_OVERRIDE.with(|c| *c.borrow_mut() = None);
        }
    }

    #[test]
    fn the_override_actually_redirects_the_store() {
        let real = {
            let _no_store: Option<TempStore> = None;
            prefs_path()
        };
        let store = TempStore::new();
        assert_eq!(prefs_path(), store.path);
        assert_ne!(prefs_path(), real);
        drop(store);
        assert_eq!(prefs_path(), real, "the override must not outlive the guard");
    }

    #[test]
    fn clearing_an_absent_key_is_a_no_op_not_an_error() {
        let _store = TempStore::new();
        assert!(clear_num("____never_set_either____").is_ok());
    }

    #[test]
    fn a_missing_preference_answers_with_the_callers_default() {
        let _store = TempStore::new();
        assert_eq!(get_num("____never_set____", 260.0), 260.0);
    }

    #[test]
    fn a_non_finite_value_is_refused_rather_than_stored() {
        let _store = TempStore::new();
        assert!(set_num("____nan____", f64::NAN).is_err());
        assert!(set_num("____inf____", f64::INFINITY).is_err());
        // The refusal must also not have written the key on its way out.
        assert_eq!(get_num("____nan____", 7.0), 7.0);
    }

    /// Was `#[ignore]`d — the reason (it touched the real file) is gone.
    #[test]
    fn ui_prefs_roundtrip() {
        let _store = TempStore::new();
        let key = "compareSplitWidth";
        assert_eq!(get_num(key, 42.0), 42.0, "unset pref must answer the default");
        set_num(key, 315.5).expect("set failed");
        assert_eq!(get_num(key, 42.0), 315.5, "pref must read back what was set");
    }

    #[test]
    fn a_set_preference_survives_a_cold_read_from_disk() {
        let store = TempStore::new();
        set_num("compareSplitWidth", 315.5).expect("set failed");
        let raw = std::fs::read_to_string(&store.path).expect("store must exist");
        assert_eq!(
            serde_json::from_str::<HashMap<String, f64>>(&raw).expect("valid json")
                .get("compareSplitWidth"),
            Some(&315.5),
            "the value never reached disk: {raw}",
        );
    }

    #[test]
    fn setting_one_preference_leaves_the_others_alone() {
        let _store = TempStore::new();
        set_num("compareSplitWidth", 315.5).expect("set a");
        set_num("proofFontSize", 18.0).expect("set b");
        assert_eq!(get_num("compareSplitWidth", 0.0), 315.5);
        assert_eq!(get_num("proofFontSize", 0.0), 18.0);
    }

    #[test]
    fn clear_num_removes_the_key_and_spares_the_rest() {
        // `clear_num` is a real delete, not a sentinel — so the probe is that
        // the caller's default comes back, AND that the sibling is untouched.
        let _store = TempStore::new();
        set_num("compareSplitWidth", 315.5).expect("set a");
        set_num("proofFontSize", 18.0).expect("set b");
        clear_num("compareSplitWidth").expect("clear failed");
        assert_eq!(get_num("compareSplitWidth", 42.0), 42.0);
        assert_eq!(get_num("proofFontSize", 0.0), 18.0);
    }

    #[test]
    fn a_successful_write_leaves_no_tmp_sibling() {
        let store = TempStore::new();
        set_num("compareSplitWidth", 315.5).expect("set failed");
        assert!(!store.path.with_extension("json.tmp").exists());
    }

    #[test]
    fn a_corrupt_store_answers_with_defaults_rather_than_failing_a_launch() {
        // Note the blast radius, measured while writing this: the parse is
        // all-or-nothing, so ONE unreadable value costs every other preference
        // in the file. There is no test for that below it, deliberately —
        // serde_json rejects every non-finite encoding at the lexer (`1e999`
        // and `-1e999` are "number out of range", `"NaN"` is a type error,
        // bare `Infinity` is not JSON), so the whole-map loss is forced by the
        // parser and no change to this file can flip it. A test for it would
        // pass against any implementation, which is worse than no test.
        //
        // The same measurement makes `get_num`'s `is_finite()` arm unreachable
        // from disk: it guards the in-memory map only, and deleting it breaks
        // nothing here. That is deliberate, not an omission.
        let store = TempStore::new();
        store.write_raw("{not json");
        assert_eq!(get_num("compareSplitWidth", 260.0), 260.0);
    }

}
