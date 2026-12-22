//! User-assigned per-book quality ratings for Libyx.
//!
//! The user grades a finished book in the Library; the Stats view aggregates
//! those grades by **model × target language** ("does Opus translate well to
//! Swedish?"). A book carries up to two independent grades:
//!   - `translate`: quality of the translation (pinned to the translate model)
//!   - `polish`:    quality of the polish pass (pinned to the polish model)
//! Both pin the (model, target_language) that produced the output the user
//! judged, so a later re-run with a different model can't re-attribute a grade.
//!
//! Storage: `{user_data_dir}/ratings.json` (same dir + atomic temp+rename
//! pattern as `ui_flags.rs` / `keychain.rs`). The map is `epub_id -> BookRatings`.
//! Ratings are user judgement, kept out of the pipeline-owned files
//! (`meta.json`, summaries) so there's no read-modify-write race with Python.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// The three grades a user can assign, stored as these lowercase strings.
pub const VALID_RATINGS: [&str; 3] = ["bad", "good", "very_good"];
/// The two phases a grade can apply to.
pub const VALID_PHASES: [&str; 2] = ["translate", "polish"];

/// One graded judgement: a grade plus the model/language it pins.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Rating {
    /// "bad" | "good" | "very_good".
    pub rating: String,
    /// Epoch seconds when set/updated.
    pub rated_at: f64,
    /// Model + target language pinned at rating time (see module docs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_language: Option<String>,
}

/// A book's two optional grades.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct BookRatings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translate: Option<Rating>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polish: Option<Rating>,
}

fn ratings_path() -> PathBuf {
    crate::db::state_db_path()
        .parent()
        .map(|p| p.join("ratings.json"))
        .unwrap_or_else(|| PathBuf::from("ratings.json"))
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Read the full ratings map. Empty on any error (missing file, bad JSON).
pub fn read_all() -> HashMap<String, BookRatings> {
    read_all_at(&ratings_path())
}

/// Read from an explicit path — used by `db::compute_stats` and tests.
///
/// Migration-tolerant: an entry written by the original flat schema
/// (`{rating, rated_at, model, ...}` with no `translate`/`polish` keys) is read
/// as a `translate` grade so early test data isn't silently dropped.
pub fn read_all_at(path: &std::path::Path) -> HashMap<String, BookRatings> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) => return HashMap::new(),
    };
    let raw: HashMap<String, serde_json::Value> = match serde_json::from_str(&text) {
        Ok(m) => m,
        Err(_) => return HashMap::new(),
    };
    let mut out = HashMap::new();
    for (k, v) in raw {
        let is_legacy_flat = v.get("rating").is_some()
            && v.get("translate").is_none()
            && v.get("polish").is_none();
        if is_legacy_flat {
            if let Ok(r) = serde_json::from_value::<Rating>(v) {
                out.insert(k, BookRatings { translate: Some(r), polish: None });
            }
        } else if let Ok(br) = serde_json::from_value::<BookRatings>(v) {
            out.insert(k, br);
        }
    }
    out
}

fn write_all(map: &HashMap<String, BookRatings>) -> Result<(), String> {
    let path = ratings_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(map).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, &json).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
}

/// Set or update one book's grade for `phase` ("translate" | "polish").
pub fn set(
    epub_id: &str,
    phase: &str,
    rating: &str,
    model: Option<String>,
    target_language: Option<String>,
) -> Result<(), String> {
    if !VALID_RATINGS.contains(&rating) {
        return Err(format!("invalid rating: {rating}"));
    }
    if !VALID_PHASES.contains(&phase) {
        return Err(format!("invalid phase: {phase}"));
    }
    let mut map = read_all();
    let entry = map.entry(epub_id.to_string()).or_default();
    let r = Rating { rating: rating.to_string(), rated_at: now_secs(), model, target_language };
    if phase == "translate" {
        entry.translate = Some(r);
    } else {
        entry.polish = Some(r);
    }
    write_all(&map)
}

/// Clear one book's grade for `phase`. Drops the whole entry if both slots end
/// up empty. No-op if absent.
pub fn clear(epub_id: &str, phase: &str) -> Result<(), String> {
    if !VALID_PHASES.contains(&phase) {
        return Err(format!("invalid phase: {phase}"));
    }
    let mut map = read_all();
    let Some(entry) = map.get_mut(epub_id) else { return Ok(()) };
    if phase == "translate" {
        entry.translate = None;
    } else {
        entry.polish = None;
    }
    if entry.translate.is_none() && entry.polish.is_none() {
        map.remove(epub_id);
    }
    write_all(&map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_all_at_missing_is_empty() {
        assert!(read_all_at(std::path::Path::new("/nonexistent/ratings.json")).is_empty());
    }

    #[test]
    fn parses_new_two_slot_shape() {
        let json = r#"{"b1":{
            "translate":{"rating":"very_good","rated_at":1.0,"model":"claude-opus-4-8","target_language":"Swedish"},
            "polish":{"rating":"good","rated_at":2.0,"model":"claude-sonnet-4-6","target_language":"Swedish"}
        }}"#;
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("ratings.json");
        std::fs::write(&p, json).unwrap();
        let m = read_all_at(&p);
        assert_eq!(m["b1"].translate.as_ref().unwrap().rating, "very_good");
        assert_eq!(m["b1"].polish.as_ref().unwrap().model.as_deref(), Some("claude-sonnet-4-6"));
    }

    #[test]
    fn migrates_legacy_flat_record_to_translate() {
        let json = r#"{"b2":{"rating":"good","rated_at":1.0,"model":"gpt-5.4","target_language":"German"}}"#;
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("ratings.json");
        std::fs::write(&p, json).unwrap();
        let m = read_all_at(&p);
        assert_eq!(m["b2"].translate.as_ref().unwrap().rating, "good");
        assert!(m["b2"].polish.is_none());
    }

    #[test]
    fn valid_constants() {
        assert!(VALID_RATINGS.contains(&"very_good"));
        assert!(!VALID_RATINGS.contains(&"excellent"));
        assert!(VALID_PHASES.contains(&"polish"));
        assert!(!VALID_PHASES.contains(&"critic"));
    }
}
