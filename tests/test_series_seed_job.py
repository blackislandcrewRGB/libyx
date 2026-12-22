"""Seeding a run from an earlier volume's glossary (jobs.apply_series_seed).

The merge itself is covered in test_series_glossary_merge.py. These tests cover
the job-level contract: what lands on disk, what the editor gets to show, and
the two ways the seed is refused rather than silently dropped.
"""

import json

import pytest

from app.glossary import Glossary
from app.jobs import SeriesSeedError, apply_series_seed, resolve_series_seed
from app.storage import book_paths, save_meta


def _book(work_dir, epub_id, *, glossary=None, meta=None):
    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    save_meta(paths, {"epub_id": epub_id, "filename": f"{epub_id}.epub", **(meta or {})})
    if glossary is not None:
        paths.glossary.write_text(
            json.dumps(glossary, ensure_ascii=False), encoding="utf-8")
    return paths


@pytest.fixture
def work_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("app.storage.WORK_DIR", tmp_path)
    return tmp_path


VOLUME_ONE = {
    "names": ["Corvian", "Dorcas"],
    "terms": [{"term": "atramen", "description": "a colour",
               "suggested_translation": "atramen"}],
    "character_voices": [{"name": "Corvian", "speech_traits": "formal",
                          "register": "high"}],
    "voice_profile": {"tone": "elegiac", "register": "high",
                      "narrator_pov": "first", "sentence_rhythm": "long"},
    "formality": "formal",
    "schema_version": "2.0",
}


def test_merged_glossary_lands_on_disk_and_validates(work_dir):
    _book(work_dir, "vol1", glossary=VOLUME_ONE, meta={"target_language": "Swedish"})
    vol2 = _book(work_dir, "vol2")

    merged = apply_series_seed(vol2, "vol1", {
        "names": ["Corvian", "Baldanders"],
        "terms": [{"term": "notules", "description": "a creature",
                   "suggested_translation": "notuler"}],
    }, "Swedish")

    on_disk = json.loads(vol2.glossary.read_text(encoding="utf-8"))
    assert on_disk == merged
    assert on_disk["names"] == ["Corvian", "Dorcas", "Baldanders"]
    assert [t["term"] for t in on_disk["terms"]] == ["atramen", "notules"]
    # Voice and formality ride along — that is half of what the feature promises.
    assert on_disk["voice_profile"]["tone"] == "elegiac"
    assert on_disk["formality"] == "formal"
    Glossary.model_validate(on_disk)


def test_the_report_records_what_the_editor_has_to_show(work_dir):
    _book(work_dir, "vol1", glossary=VOLUME_ONE,
          meta={"target_language": "Swedish", "title": "The Shadow of the Warden"})
    vol2 = _book(work_dir, "vol2")

    apply_series_seed(vol2, "vol1", {
        "names": ["Baldanders"],
        "terms": [{"term": "atramen", "description": "a colour",
                   "suggested_translation": "atramen (mörksvart)"}],
    }, "Swedish")

    report = json.loads(vol2.series_merge.read_text(encoding="utf-8"))
    assert report["seed_epub_id"] == "vol1"
    assert report["seed_title"] == "The Shadow of the Warden"
    assert report["total_carried"] > 0 and report["total_added"] == 1
    assert report["conflicts"] == [{
        "field": "terms", "key": "atramen",
        "kept": "atramen", "found": "atramen (mörksvart)",
    }]


def test_no_report_conflicts_when_the_volumes_agree(work_dir):
    _book(work_dir, "vol1", glossary=VOLUME_ONE, meta={"target_language": "Swedish"})
    vol2 = _book(work_dir, "vol2")
    apply_series_seed(vol2, "vol1", {"names": ["Baldanders"], "terms": []}, "Swedish")
    assert json.loads(vol2.series_merge.read_text(encoding="utf-8"))["conflicts"] == []


# ── Refusals: never silently fall back to a from-scratch glossary ───────────

def test_a_missing_seed_glossary_is_refused(work_dir):
    _book(work_dir, "vol1", meta={"target_language": "Swedish"})   # no glossary.json
    with pytest.raises(SeriesSeedError):
        resolve_series_seed("vol1", "Swedish")


def test_an_unregistered_seed_is_refused(work_dir):
    with pytest.raises(SeriesSeedError):
        resolve_series_seed("nope", "Swedish")


def test_a_seed_from_another_language_is_refused(work_dir):
    # The schema holds target-language wordings and no record of which language
    # they are, so this would inject Swedish into an Italian prompt unnoticed.
    _book(work_dir, "vol1", glossary=VOLUME_ONE, meta={"target_language": "Swedish"})
    with pytest.raises(SeriesSeedError) as excinfo:
        resolve_series_seed("vol1", "Italian")
    assert "Swedish" in str(excinfo.value) and "Italian" in str(excinfo.value)


def test_language_matching_ignores_case_and_padding(work_dir):
    _book(work_dir, "vol1", glossary=VOLUME_ONE, meta={"target_language": " swedish "})
    assert resolve_series_seed("vol1", "Swedish")["names"] == ["Corvian", "Dorcas"]


def test_a_seed_with_no_recorded_language_is_allowed(work_dir):
    # Books translated before target_language was persisted have none. Refusing
    # would lock them out of the feature permanently; the picker warns instead.
    _book(work_dir, "vol1", glossary=VOLUME_ONE)
    assert resolve_series_seed("vol1", "Italian")["formality"] == "formal"


def test_a_schema_invalid_seed_is_refused(work_dir):
    _book(work_dir, "vol1", glossary={"names": "not-a-list"},
          meta={"target_language": "Swedish"})
    with pytest.raises(SeriesSeedError):
        resolve_series_seed("vol1", "Swedish")


def test_an_unwritable_report_does_not_fail_the_run(work_dir, monkeypatch):
    # The merge is on disk and the run is paid for; only the editor's display of
    # it would be lost. Never fail the run over a report file.
    _book(work_dir, "vol1", glossary=VOLUME_ONE, meta={"target_language": "Swedish"})
    vol2 = _book(work_dir, "vol2")

    real_write = __import__("app.jobs", fromlist=["write_text_atomic"]).write_text_atomic

    def _fail_on_report(path, *args, **kwargs):
        if path.name == "series_merge.json":
            raise OSError("disk full")
        return real_write(path, *args, **kwargs)

    monkeypatch.setattr("app.jobs.write_text_atomic", _fail_on_report)
    merged = apply_series_seed(vol2, "vol1", {"names": ["Baldanders"]}, "Swedish")
    assert "Baldanders" in merged["names"]
    assert vol2.glossary.exists()
    assert not vol2.series_merge.exists()


# ── Carry-over only (Auto-glossary off) ─────────────────────────────────────

def test_carry_over_with_no_fresh_extraction_copies_the_seed(work_dir):
    # What "Part of a series" + Auto-glossary off produces: the earlier volume's
    # glossary, verbatim, with nothing read from this book and nothing charged.
    _book(work_dir, "vol1", glossary=VOLUME_ONE, meta={"target_language": "Swedish"})
    vol2 = _book(work_dir, "vol2")

    merged = apply_series_seed(vol2, "vol1", None, "Swedish")

    assert merged["names"] == VOLUME_ONE["names"]
    assert [t["term"] for t in merged["terms"]] == ["atramen"]
    assert merged["voice_profile"] == VOLUME_ONE["voice_profile"]
    assert merged["formality"] == "formal"
    Glossary.model_validate(merged)


def test_carry_over_only_reports_nothing_added_and_no_conflicts(work_dir):
    _book(work_dir, "vol1", glossary=VOLUME_ONE, meta={"target_language": "Swedish"})
    vol2 = _book(work_dir, "vol2")
    apply_series_seed(vol2, "vol1", None, "Swedish")

    report = json.loads(vol2.series_merge.read_text(encoding="utf-8"))
    assert report["total_added"] == 0
    assert report["conflicts"] == []
    # There is still something to show: what came across.
    assert report["total_carried"] > 0
