"""When the earlier volume overrules a setting the user just chose, say so.

The series merge is seed-wins by construction, and for entries that rule is
already visible: conflicts are reported so the editor can show them, on the
stated principle that "the earlier book wins" is only defensible when the user
can see what it decided (app/jobs.py, _apply_series_seed).

Single-value fields were outside that report — and they are the ones where it
matters most, because `formality` and `name_policy` are not extractions the seed
outranks by having been hand-edited. They are settings the user picked minutes
earlier on the translate screen, for this book, and then watched be replaced by
nothing at all.

The rule itself is unchanged: the seed still wins. Only the silence is fixed.
"""
from __future__ import annotations

import json

import pytest

from app.glossary import merge_series_glossary


def _merge(seed_extra, fresh_extra):
    seed = {"names": ["Corvian"], "terms": [], **seed_extra}
    fresh = {"names": ["Dorcas"], "terms": [], **fresh_extra}
    return merge_series_glossary(seed, fresh)


def test_an_overruled_naming_policy_is_reported() -> None:
    merged, report = _merge({"name_policy": "preserve"},
                            {"name_policy": "domesticate"})
    assert merged["name_policy"] == "preserve"        # the rule is unchanged
    assert [(o.field, o.kept, o.found) for o in report.overrides] == [
        ("name_policy", "preserve", "domesticate")]


def test_formality_is_reported_the_same_way() -> None:
    _merged, report = _merge({"formality": "formal"}, {"formality": "informal"})
    assert [(o.field, o.kept, o.found) for o in report.overrides] == [
        ("formality", "formal", "informal")]


def test_agreement_is_not_an_override() -> None:
    """Both volumes asked for the same thing — nothing was overruled, and a line
    saying otherwise would be noise on every volume of a consistent series."""
    _merged, report = _merge({"name_policy": "preserve"},
                             {"name_policy": "preserve"})
    assert report.overrides == []


def test_adopting_the_fresh_value_is_not_an_override() -> None:
    """Volume one predates the setting, so the fresh value is simply taken."""
    merged, report = _merge({}, {"name_policy": "domesticate"})
    assert merged["name_policy"] == "domesticate"
    assert report.overrides == []


def test_auto_this_volume_is_not_an_override() -> None:
    """The user left it on Auto: there is no choice to overrule, and the seed's
    carries over exactly as before."""
    merged, report = _merge({"name_policy": "preserve"}, {})
    assert merged["name_policy"] == "preserve"
    assert report.overrides == []


def test_a_carried_voice_profile_is_reported_without_dumping_it() -> None:
    """voice_profile is a dict. It is worth a mention — the user's Pass 1b ran
    and is not being used — but rendering two of them into a UI line is noise."""
    _merged, report = _merge(
        {"voice_profile": {"tone": "dry"}}, {"voice_profile": {"tone": "wry"}})
    assert [(o.field, o.kept, o.found) for o in report.overrides] == [
        ("voice_profile", "", "")]


def test_every_override_survives_the_json_the_ui_reads() -> None:
    """apply_series_seed writes the report to series_merge.json and the editor
    reads it back. A dataclass field that never reaches that file is invisible
    however carefully it was computed."""
    _merged, report = _merge(
        {"name_policy": "preserve", "formality": "formal"},
        {"name_policy": "domesticate", "formality": "informal"})
    payload = json.loads(json.dumps({
        "overrides": [{"field": o.field, "kept": o.kept, "found": o.found}
                      for o in report.overrides],
    }))
    assert payload["overrides"] == [
        {"field": "formality", "kept": "formal", "found": "informal"},
        {"field": "name_policy", "kept": "preserve", "found": "domesticate"},
    ]


def test_the_report_writer_carries_the_field(tmp_path) -> None:
    """The other half of that coupling, in the production writer rather than a
    hand-built dict: apply_series_seed must serialise `overrides`."""
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent / "app" / "jobs.py").read_text(
        encoding="utf-8")
    start = src.index("def apply_series_seed")
    body = src[start:src.index("\ndef ", start + 10)]
    assert '"overrides"' in body, (
        "apply_series_seed does not write overrides into series_merge.json — "
        "the editor cannot show what it never receives"
    )


# ── the UI half ─────────────────────────────────────────────────────────────
#
# Parsed from source: the repo has no JS test runner (see
# test_custom_endpoint_sub_selects). What these guard is the coupling, not the
# markup — a report field the panel never reads is the same silence as before.

def _main_ts() -> str:
    from pathlib import Path
    return (Path(__file__).resolve().parent.parent / "src" / "main.ts").read_text(
        encoding="utf-8")


def test_the_series_panel_renders_the_overrides() -> None:
    import re
    body = re.search(r"function buildSeriesMergePanel\(.*?\n\}", _main_ts(), re.S)
    assert body, "buildSeriesMergePanel not found"
    assert "report.overrides" in body.group(0), (
        "the panel ignores the overrides — the merge still overrules the user's "
        "setting silently, only now with the reason sitting unread on disk"
    )


def test_the_override_line_is_not_a_second_control() -> None:
    """Read-only on purpose: the Naming policy and Formality selects a few rows
    up are where the value changes, and applySeriesConflictChoices only knows
    how to write list fields — a radio here would look live and do nothing."""
    src = _main_ts()
    marker = "for (const o of report.overrides ?? []) {"
    assert marker in src, "the overrides loop is gone"
    i = src.index(marker) + len(marker) - 1
    depth, j = 0, i
    while j < len(src):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    loop = src[i:j]
    assert "input" not in loop and "radio" not in loop, (
        "the override line builds a control; it must state what happened and "
        "point at the select that already owns the value"
    )


@pytest.mark.parametrize("key", [
    "glossaryEdit.series.override.name_policy",
    "glossaryEdit.series.override.formality",
    "glossaryEdit.series.override.voice_profile",
    "glossaryEdit.series.overrideKept",
    "glossaryEdit.series.overrideKeptPlain",
])
def test_the_new_strings_exist(key) -> None:
    from pathlib import Path
    en = json.loads((Path(__file__).resolve().parent.parent / "src" / "i18n"
                     / "locales" / "en.json").read_text(encoding="utf-8"))
    assert key in en, f"{key} would render as the raw key"


def test_the_override_fields_all_have_a_label() -> None:
    """The panel builds its label key from the field name, so a field added to
    the merge's single-value list without a string renders as the key itself."""
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent / "app" / "glossary.py").read_text(
        encoding="utf-8")
    m = re.search(r'for single in \(([^)]*)\)', src)
    assert m, "the single-value carry list was not found"
    fields = re.findall(r'"([a-z_]+)"', m.group(1))
    assert fields, "could not parse the field list"
    en = json.loads((Path(__file__).resolve().parent.parent / "src" / "i18n"
                     / "locales" / "en.json").read_text(encoding="utf-8"))
    missing = [f for f in fields
               if f"glossaryEdit.series.override.{f}" not in en]
    assert missing == [], f"no UI label for: {missing}"
