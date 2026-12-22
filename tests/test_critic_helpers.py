"""Tests for app.critic helpers — decision matrix, payload validation,
suggestion normalisation, and CriticConfig env-var reading per
CRITIC_PROMPT_DESIGN.md §2.3 + §2.4.

Pure-function tests; no LLM calls. Run as part of the standard suite.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from app.critic import (
    CRITIC_FILE_SCHEMA_VERSION,
    CRITIC_ISSUE_TYPES,
    CRITIC_PROMPT_VERSION,
    CRITIC_SEVERITIES,
    CriticIssue,
    CriticResult,
    critic_config,
    critic_decision,
    critic_decision_reason,
    load_persisted_critic,
    persist_critic,
    render_critic_feedback,
    validate_critic_payload,
)


# ── Test fixture: minimal BookPaths-shaped dataclass ─────────────────


@dataclass
class _StubPaths:
    """Duck-typed stand-in for app.storage.BookPaths.

    persist_critic / load_persisted_critic only need .polish_chapters
    (a Path). Avoids importing the full BookPaths just to test the
    persistence helpers.
    """
    polish_chapters: Path


# ── critic_decision: full beslutsmatris ──────────────────────────────


@pytest.mark.parametrize(
    "crit,mod,minr,expected",
    [
        # Empty: skip
        (0, 0, 0, "skip"),
        # 25/5/1 scoring — threshold 5
        (0, 0, 1, "skip"),    # score=1 → skip
        (0, 0, 4, "skip"),    # score=4 → skip
        (0, 0, 5, "polish"),  # score=5 → polish
        # 1+ moderate: score ≥ 5 always
        (0, 1, 0, "polish"),
        (0, 1, 5, "polish"),
        (0, 2, 0, "polish"),
        (0, 3, 0, "polish"),
        (0, 5, 0, "polish"),
        (0, 10, 5, "polish"),
        # Any critical: polish regardless
        (1, 0, 0, "polish"),
        (1, 5, 5, "polish"),
        (3, 0, 0, "polish"),
    ],
)
def test_critic_decision_matrix(crit, mod, minr, expected):
    summary = {"critical": crit, "moderate": mod, "minor": minr}
    assert critic_decision(summary) == expected


def test_critic_decision_handles_missing_keys():
    """severity_summary may have missing keys — missing → 0."""
    assert critic_decision({}) == "skip"
    assert critic_decision({"critical": 1}) == "polish"


# ── Helpers ──────────────────────────────────────────────────────────


def _well_formed_payload() -> dict:
    return {
        "issues": [
            {
                "span": "Han sträckte sig efter glaset och kände hur",
                "issue_type": "literalism",
                "severity": "moderate",
                "explanation": "Calque of English idiom.",
                "suggestion": "Use Swedish equivalent.",
            },
            {
                "span": "Hon såg på honom med sina ögon",
                "issue_type": "awkward_prose",
                "severity": "minor",
                "explanation": "Pronoun overuse.",
            },
        ],
        "severity_summary": {"critical": 0, "moderate": 1, "minor": 1},
    }


# ── validate_critic_payload: well-formed input → CriticResult ────────


def test_validate_well_formed_payload_returns_critic_result():
    result = validate_critic_payload(
        _well_formed_payload(),
        critic_model="claude-haiku-4-5-20251001",
        timestamp="2026-05-06T12:00:00Z",
    )
    assert result is not None
    assert isinstance(result, CriticResult)
    assert len(result.issues) == 2
    assert result.issues[0].issue_type == "literalism"
    assert result.issues[0].severity == "moderate"
    assert result.issues[0].suggestion == "Use Swedish equivalent."
    assert result.issues[1].suggestion is None  # missing key normalised
    assert result.severity_summary == {"critical": 0, "moderate": 1, "minor": 1}
    assert result.decision == "polish"  # 1 moderate → polish försiktighet
    assert result.critic_model == "claude-haiku-4-5-20251001"
    assert result.timestamp == "2026-05-06T12:00:00Z"


def test_validate_empty_issues_returns_skip_decision():
    payload = {
        "issues": [],
        "severity_summary": {"critical": 0, "moderate": 0, "minor": 0},
    }
    result = validate_critic_payload(payload, critic_model="m", timestamp="t")
    assert result is not None
    assert result.issues == []
    assert result.decision == "skip"


# ── severity_summary mismatch is non-fatal ───────────────────────────


def test_validate_severity_summary_mismatch_recomputes(caplog):
    payload = _well_formed_payload()
    payload["severity_summary"] = {"critical": 5, "moderate": 0, "minor": 0}  # wrong
    with caplog.at_level("WARNING"):
        result = validate_critic_payload(
            payload,
            critic_model="m",
            timestamp="t",
        )
    assert result is not None
    assert result.severity_summary == {"critical": 0, "moderate": 1, "minor": 1}
    assert result.decision == "polish"  # 1 moderate via recompute
    assert any(
        "severity_summary mismatch" in rec.getMessage()
        for rec in caplog.records
    )


def test_validate_severity_summary_missing_recomputes(caplog):
    payload = _well_formed_payload()
    del payload["severity_summary"]
    with caplog.at_level("WARNING"):
        result = validate_critic_payload(payload, critic_model="m", timestamp="t")
    assert result is not None
    assert result.severity_summary == {"critical": 0, "moderate": 1, "minor": 1}


# ── glossary_violation removed (D-139) ───────────────────────────────


def test_glossary_violation_issue_is_dropped():
    """glossary_violation is no longer a valid issue type — a model that
    still emits one has it dropped, and the rest of the payload survives.
    Prevents the false-positive class (valid localizations flagged as
    'violations') from reaching the report, afterword, or polish guidance."""
    payload = {
        "issues": [
            {"issue_type": "glossary_violation", "severity": "moderate",
             "explanation": "'The Watcher' rendered as 'Ögat'."},
            {"issue_type": "mistranslation", "severity": "minor",
             "explanation": "A real issue."},
        ],
        "severity_summary": {"critical": 0, "moderate": 1, "minor": 1},
    }
    result = validate_critic_payload(payload, critic_model="m", timestamp="t")
    assert result is not None
    assert [i.issue_type for i in result.issues] == ["mistranslation"]
    assert result.severity_summary == {"critical": 0, "moderate": 0, "minor": 1}


def test_only_glossary_violation_yields_no_signal():
    """A payload of nothing but glossary_violation drops to no usable
    signal → None (caller falls back to polish-without-feedback)."""
    payload = {
        "issues": [
            {"issue_type": "glossary_violation", "severity": "critical",
             "explanation": "'Despair' rendered as 'Förtvivlan'."},
        ],
        "severity_summary": {"critical": 1, "moderate": 0, "minor": 0},
    }
    result = validate_critic_payload(payload, critic_model="m", timestamp="t")
    assert result is None


# ── Partial salvage: drop bad issues, keep the valid ones ────────────


def test_validate_invalid_issue_type_drops_only_that_issue():
    # Issue 0 has an invented issue_type → dropped. Issue 1 is valid →
    # kept. The whole payload is no longer discarded.
    payload = _well_formed_payload()
    payload["issues"][0]["issue_type"] = "totally_made_up"
    result = validate_critic_payload(payload, critic_model="m", timestamp="t")
    assert result is not None
    assert len(result.issues) == 1
    assert result.issues[0].issue_type == "awkward_prose"
    assert result.decision == "polish"
    assert result.decision_reason == "critic_partial"


def test_validate_invalid_severity_drops_only_that_issue():
    payload = _well_formed_payload()
    payload["issues"][0]["severity"] = "catastrophic"
    result = validate_critic_payload(payload, critic_model="m", timestamp="t")
    assert result is not None
    assert len(result.issues) == 1
    assert result.issues[0].severity == "minor"
    assert result.decision == "polish"
    assert result.decision_reason == "critic_partial"


def test_validate_missing_required_field_drops_only_that_issue():
    payload = _well_formed_payload()
    del payload["issues"][0]["explanation"]
    result = validate_critic_payload(payload, critic_model="m", timestamp="t")
    assert result is not None
    assert len(result.issues) == 1
    assert result.issues[0].issue_type == "awkward_prose"
    assert result.decision_reason == "critic_partial"


def test_validate_partial_salvage_forces_polish_over_skip():
    # The single surviving issue is a lone minor — critic_decision would
    # route that to "skip" (score=1 < 5). Salvage must override this:
    # the critic clearly found problems, we just could not parse them all.
    payload = _well_formed_payload()
    payload["issues"][0]["severity"] = "catastrophic"  # the moderate one
    result = validate_critic_payload(payload, critic_model="m", timestamp="t")
    assert result is not None
    assert result.severity_summary == {"critical": 0, "moderate": 0, "minor": 1}
    assert result.decision == "polish"  # forced, not computed


def test_validate_all_issues_invalid_returns_none():
    # Every issue malformed → no salvageable signal → None, caller falls
    # back to polish-without-feedback.
    payload = _well_formed_payload()
    payload["issues"][0]["severity"] = "catastrophic"
    payload["issues"][1]["issue_type"] = "totally_made_up"
    assert validate_critic_payload(
        payload, critic_model="m", timestamp="t",
    ) is None


def test_validate_salvage_logs_dropped_issue(caplog):
    payload = _well_formed_payload()
    payload["issues"][0]["severity"] = "catastrophic"
    with caplog.at_level("WARNING"):
        validate_critic_payload(payload, critic_model="m", timestamp="t")
    assert any(
        "invalid severity 'catastrophic'" in rec.getMessage()
        for rec in caplog.records
    )


def test_validate_non_string_span_treated_as_none():
    # span is optional — a non-string value is tolerated and set to None
    # rather than invalidating the whole payload.
    payload = _well_formed_payload()
    payload["issues"][0]["span"] = 42
    result = validate_critic_payload(payload, critic_model="m", timestamp="t")
    assert result is not None
    assert result.issues[0].span is None


def test_validate_non_list_issues_returns_none():
    assert validate_critic_payload(
        {"issues": "not a list", "severity_summary": {}},
        critic_model="m", timestamp="t",
    ) is None


def test_validate_non_dict_data_returns_none():
    assert validate_critic_payload(None, critic_model="m", timestamp="t") is None
    assert validate_critic_payload(
        "not a dict", critic_model="m", timestamp="t",  # type: ignore[arg-type]
    ) is None
    assert validate_critic_payload(
        [{"issues": []}], critic_model="m", timestamp="t",  # type: ignore[arg-type]
    ) is None


def test_validate_non_dict_issue_returns_none():
    payload = {
        "issues": ["not an issue dict"],
        "severity_summary": {"critical": 0, "moderate": 0, "minor": 0},
    }
    assert validate_critic_payload(
        payload, critic_model="m", timestamp="t",
    ) is None


# ── suggestion normalisation: omitted/null/"" → None ─────────────────


def _minimal_issue() -> dict:
    return {
        "issue_type": "literalism",
        "severity": "minor",
        "explanation": "y",
    }


def _minimal_payload(issue: dict) -> dict:
    return {
        "issues": [issue],
        "severity_summary": {"critical": 0, "moderate": 0, "minor": 1},
    }


def test_suggestion_missing_key_normalises_to_none():
    result = validate_critic_payload(
        _minimal_payload(_minimal_issue()),
        critic_model="m", timestamp="t",
    )
    assert result is not None
    assert result.issues[0].suggestion is None


def test_suggestion_null_normalises_to_none():
    issue = _minimal_issue()
    issue["suggestion"] = None
    result = validate_critic_payload(
        _minimal_payload(issue), critic_model="m", timestamp="t",
    )
    assert result is not None
    assert result.issues[0].suggestion is None


def test_suggestion_empty_string_normalises_to_none():
    issue = _minimal_issue()
    issue["suggestion"] = ""
    result = validate_critic_payload(
        _minimal_payload(issue), critic_model="m", timestamp="t",
    )
    assert result is not None
    assert result.issues[0].suggestion is None


def test_suggestion_non_empty_string_kept():
    issue = _minimal_issue()
    issue["suggestion"] = "fix it like this"
    result = validate_critic_payload(
        _minimal_payload(issue), critic_model="m", timestamp="t",
    )
    assert result is not None
    assert result.issues[0].suggestion == "fix it like this"


def test_suggestion_other_type_returns_none():
    """False, 0, list, dict are all malformed."""
    for bad in (False, 0, [], {}, 123):
        issue = _minimal_issue()
        issue["suggestion"] = bad
        assert validate_critic_payload(
            _minimal_payload(issue), critic_model="m", timestamp="t",
        ) is None, f"Expected None for suggestion={bad!r}"


# ── CriticConfig env-var reading ─────────────────────────────────────


@pytest.fixture
def clean_env(monkeypatch):
    """Clear all LIBYX_CRITIC_* env-vars so default-resolution tests
    aren't contaminated by the developer's shell."""
    for key in (
        "LIBYX_CRITIC_MODEL",
        "LIBYX_CRITIC_MIN_BLOCKS",
        "LIBYX_CRITIC_MIN_CHARS",
        "LIBYX_CRITIC_MINOR_POLISH",
        "LIBYX_CRITIC_DISABLE",
    ):
        monkeypatch.delenv(key, raising=False)


def test_critic_config_defaults(clean_env):
    cfg = critic_config()
    assert cfg.model == "claude-haiku-4-5-20251001"
    assert cfg.min_blocks == 3
    assert cfg.min_chars == 1500
    assert cfg.disabled is False


def test_critic_config_overrides(monkeypatch):
    monkeypatch.setenv("LIBYX_CRITIC_MODEL", "custom-model")
    monkeypatch.setenv("LIBYX_CRITIC_MIN_BLOCKS", "5")
    monkeypatch.setenv("LIBYX_CRITIC_MIN_CHARS", "2500")
    monkeypatch.setenv("LIBYX_CRITIC_DISABLE", "1")
    cfg = critic_config()
    assert cfg.model == "custom-model"
    assert cfg.min_blocks == 5
    assert cfg.min_chars == 2500
    assert cfg.disabled is True


def test_critic_config_invalid_int_falls_back_to_default(monkeypatch, caplog):
    monkeypatch.setenv("LIBYX_CRITIC_MIN_BLOCKS", "not-a-number")
    with caplog.at_level("WARNING"):
        cfg = critic_config()
    assert cfg.min_blocks == 3  # default
    assert any("LIBYX_CRITIC_MIN_BLOCKS" in rec.getMessage() for rec in caplog.records)


def test_critic_config_empty_string_treated_as_unset(monkeypatch):
    monkeypatch.setenv("LIBYX_CRITIC_MIN_BLOCKS", "")
    monkeypatch.setenv("LIBYX_CRITIC_DISABLE", "")
    cfg = critic_config()
    assert cfg.min_blocks == 3
    assert cfg.disabled is False


def test_critic_config_bool_only_one_means_true(monkeypatch):
    """LIBYX_CRITIC_DISABLE accepts "1" specifically; "true", "yes" etc.
    are NOT truthy, matching app.llm_cache.cache_debug_enabled() pattern."""
    monkeypatch.setenv("LIBYX_CRITIC_DISABLE", "true")
    assert critic_config().disabled is False
    monkeypatch.setenv("LIBYX_CRITIC_DISABLE", "yes")
    assert critic_config().disabled is False
    monkeypatch.setenv("LIBYX_CRITIC_DISABLE", "1")
    assert critic_config().disabled is True


# ── Constants sanity ─────────────────────────────────────────────────


def test_constants_have_expected_values():
    assert len(CRITIC_ISSUE_TYPES) == 10
    assert len(CRITIC_SEVERITIES) == 3
    assert set(CRITIC_SEVERITIES) == {"minor", "moderate", "critical"}
    assert "literalism" in CRITIC_ISSUE_TYPES
    assert "voice_drift" in CRITIC_ISSUE_TYPES
    assert "dialogue_flat" in CRITIC_ISSUE_TYPES
    # glossary_violation removed in D-139 (noise — flagged valid localizations).
    assert "glossary_violation" not in CRITIC_ISSUE_TYPES
    assert "mistranslation" in CRITIC_ISSUE_TYPES
    assert "omission" in CRITIC_ISSUE_TYPES
    assert "addition" in CRITIC_ISSUE_TYPES


def test_critic_prompt_version_is_int():
    assert isinstance(CRITIC_PROMPT_VERSION, int)
    assert CRITIC_PROMPT_VERSION >= 1


# ── CriticIssue / CriticResult round-trip ────────────────────────────


def test_critic_issue_defaults():
    issue = CriticIssue(issue_type="literalism", severity="minor", explanation="y")
    assert issue.suggestion is None
    assert issue.span is None


def test_critic_result_construction():
    result = CriticResult(
        issues=[],
        severity_summary={"critical": 0, "moderate": 0, "minor": 0},
        decision="skip",
        decision_reason="clean",
        critic_model="m",
        timestamp="t",
    )
    assert result.raw_response_truncated is None
    assert result.issues == []


# ── critic_decision_reason: parallel to critic_decision ──────────────


@pytest.mark.parametrize(
    "crit,mod,minr,expected",
    [
        # All zero → clean
        (0, 0, 0, "clean"),
        # Only minors — <5 → only_minors, ≥5 → minor_accumulation
        (0, 0, 1, "only_minors"),
        (0, 0, 4, "only_minors"),
        (0, 0, 5, "minor_accumulation"),
        (0, 0, 10, "minor_accumulation"),
        # Moderate counts
        (0, 1, 0, "moderate_1"),
        (0, 2, 5, "moderate_2"),
        (0, 3, 0, "moderate_3"),
        (0, 11, 7, "moderate_11"),
        # Critical wins regardless
        (1, 0, 0, "critical_1"),
        (1, 5, 5, "critical_1"),
        (3, 0, 0, "critical_3"),
        (8, 11, 7, "critical_8"),
    ],
)
def test_critic_decision_reason_matrix(crit, mod, minr, expected):
    summary = {"critical": crit, "moderate": mod, "minor": minr}
    assert critic_decision_reason(summary) == expected


def test_validate_payload_sets_decision_reason():
    """validate_critic_payload should populate decision_reason from
    critic_decision_reason on the recomputed severity_summary."""
    payload = _well_formed_payload()  # 1 moderate + 1 minor → "moderate_1"
    result = validate_critic_payload(payload, critic_model="m", timestamp="t")
    assert result is not None
    assert result.decision_reason == "moderate_1"


# ── Persistence: round-trip + version handling ───────────────────────


def _make_paths(tmp_path: Path) -> _StubPaths:
    return _StubPaths(polish_chapters=tmp_path / "polish_chapters")


def _sample_result(suggestion: str | None = "fix it") -> CriticResult:
    """Build a CriticResult with one of each severity for round-trip tests."""
    return CriticResult(
        issues=[
            CriticIssue(
                span="Han lyfte glaset och drack långsamt",
                issue_type="literalism",
                severity="critical",
                explanation="A calque from English.",
                suggestion=suggestion,
            ),
            CriticIssue(
                span=None,
                issue_type="awkward_prose",
                severity="moderate",
                explanation="Pronoun overuse.",
                suggestion=None,  # explicit None → omitted in JSON
            ),
            CriticIssue(
                issue_type="lost_subtext",
                severity="minor",
                explanation="Lost irony.",
            ),
        ],
        severity_summary={"critical": 1, "moderate": 1, "minor": 1},
        decision="polish",
        decision_reason="critical_1",
        critic_model="claude-haiku-4-5-20251001",
        timestamp="2026-05-06T12:00:00Z",
        raw_response_truncated="(raw model output excerpt)",
    )


def test_persist_then_load_round_trip(tmp_path):
    paths = _make_paths(tmp_path)
    result = _sample_result()

    persist_critic(paths, "ch_03", result, chapter_id="c03")

    file_path = paths.polish_chapters / "ch_03.critic.json"
    assert file_path.exists()
    on_disk = json.loads(file_path.read_text(encoding="utf-8"))
    assert on_disk["schema_version"] == CRITIC_FILE_SCHEMA_VERSION
    assert on_disk["critic_prompt_version"] == CRITIC_PROMPT_VERSION
    assert on_disk["chapter_id"] == "c03"
    issues_on_disk = on_disk["issues"]
    # span: non-None kept, None omitted
    assert issues_on_disk[0]["span"] == "Han lyfte glaset och drack långsamt"
    assert "span" not in issues_on_disk[1]   # None → omitted
    assert "span" not in issues_on_disk[2]   # default None → omitted
    # suggestion: non-None kept, None omitted
    assert "suggestion" in issues_on_disk[0]
    assert "suggestion" not in issues_on_disk[1]
    assert "suggestion" not in issues_on_disk[2]

    loaded = load_persisted_critic(paths, "ch_03")
    assert loaded is not None
    assert loaded.decision == result.decision
    assert loaded.decision_reason == result.decision_reason
    assert loaded.critic_model == result.critic_model
    assert loaded.timestamp == result.timestamp
    assert loaded.severity_summary == result.severity_summary
    assert loaded.raw_response_truncated == result.raw_response_truncated
    assert len(loaded.issues) == 3
    assert loaded.issues[0].span == "Han lyfte glaset och drack långsamt"
    assert loaded.issues[1].span is None
    assert loaded.issues[2].span is None
    assert loaded.issues[0].suggestion == "fix it"
    assert loaded.issues[1].suggestion is None
    assert loaded.issues[2].suggestion is None


def test_persist_creates_polish_chapters_dir(tmp_path):
    """When polish_chapters doesn't exist, persist creates it (mkdir parents)."""
    paths = _StubPaths(polish_chapters=tmp_path / "missing" / "polish_chapters")
    assert not paths.polish_chapters.exists()
    persist_critic(paths, "ch", _sample_result(), chapter_id="ch")
    assert paths.polish_chapters.exists()
    assert (paths.polish_chapters / "ch.critic.json").exists()


def test_persist_failure_does_not_raise(monkeypatch, tmp_path, caplog):
    """If json.dumps blows up, persist logs warning but returns None."""
    paths = _make_paths(tmp_path)
    paths.polish_chapters.mkdir(parents=True)

    def _broken_dumps(*args, **kwargs):
        raise ValueError("simulated serialization failure")

    monkeypatch.setattr("app.critic.json.dumps", _broken_dumps)
    with caplog.at_level("WARNING"):
        # Must not raise.
        persist_critic(paths, "ch", _sample_result(), chapter_id="ch")
    assert any("persist_critic" in rec.getMessage() for rec in caplog.records)
    assert not (paths.polish_chapters / "ch.critic.json").exists()


def test_load_missing_file_returns_none_silently(tmp_path, caplog):
    """A missing file is the most common case (resume on a fresh chapter)
    and must NOT log a warning — too noisy."""
    paths = _make_paths(tmp_path)
    paths.polish_chapters.mkdir(parents=True)
    with caplog.at_level("WARNING"):
        result = load_persisted_critic(paths, "nonexistent")
    assert result is None
    assert not any(
        "load_persisted_critic" in rec.getMessage() for rec in caplog.records
    )


def test_load_wrong_schema_version_returns_none_with_warning(tmp_path, caplog):
    paths = _make_paths(tmp_path)
    paths.polish_chapters.mkdir(parents=True)
    bad_payload = {
        "schema_version": 999,
        "critic_model": "x", "critic_prompt_version": CRITIC_PROMPT_VERSION,
        "timestamp": "t", "chapter_id": "c", "decision": "skip",
        "decision_reason": "clean",
        "issues": [], "severity_summary": {"critical": 0, "moderate": 0, "minor": 0},
        "raw_response_truncated": None,
    }
    (paths.polish_chapters / "c.critic.json").write_text(
        json.dumps(bad_payload), encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        result = load_persisted_critic(paths, "c")
    assert result is None
    assert any(
        "schema_version" in rec.getMessage() for rec in caplog.records
    )


def test_load_wrong_prompt_version_returns_none_with_warning(tmp_path, caplog):
    paths = _make_paths(tmp_path)
    paths.polish_chapters.mkdir(parents=True)
    bad_payload = {
        "schema_version": CRITIC_FILE_SCHEMA_VERSION,
        "critic_model": "x", "critic_prompt_version": CRITIC_PROMPT_VERSION + 999,
        "timestamp": "t", "chapter_id": "c", "decision": "skip",
        "decision_reason": "clean",
        "issues": [], "severity_summary": {"critical": 0, "moderate": 0, "minor": 0},
        "raw_response_truncated": None,
    }
    (paths.polish_chapters / "c.critic.json").write_text(
        json.dumps(bad_payload), encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        result = load_persisted_critic(paths, "c")
    assert result is None
    assert any(
        "critic_prompt_version" in rec.getMessage() for rec in caplog.records
    )


def test_load_corrupt_json_returns_none_with_warning(tmp_path, caplog):
    paths = _make_paths(tmp_path)
    paths.polish_chapters.mkdir(parents=True)
    (paths.polish_chapters / "c.critic.json").write_text(
        "{not valid json,", encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        result = load_persisted_critic(paths, "c")
    assert result is None
    assert any(
        "unreadable" in rec.getMessage() for rec in caplog.records
    )


def test_load_missing_required_field_returns_none_with_warning(tmp_path, caplog):
    """Defensive: even with a current schema_version + prompt_version,
    if a required field is missing, fall back to None (treat as missing)."""
    paths = _make_paths(tmp_path)
    paths.polish_chapters.mkdir(parents=True)
    bad_payload = {
        "schema_version": CRITIC_FILE_SCHEMA_VERSION,
        "critic_model": "x", "critic_prompt_version": CRITIC_PROMPT_VERSION,
        # missing timestamp, decision, etc.
        "issues": [],
    }
    (paths.polish_chapters / "c.critic.json").write_text(
        json.dumps(bad_payload), encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        result = load_persisted_critic(paths, "c")
    assert result is None
    assert any(
        "missing/invalid field" in rec.getMessage() for rec in caplog.records
    )


def test_load_non_dict_issue_entry_returns_none(tmp_path, caplog):
    """A corrupt file whose issues array contains a non-dict entry must be
    treated as missing, not crash the polish resume path. Regression: the
    except tuple lacked AttributeError, so `raw_iss.get(...)` on a str
    escaped the loader and propagated into the polish job."""
    paths = _make_paths(tmp_path)
    paths.polish_chapters.mkdir(parents=True)
    bad_payload = {
        "schema_version": CRITIC_FILE_SCHEMA_VERSION,
        "critic_model": "x", "critic_prompt_version": CRITIC_PROMPT_VERSION,
        "timestamp": "2026-07-02T00:00:00Z",
        "decision": "polish", "decision_reason": "clean",
        "issues": ["garbage-not-a-dict"],
        "severity_summary": {"critical": 0, "moderate": 0, "minor": 0},
    }
    (paths.polish_chapters / "c.critic.json").write_text(
        json.dumps(bad_payload), encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        result = load_persisted_critic(paths, "c")
    assert result is None


def test_load_non_mapping_severity_summary_returns_none(tmp_path, caplog):
    """severity_summary as a bare string raises ValueError from dict(); the
    loader must swallow it and return None like any other corrupt shape."""
    paths = _make_paths(tmp_path)
    paths.polish_chapters.mkdir(parents=True)
    bad_payload = {
        "schema_version": CRITIC_FILE_SCHEMA_VERSION,
        "critic_model": "x", "critic_prompt_version": CRITIC_PROMPT_VERSION,
        "timestamp": "2026-07-02T00:00:00Z",
        "decision": "polish", "decision_reason": "clean",
        "issues": [],
        "severity_summary": "corrupt",
    }
    (paths.polish_chapters / "c.critic.json").write_text(
        json.dumps(bad_payload), encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        result = load_persisted_critic(paths, "c")
    assert result is None


def test_load_ignores_leftover_tmp_file(tmp_path):
    """If a worker crashed mid-write, only `<sid>.critic.json.tmp` exists
    (no canonical `<sid>.critic.json`). load must return None as if the
    file doesn't exist — atomic-write semantics preserved."""
    paths = _make_paths(tmp_path)
    paths.polish_chapters.mkdir(parents=True)
    # Simulate mid-write crash: .tmp present, canonical absent.
    tmp_file = paths.polish_chapters / "ch.critic.json.tmp"
    tmp_file.write_text(json.dumps({"partial": True}), encoding="utf-8")
    assert tmp_file.exists()
    canonical = paths.polish_chapters / "ch.critic.json"
    assert not canonical.exists()
    assert load_persisted_critic(paths, "ch") is None


def test_persist_preserves_all_decision_reason_values(tmp_path):
    """All decision_reason values must round-trip cleanly."""
    paths = _make_paths(tmp_path)
    reasons = [
        ("clean",              "skip"),
        ("only_minors",        "skip"),
        ("minor_accumulation", "polish"),
        ("moderate_1",         "polish"),
        ("moderate_5",         "polish"),
        ("critical_1",         "polish"),
        ("too_short",          "skip"),
        ("critic_failed",      "polish"),
        ("critic_partial",     "polish"),
        ("disabled",           "polish"),
    ]
    for reason, decision in reasons:
        result = CriticResult(
            issues=[],
            severity_summary={"critical": 0, "moderate": 0, "minor": 0},
            decision=decision,
            decision_reason=reason,
            critic_model="m",
            timestamp="t",
            raw_response_truncated=None,
        )
        persist_critic(paths, f"ch_{reason}", result, chapter_id="x")
        loaded = load_persisted_critic(paths, f"ch_{reason}")
        assert loaded is not None, f"round-trip failed for reason={reason}"
        assert loaded.decision_reason == reason
        assert loaded.decision == decision


# ── render_critic_feedback ───────────────────────────────────────────


def test_render_critic_feedback_returns_none_for_none_input():
    assert render_critic_feedback(None) is None


def test_render_critic_feedback_returns_none_for_skip_decision():
    result = CriticResult(
        issues=[CriticIssue(issue_type="literalism", severity="minor", explanation="y")],
        severity_summary={"critical": 0, "moderate": 0, "minor": 1},
        decision="skip",
        decision_reason="only_minors",
        critic_model="m", timestamp="t",
    )
    # Even with issues, skip decision means polish shouldn't run at all
    # — render returns None defensively.
    assert render_critic_feedback(result) is None


def test_render_critic_feedback_returns_none_for_polish_with_no_issues():
    """critic_failed fallback: decision=polish but issues=[]."""
    result = CriticResult(
        issues=[],
        severity_summary={"critical": 0, "moderate": 0, "minor": 0},
        decision="polish",
        decision_reason="critic_failed",
        critic_model="m", timestamp="t",
    )
    assert render_critic_feedback(result) is None


def test_render_critic_feedback_renders_issues_with_suggestions():
    result = CriticResult(
        issues=[
            CriticIssue(
                span="Han sträckte sig efter glaset och kände hur",
                issue_type="literalism",
                severity="moderate",
                explanation="Calque of English idiom.",
                suggestion="Use Swedish equivalent.",
            ),
            CriticIssue(
                # no span — omitted from render
                issue_type="awkward_prose",
                severity="minor",
                explanation="Pronoun overuse.",
            ),
        ],
        severity_summary={"critical": 0, "moderate": 1, "minor": 1},
        decision="polish",
        decision_reason="moderate_1",
        critic_model="m", timestamp="t",
    )
    out = render_critic_feedback(result)
    assert out is not None
    assert "Focus polish on these areas" in out
    assert "[Issue 1] moderate: literalism" in out
    assert "Span: «Han sträckte sig efter glaset och kände hur»" in out
    assert "Problem: Calque of English idiom." in out
    assert "Suggestion: Use Swedish equivalent." in out
    assert "[Issue 2] minor: awkward_prose" in out
    assert "Problem: Pronoun overuse." in out
    # Issue 2 has no span → no Span: line in its block
    issue_2_block = out.split("[Issue 2]")[1]
    assert "Span:" not in issue_2_block
    assert "Suggestion:" not in issue_2_block
