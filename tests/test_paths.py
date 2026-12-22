"""Tests for app/paths.py."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from platformdirs import user_data_dir

from app import env as app_env
from app.paths import state_db_path, work_dir


def test_work_dir_uses_env_override(monkeypatch, tmp_path):
    target = tmp_path / "custom_work"
    monkeypatch.setenv("LIBYX_WORK_DIR", str(target))
    assert work_dir() == target


def test_work_dir_default_matches_storage_resolution(monkeypatch):
    """Without override, work_dir() must match storage.py's resolution.

    The autouse conftest fixture sets LIBYX_WORK_DIR; we delenv to test
    the platformdirs fallback path.
    """
    monkeypatch.delenv("LIBYX_WORK_DIR", raising=False)
    expected = Path(user_data_dir("Libyx", appauthor=False))
    assert work_dir() == expected


def test_state_db_path_default_under_work_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path))
    monkeypatch.delenv("LIBYX_STATE_DB", raising=False)
    assert state_db_path() == tmp_path / "state.db"


def test_state_db_path_env_override_independent_of_work_dir(
    monkeypatch, tmp_path
):
    """LIBYX_STATE_DB takes precedence and doesn't get the work_dir prefix."""
    monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path / "work"))
    db_target = tmp_path / "elsewhere" / "custom.db"
    monkeypatch.setenv("LIBYX_STATE_DB", str(db_target))
    assert state_db_path() == db_target


def test_idempotent(monkeypatch, tmp_path):
    """Repeated calls return the same Path with no side effects."""
    monkeypatch.setenv("LIBYX_WORK_DIR", str(tmp_path))
    a = work_dir()
    b = work_dir()
    assert a == b
    assert state_db_path() == state_db_path()


def test_state_db_path_override_does_not_create_file(monkeypatch, tmp_path):
    """Resolution is pure — no implicit mkdir or touch."""
    target = tmp_path / "no_such_dir" / "no_such.db"
    monkeypatch.setenv("LIBYX_STATE_DB", str(target))
    assert state_db_path() == target
    assert not target.exists()
    assert not target.parent.exists()


def test_legacy_epyx_work_dir_fallback(monkeypatch, tmp_path, caplog):
    """EPYX_WORK_DIR (with LIBYX_WORK_DIR unset) still resolves and emits deprecation warning."""
    monkeypatch.setattr(app_env, "_WARNED", set())
    monkeypatch.delenv("LIBYX_WORK_DIR", raising=False)
    target = tmp_path / "legacy_work"
    monkeypatch.setenv("EPYX_WORK_DIR", str(target))
    with caplog.at_level("WARNING"):
        result = work_dir()
    assert result == target
    assert any("EPYX_WORK_DIR" in r.getMessage() and "deprecated" in r.getMessage()
               for r in caplog.records)


def test_legacy_epyx_state_db_fallback(monkeypatch, tmp_path, caplog):
    """EPYX_STATE_DB (with LIBYX_STATE_DB unset) still resolves and emits deprecation warning."""
    monkeypatch.setattr(app_env, "_WARNED", set())
    monkeypatch.delenv("LIBYX_STATE_DB", raising=False)
    target = tmp_path / "legacy.db"
    monkeypatch.setenv("EPYX_STATE_DB", str(target))
    with caplog.at_level("WARNING"):
        result = state_db_path()
    assert result == target
    assert any("EPYX_STATE_DB" in r.getMessage() and "deprecated" in r.getMessage()
               for r in caplog.records)


def test_the_deprecation_warning_really_is_one_time(monkeypatch, tmp_path, caplog):
    """`read_env`'s docstring promised a one-time warning and warned every call.

    Small in volume — `storage.WORK_DIR` resolves once at import and there are
    only a handful of `work_dir()` call sites — but a per-call warning reports how
    often a helper is called rather than that a variable is deprecated, and the
    line reads as if something new happened each time.
    """
    monkeypatch.setattr(app_env, "_WARNED", set())
    monkeypatch.delenv("LIBYX_WORK_DIR", raising=False)
    monkeypatch.delenv("LIBYX_STATE_DB", raising=False)
    monkeypatch.setenv("EPYX_WORK_DIR", str(tmp_path / "legacy_work"))
    monkeypatch.setenv("EPYX_STATE_DB", str(tmp_path / "legacy.db"))
    with caplog.at_level("WARNING"):
        for _ in range(5):
            work_dir()
            state_db_path()
    warnings = [r.getMessage() for r in caplog.records if "deprecated" in r.getMessage()]
    assert len(warnings) == 2, (
        f"expected one warning per legacy name, got {len(warnings)}: {warnings}"
    )
    # Each variable still gets named — the dedup is per name, not global.
    assert sum("EPYX_WORK_DIR" in w for w in warnings) == 1
    assert sum("EPYX_STATE_DB" in w for w in warnings) == 1
