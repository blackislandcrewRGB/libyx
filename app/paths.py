"""Canonical file-system paths for Libyx.

Centralizes platform-aware path resolution so the Python sidecar (Tauri-
launched) and the Rust shell can agree on where state lives without
re-implementing the resolution logic on each side.

Rust passes nothing — it reads the same `Libyx` user_data_dir via
the `directories` crate. Python resolves here. Env-var overrides
(`LIBYX_WORK_DIR`, `LIBYX_STATE_DB`) follow the precedent set by D-004.
Legacy names `EPYX_WORK_DIR` / `EPYX_STATE_DB` are accepted with a
deprecation warning (see D-077).
"""

from __future__ import annotations

from pathlib import Path

from platformdirs import user_data_dir

from app.env import read_env


def work_dir() -> Path:
    """Resolve the user-data directory for book artifacts.

    Priority:
    1. ``LIBYX_WORK_DIR`` env var (``EPYX_WORK_DIR`` accepted with deprecation warning).
    2. ``platformdirs.user_data_dir("Libyx", appauthor=False)``:
       - macOS: ``~/Library/Application Support/Libyx``
       - Windows: ``%LOCALAPPDATA%\\Libyx``
    """
    override = read_env("LIBYX_WORK_DIR", "EPYX_WORK_DIR")
    if override:
        return Path(override)
    return Path(user_data_dir("Libyx", appauthor=False))


def state_db_path() -> Path:
    """Resolve the SQLite job-state DB path used by JobRunner.

    Default: ``<work_dir()>/state.db``. The DB lives alongside book
    artifacts so a single ``LIBYX_WORK_DIR`` override relocates everything
    coherently.

    ``LIBYX_STATE_DB`` env var lets tests/CI use an isolated DB without
    moving the work dir (``EPYX_STATE_DB`` accepted with deprecation warning).
    """
    override = read_env("LIBYX_STATE_DB", "EPYX_STATE_DB")
    if override:
        return Path(override)
    return work_dir() / "state.db"
