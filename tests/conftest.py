"""Shared pytest configuration for libyx-desktop tests.

Ensures each test runs with an isolated WORK_DIR so no test writes to
the user's ~/Library/Application Support/Libyx and tests don't
interfere with each other.
"""

import asyncio
import os
import shutil
import tempfile

# Redirect WORK_DIR *before* the first app/cli import — module-level side effects
# bind to it at import time and are out of reach of any fixture, which runs after
# collection. Two of them exist: `app.storage` computes WORK_DIR and mkdir()s it
# (storage.py:44), and `cli.sidecar` attaches the sidecar.log handler
# (sidecar.py:59). Both landed in the user's real data dir for the whole suite —
# a test run's logging displaced the field crash reports the 2 MB file is for.
# The autouse fixture below still gives every *test* its own dir; this only moves
# the import-time baseline.
_IMPORT_TIME_WORK_DIR = tempfile.mkdtemp(prefix="libyx-test-import-")
os.environ["LIBYX_WORK_DIR"] = _IMPORT_TIME_WORK_DIR

import aiosqlite.core as _aiosqlite_core
import pytest

# aiosqlite worker threads default to non-daemon, which blocks process exit if
# a test creates a JobRunner but doesn't call runner.stop() before
# asyncio.run() returns. Patch at session start so every connection created
# during tests uses a daemon thread — safe because all test DBs are :memory:.
_orig_aiosqlite_init = _aiosqlite_core.Connection.__init__


def _aiosqlite_init_daemon(self, *args, **kwargs):
    _orig_aiosqlite_init(self, *args, **kwargs)
    self._thread.daemon = True


_aiosqlite_core.Connection.__init__ = _aiosqlite_init_daemon

from app.job_runner import JobRunner


@pytest.fixture(scope="session", autouse=True)
def _remove_import_time_work_dir():
    """Drop the import-time baseline dir when the session ends.

    The sidecar.log handler still holds the file open; POSIX unlinks it anyway
    and `ignore_errors` covers the Windows case where it cannot.
    """
    yield
    shutil.rmtree(_IMPORT_TIME_WORK_DIR, ignore_errors=True)


@pytest.fixture
def make_runner():
    """Factory fixture that creates JobRunner instances for tests.

    Returns a callable that accepts an optional db_path (defaults to
    :memory:). All created runners are stopped in teardown.
    """
    runners: list[JobRunner] = []

    def _make(db_path: str = ":memory:") -> JobRunner:
        r = JobRunner(db_path)
        runners.append(r)
        return r

    yield _make

    for r in runners:
        try:
            asyncio.run(r.stop())
        except RuntimeError:
            pass


@pytest.fixture(autouse=True)
def _reset_usage_aggregator():
    """No test may inherit another test's usage aggregator.

    `set_current_aggregator` binds a ContextVar, and a SYNC test that binds one
    does it in the session's own context — where it survives the test, the file,
    and the rest of the run. Measured: `test_usage_aggregator.py::
    test_record_batch_usage_routes_long_context` leaks a bucket of
    `gemini/gemini-2.5-pro` tokens into every test that follows it, for the whole
    session.

    That is the quiet kind of harness bug. Nothing fails; code under test that
    self-installs an aggregator "only when none is bound" silently reuses the
    stranger's, and a snapshot diff taken around a paid pass comes out as zero
    because the tokens were already in the before-snapshot. A test asserting
    spend then passes on its own and fails in the suite — or worse, passes in
    both while measuring nothing.
    """
    from app.usage_aggregator import _aggregator, set_current_aggregator
    token = set_current_aggregator(None)
    yield
    try:
        _aggregator.reset(token)
    except ValueError:
        # Reset from a different context than the set — nothing to restore, and
        # the next test's setup binds None again anyway.
        pass


@pytest.fixture(autouse=True)
def _isolated_work_dir(tmp_path_factory, monkeypatch):
    """Redirect WORK_DIR to a per-test temp directory.

    Uses tmp_path_factory (not tmp_path) so the work dir is in a separate
    temp path from the one test bodies receive via their own tmp_path fixture.
    This avoids polluting tmp_path.iterdir() listings in tests that check
    for unexpected stray files (e.g. test_atomic_writes.py).
    """
    work = tmp_path_factory.mktemp("libyx_work")
    monkeypatch.setenv("LIBYX_WORK_DIR", str(work))
    from app import storage
    monkeypatch.setattr(storage, "WORK_DIR", work)
    yield
