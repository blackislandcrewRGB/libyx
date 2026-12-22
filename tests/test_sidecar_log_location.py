"""Where `sidecar.log` is written — and where it must never be written.

The file is the crash-report buffer: Rust reads its tail into every bug report
(`lib.rs:1342`) and it rotates at 2 MB. Two properties are gated here.

1. A test run must not write into the user's real data directory. It did, for
   the whole suite, because the handler is attached at import time and no
   fixture runs early enough to redirect it.
2. The path must follow the same anchor Rust reads from, so an override moves
   writer and reader together instead of splitting them.
"""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from platformdirs import user_data_dir

# Load-bearing, and deliberately at module level: importing `cli.sidecar` is what
# attaches the log handler, and it must happen at *collection* time — the moment
# the ten other test modules that import it do, and the moment the autouse
# fixtures have not run yet. Moved into a test body this import would resolve
# against the per-test WORK_DIR and pass no matter what conftest does.
import cli.sidecar  # noqa: E402,F401

REPO_ROOT = Path(__file__).resolve().parent.parent

# Emit one record, then report where the root logger's file handlers point.
_PROBE = (
    "import json, logging, sys; "
    "import cli.sidecar; "
    "logging.getLogger('probe').warning('probe-line'); "
    "print(json.dumps([h.baseFilename for h in logging.getLogger().handlers "
    "                  if isinstance(h, logging.FileHandler)]), file=sys.stderr)"
)


def _probe_handler_paths(env_overrides: dict[str, str]) -> list[Path]:
    """Import `cli.sidecar` in a subprocess and return its file-handler paths.

    A subprocess is required: the handler is created once, at import time, and
    this process imported the module long before the test started.
    """
    env = {**os.environ, **env_overrides}
    for key in ("LIBYX_WORK_DIR", "LIBYX_STATE_DB", "EPYX_WORK_DIR", "EPYX_STATE_DB"):
        if key not in env_overrides:
            env.pop(key, None)

    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True, encoding="utf-8",
        cwd=str(REPO_ROOT),
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    return [Path(p) for p in json.loads(proc.stderr.strip().splitlines()[-1])]


def test_suite_does_not_log_into_the_real_user_data_dir():
    """No handler in this very process may point at ~/…/Application Support/Libyx.

    Guards the import-time redirect in conftest.py. Without it, every `app.*`
    log record from the whole suite is appended to the user's production log —
    invisible, and it evicts real field diagnostics through rotation.
    """
    real_dir = Path(user_data_dir("Libyx", appauthor=False)).resolve()

    offenders = [
        h.baseFilename
        for h in logging.getLogger().handlers
        if isinstance(h, logging.FileHandler)
        and real_dir in Path(h.baseFilename).resolve().parents
    ]

    assert not offenders, (
        "the test suite is writing into the user's real Libyx data dir: "
        f"{offenders} — conftest must redirect WORK_DIR before the first import"
    )


def test_work_dir_override_moves_the_log(tmp_path):
    """`LIBYX_WORK_DIR` must relocate sidecar.log, as app/paths.py promises."""
    work = tmp_path / "work"

    handlers = _probe_handler_paths({"LIBYX_WORK_DIR": str(work)})

    assert work / "sidecar.log" in handlers
    assert "probe-line" in (work / "sidecar.log").read_text(encoding="utf-8")


def test_state_db_override_keeps_the_log_next_to_the_db(tmp_path):
    """`LIBYX_STATE_DB` alone must move the log too — Rust resolves the bug-report
    log tail as `state_db_path().parent / "sidecar.log"`, so anchoring anywhere
    else would hand the reader an empty tail while the writer logged elsewhere."""
    db_dir = tmp_path / "elsewhere"
    db_dir.mkdir()

    handlers = _probe_handler_paths(
        {"LIBYX_WORK_DIR": str(tmp_path / "work"), "LIBYX_STATE_DB": str(db_dir / "state.db")}
    )

    assert db_dir / "sidecar.log" in handlers
    assert not (tmp_path / "work" / "sidecar.log").exists()
