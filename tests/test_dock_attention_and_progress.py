"""The app icon says when a run ends, and how far the running work has come (D-682).

Two OS-level signals, both Rust-side so neither needs a capability entry:

  1. `notify_job_done` — already the one place every ending (done, failed,
     stopped by itself, and an unfocused run's end) posts its banner — also asks
     for attention at the Critical level: the dock icon bounces on macOS until
     the user comes back, the taskbar button flashes on Windows.
  2. `set_dock_progress` — a bar on the dock icon / taskbar button, fed by the
     active-runs poll. The poll and not the focused run's channel, because the
     poll is what notices the LAST run is gone; a bar that nothing takes down
     would stand at 80 % on an idle app.

Read from source, like the other surfaces in this area: the behaviour itself is
the OS's, and cannot be exercised without a window. The Rust half of the mapping
(running/percent → bar state) is unit-tested in lib.rs.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MAIN = (REPO / "src/main.ts").read_text(encoding="utf-8")
LIB = (REPO / "src-tauri/src/lib.rs").read_text(encoding="utf-8")


def _ts_fn(name: str) -> str:
    head = re.search(rf"(?:async )?function {name}\(", MAIN)
    assert head, f"{name} not found in main.ts"
    return MAIN[head.start():].split("\n}", 1)[0]


def _rs_fn(name: str) -> str:
    head = re.search(rf"fn {name}\(", LIB)
    assert head, f"{name} not found in lib.rs"
    return LIB[head.start():].split("\n}", 1)[0]


def test_every_ending_that_notifies_also_bounces():
    body = _rs_fn("notify_job_done")
    assert "request_user_attention(Some(tauri::UserAttentionType::Critical))" in body, (
        "the ending must ask for attention at the Critical level — Informational "
        "bounces once on macOS, which is what the user asked NOT to get"
    )


def test_the_bounce_is_still_gated_on_the_user_being_away():
    """The Rust side bounces unconditionally; the gate is the caller's. Tauri's
    own no-op-when-focused is a second line, not the only one."""
    body = _ts_fn("notifyIfAway")
    assert "document.hasFocus()" in body
    assert 'invoke("notify_job_done"' in body


def test_the_dock_progress_command_is_registered():
    handler = LIB.split("generate_handler![", 1)[1].split("])", 1)[0]
    assert re.search(r"\bset_dock_progress,", handler), (
        "set_dock_progress is defined but not in the invoke handler — every call "
        "would fail silently behind the frontend's best-effort catch"
    )


def test_the_poll_drives_the_bar_and_takes_it_down():
    assert "syncDockProgress(rows);" in _ts_fn("fetchActiveRuns"), (
        "the bar must follow every poll, or it freezes at its last value"
    )
    stop = _ts_fn("syncActiveRunPoll").split("else if (!wanted", 1)[1]
    assert "syncDockProgress([])" in stop, (
        "the poll stopping is the moment nothing runs — the bar has to go with it"
    )


def test_the_bar_counts_the_same_runs_as_the_ending_announcements():
    body = _ts_fn("syncDockProgress")
    assert "runIsRefocusable" in body
    assert "Math.min(" in body, (
        "with several runs on one app-wide bar, the furthest-behind run decides — "
        "a full bar must never mean only one book is close"
    )
    assert 'invoke("set_dock_progress"' in body
