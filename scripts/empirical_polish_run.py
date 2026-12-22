#!/usr/bin/env python3
"""Empirical end-to-end verification of polish_mode='auto'.

Runs the sidecar as a real subprocess with:
  - glossary_mode='auto'  (generates glossary before translate)
  - polish_mode='auto'    (runs polish after translate)

Polls SQLite state DB every 500 ms, records the full phase-label sequence,
and verifies:
  1. status=complete written exactly once, at the very end.
  2. Polished EPUB exists at expected path.
  3. Translated EPUB also exists at the user-chosen output path.
  4. Glossary never wrote status=complete (regression check).

Usage:
    ANTHROPIC_API_KEY=sk-ant-... python3 scripts/empirical_polish_run.py
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).parent.parent
EPUB = REPO / "tests/fixtures/test_minimal.epub"


def poll_state(db_path: str, job_id: str) -> dict | None:
    try:
        con = sqlite3.connect(db_path, timeout=2)
        con.row_factory = sqlite3.Row
        row = con.execute(
            "SELECT * FROM job_state WHERE job_id=?", (job_id,)
        ).fetchone()
        con.close()
        return dict(row) if row else None
    except Exception:
        return None


def run() -> int:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY not set", file=sys.stderr)
        return 1

    work = tempfile.mkdtemp(prefix="libyx_polish_empirical_")
    db_path = os.path.join(work, "state.db")
    output_epub = os.path.join(work, "output.epub")
    job_id = "polish-empirical-001"

    print(f"Work dir  : {work}")
    print(f"DB        : {db_path}")
    print(f"Input EPUB: {EPUB}")
    print()

    env = os.environ.copy()
    env["ANTHROPIC_API_KEY"] = api_key
    env["LIBYX_WORK_DIR"] = work
    env["PYTHONPATH"] = str(REPO)

    proc = subprocess.Popen(
        [sys.executable, "-m", "cli.sidecar", "--db-path", db_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(REPO),
    )

    start_cmd = json.dumps({
        "cmd": "start",
        "job_id": job_id,
        "epub_path": str(EPUB),
        "target": "svenska",
        "model": "claude-haiku-4-5-20251001",
        "glossary_mode": "auto",
        "polish_mode": "auto",
        "polish_intensity": "standard",
        "polish_custom_instructions": "",
        "output_path": output_epub,
    }) + "\n"

    proc.stdin.write(start_cmd.encode())
    proc.stdin.flush()
    print(f"Sent: {start_cmd.strip()}")
    print()

    timeline: list[dict] = []
    last_phase = None
    last_status = None
    complete_count = 0
    terminal = False
    deadline = time.time() + 900  # 15-minute ceiling

    print("=== Phase timeline ===")
    while time.time() < deadline:
        time.sleep(0.5)
        state = poll_state(db_path, job_id)
        if state is None:
            continue

        phase   = state.get("phase")
        status  = state.get("status")
        label   = state.get("phase_label") or ""
        current = state.get("current_chapter")
        total   = state.get("total_chapters")
        err     = state.get("error")
        out     = state.get("output_path")

        if phase != last_phase or status != last_status:
            ts = time.strftime("%H:%M:%S")
            entry = {
                "t": ts, "status": status, "phase": phase,
                "label": label, "ch": current, "total": total,
                "output_path": out,
            }
            timeline.append(entry)
            ch_str = f" ch={current}/{total}" if current is not None else ""
            print(f"  {ts}  status={status or '-':12s}  phase={phase or '-':22s}  label={label!r}{ch_str}")
            if err:
                print(f"            error={err}")
            if out:
                print(f"            output_path={out}")
            if status == "complete":
                complete_count += 1
            last_phase  = phase
            last_status = status

        if status in ("complete", "failed", "cancelled", "interrupted"):
            terminal = True
            break

    if not terminal:
        print("\nTIMEOUT: job did not reach terminal status within 15 minutes")
        proc.terminate()
        return 1

    # Graceful shutdown.
    proc.stdin.write(b'{"cmd":"shutdown"}\n')
    proc.stdin.flush()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()

    print()
    print("=== Artefacts ===")

    # Glossary
    glossary_files = list(Path(work).glob("*/glossary.json"))
    if glossary_files:
        g = glossary_files[0]
        text = g.read_text(encoding="utf-8")
        print(f"glossary.json ({g}):")
        print(f"  first 200 chars: {text[:200]!r}")
    else:
        print("glossary.json: NOT FOUND")

    # Translated EPUB (user-chosen output path)
    translated = Path(output_epub)
    if translated.exists():
        print(f"Translated EPUB: EXISTS ({translated.stat().st_size} bytes) at {translated}")
    else:
        print(f"Translated EPUB: NOT FOUND at {translated}")

    # Polished EPUB (auto-generated beside translated)
    polished_files = list(Path(work).glob("**/*Polished*.epub"))
    if polished_files:
        for p in polished_files:
            print(f"Polished EPUB: EXISTS ({p.stat().st_size} bytes) at {p}")
    else:
        print(f"Polished EPUB: NOT FOUND (searched {work}/**/*Polished*.epub)")

    print()
    print("=== Sidecar stderr (last 40 lines) ===")
    stderr_out = proc.stderr.read().decode(errors="replace")
    lines = stderr_out.splitlines()
    for ln in lines[-40:]:
        print(f"  {ln}")

    print()
    print("=== Summary ===")
    glossary_phases = [e for e in timeline if (e["phase"] or "").startswith("glossary_")]
    translate_done  = [e for e in timeline if e.get("phase") == "translate_done"]
    polish_phases   = [e for e in timeline if (e["phase"] or "").startswith("polish")]
    complete_writes = [e for e in timeline if e.get("status") == "complete"]

    print(f"Total state transitions : {len(timeline)}")
    print(f"Glossary phases         : {[e['phase'] for e in glossary_phases]}")
    print(f"translate_done phase    : {bool(translate_done)}")
    print(f"Polish phases           : {[e['phase'] for e in polish_phases]}")
    print(f"status=complete writes  : {len(complete_writes)}")
    print(f"Final status            : {timeline[-1]['status'] if timeline else 'unknown'}")
    print(f"Final phase_label       : {timeline[-1].get('label', '-') if timeline else '-'}")

    failed = False

    if len(complete_writes) != 1:
        print(f"\nFAIL: expected exactly 1 status=complete write, got {len(complete_writes)}")
        failed = True

    if complete_writes and complete_writes[0].get("phase") != "done":
        print(f"\nFAIL: complete write has unexpected phase={complete_writes[0].get('phase')!r}")
        failed = True

    # translate_done is a brief intermediate state — the 500ms poller may miss it.
    # Use the translated EPUB's existence as the proxy: if it exists, translate
    # completed and final=False was honored (polish would have blocked otherwise).
    if not translated.exists():
        print("\nFAIL: translated EPUB missing — translate did not complete (final=False branch may not have fired)")
        failed = True

    if not polished_files:
        print("\nFAIL: polished EPUB not found")
        failed = True

    if failed:
        return 1

    print("\nVERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(run())
