#!/usr/bin/env python3
"""Empirical end-to-end verification of glossary_mode='auto'.

Runs the sidecar as a real subprocess, sends a start command with
glossary_mode='auto', polls the SQLite state DB every 500 ms, and
reports the full phase-label sequence and artefacts.

Usage:
    ANTHROPIC_API_KEY=sk-ant-... python3 scripts/empirical_glossary_run.py
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).parent.parent
EPUB = REPO / "tests/fixtures/test_minimal.epub"
SIDECAR = REPO / "cli/sidecar.py"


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

    work = tempfile.mkdtemp(prefix="libyx_empirical_")
    db_path = os.path.join(work, "state.db")
    output_epub = os.path.join(work, "output.epub")
    job_id = "empirical-001"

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
        "output_path": output_epub,
    }) + "\n"

    proc.stdin.write(start_cmd.encode())
    proc.stdin.flush()
    print(f"Sent: {start_cmd.strip()}")
    print()

    # Poll DB and record every distinct state transition.
    timeline: list[dict] = []
    last_phase = None
    last_status = None
    terminal = False
    deadline = time.time() + 600  # 10-minute ceiling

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

        if phase != last_phase or status != last_status:
            ts = time.strftime("%H:%M:%S")
            entry = {
                "t": ts, "status": status, "phase": phase,
                "label": label, "ch": current, "total": total,
            }
            timeline.append(entry)
            ch_str = f" ch={current}/{total}" if current is not None else ""
            print(f"  {ts}  status={status or '-':12s}  phase={phase or '-':20s}  label={label!r}{ch_str}")
            if err:
                print(f"            error={err}")
            last_phase  = phase
            last_status = status

        if status in ("complete", "failed", "cancelled", "interrupted"):
            terminal = True
            break

    if not terminal:
        print("\nTIMEOUT: job did not reach terminal status within 5 minutes")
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

    # glossary.json — find it under the work dir.
    glossary_files = list(Path(work).glob("*/glossary.json"))
    if glossary_files:
        g = glossary_files[0]
        text = g.read_text(encoding="utf-8")
        print(f"glossary.json ({g}):")
        print(f"  first 200 chars: {text[:200]!r}")
        try:
            gdata = json.loads(text)
            print(f"  names ({len(gdata.get('names', []))}): {gdata.get('names', [])[:5]}")
            print(f"  terms ({len(gdata.get('terms', []))}): first term = {gdata.get('terms', [{}])[0] if gdata.get('terms') else 'none'}")
            print(f"  schema_version: {gdata.get('schema_version')}")
            print(f"  extracted_by: {gdata.get('extracted_by')}")
        except Exception as exc:
            print(f"  (parse error: {exc})")
    else:
        print("glossary.json: NOT FOUND")

    print()
    out_path = Path(output_epub)
    if out_path.exists():
        print(f"Output EPUB: EXISTS ({out_path.stat().st_size} bytes)")
    else:
        print("Output EPUB: NOT FOUND")

    print()
    print("=== Sidecar stderr (last 30 lines) ===")
    stderr_out = proc.stderr.read().decode(errors="replace")
    lines = stderr_out.splitlines()
    for ln in lines[-30:]:
        print(f"  {ln}")

    print()
    print("=== Summary ===")
    complete_writes = [e for e in timeline if e["status"] == "complete"]
    glossary_phases = [e for e in timeline if (e["phase"] or "").startswith("glossary_")]
    translate_phases = [e for e in timeline if e["phase"] == "translating"]

    print(f"Total state transitions : {len(timeline)}")
    print(f"Glossary phases seen    : {[e['phase'] for e in glossary_phases]}")
    print(f"Translate phase seen    : {bool(translate_phases)}")
    print(f"status=complete writes  : {len(complete_writes)}")
    print(f"Final status            : {timeline[-1]['status'] if timeline else 'unknown'}")

    if len(complete_writes) > 1:
        print("\nBUG: status=complete written more than once — channel would close prematurely")
        return 1
    if not glossary_phases:
        print("\nBUG: no glossary phases observed — _run_glossary_as_phase was not called")
        return 1
    if not translate_phases:
        print("\nWARNING: no 'translating' phase seen (EPUB may be too small for chapter loop)")

    print("\nVERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(run())
