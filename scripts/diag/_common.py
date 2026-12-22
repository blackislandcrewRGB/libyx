"""Shared helpers for the read-only diagnostic spike (session 185).

These scripts answer the four offline analyses in
docs/IDEATION_CONVERGENCE.md Pass C(ii). They are READ-ONLY: they open files
under WORK_DIR and import app.pricing for its rate table. Nothing here writes
to WORK_DIR, touches the pipeline, or makes a network call.

Run from the repo root with the system interpreter:

    python3 scripts/diag/corpus_census.py

The repo .venv is broken (D-225) — do not use it.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

# The five passes CalibrationRecord promises with a fixed shape.
# app/calibration.py:210-212 — "per_pass_usage always has all four keys
# (pass1a, pass1b, translate, polish); missing passes are None."
# Schema 2 added critic (app/calibration.py:232-237).
PASSES = ("pass1a", "pass1b", "translate", "polish", "critic")


def work_dir() -> Path:
    """Mirror app/paths.py:23-35 without importing it (which pulls the
    pipeline). LIBYX_WORK_DIR override, else platformdirs' user_data_dir.
    """
    override = os.environ.get("LIBYX_WORK_DIR")
    if override:
        return Path(override)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Libyx"
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        return Path(base) / "Libyx"
    return Path.home() / ".local" / "share" / "Libyx"


@dataclass
class Record:
    path: Path
    data: dict[str, Any]

    @property
    def epub_id(self) -> str:
        return str(self.data.get("epub_id") or self.path.parent.name)

    @property
    def schema(self) -> int:
        return int(self.data.get("schema_version") or 0)

    @property
    def kind(self) -> str:
        return str(self.data.get("job_kind") or "?")

    @property
    def mode(self) -> str:
        return str(self.data.get("mode") or "?")

    @property
    def lang(self) -> str:
        return str(self.data.get("target_language") or "?")

    @property
    def git_sha(self) -> str:
        return str(self.data.get("git_sha") or "unknown")

    @property
    def source_chars(self) -> int:
        return int(self.data.get("source_chars") or 0)

    @property
    def unpriced(self) -> bool:
        """True when a model in this record has no app.pricing entry, so no
        honest cost exists for it. Absent on pre-D-230 records → False."""
        return bool(self.data.get("unpriced"))

    @property
    def cost_usd(self) -> float | None:
        """Job cost, or None when there isn't one.

        Deliberately NOT `float(... or 0.0)`. That collapsed three distinct
        states — "not exercised", "ran and spent nothing", and "ran, spent
        real money, cannot price it" — into a single 0.0, which is exactly
        the fabricated zero D-230 exists to prevent. Callers must decide
        what to do with None; summing must skip it, not coerce it.
        """
        raw = self.data.get("total_cost_usd")
        return float(raw) if isinstance(raw, (int, float)) else None

    def pass_usage(self, name: str) -> dict[str, Any] | None:
        pu = self.data.get("per_pass_usage") or {}
        v = pu.get(name)
        return v if isinstance(v, dict) else None

    def populated_passes(self) -> list[str]:
        return [p for p in PASSES if self.pass_usage(p) is not None]

    def models(self) -> dict[str, Any]:
        return self.data.get("models") or {}


def load_records(root: Path | None = None) -> list[Record]:
    """Every calibration record, from BOTH locations.

    Records now land at WORK_DIR/calibration/<epub_id>/<job_id>.json so
    delete_book cannot erase them (docs/DIAGNOSTIC_SPIKE.md F5). Records
    emitted before that change are still at
    WORK_DIR/<epub_id>/calibration_<job_id>.json and are deliberately not
    migrated, so both globs are load-bearing.

    The two globs cannot overlap: legacy files are named calibration_*.json,
    new ones <job_id>.json, and the corpus tree is one level deeper.
    """
    root = root or work_dir()
    out: list[Record] = []
    paths = sorted(root.glob("calibration/*/*.json")) + sorted(
        root.glob("*/calibration_*.json")
    )
    for p in paths:
        try:
            out.append(Record(p, json.loads(p.read_text())))
        except Exception as exc:  # noqa: BLE001 - a corrupt record is a finding
            print(f"  !! unreadable: {p.name}: {exc}", file=sys.stderr)
    return out


def iter_books(root: Path | None = None) -> Iterator[Path]:
    root = root or work_dir()
    for d in sorted(root.iterdir()):
        if d.is_dir() and (d / "source.epub").exists():
            yield d


def pct(part: float, whole: float) -> str:
    if not whole:
        return "  n/a"
    return f"{100.0 * part / whole:5.1f}%"


def rule(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))
