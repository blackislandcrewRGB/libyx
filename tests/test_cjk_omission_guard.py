"""The short-output omission guard is calibrated for non-CJK targets only.

CJK scripts (Chinese/Japanese/Korean) legitimately compress prose to ~25-40% of
the source character count, so the ratio guard reads every substantial block as
a silent omission — and in the batch path trips a full (paid) realtime
chapter-redo for the whole book. ``_is_cjk_target`` gates the guard off for CJK
targets. This test pins the classifier and its wiring into both translate paths.
"""
from __future__ import annotations

import ast
from pathlib import Path

from app.translator import _is_cjk_target

_REPO = Path(__file__).resolve().parents[1]


def test_cjk_targets_detected() -> None:
    for lang in (
        "Japanese",
        "Korean",
        "Mandarin (Simplified)",
        "Chinese",
        "chinese",
        "  Japanese  ",
        "Cantonese",
    ):
        assert _is_cjk_target(lang), lang


def test_non_cjk_targets_not_detected() -> None:
    for lang in ("Swedish", "English", "Spanish", "Thai", "Vietnamese", "Arabic", "", None):
        assert not _is_cjk_target(lang), lang  # None must not raise


def _func_reads_name(rel: str, func_name: str, name: str) -> bool:
    tree = ast.parse((_REPO / rel).read_text(encoding="utf-8"))
    for func in ast.walk(tree):
        if isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)) and func.name == func_name:
            return any(
                isinstance(n, ast.Name) and n.id == name for n in ast.walk(func)
            )
    return False


def test_guard_gated_in_realtime_translate() -> None:
    assert _func_reads_name("app/translator.py", "translate_chapter", "_is_cjk_target"), (
        "translate_chapter no longer gates the omission guard on _is_cjk_target"
    )


def test_guard_gated_in_batch_finalize() -> None:
    assert _func_reads_name("app/jobs.py", "finalize_batch_job", "_is_cjk_target"), (
        "finalize_batch_job no longer gates the omission guard on _is_cjk_target"
    )
