"""The omission guard is translate-pass ONLY.

`_looks_like_omission` / `_omission_ratio` must never be reachable from a
polish code path: polish legitimately tightens prose, so a shorter result
there is expected, not a defect. This test fails if a guard call ever
appears inside a function whose name mentions polish.
"""
from __future__ import annotations

import ast
from pathlib import Path

_GUARD_NAMES = {"_looks_like_omission", "_omission_ratio"}
_REPO = Path(__file__).resolve().parents[1]
_SOURCES = ("app/translator.py", "app/jobs.py")


def _guard_calls_in(func: ast.AST) -> list[ast.Call]:
    return [
        node for node in ast.walk(func)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _GUARD_NAMES
    ]


def test_omission_guard_never_called_from_polish() -> None:
    for rel in _SOURCES:
        tree = ast.parse((_REPO / rel).read_text(encoding="utf-8"))
        for func in ast.walk(tree):
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if "polish" not in func.name.lower():
                continue
            calls = _guard_calls_in(func)
            assert not calls, (
                f"{rel}:{calls[0].lineno}: omission guard "
                f"{calls[0].func.id}() reached from polish function "  # type: ignore[attr-defined]
                f"{func.name!r} — the guard is translate-pass only"
            )


def _func_uses_guard(rel: str, func_name: str) -> bool:
    tree = ast.parse((_REPO / rel).read_text(encoding="utf-8"))
    return any(
        isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef))
        and func.name == func_name
        and _guard_calls_in(func)
        for func in ast.walk(tree)
    )


def test_omission_guard_wired_into_realtime_translate() -> None:
    """Guard against a vacuous suite: the realtime path uses the guard."""
    assert _func_uses_guard("app/translator.py", "translate_chapter"), (
        "omission guard is not wired into translate_chapter (realtime path)"
    )


def test_omission_guard_wired_into_batch_translate() -> None:
    """The batch-translate finalize path uses the guard too."""
    assert _func_uses_guard("app/jobs.py", "finalize_batch_job"), (
        "omission guard is not wired into finalize_batch_job (batch path)"
    )
