"""The licence file that ships in the app (D-737)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("collect_licenses", ROOT / "scripts/collect_licenses.py")
CL = importlib.util.module_from_spec(_spec)
sys.modules["collect_licenses"] = CL
_spec.loader.exec_module(CL)


def _c(**kw):
    return CL.Component(**{"kind": "Python", "name": "x", "version": "1", "licence": "MIT", **kw})


def test_a_component_without_a_text_stops_the_build() -> None:
    with pytest.raises(SystemExit, match="mystery 2"):
        CL.render([_c(name="mystery", version="2", licence="Custom")])


def test_a_package_that_ships_no_text_gets_the_standard_one_with_its_holder() -> None:
    got = CL.with_standard_text(_c(licence="MIT/Apache-2.0", holder="Ann Author")).texts
    assert "Ann Author" in got[0] and "Permission is hereby granted" in got[0]


def test_its_own_text_is_never_replaced() -> None:
    assert CL.with_standard_text(_c(texts=["mine"])).texts == ["mine"]


def test_a_shared_text_is_printed_once_and_names_everyone_it_covers() -> None:
    out = CL.render([_c(name="a", texts=["SAME"]), _c(name="b", texts=["SAME"])])
    assert out.count("SAME") == 1
    assert "a 1, b 1" in out
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in out


def test_only_crates_that_ship_are_listed() -> None:
    def dep(pkg, kind):
        return {"pkg": pkg, "dep_kinds": [{"kind": kind}]}
    meta = {"resolve": {"root": "r", "nodes": [
        {"id": "r", "deps": [dep("a", None), dep("t", "dev"), dep("m", "build")]},
        {"id": "a", "deps": [dep("b", None)]},
        {"id": "b", "deps": []}, {"id": "t", "deps": []}, {"id": "m", "deps": []}]},
        "packages": [{"id": i} for i in "rabtm"]}
    assert {p["id"] for p in CL.shipped_crates(meta)} == {"r", "a", "b"}


def test_the_fonts_and_the_borrowed_kobo_code_are_in() -> None:
    parts = CL.own_components()
    assert {c.name for c in parts} >= {"Fraunces", "SchibstedGrotesk", "kepubify"}
    assert all(c.texts and c.texts[0] for c in parts)


@pytest.mark.parametrize("script", ["build_app.sh", "build_app.ps1"])
def test_both_builds_write_the_file_the_app_opens(script: str) -> None:
    text = (ROOT / "scripts" / script).read_text(encoding="utf-8")
    assert "collect_licenses.py" in text and "THIRD_PARTY_LICENSES.txt" in text
    assert "THIRD_PARTY_LICENSES.txt" in (ROOT / "src-tauri/src/lib.rs").read_text(encoding="utf-8")
