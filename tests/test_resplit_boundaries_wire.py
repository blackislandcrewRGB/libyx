"""The confirmed monolith split (D-196) must survive every registering command.

There is no boundary store. `resplit_uploaded_epub` rewrites the EPUB bytes once,
in `_validate_and_read_epub_upload`, and from then on the registered `source.epub`
IS a multi-document book. So "did the split persist?" reduces to a single
question: did the boundaries reach the payload of the job that registered the
book? If they did not, nothing on disk remembers the user ever ran detection —
there is no field to repair and no later run that can re-apply it (the reuse
branch skips the preflight by design).

That made a missing payload field total loss rather than a delay, and two of the
four registering commands were missing it: `start_glossary` and `start_preview`
carried no `resplit_boundaries` on the Rust wire, so their Python handlers'
`_parse_resplit_boundaries` calls were dead code from the day they were written.
Since the review-glossary pause is opt-out, `start_glossary` is where "Start
translation" actually goes whenever a glossary is built — i.e. the default path.

These tests walk the wire the way the value does: Python (who registers) → Rust
(who serialises) → TypeScript (who fills it in). The Python end alone would have
passed throughout the bug's life, which is why the assertions deliberately read
the other two languages' source rather than mocking them.

Anchored on `_validate_and_read_epub_upload` rather than on today's four command
names, so a fifth registration path added later is covered on the day it appears.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_PY_SIDECAR = _ROOT / "cli" / "sidecar.py"
_RS_SIDECAR = _ROOT / "src-tauri" / "src" / "sidecar.rs"
_TS_MAIN = _ROOT / "src" / "main.ts"

# sidecar `cmd` name -> (Rust SidecarCommand variant, Tauri command invoked from TS).
# The three names differ per hop, which is itself part of why a gap here is quiet:
# nothing textually links `start_preview` to `StartPreview` to
# `start_preview_chapter`, so a grep for one finds neither of the others.
_COMMAND_MAP = {
    "start":         ("Start",         "start_translation"),
    "start_batch":   ("StartBatch",    "start_batch_translation"),
    "start_glossary": ("StartGlossary", "start_glossary"),
    "start_preview": ("StartPreview",  "start_preview_chapter"),
}


def _registering_commands() -> list[str]:
    """Every `cmd=` passed to `_validate_and_read_epub_upload` in the sidecar.

    That helper is the single door to `new_book()`, so its call sites are exactly
    the set of commands that register a book — and therefore the set that must
    carry the boundaries.
    """
    src = _PY_SIDECAR.read_text(encoding="utf-8")
    calls = re.findall(
        r"_validate_and_read_epub_upload\((.*?)\)\s*$",
        src, re.DOTALL | re.MULTILINE,
    )
    names = []
    for args in calls:
        m = re.search(r'cmd=["\']([a-z_]+)["\']', args)
        if m:
            names.append(m.group(1))
    return names


def _rust_variant_body(variant: str) -> str:
    """The field block of one `SidecarCommand` variant, by brace matching."""
    src = _RS_SIDECAR.read_text(encoding="utf-8")
    start = src.index(f"\n    {variant} {{")
    depth = 0
    for i in range(start, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[start:i]
    raise AssertionError(f"unterminated Rust variant {variant}")


def _ts_invoke_payloads(command: str) -> list[str]:
    """Every `invoke(...)("<command>", { … })` payload literal in main.ts."""
    src = _TS_MAIN.read_text(encoding="utf-8")
    payloads = []
    for m in re.finditer(rf'invoke[^(\n]*\(\s*"{re.escape(command)}",\s*\{{', src):
        start = m.end() - 1
        depth = 0
        for i in range(start, len(src)):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    payloads.append(src[start:i])
                    break
    return payloads


def test_every_registering_command_is_mapped():
    """Guard the guard: an unmapped registration path would silently test nothing.

    Without this, adding a fifth `_validate_and_read_epub_upload` call site and
    forgetting `_COMMAND_MAP` would make the three sweeps below skip it — the
    same shape of silent omission they exist to catch.
    """
    found = set(_registering_commands())
    assert found, "no _validate_and_read_epub_upload call sites found — did the helper move?"
    assert found <= set(_COMMAND_MAP), (
        f"registering command(s) not in _COMMAND_MAP: {sorted(found - set(_COMMAND_MAP))}"
    )
    assert found == set(_COMMAND_MAP), (
        f"_COMMAND_MAP has entries that no longer register a book: "
        f"{sorted(set(_COMMAND_MAP) - found)}"
    )


@pytest.mark.parametrize("cmd", sorted(_COMMAND_MAP))
def test_registering_handler_parses_resplit_boundaries(cmd):
    """The Python end: every registering call site passes the parsed boundaries."""
    src = _PY_SIDECAR.read_text(encoding="utf-8")
    call = re.search(
        rf"_validate_and_read_epub_upload\((?:[^()]|\([^()]*\))*?cmd=[\"']{cmd}[\"'](?:[^()]|\([^()]*\))*?\)",
        src, re.DOTALL,
    )
    assert call, f"no _validate_and_read_epub_upload call with cmd={cmd!r}"
    assert "resplit_boundaries=" in call.group(0), (
        f"{cmd} registers a book without passing resplit_boundaries — the "
        f"confirmed split is dropped and cannot be re-applied later"
    )


@pytest.mark.parametrize("cmd", sorted(_COMMAND_MAP))
def test_registering_command_carries_the_field_on_the_rust_wire(cmd):
    """The Rust end — the hop that was actually missing.

    A handler can parse a key the serialiser never emits, and serde drops an
    unknown key in silence at both ends, so this asymmetry produces no error at
    any layer: the field is simply always None.
    """
    variant, _ = _COMMAND_MAP[cmd]
    body = _rust_variant_body(variant)
    assert "resplit_boundaries" in body, (
        f"SidecarCommand::{variant} has no resplit_boundaries field, but "
        f"_handle_{cmd} parses one — the parse is dead code"
    )


@pytest.mark.parametrize("cmd", sorted(_COMMAND_MAP))
def test_frontend_fills_the_field_on_every_registering_invoke(cmd):
    """The TypeScript end: the field exists on the wire and is actually filled.

    Every invoke is checked, not just one per command — `start_glossary` has two
    call sites (the full-translation pause and the preview pause) and only one
    of them being fixed is the exact half-fix this file exists to prevent. A
    reuse-capable call site still passes the key (with null), so requiring the
    key everywhere costs nothing and leaves no site unasserted.
    """
    _, tauri_cmd = _COMMAND_MAP[cmd]
    payloads = _ts_invoke_payloads(tauri_cmd)
    assert payloads, f"no invoke(\"{tauri_cmd}\", {{…}}) found in main.ts"
    for i, payload in enumerate(payloads):
        assert "resplitBoundaries:" in payload, (
            f"invoke(\"{tauri_cmd}\") call site #{i + 1} of {len(payloads)} omits "
            f"resplitBoundaries — that run registers the book without the split"
        )
