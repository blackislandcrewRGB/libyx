"""The extraction field selection must survive every registering command.

Step 4 of `docs/EXTRACTION_FIELD_SELECTION_INVESTIGATION.md` §6, and a direct
sibling of `test_resplit_boundaries_wire.py` — same shape, same reason, one
field over.

D-315 is why this exists before the feature does. `resplit_boundaries` was
carried by two of the four registering commands and silently absent from the
other two for months: the Python handlers parsed a key the Rust serialiser had
no field for, so the parse was dead code and every book registered through the
review-glossary pause lost the user's confirmed chapter split. Nothing failed,
nothing was logged, and no test noticed — because no test walked the wire.

This field is worse to lose than that one. `collect_fields` is what a later
Continue reads *instead of* the toggle (see `Glossary.collect_fields`): if it
does not reach storage, a terms-only book is billed for a names extraction its
owner declined, on the remembered extraction model, which may be a different
provider than the translation itself. That is D-299, reported once already on a
real book.

Anchored on the commands that register, not on today's four names, so a fifth
registration path is covered on the day it appears.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_PY = _ROOT / "cli" / "sidecar.py"
_RS = _ROOT / "src-tauri" / "src" / "sidecar.rs"
_TS = _ROOT / "src" / "main.ts"

# sidecar handler -> (Rust SidecarCommand variant, Tauri command invoked from TS).
# Deliberately the same table as the resplit sweep: the two fields ride the same
# four commands, and if that ever stops being true the divergence is the finding.
_COMMAND_MAP = {
    "_handle_start":          ("Start",         "start_translation"),
    "_handle_start_batch":    ("StartBatch",    "start_batch_translation"),
    "_handle_start_glossary": ("StartGlossary", "start_glossary"),
    "_handle_start_preview":  ("StartPreview",  "start_preview_chapter"),
}


def _handler_body(name: str) -> str:
    src = _PY.read_text(encoding="utf-8")
    start = src.index(f"async def {name}(")
    nxt = src.find("\nasync def ", start + 10)
    return src[start:nxt if nxt != -1 else len(src)]


def _rust_variant_body(variant: str) -> str:
    src = _RS.read_text(encoding="utf-8")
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
    src = _TS.read_text(encoding="utf-8")
    out = []
    for m in re.finditer(rf'invoke[^(\n]*\(\s*"{re.escape(command)}",\s*\{{', src):
        start = m.end() - 1
        depth = 0
        for i in range(start, len(src)):
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
                if depth == 0:
                    out.append(src[start:i])
                    break
    return out


def test_the_registering_handlers_are_the_ones_mapped():
    """Guard the guard. An unmapped handler makes every sweep below skip it —
    the same silent omission they exist to catch."""
    src = _PY.read_text(encoding="utf-8")
    registering = set(re.findall(r"async def (_handle_start\w*)\(", src))
    # `_handle_start_polish*` register nothing: they run on an existing book.
    registering = {h for h in registering if "polish" not in h}
    assert registering == set(_COMMAND_MAP), (
        f"registering handlers changed: {sorted(registering ^ set(_COMMAND_MAP))}"
    )


@pytest.mark.parametrize("handler", sorted(_COMMAND_MAP))
def test_every_registering_handler_parses_the_selection(handler):
    body = _handler_body(handler)
    assert "_parse_collect_fields(payload)" in body, (
        f"{handler} registers a book without reading collect_fields — the "
        f"user's selection never reaches storage, and the next Continue bills "
        f"them for a field they declined"
    )


@pytest.mark.parametrize("handler", sorted(_COMMAND_MAP))
def test_every_registering_command_carries_the_field_on_the_rust_wire(handler):
    """The hop D-315 was missing. A handler can parse a key the serialiser never
    emits: serde drops an unknown key in silence at both ends, so the field is
    simply always None and nothing anywhere complains."""
    variant, _ = _COMMAND_MAP[handler]
    body = _rust_variant_body(variant)
    assert "collect_fields" in body, (
        f"SidecarCommand::{variant} has no collect_fields field, but "
        f"{handler} parses one — the parse is dead code"
    )


@pytest.mark.parametrize("handler", sorted(_COMMAND_MAP))
def test_the_frontend_fills_it_on_every_registering_invoke(handler):
    """Every call site, not one per command — `start_glossary` has two, and only
    one of them being wired is the exact half-fix D-315 shipped."""
    _, tauri_cmd = _COMMAND_MAP[handler]
    payloads = _ts_invoke_payloads(tauri_cmd)
    assert payloads, f'no invoke("{tauri_cmd}", {{…}}) found in main.ts'
    for i, payload in enumerate(payloads):
        assert "collectFields:" in payload, (
            f'invoke("{tauri_cmd}") call site #{i + 1} of {len(payloads)} omits '
            f"collectFields"
        )


def test_the_frontend_has_exactly_one_reader_of_the_selection():
    """One owner, five call sites. A second hand-rolled expression is how the
    setting reaches one payload and not its siblings — D-294, D-304 and D-305
    are three instances of that same shape."""
    src = _TS.read_text(encoding="utf-8")
    # Counted in payload position, not by bare name: the function's own doc
    # comment mentions it too, and a count that includes prose is a count that
    # changes when someone edits a comment.
    assert len(re.findall(r"collectFields:\s*buildCollectFieldsPayload\(", src)) == 5, (
        "expected five call sites, one per registering invoke; a call site was "
        "added or removed, or the selection is being read some other way"
    )
    assert src.count("function buildCollectFieldsPayload(") == 1, \
        "a second definition of the owner is a second answer to the same question"
    # The variable itself must not be read directly by a payload.
    payload_reads = re.findall(r"collectFields:\s*collectFields\b", src)
    assert not payload_reads, (
        "a payload reads `collectFields` directly instead of through "
        "buildCollectFieldsPayload — a reuse run would then send the current "
        "form state and override the book's stored selection"
    )


def test_a_reuse_run_sends_nothing_so_the_stored_selection_wins():
    """The whole point of the indirection, asserted on the predicate.

    The Library's Continue ticks Auto-glossary from `extracted_by.terms`, so a
    terms-only book on that screen would otherwise arrive carrying a request for
    every field — and `glossary_work_owed` reads an explicit request as "the
    user changed their mind", which is a paid Pass 1a.
    """
    src = _TS.read_text(encoding="utf-8")
    fn = src[src.index("function buildCollectFieldsPayload("):]
    fn = fn[:fn.index("\n}")]
    assert "isReuse ? null" in fn, (
        "buildCollectFieldsPayload stopped returning null for a reuse run — a "
        "Continue now overrides the book's stored selection with form state"
    )


def test_the_parser_refuses_a_field_the_pipeline_cannot_satisfy():
    """A field name no pass can produce would be recorded as this book's
    selection and then be permanently outstanding — the freeze in its purest
    form. Behavioural, because the parser is importable."""
    from cli.sidecar import _parse_collect_fields
    from app.glossary import PASS1A_FIELD_NAMES

    assert _parse_collect_fields({}) is None
    assert _parse_collect_fields({"collect_fields": None}) is None
    assert _parse_collect_fields({"collect_fields": []}) is None
    assert _parse_collect_fields({"collect_fields": ["nope"]}) is None
    assert _parse_collect_fields({"collect_fields": ["terms"]}) == ["terms"]
    assert _parse_collect_fields(
        {"collect_fields": ["terms", "nope", 7]}) == ["terms"]
    # Order follows the pipeline's, so two clients listing the same fields
    # differently cannot produce two different stored selections.
    assert _parse_collect_fields(
        {"collect_fields": ["terms", "names"]}) == ["names", "terms"]
    assert set(_parse_collect_fields(
        {"collect_fields": list(PASS1A_FIELD_NAMES)})) == set(PASS1A_FIELD_NAMES)
