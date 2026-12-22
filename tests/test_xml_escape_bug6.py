"""Regression tests for Bug #6 — Mistral XML-escape handling.

Two concerns covered:

1. `_fix_loose_ampersands` must remain idempotent and conservative — the
   prompt change in commit "Instruct LLM to escape XML-reserved chars"
   asks the model to emit `&amp;` rather than bare `&`. The model still
   occasionally slips, so amp-fix stays in place as a safety net. We
   need to verify it does not corrupt already-escaped output.

2. The "Block translation is not well-formed XML" warning emitted by
   `_set_inner_html` must include `chapter=` and `block=` context so
   future log diagnostics can correlate warnings with source paragraphs.

Run with: python3 -m pytest tests/test_xml_escape_bug6.py -v
"""

import logging

from lxml import etree

from app.translator import (
    _fix_loose_ampersands,
    _set_inner_html,
    _set_inner_html_recover,
    _try_apply_translation,
)


_XHTML_NS = "http://www.w3.org/1999/xhtml"


def _make_p() -> etree._Element:
    return etree.fromstring(f'<p xmlns="{_XHTML_NS}"/>')


# ── 1. amp-fix idempotence ──────────────────────────────────────────────


def test_amp_fix_does_not_double_escape_named_entities():
    """`Tom &amp; Jerry` must stay `Tom &amp; Jerry`, not become
    `Tom &amp;amp; Jerry`. Without this guarantee the prompt+post-process
    defense-in-depth would make output WORSE in the common case where the
    model complied with the new escape instruction."""
    cases = [
        "Tom &amp; Jerry",
        "Marks &amp; Spencer Ltd.",
        "&amp;",
        "He said &lt;script&gt; out loud.",
        "Right &gt; left.",
        "A &quot;quoted&quot; phrase.",
        "Mixed: &amp; and &lt; on the same line.",
    ]
    for html in cases:
        assert _fix_loose_ampersands(html) == html, (
            f"amp-fix mutated already-escaped input: {html!r}"
        )


def test_amp_fix_does_not_double_escape_numeric_entities():
    """Numeric character references (decimal and hex) must also pass
    through untouched — the regex anchors on these explicitly."""
    cases = [
        "fancy &#38; ampersand",
        "decimal &#9; tab",
        "hex &#x1F; control",
        "hex caps &#xFF; byte",
    ]
    for html in cases:
        assert _fix_loose_ampersands(html) == html, (
            f"amp-fix mutated numeric entity: {html!r}"
        )


def test_amp_fix_still_escapes_bare_ampersand():
    """Sanity backstop: amp-fix must keep doing its job for the cases
    that motivated it — bare `&` from a non-compliant model."""
    assert _fix_loose_ampersands("Tom & Jerry") == "Tom &amp; Jerry"
    assert _fix_loose_ampersands("a & b & c") == "a &amp; b &amp; c"
    # Mixed: one already-escaped, one bare. Only the bare one is rewritten.
    assert (
        _fix_loose_ampersands("First &amp; second & third")
        == "First &amp; second &amp; third"
    )


def test_amp_fix_is_idempotent_after_one_pass():
    """Applying amp-fix twice must produce the same output as applying
    it once — protects against regressions where someone tightens the
    regex and accidentally drops the entity-aware lookahead."""
    inputs = [
        "Tom & Jerry",
        "&amp;",
        "Pre-escaped &amp; mixed with bare &.",
        "no ampersands here",
    ]
    for html in inputs:
        once = _fix_loose_ampersands(html)
        twice = _fix_loose_ampersands(once)
        assert once == twice, (
            f"amp-fix not idempotent on {html!r}: "
            f"first pass {once!r}, second pass {twice!r}"
        )


# ── 2. New log line format ──────────────────────────────────────────────


def test_set_inner_html_warning_includes_chapter_and_block(caplog):
    """The warning fired on strict-parse failure must carry both
    `chapter=` and `block=` markers so log diagnostics can grep back
    to a specific block."""
    elem = _make_p()
    malformed = '<span class="x">unclosed'  # no closing </span>

    with caplog.at_level(logging.WARNING, logger="app.translator"):
        ok = _set_inner_html(
            elem, malformed, chapter="ch12.xhtml", block_id=42,
        )

    assert ok is False
    matches = [
        r for r in caplog.records
        if "not well-formed XML" in r.getMessage()
    ]
    assert len(matches) == 1, (
        f"expected one well-formed warning, got {len(matches)}"
    )
    msg = matches[0].getMessage()
    assert "chapter=ch12.xhtml" in msg, msg
    assert "block=42" in msg, msg


def test_set_inner_html_warning_defaults_to_question_marks(caplog):
    """Callers that don't have chapter / block context (legacy or
    cross-module call sites) must still get a usable warning. The
    fallback `?` keeps the format consistent without requiring every
    caller to thread context immediately."""
    elem = _make_p()
    malformed = '<span class="x">unclosed'

    with caplog.at_level(logging.WARNING, logger="app.translator"):
        _set_inner_html(elem, malformed)

    matches = [
        r for r in caplog.records
        if "not well-formed XML" in r.getMessage()
    ]
    assert matches, "expected a well-formed warning"
    msg = matches[0].getMessage()
    assert "chapter=?" in msg, msg
    assert "block=?" in msg, msg


def test_try_apply_translation_propagates_block_id_to_warning(caplog):
    """End-to-end: when a caller passes `block_id` to the cascade
    helper, the warning emitted from inside `_set_inner_html` must
    surface that id so log lines stay traceable."""
    elem = _make_p()
    # Tag-balance error so amp-fix won't silently rescue the input —
    # both the strict pass and the amp-fix retry will fail and log.
    malformed = '<em>hej<strong>bold</em>'

    with caplog.at_level(logging.WARNING, logger="app.translator"):
        ok, level = _try_apply_translation(
            elem, malformed, chapter="ch07.xhtml", block_id=99,
        )

    matches = [
        r for r in caplog.records
        if "not well-formed XML" in r.getMessage()
    ]
    assert matches, "expected at least one warning from the cascade"
    for record in matches:
        msg = record.getMessage()
        assert "chapter=ch07.xhtml" in msg, msg
        assert "block=99" in msg, msg


def test_recover_mode_warning_includes_chapter_and_block(caplog):
    """The recover-mode rejection warnings (block-element guard and
    text-mass guard) must also carry context so a future operator can
    find the offending block from the log alone."""
    elem = _make_p()
    # Block element <div> in inline context — trips the structural guard.
    block_in_inline = '<span>before<div>middle</div>after</span> rest'

    with caplog.at_level(logging.WARNING, logger="app.translator"):
        ok = _set_inner_html_recover(
            elem, block_in_inline, chapter="ch03.xhtml", block_id=7,
        )

    assert ok is False
    matches = [
        r for r in caplog.records
        if "Recover-mode rejected" in r.getMessage()
    ]
    assert matches, "expected a recover-mode rejection warning"
    msg = matches[0].getMessage()
    assert "chapter=ch03.xhtml" in msg, msg
    assert "block=7" in msg, msg
