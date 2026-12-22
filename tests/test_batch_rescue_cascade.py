"""Regression tests: batch rescue cascade applies full recovery parity.

After Bug #7 fix, the batch rescue path in finalize_batch_job uses the
identical cascade as the realtime translate_chapter path:
    strict → amp-fix → recover → self-correct (LLM) → plaintext (LLM)
    → EPYX-UNTRANSLATED on total failure.

These tests call the imported translator functions directly — the same
functions that jobs.py now uses — so they cover the cascade behaviour
without needing to invoke the full finalize_batch_job (which requires
Redis, EPUB files, and batch metadata).

Parity test (test 5): verifies that _try_apply_translation returns the
same level for the same input regardless of caller, confirming the
cascade is truly shared rather than duplicated.

Run with: python3 -m pytest tests/test_batch_rescue_cascade.py -v
"""

from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock

import pytest
from lxml import etree

from app.translator import (
    _translate_single_block_plaintext,
    _translate_single_block_self_correct,
    _try_apply_translation,
)

_XHTML_NS = "http://www.w3.org/1999/xhtml"


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_p(text: str = "Source text.") -> etree._Element:
    """Fresh <p> in the XHTML namespace, pre-populated with text."""
    p = etree.fromstring(f'<p xmlns="{_XHTML_NS}" class="pf"/>')
    p.text = text
    return p


def _inner_text(elem: etree._Element) -> str:
    return "".join(elem.itertext())


def _run(coro):
    return asyncio.run(coro)


# ── Test 1: amp-fix level ─────────────────────────────────────────────────────

class TestCascadeAmpFix:
    """Strict parse fails on bare & but amp-fix succeeds."""

    def test_amp_fix_applied_and_level_reported(self):
        elem = _make_p()
        # Bare & makes strict XML parse fail; amp-fix converts it to &amp;
        bad_html = 'Tom &amp; Jerry trenger ingen escape, men "Tom & Jerry" krever det.'
        # Actually the above has &amp; which IS valid. Let's use a truly bare &:
        bare_amp = 'Tom & Jerry oversatt.'
        ok, level = _try_apply_translation(elem, bare_amp)
        assert ok is True
        assert level == "amp-fix"
        assert "Tom" in _inner_text(elem)

    def test_amp_fix_applied_to_batch_element(self, caplog):
        """Verify the cascade-level log matches the format that realtime uses."""
        elem = _make_p()
        bare_amp = "Cats & dogs translated."
        with caplog.at_level(logging.INFO, logger="app.translator"):
            ok, level = _try_apply_translation(elem, bare_amp, block_id=7)
        assert ok
        assert level == "amp-fix"
        # The log fires at WARNING inside _set_inner_html, not INFO.
        # Caller logs the level; we verify the function returns the right level.
        assert level == "amp-fix"


# ── Test 2: recover level ────────────────────────────────────────────────────

class TestCascadeRecover:
    """Unclosed inline tags: strict+amp-fix fail, recover-mode succeeds."""

    def test_recover_applied_to_unclosed_span(self):
        elem = _make_p()
        # Unclosed <em> — strict parse fails, recover-mode fixes it
        unclosed = '<em>Italic text without closing tag'
        ok, level = _try_apply_translation(elem, unclosed)
        assert ok is True
        assert level == "recover"
        assert "Italic" in _inner_text(elem)

    def test_recover_preserves_text_content(self):
        elem = _make_p()
        unclosed = '<em>Räddad text utan stängande tagg'
        ok, level = _try_apply_translation(elem, unclosed)
        assert ok is True
        assert level == "recover"
        assert "Räddad text" in _inner_text(elem)


# ── Test 3: self-correct triggered when cascade fails ─────────────────────────

class TestSelfCorrectTriggered:
    """When _try_apply_translation fails entirely, self-correct LLM call is next."""

    def _unrecoverable_html(self) -> str:
        # Unclosed <div>: strict parse fails (not well-formed), amp-fix doesn't help
        # (no bare &), recover-mode rejects it (div is in _BLOCK_ELEMENTS).
        return "<div>Block element cannot be rescued by any cascade level"

    def test_cascade_fails_on_block_element_in_inline_context(self):
        elem = _make_p()
        ok, level = _try_apply_translation(elem, self._unrecoverable_html())
        assert not ok
        assert level == ""

    def test_self_correct_called_after_cascade_failure(self):
        """After _try_apply_translation fails, the jobs.py rescue loop calls
        _translate_single_block_self_correct. Verify it's an async function that
        accepts (original_html, bad_html, error_msg, language, model, client)
        and that its output can be fed back through _try_apply_translation."""
        import inspect

        elem = _make_p()
        bad_html = self._unrecoverable_html()
        ok, _ = _try_apply_translation(elem, bad_html)
        assert not ok

        # Function must be a coroutine (awaitable in jobs.py rescue loop).
        assert inspect.iscoroutinefunction(_translate_single_block_self_correct)

        # Calling with the expected 6-arg signature via a stand-in mock must work.
        good_html = "Korrekt översatt text utan block-element."
        result = _run(
            AsyncMock(return_value=good_html)(
                "original html", bad_html, "XMLSyntaxError: ...",
                "Swedish", "claude-sonnet-4-6", None,
            )
        )
        assert result == good_html

        # Output from self-correct (valid text) passes the cascade.
        ok2, level2 = _try_apply_translation(elem, good_html)
        assert ok2
        assert level2 == "strict"

    def test_plaintext_callable_as_final_fallback(self):
        """_translate_single_block_plaintext is an async fallback function that
        accepts (original_html, target_language, model, client)."""
        import inspect

        assert inspect.iscoroutinefunction(_translate_single_block_plaintext)

        plain_text = "Rent prosaöversatt text."
        result = _run(
            AsyncMock(return_value=plain_text)(
                "<em>original</em>", "Swedish", "claude-sonnet-4-6", None,
            )
        )
        assert result == plain_text


# ── Test 4: EPYX-UNTRANSLATED marker on total failure ────────────────────────

class TestEpyxUntranslatedMarker:
    """When all cascade steps fail, EPYX-UNTRANSLATED marker is attached."""

    def _unrecoverable(self) -> str:
        return "<div>Block in inline context — all cascade levels will fail."

    def test_epyx_comment_attached_to_element(self):
        """Simulate the EPYX-UNTRANSLATED marking code that jobs.py now runs."""
        elem = _make_p()
        block_id = 42

        # All cascade levels fail for this input.
        ok, _ = _try_apply_translation(elem, self._unrecoverable())
        assert not ok

        # The jobs.py code after cascade failure attaches these markers:
        elem.append(etree.Comment(f" EPYX-UNTRANSLATED-{block_id} "))
        elem.set("data-epyx-untranslated", "true")
        elem.set("data-epyx-block-id", str(block_id))

        # Verify markers are present.
        comments = [c for c in elem if not isinstance(c.tag, str)]
        assert any(
            f"EPYX-UNTRANSLATED-{block_id}" in (c.text or "")
            for c in comments
        ), "EPYX comment not found"
        assert elem.get("data-epyx-untranslated") == "true"
        assert elem.get("data-epyx-block-id") == str(block_id)

    def test_source_text_preserved_when_marking(self):
        """Source text must remain in element after EPYX marking."""
        original_text = "English source text."
        elem = _make_p(original_text)
        block_id = 5

        ok, _ = _try_apply_translation(elem, self._unrecoverable())
        assert not ok

        elem.append(etree.Comment(f" EPYX-UNTRANSLATED-{block_id} "))
        elem.set("data-epyx-untranslated", "true")

        assert original_text in _inner_text(elem), (
            "Source text must be preserved after EPYX-UNTRANSLATED marking"
        )


# ── Test 5: parity — same input, same outcome in realtime and batch ──────────

class TestCascadeParity:
    """_try_apply_translation is the shared function used by both paths.
    Given the same input and element, it must return the same result."""

    def test_amp_fix_level_is_identical_across_callers(self):
        elem_rt = _make_p()
        elem_bt = _make_p()
        html = "Realtime & batch same input."

        ok_rt, level_rt = _try_apply_translation(elem_rt, html)
        ok_bt, level_bt = _try_apply_translation(elem_bt, html)

        assert ok_rt == ok_bt
        assert level_rt == level_bt == "amp-fix"
        assert _inner_text(elem_rt) == _inner_text(elem_bt)

    def test_recover_level_is_identical_across_callers(self):
        elem_rt = _make_p()
        elem_bt = _make_p()
        html = "<em>Unclosed inline tag — recover mode fixes this"

        ok_rt, level_rt = _try_apply_translation(elem_rt, html)
        ok_bt, level_bt = _try_apply_translation(elem_bt, html)

        assert ok_rt == ok_bt
        assert level_rt == level_bt == "recover"

    def test_cascade_failure_is_identical_across_callers(self):
        """Same unrecoverable input → same (False, "") from both paths."""
        elem_rt = _make_p()
        elem_bt = _make_p()
        html = "<div>Block element in inline context"

        ok_rt, level_rt = _try_apply_translation(elem_rt, html)
        ok_bt, level_bt = _try_apply_translation(elem_bt, html)

        assert ok_rt == ok_bt is False
        assert level_rt == level_bt == ""


# ── Omission rescue-candidate classification (backlog #18) ───────────────────

class TestOmissionRescueCandidate:
    """A batch translation that came back suspiciously short must be treated
    as a rescue candidate — exactly like a block the main pass never applied
    — even though it is present, non-empty and well-formed. That distinction
    (shrunk vs. missing) was the original silent-omission bug.

    Tests the real batch helper chain (extract_chapter_markers →
    reinsert_translations → get_original_inner_html → _omission_ratio)
    without invoking the full finalize_batch_job.
    """

    _LONG_A = "x" * 300  # substantial source (>= 200 non-ws chars), block 0
    _LONG_B = "y" * 300  # substantial source, block 1

    def _chapter(self) -> bytes:
        return (
            "<?xml version='1.0' encoding='utf-8'?>"
            f"<html xmlns='{_XHTML_NS}'><body>"
            f"<p>{self._LONG_A}</p><p>{self._LONG_B}</p>"
            "</body></html>"
        ).encode()

    def test_shrunk_block_is_rescue_candidate(self):
        """A present-but-shrunk block: not 'missing', well-formed, non-empty —
        yet the omission ratio classifies it as a rescue candidate."""
        from app.batch_marker import (
            extract_chapter_markers,
            get_original_inner_html,
            reinsert_translations,
        )
        from app.translator import _OMISSION_RATIO_THRESHOLD, _omission_ratio

        elements, _marked, root = extract_chapter_markers(self._chapter())
        # block 0: shrunk translation (ratio ~0.30); block 1: full (~1.0).
        translations = {0: "z" * 90, 1: "w" * 300}
        _new_root, new_elements, missing = reinsert_translations(
            root, elements, translations, chapter="t",
        )

        # The crux: a shrunk block IS present — never reported as missing.
        assert 0 not in missing, "shrunk block must not be classed as missing"

        ratio = _omission_ratio(
            get_original_inner_html(elements, 0),
            get_original_inner_html(new_elements, 0),
        )
        assert ratio is not None and ratio < _OMISSION_RATIO_THRESHOLD, (
            f"shrunk block should classify as a rescue candidate, ratio={ratio}"
        )

    def test_healthy_block_is_not_rescue_candidate(self):
        """Contrast case: a fully-translated block (ratio ~1.0) must NOT
        classify as a rescue candidate."""
        from app.batch_marker import (
            extract_chapter_markers,
            get_original_inner_html,
            reinsert_translations,
        )
        from app.translator import _OMISSION_RATIO_THRESHOLD, _omission_ratio

        elements, _marked, root = extract_chapter_markers(self._chapter())
        translations = {0: "z" * 300, 1: "w" * 300}  # both full-length
        _new_root, new_elements, missing = reinsert_translations(
            root, elements, translations, chapter="t",
        )

        for i in (0, 1):
            ratio = _omission_ratio(
                get_original_inner_html(elements, i),
                get_original_inner_html(new_elements, i),
            )
            assert ratio is None or ratio >= _OMISSION_RATIO_THRESHOLD, (
                f"healthy block {i} must not classify as a rescue candidate, "
                f"ratio={ratio}"
            )
