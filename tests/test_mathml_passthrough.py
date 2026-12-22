"""Tests for MathML pass-through (Step 2 of the EPUB-library hardening
follow-up).

Library scan found 2/180 books with MathML (Petzel's *Code* — 19
chapters, Fry's *Hello World* — 20 chapters). Those chapters' math
markup would otherwise be silently dropped or mangled by the LLM
because the system prompt instructs preservation only of inline HTML
tags, not foreign-namespace elements.

Pipeline guard: `_stash_mathml(root)` rewrites every top-level <math>
subtree into an empty <span class="libyx-mathml-placeholder"
data-libyx-math-id="..."> placeholder; the LLM gets only the
placeholder; `_restore_mathml(root, stash)` puts the original subtrees
back before serialisation.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

from lxml import etree

from app.translator import (
    _MATH_PLACEHOLDER_ATTR,
    _MATH_PLACEHOLDER_CLASS,
    _MATHML_NS,
    _restore_mathml,
    _stash_mathml,
    translate_chapter,
)


# ── helpers ───────────────────────────────────────────────────────────────


def _xhtml_with_math(math_inner: str, surrounding: str = "") -> bytes:
    """Build a minimal XHTML chapter containing a <math> element.

    `math_inner` is the contents of <math xmlns="…MathML">…</math>.
    `surrounding` is optional prose around the math, used by the
    end-to-end translate_chapter test.

    The MathML namespace is declared inline on the <math> element only
    (not via an `xmlns:m=` prefix on <html>) — that mirrors the common
    convention in real-world EPUBs and avoids prefix-vs-default
    serialisation differences when comparing bytes round-trip.
    """
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        '<head><title>Stub</title></head>\n'
        f'<body><p>{surrounding}<math xmlns="{_MATHML_NS}">{math_inner}'
        '</math> done.</p></body>\n'
        '</html>\n'
    ).encode("utf-8")


def _parse(content: bytes) -> etree._Element:
    return etree.fromstring(content)


# ── stash unit tests ──────────────────────────────────────────────────────


def test_stash_replaces_math_with_placeholder() -> None:
    """A <math> element gets swapped for a placeholder span. The math
    subtree is preserved in the returned dict so it can be restored."""
    root = _parse(_xhtml_with_math("<mi>E</mi>"))
    stash = _stash_mathml(root)
    assert len(stash) == 1

    # No <math> remains in the tree.
    assert root.xpath("//*[local-name()='math']") == []

    # A placeholder span replaced it.
    placeholders = root.xpath(
        f"//*[local-name()='span' and @class='{_MATH_PLACEHOLDER_CLASS}']"
    )
    assert len(placeholders) == 1
    assert placeholders[0].get(_MATH_PLACEHOLDER_ATTR) == "libyx-math-0"


def test_stash_preserves_tail_text() -> None:
    """The text following </math> (lxml's "tail") must transfer to the
    placeholder so surrounding prose spacing is unchanged."""
    root = _parse(_xhtml_with_math("<mi>E</mi>"))
    # Verify pre-state: math has tail " done."
    math = root.xpath("//*[local-name()='math']")[0]
    assert (math.tail or "").strip() == "done."

    stash = _stash_mathml(root)
    placeholder = root.xpath(
        f"//*[local-name()='span' and @class='{_MATH_PLACEHOLDER_CLASS}']"
    )[0]
    assert (placeholder.tail or "").strip() == "done."

    # Sanity: the stashed math still has its original tail too (it doesn't
    # need it after restore, but the dict holds the deepcopy as-was).
    assert "libyx-math-0" in stash


def test_stash_empty_when_no_math() -> None:
    """No <math> in the document — returns empty dict, leaves tree alone."""
    content = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        '<head><title>Stub</title></head>\n'
        '<body><p>Plain prose, no math.</p></body>\n'
        '</html>\n'
    ).encode("utf-8")
    root = _parse(content)
    stash = _stash_mathml(root)
    assert stash == {}
    # No placeholder spans should have been added.
    assert root.xpath(
        f"//*[local-name()='span' and @class='{_MATH_PLACEHOLDER_CLASS}']"
    ) == []


def test_stash_multiple_math_elements_get_unique_ids() -> None:
    """Two <math> elements in the same chapter get distinct ids so the
    restore can match each to its original."""
    content = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        '<head><title>Stub</title></head>\n'
        f'<body><p>A <math xmlns="{_MATHML_NS}"><mi>x</mi></math> '
        f'B <math xmlns="{_MATHML_NS}"><mi>y</mi></math> C.</p></body>\n'
        '</html>\n'
    ).encode("utf-8")
    root = _parse(content)
    stash = _stash_mathml(root)
    assert len(stash) == 2
    assert set(stash.keys()) == {"libyx-math-0", "libyx-math-1"}


def test_stash_skips_nested_math() -> None:
    """A <math> inside another <math> is part of the outer's subtree —
    only the outer is stashed, the inner travels in the deepcopy."""
    content = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        '<head><title>Stub</title></head>\n'
        f'<body><p><math xmlns="{_MATHML_NS}">'
        f'<mfrac><mi>x</mi><math xmlns="{_MATHML_NS}"><mi>y</mi></math>'
        '</mfrac></math></p></body>\n'
        '</html>\n'
    ).encode("utf-8")
    root = _parse(content)
    stash = _stash_mathml(root)
    assert len(stash) == 1, "outer math should be stashed; inner travels with it"


# ── restore unit tests ────────────────────────────────────────────────────


def test_restore_round_trips_byte_identical_math() -> None:
    """Stash then restore — the math subtree comes back. Compare the
    serialised <math> element on both sides to verify nothing changed."""
    content = _xhtml_with_math(
        "<mi>E</mi><mo>=</mo><mi>m</mi><msup><mi>c</mi><mn>2</mn></msup>"
    )
    root = _parse(content)
    original_math_bytes = etree.tostring(
        root.xpath("//*[local-name()='math']")[0]
    )

    stash = _stash_mathml(root)
    restored = _restore_mathml(root, stash)
    assert restored == 1

    new_math = root.xpath("//*[local-name()='math']")
    assert len(new_math) == 1
    assert etree.tostring(new_math[0]) == original_math_bytes


def test_restore_preserves_placeholder_tail() -> None:
    """When restore replaces a placeholder with the stashed math, the
    placeholder's tail must transfer onto the restored math so trailing
    prose still flows correctly."""
    root = _parse(_xhtml_with_math("<mi>E</mi>"))
    stash = _stash_mathml(root)
    restored_count = _restore_mathml(root, stash)
    assert restored_count == 1
    math = root.xpath("//*[local-name()='math']")[0]
    assert (math.tail or "").strip() == "done."


def test_restore_skips_placeholder_with_unknown_id(caplog) -> None:
    """If the LLM mangled or dropped one placeholder's id-attribute, the
    restore leaves it in place (renders as empty span). A WARNING is
    logged because lost math is auditable."""
    import logging
    root = _parse(_xhtml_with_math("<mi>E</mi>"))
    stash = _stash_mathml(root)
    # Simulate LLM mangling the id attribute
    placeholder = root.xpath(
        f"//*[local-name()='span' and @class='{_MATH_PLACEHOLDER_CLASS}']"
    )[0]
    placeholder.set(_MATH_PLACEHOLDER_ATTR, "totally-wrong-id")
    with caplog.at_level(logging.WARNING, logger="app.translator"):
        restored = _restore_mathml(root, stash)
    assert restored == 0
    # The original <math> never came back.
    assert root.xpath("//*[local-name()='math']") == []
    # The warning fired with the right shape.
    assert any(
        "MathML restore" in rec.message and "0/1" in rec.message
        for rec in caplog.records
    )


def test_restore_no_op_when_stash_empty() -> None:
    """Calling restore with empty stash is a no-op — the tree is untouched
    and no warning fires."""
    content = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        '<head><title>Stub</title></head>\n'
        '<body><p>Plain prose.</p></body>\n'
        '</html>\n'
    ).encode("utf-8")
    root = _parse(content)
    before = etree.tostring(root)
    restored = _restore_mathml(root, {})
    assert restored == 0
    assert etree.tostring(root) == before


# ── translate_chapter end-to-end with mocked LLM ──────────────────────────


def test_translate_chapter_preserves_mathml_byte_identical() -> None:
    """End-to-end: pass a chapter containing <p>The equation
    <math>E=mc²</math> is famous.</p> through translate_chapter with a
    mocked LLM that returns the surrounding prose translated and the
    placeholder span preserved. Verify:
      * the original <math> subtree is byte-identical in the output
      * the surrounding prose IS translated (i.e. the placeholder did
        get to the LLM and back)
    """
    chapter = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        '<head><title>Ch1</title></head>\n'
        '<body><p>The equation <math xmlns="http://www.w3.org/1998/Math/MathML">'
        '<mi>E</mi><mo>=</mo><mi>m</mi><msup><mi>c</mi><mn>2</mn></msup>'
        '</math> is famous.</p></body>\n'
        '</html>\n'
    ).encode("utf-8")

    # Snapshot the exact math subtree bytes from the source to compare
    # later. `with_tail=False` excludes the trailing prose " is famous."
    # — the tail belongs to the surrounding paragraph and is expected to
    # change when the paragraph is translated.
    src_root = etree.fromstring(chapter)
    original_math = src_root.xpath("//*[local-name()='math']")[0]
    original_math_bytes = etree.tostring(original_math, with_tail=False)

    # Mock _request_translations to return the prose with the placeholder
    # span faithfully preserved — this is what a well-behaved LLM does
    # under the existing "preserve inline tags" prompt rule.
    async def fake_request(blocks, *args, **kwargs):
        # There are two blocks: the <title> and the <p>. Look up by id.
        out = []
        for b in blocks:
            html = b["html"]
            if "libyx-mathml-placeholder" in html:
                out.append({
                    "id": b["id"],
                    "html": (
                        'Ekvationen '
                        '<span class="libyx-mathml-placeholder" '
                        'data-libyx-math-id="libyx-math-0"></span> '
                        'är berömd.'
                    ),
                })
            else:
                out.append({"id": b["id"], "html": "Ch1"})
        return out

    with patch("app.translator._request_translations", side_effect=fake_request):
        translated, _summary, _report = asyncio.run(translate_chapter(
            chapter, "Swedish", "deepseek/deepseek-v4-flash", None, "",
        ))

    out_root = etree.fromstring(translated.encode("utf-8"))
    out_math = out_root.xpath("//*[local-name()='math']")
    assert len(out_math) == 1, "math subtree must be restored exactly once"
    assert etree.tostring(out_math[0], with_tail=False) == original_math_bytes, (
        "math subtree must be byte-identical to source"
    )

    # Surrounding prose is translated.
    paragraph_text = "".join(out_root.xpath("//*[local-name()='p']")[0].itertext())
    assert "Ekvationen" in paragraph_text
    assert "berömd" in paragraph_text
    # And the placeholder is gone.
    assert "libyx-mathml-placeholder" not in translated


def test_translate_chapter_no_math_unchanged_behaviour() -> None:
    """Smoke-test: a chapter without MathML behaves exactly as before —
    stash/restore is a no-op path. Guards against regressing the common
    case."""
    chapter = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml">\n'
        '<head><title>Ch1</title></head>\n'
        '<body><p>Plain prose, no math.</p></body>\n'
        '</html>\n'
    ).encode("utf-8")

    async def fake_request(blocks, *args, **kwargs):
        return [
            {"id": b["id"], "html": "Vanlig prosa, ingen matte."}
            if "Plain" in b["html"] else
            {"id": b["id"], "html": "Ch1"}
            for b in blocks
        ]

    with patch("app.translator._request_translations", side_effect=fake_request):
        translated, _summary, _report = asyncio.run(translate_chapter(
            chapter, "Swedish", "deepseek/deepseek-v4-flash", None, "",
        ))
    assert "Vanlig prosa" in translated
    # No <math>, no placeholder, no errors.
    assert "libyx-mathml-placeholder" not in translated
