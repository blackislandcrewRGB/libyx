"""Unit tests for sub-batch splitting (Fix A).

Test A: 90-marker chapter splits into 2 sub-batches; missing sub-batch 1
        routes only markers 64-89 to rescue, markers 0-63 reinsert correctly.
Test B: ≤64-marker chapter produces single sub-text + bare cid (no _00 suffix).
"""

from __future__ import annotations

from app.batch_marker import _split_marked_text, extract_chapter_markers
from app.batch_providers import _sub_idx_from_cid

_XHTML_NS = "http://www.w3.org/1999/xhtml"

# ── helpers ───────────────────────────────────────────────────────────────────


def _make_chapter_xhtml(n_paragraphs: int) -> bytes:
    """Build a minimal XHTML chapter with n_paragraphs <p> elements."""
    paras = "".join(f"<p>Block {i} content.</p>" for i in range(n_paragraphs))
    return (
        f"<?xml version='1.0' encoding='utf-8'?>"
        f"<html xmlns='{_XHTML_NS}'><body>{paras}</body></html>"
    ).encode()


def _make_marked_text(n_markers: int) -> str:
    """Build a marked-text string with exactly n_markers ⟦Pn⟧...⟦/Pn⟧ blocks."""
    return "".join(
        f"⟦P{i}⟧Block {i} content.⟦/P{i}⟧\n"
        for i in range(n_markers)
    )


# ── Test A: 90-marker chapter, sub-batch 1 missing ───────────────────────────


class TestSubBatchPartialMiss:
    """90 markers → 2 sub-batches (0-63 + 64-89); sub-batch 1 missing from
    results; finalize grouping logic routes only 64-89 to rescue."""

    def _build_custom_id_map(self) -> dict[str, str]:
        """Simulate what _submit_* produces for a 90-marker chapter."""
        # chapter_a is at ch_idx=0; sub_batch_total=2 → cids get _XX suffix.
        return {
            "chapter_0000_00": "chapter_a",
            "chapter_0000_01": "chapter_a",
        }

    def test_split_produces_two_sub_texts(self):
        """_split_marked_text(90-marker text, 64) returns exactly 2 sub-texts."""
        marked = _make_marked_text(90)
        sub_texts = _split_marked_text(marked, 64)
        assert len(sub_texts) == 2, (
            f"Expected 2 sub-texts for 90 markers, got {len(sub_texts)}"
        )

    def test_sub_batch_0_has_64_markers(self):
        """First sub-text contains markers 0-63 (exactly 64)."""
        import re
        marked = _make_marked_text(90)
        sub_texts = _split_marked_text(marked, 64)
        ids_in_0 = re.findall(r"⟦P(\d+)⟧", sub_texts[0])
        assert len(ids_in_0) == 64, (
            f"Sub-batch 0 should have 64 markers, got {len(ids_in_0)}"
        )
        assert ids_in_0[0] == "0"
        assert ids_in_0[-1] == "63"

    def test_sub_batch_1_has_26_markers(self):
        """Second sub-text contains markers 64-89 (exactly 26)."""
        import re
        marked = _make_marked_text(90)
        sub_texts = _split_marked_text(marked, 64)
        ids_in_1 = re.findall(r"⟦P(\d+)⟧", sub_texts[1])
        assert len(ids_in_1) == 26, (
            f"Sub-batch 1 should have 26 markers, got {len(ids_in_1)}"
        )
        assert ids_in_1[0] == "64"
        assert ids_in_1[-1] == "89"

    def test_missing_sub_batch_1_only_missing_26_markers(self):
        """When sub-batch 1 is absent from results, only markers 64-89 end up
        in `missing` after reinsert_translations."""
        from app.batch_marker import reinsert_translations
        from lxml import etree

        marked = _make_marked_text(90)
        sub_texts = _split_marked_text(marked, 64)

        # Build a chapter XML with 90 <p> elements.
        raw = _make_chapter_xhtml(90)
        elements, _marked, root = extract_chapter_markers(raw)
        assert len(elements) == 90

        # custom_id_map: sub-batch 0 present, sub-batch 1 absent.
        custom_id_map = self._build_custom_id_map()
        text_by_cid = {
            "chapter_0000_00": sub_texts[0],  # present
            # "chapter_0000_01" intentionally absent
        }

        # Replicate the by_chapter_parts grouping from finalize_batch_job.
        by_chapter_parts: dict[str, list[tuple[int, str]]] = {}
        for cid, our_id in custom_id_map.items():
            text = text_by_cid.get(cid)
            if text:
                sub_idx = _sub_idx_from_cid(cid)
                by_chapter_parts.setdefault(our_id, []).append((sub_idx, text))

        chapters_with_result = set(by_chapter_parts)
        missing_chapters = [
            our_id for our_id in dict.fromkeys(custom_id_map.values())
            if our_id not in chapters_with_result
        ]
        by_chapter = {
            our_id: "".join(t for _, t in sorted(parts))
            for our_id, parts in by_chapter_parts.items()
        }

        # chapter_a is NOT missing at the chapter level — sub-batch 0 returned.
        assert "chapter_a" not in missing_chapters, (
            "chapter_a should not be missing — sub-batch 0 returned"
        )

        # The combined text for chapter_a contains only the 64 markers from sub-batch 0.
        import re as _re
        combined = by_chapter["chapter_a"]
        ids_in_combined = _re.findall(r"⟦P(\d+)⟧", combined)
        assert len(ids_in_combined) == 64, (
            f"Combined text should have 64 markers (sub-batch 0), got {len(ids_in_combined)}"
        )

        # Reinsert the combined translations (sub-batch 0 only).
        from app.batch_marker import parse_marked_response
        translations = parse_marked_response(combined)
        _new_root, _new_elements, block_missing = reinsert_translations(
            root, elements, translations, chapter="chapter_a",
        )

        # Exactly the 26 markers from sub-batch 1 (ids 64-89) are in missing.
        assert set(block_missing) == set(range(64, 90)), (
            f"Expected missing indices 64-89, got {sorted(block_missing)}"
        )

    def test_sub_batch_0_markers_reinsert_correctly(self):
        """After reinsertion, elements 0-63 carry translated text from sub-batch 0."""
        from app.batch_marker import parse_marked_response, reinsert_translations

        marked = _make_marked_text(90)
        sub_texts = _split_marked_text(marked, 64)
        raw = _make_chapter_xhtml(90)
        elements, _marked, root = extract_chapter_markers(raw)

        # Pretend translation: add a " [TR]" suffix to each block's content.
        translated_sub0 = "".join(
            f"⟦P{i}⟧Block {i} translated.⟦/P{i}⟧\n"
            for i in range(64)
        )
        translations = parse_marked_response(translated_sub0)
        _new_root, new_elements, block_missing = reinsert_translations(
            root, elements, translations, chapter="chapter_a",
        )

        # Elements 0-63 must be translated (not missing).
        for i in range(64):
            assert i not in block_missing, f"Element {i} should not be missing"
            inner = "".join(new_elements[i].itertext())
            assert "translated" in inner, (
                f"Element {i} should have translated text, got: {inner!r}"
            )


# ── Test B: small chapter (≤64 markers) → single sub-text + bare cid ─────────


class TestSingleSubBatch:
    """A chapter with ≤64 markers takes the fast path: one sub-text, bare cid."""

    def test_split_10_markers_returns_single_sub_text(self):
        """_split_marked_text(10-marker text, 64) returns exactly 1 sub-text."""
        marked = _make_marked_text(10)
        sub_texts = _split_marked_text(marked, 64)
        assert len(sub_texts) == 1, (
            f"Expected 1 sub-text for 10 markers, got {len(sub_texts)}"
        )

    def test_split_single_returns_original_text_unchanged(self):
        """The single sub-text is the original marked text (no modification)."""
        marked = _make_marked_text(10)
        sub_texts = _split_marked_text(marked, 64)
        assert sub_texts[0] == marked

    def test_split_exactly_64_markers_returns_single_sub_text(self):
        """_split_marked_text(64-marker text, 64) stays under threshold → 1 sub-text."""
        marked = _make_marked_text(64)
        sub_texts = _split_marked_text(marked, 64)
        assert len(sub_texts) == 1, (
            f"Expected 1 sub-text for exactly 64 markers, got {len(sub_texts)}"
        )

    def test_small_chapter_produces_bare_cid(self):
        """A chapter entry with sub_batch_total=1 produces cid 'chapter_0000' (no _XX)."""
        # Replicate the cid-generation logic from _submit_mistral / _submit_anthropic
        # / _submit_openai / _submit_gemini — all four use the same pattern.
        chapters = [
            {
                "chapter_id": "chapter_a",
                "chapter_name": "Chapter A",
                "marked_text": _make_marked_text(10),
                "ch_idx": 0,
                "sub_batch_idx": 0,
                "sub_batch_total": 1,
            }
        ]

        cids = []
        for i, ch in enumerate(chapters):
            ch_idx    = ch.get("ch_idx", i)
            sub_total = ch.get("sub_batch_total", 1)
            sub_idx   = ch.get("sub_batch_idx", 0)
            cid = (
                f"chapter_{ch_idx:04d}_{sub_idx:02d}"
                if sub_total > 1
                else f"chapter_{ch_idx:04d}"
            )
            cids.append(cid)

        assert len(cids) == 1
        assert cids[0] == "chapter_0000", (
            f"Expected 'chapter_0000', got {cids[0]!r}"
        )
        # 'chapter_0000' has 2 underscores in it (before '0000'); a suffixed cid
        # would be 'chapter_0000_00' with 3 parts when split on '_'.
        assert len(cids[0].split("_")) == 2, (
            f"Single sub-batch cid must have form 'chapter_NNNN' (2 parts), "
            f"got {cids[0]!r} ({len(cids[0].split('_'))} parts)"
        )

    def test_large_chapter_produces_suffixed_cids(self):
        """Contrast: a chapter with sub_batch_total=2 produces cids with _XX suffix."""
        chapters = [
            {
                "chapter_id": "chapter_a",
                "chapter_name": "Chapter A",
                "marked_text": _make_marked_text(64),
                "ch_idx": 0,
                "sub_batch_idx": 0,
                "sub_batch_total": 2,
            },
            {
                "chapter_id": "chapter_a",
                "chapter_name": "Chapter A",
                "marked_text": _make_marked_text(26),
                "ch_idx": 0,
                "sub_batch_idx": 1,
                "sub_batch_total": 2,
            },
        ]

        cids = []
        for i, ch in enumerate(chapters):
            ch_idx    = ch.get("ch_idx", i)
            sub_total = ch.get("sub_batch_total", 1)
            sub_idx   = ch.get("sub_batch_idx", 0)
            cid = (
                f"chapter_{ch_idx:04d}_{sub_idx:02d}"
                if sub_total > 1
                else f"chapter_{ch_idx:04d}"
            )
            cids.append(cid)

        assert cids == ["chapter_0000_00", "chapter_0000_01"], (
            f"Expected ['chapter_0000_00', 'chapter_0000_01'], got {cids}"
        )


# ── Test C: _sub_idx_from_cid helper ─────────────────────────────────────────


class TestSubIdxFromCid:
    """Verify the cid parser extracts sub-batch index correctly."""

    def test_bare_cid_returns_0(self):
        assert _sub_idx_from_cid("chapter_0003") == 0

    def test_suffixed_cid_returns_index(self):
        assert _sub_idx_from_cid("chapter_0003_02") == 2

    def test_suffixed_cid_00_returns_0(self):
        assert _sub_idx_from_cid("chapter_0003_00") == 0

    def test_suffixed_cid_01_returns_1(self):
        assert _sub_idx_from_cid("chapter_0000_01") == 1
