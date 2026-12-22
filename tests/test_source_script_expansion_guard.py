"""The expansion guard must not call a compact-script source's translation a
fabrication.

`_looks_like_hallucination` used one ceiling — 2.0x the source's character
count — for every language. That is correct for a Latin source and wrong for a
CJK one, which expands 2-4x into English simply because it writes a word in one
or two characters. A real report (Japanese -> English, 3 071 blocks) lost 653 of
them to it: the model returned a good translation, the guard rejected it, and
the finished book shipped a fifth of its paragraphs in Japanese.
docs/CJK_SOURCE_LENGTH_GUARD_INVESTIGATION.md has the diagnosis;
scripts/diag/measure_source_expansion.py has the numbers behind the ceilings.

The Latin cases are here to pin the OTHER half: that a fix for CJK did not
quietly loosen the guard where it was already right.
"""

from __future__ import annotations

import pytest

from app.translator import (
    _EXPANSION_CEILING_DEFAULT,
    _expansion_ceiling,
    _looks_like_hallucination,
)

# Verbatim from the report: chapter Section0001_0004, block 7 — the source as
# submitted and the translation Anthropic returned for it. The guard rejected
# this and wrote the Japanese into the finished book.
JA_SOURCE = (
    "途中すれ違う冒険者や商人、街の住人らしき人達から二度見されている気配を"
    "感じながらも、応じる事もなく。"
)
JA_TRANSLATION = (
    "Along the way I could feel the adventurers, merchants, and apparent "
    "townsfolk I passed doing double takes at me, but I didn't respond to any "
    "of them."
)


def _expand(source: str, ratio: float) -> str:
    """An English-looking string `ratio` times the source's length."""
    return "x" * int(len(source) * ratio)


def test_the_reported_block_is_not_a_hallucination():
    # The regression itself. Guard the premise too: if this pair ever stops
    # being a >2x expansion the test has stopped testing anything.
    assert len(JA_TRANSLATION) / len(JA_SOURCE) > 2.0
    assert not _looks_like_hallucination(JA_SOURCE, JA_TRANSLATION)


@pytest.mark.parametrize("ratio", [2.1, 2.7, 3.7, 4.9])
def test_japanese_source_accepts_its_measured_expansion_band(ratio):
    # FLORES-200 puts Japanese at p50 2.18 and max 3.69; Chinese reaches 4.26.
    # Everything up to the 5.0 ceiling is legitimate for a Han/kana source.
    source = JA_SOURCE * 3
    assert not _looks_like_hallucination(source, _expand(source, ratio))


def test_japanese_source_still_catches_real_fabrication():
    source = JA_SOURCE * 3
    assert _looks_like_hallucination(source, _expand(source, 6.0))


def test_korean_source_gets_its_own_tighter_ceiling():
    # Korean's measured maximum is 2.98, so it needs headroom the Latin default
    # denies it — but not as much as Han, and the guard should stay tighter.
    source = "그는 잠시 말을 멈추고 창밖으로 눈을 돌렸다. 거리는 이미 어둠에 잠겨 있었다." * 2
    assert _expansion_ceiling(source) == 4.0
    assert not _looks_like_hallucination(source, _expand(source, 2.9))
    assert _looks_like_hallucination(source, _expand(source, 4.5))


@pytest.mark.parametrize(
    "source",
    [
        "Han han stannade upp ett ögonblick och vände blicken mot fönstret.",
        "Er hielt einen Moment inne und wandte den Blick zum Fenster hinaus.",
        "Он на мгновение остановился и перевёл взгляд к окну на улицу.",
        "เขาหยุดชะงักไปชั่วครู่แล้วหันไปมองออกไปนอกหน้าต่างที่มืดมิดแล้ว",
    ],
)
def test_non_compact_sources_keep_the_original_ceiling(source):
    # Latin, Cyrillic and Thai all measured <= 2.25 max against English. The
    # default must not have moved for them — 2.0 is where it was calibrated.
    assert _expansion_ceiling(source) == _EXPANSION_CEILING_DEFAULT
    assert not _looks_like_hallucination(source, _expand(source, 1.9))
    assert _looks_like_hallucination(source, _expand(source, 2.1))


def test_a_latin_block_quoting_japanese_is_not_treated_as_japanese():
    # One quoted title among English prose is ~5 % of the letters; the compact
    # ceiling must need a real majority before it applies.
    source = (
        "He had been reading 月が導く異世界道中 all week, and could talk about "
        "very little else whenever the subject of novels came up at dinner."
    )
    assert _expansion_ceiling(source) == _EXPANSION_CEILING_DEFAULT


def test_short_input_branch_is_unchanged_for_latin():
    # Under 50 source chars the flat 200-char bound governs, exactly as before:
    # 2.0 * 40 = 80 never beats 200, so the max() is a no-op here.
    source = "He stopped and looked out of the window."
    assert len(source) < 50
    assert not _looks_like_hallucination(source, "x" * 200)
    assert _looks_like_hallucination(source, "x" * 201)


def test_short_input_branch_follows_the_ceiling_for_compact_scripts():
    # A 46-char Chinese block sits just inside the short branch, where the flat
    # 200 used to govern alone — yet 46 chars of Chinese legitimately reach 230
    # of English. The looser of the two bounds governs, so the flat one cannot
    # fail a block the ratio would have passed.
    source = "他停下脚步，望向窗外。街上已经完全暗了下来，只有远处一盏路灯还亮着微弱的光芒，照在石板路上。"
    assert len(source) < 50
    assert _expansion_ceiling(source) == 5.0
    bound = int(5.0 * len(source))
    assert bound > 200, "premise: the ratio bound has to beat the flat 200 here"
    assert not _looks_like_hallucination(source, "x" * bound)
    assert _looks_like_hallucination(source, "x" * (bound + 1))


def test_text_without_letters_falls_back_to_the_default():
    assert _expansion_ceiling("") == _EXPANSION_CEILING_DEFAULT
    assert _expansion_ceiling("— 1234 … 56.78 ‰") == _EXPANSION_CEILING_DEFAULT
