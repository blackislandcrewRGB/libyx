"""Tests for app.critic.find_block_for_span — specifically the 0.50 boundary.

The audit (content_processing findings) found an off-by-one: scrub_spans kept
spans with coverage >= 0.50 but find_block_for_span only selected blocks with
coverage > 0.50.  A span at exactly 0.50 would survive scrubbing but silently
fail to be targeted for polish.  Fixed to use >= 0.50 in find_block_for_span.
"""

from app.critic import find_block_for_span


def _block(id_: int, html: str) -> dict:
    return {"id": str(id_), "html": html}


def test_exact_50_coverage_finds_block():
    """A span with exactly 50% coverage should be selected (matching scrub_spans)."""
    # 8-char block, 4-char span  → 4/4 would be 100%; but we control the match.
    # Use a block and span where the longest common substring is exactly
    # len(span) * 0.50 characters.
    #
    # block_html = "AAAABBBB"  (8 chars)
    # span       = "AAAA1234"  (8 chars)
    # Longest common substring = "AAAA" → size = 4 → coverage = 4/8 = 0.50
    block_html = "AAAABBBB"
    span = "AAAA1234"

    blocks = [_block(0, block_html)]
    result = find_block_for_span(span, blocks)
    assert result == 0, (
        f"span with 0.50 coverage should be selected; got {result!r}"
    )


def test_below_50_coverage_not_found():
    """A span below 50% coverage should return None."""
    # block = "AAAABBBB" (8 chars), span = "AAAA12345678" (12 chars)
    # Longest common = "AAAA" → size = 4 → coverage = 4/12 ≈ 0.33
    block_html = "AAAABBBB"
    span = "AAAA12345678"

    blocks = [_block(0, block_html)]
    result = find_block_for_span(span, blocks)
    assert result is None


def test_above_50_coverage_finds_block():
    """A span well above 50% still finds the block."""
    block_html = "Hello, world this is a test"
    span = "Hello, world this is"

    blocks = [_block(5, block_html)]
    result = find_block_for_span(span, blocks)
    assert result == 5


def test_exact_match_finds_block():
    """Exact substring match takes fast-path and returns correct block."""
    blocks = [
        _block(0, "<p>Something else</p>"),
        _block(1, "<p>The target phrase.</p>"),
        _block(2, "<p>Another paragraph</p>"),
    ]
    result = find_block_for_span("The target phrase.", blocks)
    assert result == 1


def test_best_block_wins_among_multiple():
    """When multiple blocks have >= 0.50 coverage, highest coverage wins."""
    span = "AAAA5678"  # 8 chars
    blocks = [
        _block(0, "AAAA0000"),   # "AAAA" match → 4/8 = 0.50
        _block(1, "AAAA567X"),   # "AAAA567" match → 7/8 = 0.875
    ]
    result = find_block_for_span(span, blocks)
    assert result == 1
