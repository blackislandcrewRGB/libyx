"""Tests for `safe_id` in `app.storage`.

The previous implementation used regex-only sanitization:
  re.sub(r'[^A-Za-z0-9_-]', '_', name) or 'chapter'

IDs that differ only in punctuation (e.g. "chapter.1" vs "chapter_1")
both sanitized to "chapter_1", causing silent file overwrites and
duplicate chapter content in the output EPUB. The fix appends a 6-hex-char
MD5 suffix of the original name to guarantee uniqueness.

All expected suffix values were verified empirically before being committed
as assertions. To re-derive: `hashlib.md5(name.encode()).hexdigest()[:6]`.
"""

from __future__ import annotations

import hashlib

from app.storage import safe_id


# ── 1. Collision avoidance — the core bug fix ──────────────────────────────


def test_dot_vs_underscore_do_not_collide() -> None:
    """'chapter.1' and 'chapter_1' previously both mapped to 'chapter_1'.

    After the fix each gets a different 6-hex suffix derived from the
    original (pre-sanitization) name, so they produce different outputs.
    """
    a = safe_id("chapter.1")
    b = safe_id("chapter_1")
    assert a != b, (
        f"collision: safe_id('chapter.1') == safe_id('chapter_1') == {a!r}"
    )


def test_slash_vs_dot_do_not_collide() -> None:
    """EPUB item IDs often contain slashes: 'text/chapter1.xhtml'.
    Two IDs that differ only in punctuation must produce different paths."""
    a = safe_id("text/chapter1.xhtml")
    b = safe_id("text_chapter1_xhtml")
    assert a != b


def test_hyphen_vs_underscore_do_not_collide() -> None:
    """'my-chapter' and 'my_chapter' sanitize to the same prefix but must
    not collide — the hash distinguishes them."""
    assert safe_id("my-chapter") != safe_id("my_chapter")


# ── 2. Determinism ────────────────────────────────────────────────────────


def test_same_input_always_same_output() -> None:
    """safe_id must be deterministic across multiple calls — the path a job
    uses to write a chapter must equal the path used to read it back."""
    for name in ("chapter1", "text/ch01.xhtml", "chapter.1", ""):
        assert safe_id(name) == safe_id(name), (
            f"non-deterministic output for {name!r}"
        )


# ── 3. Format — sanitized prefix + 6-hex suffix ───────────────────────────


def test_pure_alphanumeric_format() -> None:
    """'ch01' has no unsafe characters — sanitized prefix == 'ch01'."""
    result = safe_id("ch01")
    expected_suffix = hashlib.md5(b"ch01").hexdigest()[:6]
    assert result == f"ch01_{expected_suffix}", repr(result)


def test_dot_sanitized_to_underscore_in_prefix() -> None:
    """Dots in the ID become underscores in the prefix part."""
    result = safe_id("chapter.1")
    expected_suffix = hashlib.md5(b"chapter.1").hexdigest()[:6]
    assert result == f"chapter_1_{expected_suffix}", repr(result)


def test_suffix_is_exactly_6_hex_chars() -> None:
    """The suffix must be exactly 6 lowercase hex characters."""
    import re
    for name in ("chapter1", "a.b", "", "x" * 100):
        result = safe_id(name)
        suffix = result.rsplit("_", 1)[-1]
        assert re.match(r"^[0-9a-f]{6}$", suffix), (
            f"suffix {suffix!r} is not 6 hex chars (input={name!r})"
        )


# ── 4. Edge cases ─────────────────────────────────────────────────────────


def test_empty_string_does_not_crash() -> None:
    """Empty input → 'chapter_{md5_of_empty}'.

    The sanitized part falls back to 'chapter' (the `or 'chapter'`
    guard), and the suffix is MD5('') = 'd41d8c'.
    """
    result = safe_id("")
    expected_suffix = hashlib.md5(b"").hexdigest()[:6]  # d41d8c
    assert result == f"chapter_{expected_suffix}", repr(result)
    assert isinstance(result, str)


def test_unicode_input_encoded_utf8() -> None:
    """Unicode characters are encoded as UTF-8 for the hash, so locale
    settings don't affect the suffix. Non-ASCII chars become underscores
    in the sanitized prefix."""
    name = "kapitel-ett-ö"
    result = safe_id(name)
    expected_suffix = hashlib.md5(name.encode("utf-8")).hexdigest()[:6]
    assert result.endswith(f"_{expected_suffix}"), repr(result)
    # The ö should have been sanitized away in the prefix
    assert "ö" not in result


def test_all_special_chars_become_underscores() -> None:
    """Non-safe characters are replaced with underscores (not stripped).

    '!!!###' → each char becomes '_', giving prefix '______' (6 underscores).
    The prefix is truthy so the 'chapter' fallback does NOT trigger.
    Only genuinely empty input triggers the 'chapter' fallback.
    """
    result = safe_id("!!!###")
    expected_suffix = hashlib.md5(b"!!!###").hexdigest()[:6]
    # 6 input chars → 6 underscores prefix, then _ separator, then suffix
    assert result == f"_______{expected_suffix}", repr(result)


# ── 5. Large-scale collision test ─────────────────────────────────────────


def test_no_collisions_across_1000_varied_ids() -> None:
    """Generate 1000 IDs with varying punctuation and verify all safe_id
    outputs are unique. Empirical confirmation that 6 hex chars is
    sufficient for the collision class we care about."""
    import itertools
    import string

    bases = ["chapter", "text", "section", "part", "appendix"]
    seps = list("./_- !")
    nums = list(range(40))

    ids: list[str] = []
    for base, sep, n in itertools.product(bases, seps, nums):
        ids.append(f"{base}{sep}{n}")
        if len(ids) >= 1000:
            break

    results = [safe_id(name) for name in ids]
    assert len(set(results)) == len(results), (
        f"collision found among {len(ids)} IDs: "
        + str([r for r in results if results.count(r) > 1][:5])
    )


# ── 6. Output is filesystem-safe ──────────────────────────────────────────


def test_output_contains_only_safe_chars() -> None:
    """The full output (prefix + underscore + suffix) must only contain
    characters safe for any filesystem: [A-Za-z0-9_-]."""
    import re
    tricky_inputs = [
        "chapter 1",         # space
        "text/chapter.xhtml", # slash + dot
        "Teil 1: Einleitung",  # colon + space
        "résumé",             # accented chars
        "",                   # empty
        "a" * 200,            # very long
    ]
    for name in tricky_inputs:
        result = safe_id(name)
        assert re.match(r"^[A-Za-z0-9_-]+$", result), (
            f"unsafe chars in safe_id({name!r}) → {result!r}"
        )
