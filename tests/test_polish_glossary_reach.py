"""What the polish prompt is allowed to be missing, and what it must carry.

Three findings from docs/POLISH_GLOSSARY_IMPACT_INVESTIGATION.md, pinned:

* F1 — a book translated with Auto-glossary off has no glossary.json, and
  polish must handle that. The prompt path always could; the job-level gates
  refused first, and `scan_polishable_books` hid the book from the list before
  either could run.
* F3 — `name_policy` is a book-level user setting whose own directive says it
  "applies to every name in the text". Polish rewrites every sentence, and did
  not receive it.
* F4 — `name_renderings` carries the locked target-script spellings. Polish
  sees only the translated side, so without them it cannot tell a decided
  transliteration from a typo.

Both new blocks must land in the STABLE PREFIX. They are book-level constants;
putting them in the per-chapter suffix would re-cache the prompt on every
chapter (the failure `_assert_custom_text_stable` exists to catch).
"""
from __future__ import annotations

import re
from pathlib import Path

from app.polish_prompts import build_polish_system_prompt
from app.epub_backend import (
    TocLeaf, write_book, new_book, new_document, new_ncx, new_nav)

ROOT = Path(__file__).resolve().parent.parent


def _prefix(prompt: "str | tuple[str, str]") -> str:
    return prompt[0] if isinstance(prompt, tuple) else prompt


def _suffix(prompt: "str | tuple[str, str]") -> str:
    return prompt[1] if isinstance(prompt, tuple) else ""


# ── F1: no glossary at all ─────────────────────────────────────────────────


def test_prompt_builds_with_no_glossary() -> None:
    p = _prefix(build_polish_system_prompt("Swedish", "standard", None))
    assert "FROZEN TERMINOLOGY" in p
    assert "no glossary provided" in p
    # The voice section is structural — it must still be there so the body
    # rules that reference it stay defensible.
    assert "VOICE" in p


def test_prompt_builds_with_a_voice_only_glossary() -> None:
    """Auto-glossary off + Voice & style on writes a glossary with no names
    and no terms (D-281). That must not read as a broken glossary."""
    g = {"voice_profile": {"tone": "Dry, clipped."}}
    p = _prefix(build_polish_system_prompt("Swedish", "standard", g))
    assert "glossary present but empty" in p


def test_neither_polish_job_gates_on_a_missing_glossary() -> None:
    """The two job entry points must not refuse a book without glossary.json.

    Source-level because standing up a full job harness to prove a *removed*
    precondition would test the harness. The gate was a literal
    `paths.glossary.exists()` check followed by a failed-state write; both
    error keys are gone from en.json, so a re-introduction would also have to
    re-introduce a key — this pins the direct form.
    """
    src = (ROOT / "app" / "jobs.py").read_text(encoding="utf-8")
    for marker in ("error.noGlossarySourceAware", "error.noGlossaryPolishBatch"):
        assert marker not in src, f"{marker} is back — polish is gating on a glossary again"
    # The narrower check: no `if not paths.glossary.exists():` anywhere in the
    # polish half of the module.
    assert not re.search(r"if not paths\.glossary\.exists\(\):", src)


def test_no_polish_handler_gates_on_a_missing_glossary() -> None:
    """...and neither do the sidecar handlers, which run BEFORE those jobs.

    This test used to read `app/jobs.py` and `src-tauri/src/lib.rs` only, and
    passed for a year while the shipped app refused every no-glossary book with
    `glossary.json missing for epub_id=…`: three more gates sat in
    `cli/sidecar.py`, upstream of everything the two tests above inspect, and
    the commit that removed the others never touched that file. A guard that
    cannot see the layer the request passes through is not a guard.

    Scoped to the polish half of the module: `_handle_glossary_occurrences`
    genuinely needs a glossary (it counts its entries in the book text), so a
    blanket "no such check anywhere" assertion would be wrong.
    """
    src = (ROOT / "cli" / "sidecar.py").read_text(encoding="utf-8")
    assert "glossary.json missing for epub_id" not in src, (
        "a polish handler is refusing a book for its missing glossary again"
    )
    for fn in ("_run_polish_as_phase",
               "_handle_start_polish",
               "_handle_start_polish_batch"):
        start = src.index(f"async def {fn}(")
        # Up to the next top-level `async def` / `def`, i.e. this function only.
        rest = src[start + 1:]
        m = re.search(r"^(?:async )?def ", rest, re.M)
        body = rest[: m.start()] if m else rest
        assert "paths.glossary.exists()" not in body, (
            f"{fn} gates on glossary.json — polish handles its absence "
            f"(_polish_prompt_glossary logs 'polishing without')"
        )


def test_polishable_scan_does_not_require_a_glossary() -> None:
    """`scan_polishable_books` hid no-glossary books from the Polish tab
    entirely — no card, no message. Rust side, so read the source."""
    src = (ROOT / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
    scan = src[src.index("fn scan_polishable_books"):]
    scan = scan[:scan.index("\n}\n")]
    assert 'join("glossary.json")' not in scan
    # ...while the two artifacts polish genuinely needs are still required.
    assert 'join("source.epub")' in scan
    assert "has_xhtml" in scan


# ── F3: the name policy reaches polish ─────────────────────────────────────


def test_name_policy_reaches_the_polish_prompt() -> None:
    for policy in ("domesticate", "preserve"):
        p = _prefix(build_polish_system_prompt(
            "Swedish", "standard", {"name_policy": policy}))
        assert "# NAME POLICY" in p, f"{policy} missing from the polish prompt"


def test_name_policy_says_the_same_thing_in_both_passes() -> None:
    """Rendered by translate's formatter, not a second copy — the two passes
    stating one rule differently is the defect this fixes."""
    from app.translator import _format_name_policy
    block = _format_name_policy("domesticate")
    p = _prefix(build_polish_system_prompt(
        "Swedish", "standard", {"name_policy": "domesticate"}))
    assert block.strip() in p


def test_auto_policy_renders_nothing() -> None:
    """"auto" is the pre-policy behaviour (the model judges) and must not add
    an empty header to a prompt that is otherwise byte-stable."""
    p = _prefix(build_polish_system_prompt("Swedish", "standard", {"name_policy": "auto"}))
    assert "# NAME POLICY" not in p
    # Compared against a glossary that is present but carries no policy — NOT
    # against {}, which is falsy and takes the no-glossary branch entirely.
    bare = _prefix(build_polish_system_prompt("Swedish", "standard", {"name_policy": None}))
    assert p == bare


# ── F4: the locked spellings reach polish ──────────────────────────────────


def test_name_renderings_reach_the_polish_prompt() -> None:
    g = {"name_renderings": [{"source": "Whiskeyjack",
                              "target_rendering": "Уискиджек"}]}
    p = _prefix(build_polish_system_prompt("Russian", "standard", g))
    assert "# NAME RENDERINGS" in p
    assert "Уискиджек" in p


def test_no_renderings_adds_no_header() -> None:
    p = _prefix(build_polish_system_prompt("Swedish", "standard", {"names": ["Paran"]}))
    assert "# NAME RENDERINGS" not in p


# ── Both blocks are book-level constants → stable prefix ───────────────────


def test_new_blocks_land_in_the_stable_prefix_not_the_chapter_suffix() -> None:
    g = {
        "name_policy": "domesticate",
        "name_renderings": [{"source": "Whiskeyjack",
                             "target_rendering": "Уискиджек"}],
    }
    prompt = build_polish_system_prompt(
        "Russian", "standard", g, source_context="A chapter's source text.")
    assert isinstance(prompt, tuple), "source-aware polish must still split"
    prefix, suffix = prompt
    for marker in ("# NAME POLICY", "# NAME RENDERINGS", "Уискиджек"):
        assert marker in prefix
        assert marker not in suffix


def test_prefix_is_identical_across_chapters() -> None:
    g = {"name_policy": "preserve", "terms": [{"term": "Otataral",
                                               "suggested_translation": "Otataral"}]}
    a = build_polish_system_prompt("Swedish", "standard", g, source_context="chapter one")
    b = build_polish_system_prompt("Swedish", "standard", g, source_context="chapter two")
    assert a[0] == b[0]
    assert a[1] != b[1]


# ── F2: polish gets the same filtered copy translate does ──────────────────


def _book_with_source(tmp_path, prose: str):
    """A minimal book dir: source.epub only, which is all the ranking reads."""
    from app.storage import BookPaths

    book = new_book()
    book.set_identifier("polish-filter-test")
    book.set_title("Test")
    book.set_language("en")
    ch = new_document(title="One", file_name="c1.xhtml", lang="en")
    ch.content = f"<html><body><p>{prose}</p></body></html>"
    book.add_item(ch)
    book.add_item(new_ncx())
    book.add_item(new_nav())
    book.spine = ["nav", ch]
    book.toc = (TocLeaf(ch.file_name, ch.title, ch.get_id()),)
    root = tmp_path / "book"
    root.mkdir()
    write_book(book, root / "source.epub")
    return root


def test_polish_prompt_glossary_honours_the_user_threshold(tmp_path, monkeypatch):
    """The dial is a USER control. Polish enforcing a term the user excluded
    means rewriting finished prose toward a form the translator never saw."""
    import asyncio

    from app import jobs

    prose = ("Otataral hums. Otataral hums. Otataral hums. Otataral hums. "
             "A Warren opened once. ")
    root = _book_with_source(tmp_path, prose)

    stored = {
        "schema_version": "2.0",
        "min_term_occurrences": 4,
        "names": ["Otataral"],
        "terms": [
            {"term": "Otataral", "description": "ore", "suggested_translation": "otataral"},
            {"term": "Warren", "description": "a path", "suggested_translation": "warren"},
        ],
    }

    class _Paths:
        source = None
    paths = _Paths()
    paths.source = root / "source.epub"

    monkeypatch.setattr(jobs, "existing_valid_glossary", lambda _p: stored)

    class _Runner:
        async def set_state(self, *a, **k):
            return None

    out = asyncio.run(jobs._polish_prompt_glossary(_Runner(), "job", paths))
    kept = [t["term"] for t in out["terms"]]
    assert "Otataral" in kept, "a term over the threshold must survive"
    assert "Warren" not in kept, (
        "a term the user's threshold excluded reached polish — polish would be "
        "told it 'must appear in the given target form'"
    )


def test_polish_keeps_the_names_list_on_a_latin_target(tmp_path, monkeypatch):
    """Translate drops it (measured inert for RENDERING). Polish uses it as a
    do-not-touch list in a pass that rewrites every sentence — a different
    role, unmeasured, so the null result does not transfer."""
    import asyncio

    from app import jobs

    root = _book_with_source(tmp_path, "Paran walked. Paran walked. Paran walked. ")
    stored = {"schema_version": "2.0", "names": ["Paran"], "terms": []}

    class _Paths:
        source = None
    paths = _Paths()
    paths.source = root / "source.epub"
    monkeypatch.setattr(jobs, "existing_valid_glossary", lambda _p: stored)

    class _Runner:
        async def set_state(self, *a, **k):
            return None

    out = asyncio.run(jobs._polish_prompt_glossary(_Runner(), "job", paths))
    assert out["names"] == ["Paran"]


def test_both_polish_jobs_route_through_the_filter() -> None:
    src = (ROOT / "app" / "jobs.py").read_text(encoding="utf-8")
    assert src.count("await _polish_prompt_glossary(") == 2, (
        "a polish path reads the glossary raw again"
    )
    # The deliberate exception to test_names_prompt_drop's rule, pinned here so
    # it reads as a decision rather than an oversight.
    helper = src[src.index("async def _polish_prompt_glossary"):]
    helper = helper[:helper.index("\ndef ")]
    assert "_ranked_glossary_async(runner, job_id, paths, stored, None)" in helper
