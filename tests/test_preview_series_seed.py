"""Preview must carry the series seed, and the chain must stop losing settings.

Preview chapter promotes its glossary to the book's own (H12), and the full run's
idempotency check returns *before* `apply_series_seed` is ever reached
(cli/sidecar.py). So a preview that dropped the seed did not merely show a sample
without the carry-over — it wrote a seedless glossary the full run then reused,
locking the finished book out of its inheritance. Silently: the reuse prefill
also clears the user's series selection on the way past, so the UI ends up
agreeing with the wrong outcome.

Traced on a real case: *Nightfall*, book 6 of a series, whose glossary run logged
`Series seed from 4c163a0ed171: carried 145, added 70`. Previewing first would
have cost all 145.

The third finding is the one worth a permanent test. `name_policy` went missing
on exactly this chain (D-…, "the preview silently ran on Auto while the book ran
on the user's choice"), `deep_terms` went missing on exactly this chain, and now
`series_seed_epub_id`. Three settings, one hand-mirrored path of six files:
main.ts → lib.rs → sidecar.rs → sidecar.py → jobs.py → _prepare_preview_glossary.
`test_the_two_start_payloads_do_not_drift` is the guard.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

REPO = Path(__file__).resolve().parent.parent
MAIN_TS = REPO / "src" / "main.ts"
LIB_RS = REPO / "src-tauri" / "src" / "lib.rs"
SIDECAR_RS = REPO / "src-tauri" / "src" / "sidecar.rs"
SIDECAR_PY = REPO / "cli" / "sidecar.py"
JOBS_PY = REPO / "app" / "jobs.py"


def _fn_args(src: str, decl: str) -> str:
    """The parameter list of a Rust fn / Python def, up to the closing paren."""
    assert decl in src, f"{decl} is gone — re-check this test"
    return src.split(decl, 1)[1].split(")", 1)[0]


# ── the seed reaches every link in the chain ────────────────────────────────

def test_the_frontend_sends_the_seed_on_both_preview_entry_points():
    """Two ways into a preview: straight to the sample, or via the
    review-glossary pause. The pause builds the glossary through start_glossary,
    so BOTH have to carry it or one of them promotes a seedless glossary."""
    src = MAIN_TS.read_text(encoding="utf-8")
    direct = src.split('invoke<string>("start_preview_chapter", {', 1)[1] \
                .split("});", 1)[0]
    assert "seriesSeedEpubId" in direct, \
        "runPreviewChapter no longer sends the series seed"

    # Anchored on the invoke, not on the function's first `});` — that one
    # closes the render() call above it.
    pause = src.split("async function startPreviewGlossaryReview(", 1)[1] \
               .split('invoke("start_glossary", {', 1)[1].split("});", 1)[0]
    assert "seriesSeedEpubId" in pause, \
        "the review-before-preview pause no longer sends the series seed"
    assert "autoGlossary" in pause, (
        "the pause omits autoGlossary, which the sidecar defaults to True — a "
        "voice-only preview would run and bill Pass 1a on a run that asked for "
        "no name list, then stamp extracted_by['names'] so nothing notices")


def test_the_rust_command_and_the_stdin_variant_both_declare_it():
    lib = _fn_args(LIB_RS.read_text(encoding="utf-8"),
                   "async fn start_preview_chapter(")
    assert "series_seed_epub_id: Option<String>" in lib, \
        "the Tauri command dropped the seed parameter"
    variant = SIDECAR_RS.read_text(encoding="utf-8") \
        .split("StartPreview {", 1)[1].split("\n    },", 1)[0]
    assert "series_seed_epub_id: Option<String>" in variant, \
        "SidecarCommand::StartPreview dropped the seed field"


def test_the_python_handler_and_job_both_take_it():
    handler = SIDECAR_PY.read_text(encoding="utf-8") \
        .split("await preview_chapter_job(", 1)[1].split("\n            )", 1)[0]
    assert "series_seed_epub_id=payload.get(\"series_seed_epub_id\")" in handler, \
        "_handle_start_preview no longer forwards the seed"

    jobs = JOBS_PY.read_text(encoding="utf-8")
    assert "series_seed_epub_id: str | None = None," in \
        _fn_args(jobs, "async def preview_chapter_job("), \
        "preview_chapter_job no longer accepts a seed"
    assert "series_seed_epub_id=series_seed_epub_id" in \
        jobs.split("glossary = await _prepare_preview_glossary(", 1)[1].split(")", 1)[0], \
        "preview_chapter_job accepts the seed but does not pass it on"


def test_the_seed_is_resolved_before_anything_is_paid_for():
    """Same rule as the full run: a seed that has gone missing or belongs to
    another language stops the run before Pass 1a's bill — and on THIS path a
    silent from-scratch fallback would then be promoted and inherited."""
    body = JOBS_PY.read_text(encoding="utf-8") \
        .split("async def _prepare_preview_glossary(", 1)[1] \
        .split("\nasync def ", 1)[0]
    resolve = body.index("resolve_series_seed(series_seed_epub_id")
    build = body.index("await build_glossary_fast(")
    assert resolve < build, \
        "the seed is validated after Pass 1a has already been paid for"


def test_the_merge_runs_after_each_pass_that_can_change_the_glossary():
    """Applied after Pass 1a and again after Pass 1b. The full run documents
    why re-merging beats patching: the merge is always seed × fresh, never
    file × fresh, so applying it again with the complete glossary is exactly
    equivalent to having applied it once at the end."""
    body = JOBS_PY.read_text(encoding="utf-8") \
        .split("async def _prepare_preview_glossary(", 1)[1] \
        .split("\nasync def ", 1)[0]
    assert body.count("_apply_seed(") >= 3, (
        "expected the helper plus a call after Pass 1a and after Pass 1b; "
        f"found {body.count('_apply_seed(')}")
    assert "_apply_seed(fast_only.model_dump(by_alias=True))" in body, \
        "the fast-only glossary is promoted without the carry-over"
    assert "merged_dict = _apply_seed(merged_dict)" in body, \
        "the Pass 1b glossary is promoted without the carry-over"


def test_a_carry_over_only_preview_still_builds_a_glossary():
    """Auto-glossary off + no voice + a seed reads nothing and costs nothing,
    but it is still a glossary the preview must show — and promote."""
    jobs = JOBS_PY.read_text(encoding="utf-8")
    # The gate gained a fourth term (a glossary already on disk) and moved to a
    # parenthesised form, so it is read by slice rather than by a single-line
    # regex — which matched the shape rather than the meaning.
    gate = jobs[jobs.index("if (enable_glossary or enable_voice_analysis"):]
    gate = gate[:gate.index("):") + 2]
    assert "series_seed_epub_id" in gate, \
        f"a carry-over-only preview skips the glossary phase: {gate!r}"


# ── what actually lands on disk ─────────────────────────────────────────────
#
# The tests above read source; this one runs the function. It is the one that
# would have caught the bug on its own — every source assertion above can be
# satisfied by a chain that threads the argument correctly and then never uses it.

VOLUME_ONE = {
    "names": ["Corvian", "Dorcas"],
    "terms": [{"term": "atramen", "description": "a colour",
               "suggested_translation": "atramen"}],
    "voice_profile": {"tone": "elegiac", "register": "high",
                      "narrator_pov": "first", "sentence_rhythm": "long"},
    "formality": "formal",
    "schema_version": "2.0",
}


class _StubRunner:
    """`_prepare_preview_glossary` only ever reports phase labels."""

    async def set_state(self, *_a, **_kw) -> None:
        return None


@pytest.fixture
def work_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("app.storage.WORK_DIR", tmp_path)
    return tmp_path


def _book(epub_id: str, *, glossary=None, meta=None):
    from app.storage import book_paths, save_meta

    paths = book_paths(epub_id)
    paths.root.mkdir(parents=True, exist_ok=True)
    save_meta(paths, {"epub_id": epub_id, "filename": f"{epub_id}.epub",
                      **(meta or {})})
    if glossary is not None:
        paths.glossary.write_text(json.dumps(glossary, ensure_ascii=False),
                                  encoding="utf-8")
    return paths


def _run_preview_glossary(paths, **kwargs):
    from app import jobs
    from app.glossary import FastGlossary

    fresh = FastGlossary(names=["Baldanders"], terms=[])
    # Both are imported INSIDE _prepare_preview_glossary, so the source modules
    # are the patch targets — patching app.jobs.* would bind nothing and the
    # test would exercise the real EPUB reader.
    with patch("app.epub.extract_book_chapters", return_value=["Some prose."]), \
         patch("app.glossary.build_glossary_fast",
               new=AsyncMock(return_value=fresh)):
        return asyncio.run(jobs._prepare_preview_glossary(
            runner=_StubRunner(), job_id="preview-job", paths=paths,
            target_language="Swedish", fast_model="m", style_model="m",
            run_style_pass=False, **kwargs,
        ))


def test_the_promoted_glossary_carries_the_earlier_volume(work_dir):
    """The whole point: what the preview promotes is what the full run reuses,
    because the full run's idempotency check returns before it would ever apply
    a seed itself."""
    _book("vol1", glossary=VOLUME_ONE, meta={"target_language": "Swedish"})
    vol2 = _book("vol2")

    result = _run_preview_glossary(vol2, series_seed_epub_id="vol1")

    assert result["names"] == ["Corvian", "Dorcas", "Baldanders"], result["names"]
    on_disk = json.loads(vol2.glossary.read_text(encoding="utf-8"))
    assert on_disk == result, "the promoted glossary is not the merged one"
    # Terminology and voice ride along — half of what the feature promises, and
    # the half a from-scratch preview glossary silently threw away.
    assert [t["term"] for t in on_disk["terms"]] == ["atramen"]
    assert on_disk["voice_profile"]["tone"] == "elegiac"
    # The editor's "what carried over" screen reads this file.
    assert (vol2.root / "series_merge.json").exists(), \
        "series_merge.json missing — the review screen has nothing to show"


def test_without_a_seed_nothing_changes(work_dir):
    """The no-seed path must be untouched: same fresh glossary, still promoted."""
    vol2 = _book("vol2")

    result = _run_preview_glossary(vol2, series_seed_epub_id=None)

    assert result["names"] == ["Baldanders"]
    assert json.loads(vol2.glossary.read_text(encoding="utf-8")) == result
    assert not (vol2.root / "series_merge.json").exists()


def test_a_seed_pointing_at_another_language_stops_the_preview(work_dir):
    """Before any pass is paid for. A silent from-scratch fallback here would be
    promoted and then inherited by the full run — the drift the user picked the
    feature to avoid, made permanent."""
    from app.jobs import SeriesSeedError

    _book("vol1", glossary=VOLUME_ONE, meta={"target_language": "German"})
    vol2 = _book("vol2")

    with pytest.raises(SeriesSeedError):
        _run_preview_glossary(vol2, series_seed_epub_id="vol1")
    assert not vol2.glossary.exists(), \
        "a refused seed still promoted a glossary"


# ── the guard the three lost settings all needed ────────────────────────────

def test_the_two_start_payloads_do_not_drift():
    """Every glossary-shaping setting the full run accepts must also reach the
    preview, or the preview promotes a glossary built to different rules and the
    full run inherits it.

    Deliberately not a blanket signature diff: the two commands legitimately
    differ (output_path, chapter_overrides, review_translation are meaningless
    for a one-chapter sample). This pins the settings that shape the GLOSSARY,
    which is the object that outlives the preview.
    """
    lib = LIB_RS.read_text(encoding="utf-8")
    full = _fn_args(lib, "async fn start_translation(")
    prev = _fn_args(lib, "async fn start_preview_chapter(")
    glossary_shaping = [
        "glossary_fast_model",
        "glossary_style_model",
        "name_policy",
        "deep_terms",
        "series_seed_epub_id",
    ]
    for setting in glossary_shaping:
        assert setting in full, f"{setting} is gone from start_translation"
        assert setting in prev, (
            f"{setting} shapes the glossary and reaches the full run but not the "
            "preview — the preview PROMOTES its glossary, so the full run would "
            "inherit one built to different rules")
