"""Preview chapter is available on a Library "Continue" run.

The user's argument, and it holds: that screen can start the WHOLE translation,
so refusing the cheaper one-chapter version of the same thing had no defensible
reason. The backend never needed changing — `_handle_start_preview` has taken an
`epub_id` and reused the registered book since the review-glossary pause was
built, and `_prepare_preview_glossary` then copies the existing glossary.json
instead of rebuilding it. The gate was frontend-only.
"""
from __future__ import annotations

import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
SIDECAR = (REPO / "cli" / "sidecar.py").read_text(encoding="utf-8")


def _fn(src: str, sig: str) -> str:
    i = src.index(sig)
    parens = 0
    body_start = None
    for k in range(i, len(src)):
        c = src[k]
        if c == "(":
            parens += 1
        elif c == ")":
            parens -= 1
        elif c == "{" and parens == 0 and src[k + 1] == "\n":
            body_start = k
            break
    assert body_start is not None, f"no body brace after {sig!r}"
    depth = 0
    for k in range(body_start, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
    raise AssertionError(f"unbalanced braces after {sig!r}")


def test_the_backend_accepts_a_preview_against_a_registered_book():
    """The half that already worked. If this branch ever goes, the frontend gate
    below becomes a promise the sidecar cannot keep."""
    fn = SIDECAR[SIDECAR.index("async def _handle_start_preview("):]
    fn = fn[:fn.index("\nasync def ", 10)]
    assert 'epub_id_in = payload.get("epub_id")' in fn
    assert "paths = book_paths(epub_id_in)" in fn, \
        "the reuse branch no longer resolves the registered book"
    assert "if not paths.source.exists():" in fn, \
        "the reuse branch stopped checking the book is really there"


def test_preview_is_enabled_on_a_reuse_run():
    """The whole fix. `canFreshOps` stays the gate for the two controls that
    genuinely need a fresh book; Preview is not one of them.

    The render branch no longer applies the answer directly — it records it, so
    that `updateStartBtnState` can add the key gate on top without the two
    writers fighting (see the test below). What is pinned here is the term that
    matters: `reusing` is still enough."""
    fn = _fn(TS, "function render(next: AppState)")
    case = fn[fn.index('case "file-picked"'):]
    case = case[:case.index('case "glossary-generating"')]
    assert "previewBookReady = canFreshOps || reusing;" in case, \
        "Preview is gated on a fresh book again — a Continue run can start the " \
        "full translation but not the one-chapter sample"
    assert "previewBtn.disabled = !previewBookReady;" in case, \
        "the recorded answer no longer reaches the button"


def test_preview_carries_the_same_key_gate_as_start():
    """Preview runs the same translate model on one chapter, so the same
    blocker applies — and for a long time none of it reached this button.

    With no API key anywhere, Start and Build-glossary went grey with a reason
    on hover while Preview stayed live at full opacity quoting a price; pressing
    it called `start_preview_chapter` and dropped the user on a progress screen
    for a job the provider was always going to refuse. It was the only paid
    control the key gate never covered.
    """
    fn = _fn(TS, "function updateStartBtnState()")
    assert "previewBtn.disabled = startBtn.disabled || !previewBookReady;" in fn, \
        "Preview no longer inherits Start's blockers — it can be pressed with " \
        "no API key"
    assert "previewBtn.title = blocker;" in fn, \
        "a greyed Preview button gives no reason on hover"


def test_the_preview_screen_states_a_blocker_or_a_price():
    """The screen the button leads to had neither. It quoted no figure at all —
    the price lived on the button one screen back — and named no blocker, so
    "Run preview →" sat there green and enabled with no key in the app."""
    fn = _fn(TS, "function renderPreviewStartHint()")
    assert "runPreviewBtn.disabled = blocker !== \"\";" in fn, \
        "Run preview is no longer gated on the blocker"
    assert 't("previewOpts.cost"' in fn, \
        "the preview screen no longer states what the run will cost"
    # The figure must be READ from the badge that already owns it, never
    # estimated a second time — D-321 is the shape where one run quoted two
    # different totals on two surfaces.
    assert 'getElementById("preview-cost")' in fn, \
        "the preview screen estimates its own price instead of reading the badge"


def test_the_fresh_only_controls_stay_fresh_only():
    """Guards the opposite mistake: opening Preview must not open the two that
    really do need a fresh book. Review-before-translate would pause to build a
    glossary that already exists; seeding registers a new book."""
    fn = _fn(TS, "function render(next: AppState)")
    case = fn[fn.index('case "file-picked"'):]
    case = case[:case.index('case "glossary-generating"')]
    assert "seriesToggle.disabled = !canFreshOps;" in case, \
        "the series carry-over is no longer fresh-only"
    assert "applyReviewBeforeState(willBuildGlossary(), canFreshOps);" in case, \
        "review-before-translate is no longer fresh-only"


def test_a_pathless_book_is_always_previewed_by_id():
    """An empty `epubPath` reaching the sidecar is a confusing failure on a
    control that spends money, and there are three call sites — so the rule is
    enforced inside the runner rather than trusted from each caller."""
    fn = _fn(TS, "async function runPreviewChapter(")
    assert "const reuseEpubId = opts?.reuseEpubId" in fn, \
        "the reuse id is no longer resolved inside the runner"
    assert "pendingReuseEpubId" in fn, \
        "a pathless book cannot resolve to the book it is reusing"
    assert 'if (lastFile.path === "" && !reuseEpubId) return;' in fn, \
        "a pathless book with no id would start a job with an empty path"
    # Resolving it and then not using it is the same bug one step later: the
    # payload reads `opts?.reuseEpubId`, so the resolved value has to land there.
    assert "opts = { ...opts, reuseEpubId };" in fn, \
        "the resolved id never reaches the payload"


def test_the_explicit_option_still_wins():
    """The review-glossary pause targets the book IT registered, which is not
    necessarily the one pendingReuseEpubId points at. Its argument must not be
    overridden by the fallback."""
    fn = _fn(TS, "async function runPreviewChapter(")
    m = re.search(r"const reuseEpubId = opts\?\.reuseEpubId\s*\n?\s*\?\?", fn)
    assert m, "the caller's explicit id is no longer preferred over the fallback"


def test_the_start_handler_passes_the_reuse_id():
    """The preview-config screen's own Start button."""
    assert "pendingReuseEpubId ? { reuseEpubId: pendingReuseEpubId } : undefined" in TS, \
        "the preview-config Start button no longer targets the reused book"
