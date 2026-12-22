"""The per-option cost badges and the run total must be the same arithmetic.

Three surfaces on the Translate screen now quote different slices of one run:

  * each model card  -> `translate`, the translation pass on that model alone
  * Auto-glossary    -> `glossary`, what that option adds
  * Voice & style    -> `voice`, what that option adds
  * the Start box    -> `total`

They agree only because all four come from one `estimateJobCostUsd` call, which
has always computed the parts separately. The failure mode this guards is a
second computation growing next to the first: a part rendered from its own
arithmetic drifts from the sum it belongs to, and a user who checks by toggling
an option sees the total move by a different amount than the badge claims.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")
INDEX = (REPO / "index.html").read_text(encoding="utf-8")


def _fn_body(src: str, header: str) -> str:
    """Body of a `function name(` declaration.

    The body's opening brace is the first one that ENDS a line. Neither "first
    brace after the header" nor "last brace on the header line" survives this
    file: a return-type annotation carries braces of its own
    (`): { total: number; ... } {`), and a signature long enough to wrap puts
    the body brace on a later line than the name.
    """
    start = src.index(header)
    i = re.search(r"\{[ \t]*\r?\n", src[start:]).start() + start
    depth, j = 0, i
    while j < len(src):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return src[i:j]


def test_the_estimator_still_returns_the_parts():
    """The premise. `estimateJobCostUsd` breaking the total down is what makes
    every surface below derivable rather than recomputed."""
    # Header through the return type — i.e. everything up to the brace that
    # opens the body (the first one ending a line), so the type literal that
    # sits before it is inside the slice rather than cut off by it.
    start = MAIN_TS.index("function estimateJobCostUsd(")
    sig = MAIN_TS[start:start + re.search(r"\{[ \t]*\r?\n", MAIN_TS[start:]).start()]
    for part in ("total", "translate", "glossary", "voice", "review"):
        assert f"{part}: number" in sig, \
            f"estimateJobCostUsd no longer returns `{part}` — the badges have nothing to read"


def test_the_breakdown_survives_the_trip_to_the_ui():
    """estimateTotalUsd used to narrow the estimator's result to
    `{ total, review }`, which is why every surface could only say what the
    whole run costs. Narrowing it again silently removes the badges."""
    body = _fn_body(MAIN_TS, "function estimateTotalUsd(")
    # Two shapes pass: returning the estimator's result untouched, or spreading
    # it and ADDING to it (D-534 attaches `range` that way). What must never
    # pass is a hand-listed object, which is how the badges lost their inputs
    # the first time — so the spread has to be of `est` itself, not a rebuild.
    whole = re.search(r"return\s+est\s*;", body)
    extended = re.search(r"return\s*\{\s*\.\.\.est\s*,", body)
    assert whole or extended, (
        "estimateTotalUsd narrows the breakdown again — return the estimator's "
        "result whole (or spread it and add to it), or the option badges lose "
        "their inputs"
    )
    for part in ("total", "translate", "glossary", "voice", "review"):
        assert not re.search(rf"\b{part}\s*:\s*est\.{part}\b", body), (
            f"`{part}` is being copied out of the estimator's result by hand — "
            "that is the narrowing this test exists to catch, wearing a spread"
        )


def test_the_badges_read_the_shared_estimate_not_their_own_sums():
    """One call, two badges. A badge computing its own figure is how a part
    stops adding up to the total it sits next to."""
    body = _fn_body(MAIN_TS, "function renderOptionCostBadges(")
    assert body.count("estimateTotalUsd()") == 1, \
        "the badges no longer share a single estimate call"
    assert "estimateJobCostUsd(" not in body, \
        "a badge is running the estimator itself instead of reading the shared result"
    for part in ("est?.glossary", "est?.voice"):
        assert part in body, f"the badge for {part} is gone"


def test_the_model_cards_price_the_translation_pass_only():
    """A card is a question about one model, so it answers for the work that
    model does. It quoted the whole run until the headline estimate — the
    number it existed to match — was removed; and the shift was never actually
    constant, because "matches your translation provider" makes the glossary's
    price depend on which card you pick while gFastModel is resolved once."""
    body = _fn_body(MAIN_TS, "function annotateModelCards(")
    m = re.search(r"const cost\s*=\s*estimateJobCostUsd\([^;]*?\)\.(\w+);", body, re.S)
    assert m, "the per-card cost is no longer read from estimateJobCostUsd"
    assert m.group(1) == "translate", (
        f"model cards quote `.{m.group(1)}` — a card that moves when an unrelated "
        "option is toggled cannot be used to compare models"
    )


def test_a_badge_cannot_be_wiped_by_the_translator():
    """Both badges live inside `.option-card-title`. applySpec writes
    textContent for a bare key, so a data-i18n on the TITLE would delete the
    badge on the first translateDOM — the defect this file's siblings have hit
    with a chevron and with a select's options."""
    for badge_id in ("glossary-cost-badge", "voice-cost-badge"):
        i = INDEX.index(f'id="{badge_id}"')
        title_open = INDEX.rindex('<div class="option-card-title"', 0, i)
        title_tag = INDEX[title_open:INDEX.index(">", title_open)]
        assert "data-i18n" not in title_tag, (
            f"the title wrapping #{badge_id} carries data-i18n — the badge will be "
            "erased on the first translateDOM"
        )


def test_the_badge_says_nothing_rather_than_zero():
    """"$0.00" is a claim ("this is free"). On an unpriced model — OpenRouter,
    a custom endpoint — it is the one thing that cannot be said, and it is also
    wrong on a free Google run and before a book is chosen."""
    body = _fn_body(MAIN_TS, "function renderOptionCostBadges(")
    assert "translateRunIsFree()" in body, \
        "the badges quote a figure on a run that bills nothing"
    assert 'state.kind === "file-picked"' in body, \
        "the badges quote a figure before there is a book to price"
    assert re.search(r"amount\s*==\s*null\s*\|\|\s*amount\s*<=\s*0", body), \
        "a zero or missing amount no longer hides the badge"
