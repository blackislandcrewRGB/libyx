"""The free-tier UI gate: every id and key it names must actually exist.

The gate itself lives in JS and cannot be exercised here — the Vite preview
aborts boot outside Tauri, so a listener is structurally untestable (D-235,
D-264). What IS testable is the part that fails silently: a model id in
`GEMINI_FREE_TIER_UNUSABLE` that matches no radio, or an i18n key that is
missing. Neither throws. The first quietly gates nothing; the second writes the
key string itself into the DOM as the tooltip.

Limits behind the list are measured, not assumed — a real free-tier key's AI
Studio page (session 204, docs/GEMINI_FREE_TIER_CACHE_INVESTIGATION.md §13):

    Gemini 3.1 Pro    0 RPM / 0 TPM / 0 RPD
    Gemini 3.6 Flash  5 RPM / 250K TPM / 20 RPD   (a book is ~53 calls)
    Flash-Lite 3.1/3.5           500 RPD          (~9 books/day — fine)
"""
from __future__ import annotations

import json
import pathlib
import re

import pytest

from app.models import MODELS

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAIN_TS = (ROOT / "src/main.ts").read_text(encoding="utf-8")
INDEX_HTML = (ROOT / "index.html").read_text(encoding="utf-8")
EN_JSON = json.loads((ROOT / "src/i18n/locales/en.json").read_text(encoding="utf-8"))


def _gated() -> dict[str, str]:
    """Parse GEMINI_FREE_TIER_UNUSABLE out of main.ts as {model_id: i18n_key}."""
    block = re.search(
        r"const GEMINI_FREE_TIER_UNUSABLE:[^=]*=\s*\{(.*?)\};", MAIN_TS, re.S
    )
    assert block, "GEMINI_FREE_TIER_UNUSABLE not found — was it renamed?"
    pairs = re.findall(r'"([^"]+)":\s*"([^"]+)"', block.group(1))
    assert pairs, "parsed the block but found no entries"
    return dict(pairs)


def test_the_gate_names_models_that_exist_in_the_registry():
    """A typo'd id gates nothing, silently, forever."""
    known = {m.id for m in MODELS}
    for model_id in _gated():
        assert model_id in known, f"{model_id} is not in app/models.py"


def test_the_gate_names_models_that_exist_in_the_picker():
    """The gate matches on radio value — an id absent from the HTML never fires."""
    values = set(re.findall(r'name="model-radio"\s+value="([^"]+)"', INDEX_HTML))
    assert values, "no model radios parsed from index.html — did the markup change?"
    for model_id in _gated():
        assert model_id in values, f"{model_id} has no radio in index.html"


@pytest.mark.parametrize("key", [
    "batch.notSupportedGoogleFreeTier",
    "model.freeTier.notOnPlan",
    "model.freeTier.dailyCapTooLow",
])
def test_the_strings_exist(key):
    """A missing key renders the key string itself as the tooltip."""
    assert key in EN_JSON, f"{key} missing from en.json"
    assert EN_JSON[key].strip(), f"{key} is empty"


def test_every_reason_key_the_gate_uses_is_a_real_string():
    for model_id, reason_key in _gated().items():
        assert reason_key in EN_JSON, f"{model_id} -> {reason_key} missing from en.json"


def test_flash_lite_is_not_gated():
    """The two models that DO work free must stay offered — gating them would
    leave a free-tier user with nothing at all."""
    gated = _gated()
    for usable in ("gemini/gemini-3.1-flash-lite", "gemini/gemini-3.5-flash-lite"):
        assert usable not in gated, f"{usable} works on the free tier (500 RPD)"


def test_the_gate_only_fires_on_a_positively_known_free_tier():
    """`null` (unknown) must behave like paid.

    Claiming "free" wrongly hides models a paying user is entitled to, which is
    the worse failure — so the comparison has to be `=== "free"`, never
    `!== "paid"`.
    """
    assert 'geminiTier === "free"' in MAIN_TS
    assert 'geminiTier !== "paid"' not in MAIN_TS


def test_the_batch_gate_is_wired_to_the_same_signal():
    assert "batchBlockReasonFor" in MAIN_TS, "batch gate not wired"
    assert "batch.notSupportedGoogleFreeTier" in MAIN_TS


@pytest.mark.parametrize("radio", ["modeBatch", "polishModeBatch"])
def test_only_one_place_decides_whether_batch_is_available(radio):
    """The bug this exists for: a THIRD call site re-enabled Batch.

    The picker's quality-tier view set `modeBatch.disabled = false`
    unconditionally, reasoning that OpenRouter was the only batch-blocked family
    and is absent from that view. Free-tier Google broke the premise — Gemini is
    listed there — so the models greyed out while Batch stayed selectable. Found
    only by running a real build (session 204).

    Pinning a single assignment site is what makes a fourth view impossible to
    add without going through the shared reason function.
    """
    sites = re.findall(rf"{radio}\.disabled\s*=", MAIN_TS)
    assert len(sites) == 1, (
        f"{radio}.disabled is assigned in {len(sites)} places — every view must "
        "go through batchBlockReasonFor, or one of them will drift"
    )


def test_the_tier_view_asks_the_same_question():
    """Tier view has no family tabs, so it must derive the family itself."""
    # There are two `grouping === "tier"` branches: the per-picker layout one
    # inside the loop, and the batch one after it. Find the branch that decides
    # batch rather than assuming an ordering.
    blocks = re.findall(r'if \(grouping === "tier"\) \{(.*?)\n  \}', MAIN_TS, re.S)
    assert blocks, "tier-view branch not found"
    batch_block = [b for b in blocks if "BatchAvailability" in b]
    assert batch_block, "no tier-view branch decides batch availability"
    body = batch_block[0]
    assert "applyTranslateBatchAvailability" in body
    assert "applyPolishBatchAvailability" in body
    assert "providerOfModel" in body, "must resolve the family from the model id"


def test_the_tier_is_learned_at_boot_not_only_on_key_save():
    """Without a boot probe the whole gate is inert for existing installs.

    `save_key` is the only other place that probes, and someone who already has
    a key has no reason to re-save — confirmed on a real install, where the
    field was simply absent after the feature shipped.
    """
    assert 'invoke<string | null>("ensure_gemini_tier")' in MAIN_TS, (
        "boot must call ensure_gemini_tier, not just read the stored value"
    )
    # The async handler is the real boot path; an earlier one-liner wires i18n.
    boot = MAIN_TS[MAIN_TS.index('window.addEventListener("DOMContentLoaded", async () => {'):]
    assert "ensure_gemini_tier" in boot[:4000], "probe must run at boot"


def test_a_stale_free_verdict_cannot_outlive_an_upgrade():
    """Re-probing a stored "free" is what stops the cached answer from rotting.

    "free" is the only value whose staleness hides a capability the user now
    pays for — the exact failure that ruled out an ask-the-user setting. A
    stale "paid" only over-offers, which is the pre-feature behaviour.
    """
    rust = (ROOT / "src-tauri/src/lib.rs").read_text(encoding="utf-8")
    fn = rust[rust.index("async fn ensure_gemini_tier"):]
    fn = fn[:fn.index("\n}\n")]
    assert "TIER_PAID" in fn, "the early-return must be on paid, not on any stored value"
    assert "TIER_FREE" not in fn, (
        "returning early on a stored 'free' would freeze the verdict forever"
    )


def test_the_dropdowns_are_gated_too_not_just_the_cards():
    """The same models are reachable from the glossary / style / review menus.

    Greying the picker cards but leaving the <select>s open moves the dead end
    one step later — and there it fails mid-run rather than before it.
    """
    fn = MAIN_TS[MAIN_TS.index("function applyGeminiTierLimits"):]
    fn = fn[:fn.index("\n}\n")]
    assert "select option" in fn, "the dropdowns are not gated"
    assert "opt.selected" in fn, "must not strand the option already chosen"


def test_free_is_only_claimed_when_the_whole_run_is_gemini():
    """A mixed run still costs money.

    Quoting "Free" for a free Gemini translation plus a paid Claude glossary
    pass would be a worse lie than the dollar figure it replaced.
    """
    fn = MAIN_TS[MAIN_TS.index("function runIsFreeOnGoogle"):]
    fn = fn[:fn.index("\n}\n")]
    assert '.every(' in fn, "must require EVERY model to be Gemini, not some"
    assert "used.length > 0" in fn, "an empty model set is not a free run"


def test_every_cost_surface_has_a_free_branch():
    """There are THREE places that render a dollar total, and the first pass at
    this fixed one. The panel read "Free" while the line above the Start button
    still quoted $0.56, the chapter modal quoted it again, and polish a fourth
    time — two numbers disagreeing on screen is worse than one wrong number.

    Pins that each rendering site sits in a function that also asks the
    free-tier question, so a NEW surface fails here instead of shipping.

    It was four until the headline `ESTIMATED COST` was removed from the Book
    panel: it was the second of two surfaces showing the same run total, and
    the box beside "Submit batch" is the one at the point of commitment. The
    count is the point of this test, so it moves with the surfaces — but only
    ever downward by deletion, never upward without the branch below.

    Five since the commit bar learned to show its arithmetic: the Speed cards
    each state what this book costs at that speed (renderSpeedCardTotals), and
    the breakdown behind the figure states the run total on its last line
    (renderCostReceipt). Both took the branch first — the receipt's is
    belt-and-braces, since updateStartBtnState answers "free" one branch before
    it is called, and it is written out because a surface gated only by its
    caller is one refactor away from being gated by nothing.

    Seven since the Simple flow: its speed cards and its receipt are that view's
    copies of the two surfaces above, and they take the branch the same way —
    the cards refuse to quote a free run at all (the figure would be a charge
    that never appears on a bill), the receipt says "Free on your Google plan"
    in place of a total. Simple adds no THIRD kind of surface; it is the same
    two questions asked in a different room, which is why the count moves by two
    and the loop below still finds a branch above each one.
    """
    sites = [i for i, line in enumerate(MAIN_TS.splitlines())
             if "total.toFixed(2)" in line]
    assert len(sites) == 7, (
        f"{len(sites)} cost surfaces found, expected 7 — a new one needs a "
        "free-tier branch before this number is updated"
    )
    lines = MAIN_TS.splitlines()
    for i in sites:
        # Walk back to the enclosing function and require a free-tier check.
        window = "\n".join(lines[max(0, i - 40):i + 1])
        assert "runIsFreeOnGoogle" in window or "translateRunIsFree" in window, (
            f"the cost rendered at line {i + 1} has no free-tier branch above it"
        )


def test_the_live_spend_during_a_run_is_not_invented():
    """"Spent so far: $0.08" is computed from list prices, so on a free key it
    invents a charge that will never appear on any bill. Found while the user
    was actually translating a book — the estimate said Free and the running
    job then counted money up."""
    assert "runIsFreeRun" in MAIN_TS, "the running job does not know it is free"
    assert "job.spentSoFar.free" in MAIN_TS
    assert "job.spentSoFar.free" in EN_JSON
    # Captured at start, where the models and tier are known — the progress
    # event carries neither.
    starts = MAIN_TS.count("runIsFreeRun =")
    assert starts >= 3, (
        f"only {starts} job-start sites set runIsFreeRun; translate has two "
        "entry points and polish one, and a missed one shows a phantom charge"
    )


def test_the_over_estimate_warning_is_suppressed_on_a_free_run():
    """The baseline is a list-price number the user was never shown, so on a
    free run any spend "exceeds" it and the amber warning always fires."""
    assert "!runIsFreeRun && est != null" in MAIN_TS, (
        "the over-estimate flag must be suppressed on a free run"
    )


def test_swapping_a_key_updates_every_surface_not_just_the_greying():
    """The mirror of the batch bug: a free->paid swap un-greyed the cards but
    left Batch disabled and the prices reading "Free". Both entry points — the
    boot probe and a key save — must go through one function."""
    fn = MAIN_TS[MAIN_TS.index("function applyTierEverywhere"):]
    fn = fn[:fn.index("\n}\n")]
    for surface in ("applyGeminiTierLimits", "switchFamily", "switchPolishFamily",
                    "updateTimeEstimate", "updatePolishEstimate", "annotateModelCards"):
        assert surface in fn, f"applyTierEverywhere does not refresh {surface}"
    assert MAIN_TS.count("applyTierEverywhere()") >= 2, (
        "both the boot probe and the key-save path must use it"
    )


def test_a_model_that_cannot_run_is_not_labelled_free():
    """"Free" on a card that is guaranteed to fail reads as an invitation to
    pick exactly the wrong one — the price slot must say what the greying says."""
    fn = MAIN_TS[MAIN_TS.index("function setCardCostBadge"):]
    fn = fn[:fn.index("\n}\n")]
    unusable = fn.index("GEMINI_FREE_TIER_UNUSABLE")
    free = fn.index("modelCard.freeOnGoogleFreeTier")
    assert unusable < free, (
        "the unusable-model branch must be tested BEFORE the free branch, or a "
        "model that cannot run is labelled Free"
    )
    assert "modelCard.unavailableOnFreeTier" in fn


def test_the_free_label_covers_every_pass_the_estimate_sums():
    """If the estimate counts a pass, the free check must consider it too —
    otherwise a paid review pass hides behind a "Free" label."""
    est = MAIN_TS[MAIN_TS.index("function estimateTotalUsd"):]
    est = est[:est.index("\n}\n")]
    free = MAIN_TS[MAIN_TS.index("function translateRunIsFree"):]
    free = free[:free.index("\n}\n")]
    for source in ("getEffectiveModel()", "effectiveGlossaryFastModel()",
                   "glossaryStyleModelSelect.value", "reviewModelSelect.value"):
        assert source in est, f"estimate no longer uses {source} — update this test"
        assert source in free, f"the free check ignores {source}"


FREE_TIER_MODAL_IDS = [
    "gemini-free-tier-modal",
    "gemini-free-tier-close",
    "gemini-free-tier-gotit",
]


@pytest.mark.parametrize("element_id", FREE_TIER_MODAL_IDS)
def test_the_notice_ids_mirror_between_html_and_js(element_id):
    """A getElementById that matches nothing throws at boot and takes the rest
    of the handler with it — the preview cannot test a listener (D-235/D-264),
    so the id mirroring is what gets gated."""
    assert f'id="{element_id}"' in INDEX_HTML, f"{element_id} missing from index.html"
    assert f'$("{element_id}")' in MAIN_TS, f"{element_id} not looked up in main.ts"


def test_every_notice_string_exists():
    """A missing key renders the key name itself into the dialog."""
    keys = set(re.findall(r'data-i18n(?:-html)?="(freeTier\.[^"]+)"', INDEX_HTML))
    assert len(keys) >= 10, f"only found {len(keys)} freeTier keys — markup changed?"
    for key in sorted(keys):
        assert key in EN_JSON, f"{key} missing from en.json"
        assert EN_JSON[key].strip(), f"{key} is empty"


def test_strings_with_markup_use_the_html_binding():
    """data-i18n sets textContent, so a <strong> in the string would be printed
    as literal tags (D-215)."""
    for key, value in EN_JSON.items():
        if not key.startswith("freeTier.") or "<" not in value:
            continue
        assert f'data-i18n-html="{key}"' in INDEX_HTML, (
            f"{key} contains markup but is bound with data-i18n, not data-i18n-html"
        )


def test_the_notice_is_shown_once_and_only_to_free_keys():
    fn = MAIN_TS[MAIN_TS.index("async function maybeShowGeminiFreeTierNotice"):]
    fn = fn[:fn.index("\n}\n")]
    assert 'geminiTier !== "free"' in fn, "a paid key must never see the notice"
    assert "ui_flag_set" in fn, "must persist durably, not only in localStorage"
    assert "ui_flag_get" in fn, "must honour the durable flag from a previous run"


def test_the_tier_is_never_assumed_when_the_probe_command_fails():
    """An older build without the command must fall back to offering everything."""
    assert re.search(
        r"catch\s*\{\s*geminiTier\s*=\s*null;", MAIN_TS
    ), "get_gemini_tier failure must reset the tier to null, not leave it stale"
