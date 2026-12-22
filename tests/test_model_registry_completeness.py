"""Every selectable model must be registered in every table that costs money.

`tests/test_rates_pricing_sync.py` already guards the frontend RATES table, and
`tests/test_batch_max_tokens_registry.py` guards the batch output cap. This file
closes the remaining gaps found while adding GPT-5.6 (D-224). Each one shares a
failure mode: a model reaches users while a hand-maintained table has no entry
for it, and NOTHING goes red — the app just quietly does the wrong thing.

The gaps, and why each test exists:

1. `_ALIAS_MAP` (app/pricing.py) had NO enumerating test at all. It is the worst
   of the set: `normalize_model_name` consults ONLY that map and never falls back
   to PRICING's own keys, so a model with a perfect PRICING row but no alias
   entry resolves to "unknown" → the zero-rate sentinel → **an entire paid book
   is accounted at $0.00**, behind a single logger.warning.

2. `MODELS ⊆ PRICING` was only asserted inside `test_rates_match_pricing`, which
   `pytest.skip`s when the id is missing from the frontend RATES table. That made
   Python-side cost coverage transitively gated on a TypeScript file — fix RATES
   and the PRICING assertion appears, forget RATES and it silently vanishes.
   Assert it standalone.

3. `BATCH_MAX_TOKENS` and `TIER_MODELS` (src/main.ts) are hand-maintained mirrors
   with no drift guard — only the RATES block is parsed by the sync test.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.batch_providers import _BATCH_MAX_TOKENS_BY_MODEL, _strip_litellm_prefix
from app.colophon import COLOPHON_MODEL_LABELS
from app.models import MODELS
from app.pricing import _ALIAS_MAP, PRICING, normalize_model_name

_MAIN_TS = Path(__file__).resolve().parents[1] / "src" / "main.ts"
_MODEL_IDS = [m.id for m in MODELS]


def _ts_table(name: str) -> str:
    """Return the raw body of a `const <name>: ... = { ... };` block."""
    src = _MAIN_TS.read_text(encoding="utf-8")
    m = re.search(rf"const {name}:[^=]*=\s*\{{(.*?)\n\}};", src, re.DOTALL)
    assert m, f"{name} object literal not found in src/main.ts"
    return m.group(1)


# ── 1. The silent-$0 trap ──────────────────────────────────────────────────
@pytest.mark.parametrize("model_id", _MODEL_IDS)
def test_every_model_normalizes_to_a_priced_id(model_id: str) -> None:
    """A model must resolve through _ALIAS_MAP to a real PRICING row.

    This is the assertion that would have caught a forgotten alias entry. It
    tests the resolution PATH (normalize_model_name), not just dict membership,
    because that is what compute_cost_usd actually calls.
    """
    canonical = normalize_model_name(model_id)
    assert canonical != "unknown", (
        f"{model_id} normalizes to 'unknown' — it is missing a self-mapping in "
        f"_ALIAS_MAP (app/pricing.py). A PRICING row alone is NOT enough: "
        f"normalize_model_name only consults _ALIAS_MAP. Every token would be "
        f"billed at the zero-rate sentinel, so a whole paid book reports $0.00."
    )
    assert canonical in PRICING, (
        f"{model_id} normalizes to {canonical!r}, which has no PRICING row."
    )


@pytest.mark.parametrize("model_id", _MODEL_IDS)
def test_litellm_prefixed_form_also_normalizes(model_id: str) -> None:
    """The provider-prefixed id must resolve to the same canonical row.

    Providers echo model ids back in different shapes (see the _ALIAS_MAP
    comment). If only the bare form is mapped, usage recorded under the
    prefixed form silently prices at $0.
    """
    family = {"claude-": "anthropic/", "gpt-": "openai/", "o3": "openai/"}
    prefix = next(
        (p for k, p in family.items() if model_id.startswith(k) or model_id == k),
        None,
    )
    if prefix is None:
        pytest.skip("already provider-prefixed (gemini/*, mistral/*)")
    assert normalize_model_name(prefix + model_id) == normalize_model_name(model_id), (
        f"{prefix + model_id!r} does not resolve to the same PRICING row as "
        f"{model_id!r} — add the prefixed key to _ALIAS_MAP."
    )


def test_alias_map_has_no_dangling_targets() -> None:
    """Every alias must point at a row that exists."""
    dangling = sorted({
        target for target in _ALIAS_MAP.values()
        if target not in PRICING
    })
    assert not dangling, (
        f"_ALIAS_MAP entries point at PRICING rows that do not exist: {dangling}"
    )


# ── 2. PRICING coverage, ungated by the frontend ───────────────────────────
@pytest.mark.parametrize("model_id", _MODEL_IDS)
def test_every_model_has_a_pricing_row(model_id: str) -> None:
    """Standalone — must not depend on src/main.ts having a RATES entry."""
    assert model_id in PRICING, (
        f"{model_id} is in app/models.py MODELS but has no app/pricing.py "
        f"PRICING row — its cost would resolve to the zero-rate sentinel."
    )


@pytest.mark.parametrize("model_id", _MODEL_IDS)
def test_long_context_threshold_implies_long_rates(model_id: str) -> None:
    """A surcharge threshold without _long rates bills the request at $0.

    _route_long_context moves the ENTIRE request's tokens into the *_long
    buckets once the threshold is crossed; _bucket_cost_usd then multiplies
    them by input_per_mtok_long / output_per_mtok_long, which default to 0.0.
    The three fields are a package — this makes the half-configured state fail
    loudly instead of silently billing nothing on long prompts.
    """
    p = PRICING[normalize_model_name(model_id)]
    if p.long_context_threshold_tokens is None:
        return
    assert p.input_per_mtok_long > 0 and p.output_per_mtok_long > 0, (
        f"{model_id} sets long_context_threshold_tokens="
        f"{p.long_context_threshold_tokens} but leaves input_per_mtok_long="
        f"{p.input_per_mtok_long} / output_per_mtok_long={p.output_per_mtok_long} "
        f"at 0.0 — every prompt over the threshold would be billed at $0."
    )


@pytest.mark.parametrize("model_id", _MODEL_IDS)
def test_every_model_has_a_colophon_label(model_id: str) -> None:
    """A missing label ships the raw model id inside the reader's book.

    _build_run_stats falls back to `model.split("/")[-1]`, so the colophon page
    bound into the delivered EPUB reads "gemini-3.6-flash" instead of
    "Gemini 3.6 Flash"; the same string lands in production_summary.json via
    run_stats.model_label. The existing guard is a `logger.info` in
    app/jobs.py, which is why both Gemini 3.x additions reached a release
    unlabelled — the two GPT-5.6 commits updated this dict, the Gemini ones
    did not.

    Historical ids (retired models, pre-repoint spellings) are deliberately
    kept in the dict beyond MODELS, so this asserts coverage, not equality.
    """
    assert model_id in COLOPHON_MODEL_LABELS, (
        f"{model_id} is in app/models.py MODELS but has no "
        f"app/colophon.py COLOPHON_MODEL_LABELS entry — the colophon in every "
        f"book translated with it would print the bare id "
        f"{model_id.split('/')[-1]!r} instead of a display name."
    )


# ── 3. Unguarded src/main.ts mirrors ───────────────────────────────────────
@pytest.mark.parametrize("model_id", _MODEL_IDS)
def test_frontend_batch_max_tokens_mirrors_python(model_id: str) -> None:
    """src/main.ts BATCH_MAX_TOKENS must match the Python source of truth.

    It drives the drop-time "may truncate" warning on the model cards. A missing
    entry silently falls back to 16384 and shows a false ⚠ on a model that is
    actually fine — with CI green, because no test parsed this table before.
    """
    body = _ts_table("BATCH_MAX_TOKENS")
    ts = {
        m.group("id"): int(m.group("cap"))
        for m in re.finditer(r'"(?P<id>[^"]+)"\s*:\s*(?P<cap>\d+)', body)
    }
    bare = _strip_litellm_prefix(model_id)
    assert bare in ts, (
        f"{bare} missing from the BATCH_MAX_TOKENS table in src/main.ts — the "
        f"model-fit warning would use the 16384 default and mis-warn."
    )
    assert ts[bare] == _BATCH_MAX_TOKENS_BY_MODEL[bare], (
        f"{bare} batch cap drift: src/main.ts says {ts[bare]}, "
        f"app/batch_providers.py says {_BATCH_MAX_TOKENS_BY_MODEL[bare]}."
    )


@pytest.mark.parametrize("model_id", _MODEL_IDS)
def test_every_model_has_a_tier(model_id: str) -> None:
    """src/main.ts TIER_MODELS must place every model in exactly one tier.

    The tier/provider grouping toggle is persisted per user, so a model absent
    from TIER_MODELS renders in NO panel for anyone whose saved preference is
    tier view — invisible, with nothing failing.
    """
    body = _ts_table("TIER_MODELS")
    tiers: dict[str, list[str]] = {}
    for m in re.finditer(r"(\w+):\s*\[([^\]]*)\]", body):
        tiers[m.group(1)] = re.findall(r'"([^"]+)"', m.group(2))
    placements = [t for t, ids in tiers.items() if model_id in ids]
    assert placements, (
        f"{model_id} is in MODELS but appears in no TIER_MODELS tier "
        f"(src/main.ts) — it renders in no panel in tier-grouped view."
    )
    assert len(placements) == 1, (
        f"{model_id} appears in multiple tiers: {placements}"
    )


# ── 4. The "$ Prices" comparison modal ─────────────────────────────────────
def _pricing_modal_rows() -> list[tuple[str, float, float]]:
    """(display name, input $/Mtok, output $/Mtok) per row of the modal table."""
    html = (Path(__file__).resolve().parents[1] / "index.html").read_text("utf-8")
    body = re.search(
        r'<table class="pricing-table">.*?<tbody>(.*?)</tbody>', html, re.DOTALL
    )
    assert body, "pricing-table tbody not found in index.html"
    rows = []
    for tr in re.findall(r"<tr>(.*?)</tr>", body.group(1), re.DOTALL):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.DOTALL)
        assert len(cells) == 4, f"unexpected pricing row shape: {tr!r}"
        name = re.sub(r"<[^>]+>", "", cells[0])          # drop footnote <span>
        name = name.strip(" ¶§†‡*\n\t")                   # drop footnote markers
        rows.append((name, float(cells[2].strip(" $")), float(cells[3].strip(" $"))))
    return rows


def test_pricing_modal_covers_every_model() -> None:
    """The modal table is hand-maintained and read by users comparing cost.

    It was exhaustive (one row per selectable model) and silently went stale when
    GPT-5.6 was added — a user could pick a model the "$ Prices" table did not
    list, which reads as "this model has no price" rather than "the table is
    out of date". No test parsed this table before; nothing went red.
    """
    rows = _pricing_modal_rows()
    assert len(rows) == len(MODELS), (
        f"The $ Prices modal has {len(rows)} rows but there are {len(MODELS)} "
        f"selectable models. Every model needs a row in index.html's "
        f"pricing-table — users read it as the complete price list.\n"
        f"  table: {sorted(n for n, _, _ in rows)}\n"
        f"  models: {sorted(m.display_name for m in MODELS)}"
    )


@pytest.mark.parametrize("model_id", _MODEL_IDS)
def test_pricing_modal_rates_match_pricing(model_id: str) -> None:
    """A row must exist whose rates match this model's PRICING row.

    Matched on rates rather than display name: the table's labels are prose and
    already drift from Model.display_name (e.g. "Mistral Medium 3.1" vs
    "Mistral Medium"). Rates are the part that misleads users when wrong.
    """
    p = PRICING[normalize_model_name(model_id)]
    pairs = {(i, o) for _, i, o in _pricing_modal_rows()}
    assert (p.input_per_mtok, p.output_per_mtok) in pairs, (
        f"No $ Prices modal row shows {model_id}'s rates "
        f"(${p.input_per_mtok:.2f} / ${p.output_per_mtok:.2f} per Mtok). "
        f"Add/correct its row in index.html's pricing-table."
    )


# ── 4b. …and the other direction: no option the registry has never heard of ─
#
# Everything above walks MODELS and checks the UI has a place for each entry.
# Nothing walked the UI, so an `<option value="…">` that MODELS does not contain
# went unnoticed — and MODELS is what registers a model with litellm
# (translator._register_models, the "Registered N model(s)" boot line) and what
# supplies model_preflight's alternatives. jobs.py skips the liveness check
# entirely when find_model returns None, so a UI-only id gets no preflight at
# all: silent, unlike the routing failure.
_OPENROUTER_PREFIX = "openrouter/"

# Two option values are UI sentinels rather than model ids, and neither ever
# reaches litellm: `__or_custom__` switches the picker to the free-text
# OpenRouter field (main.ts:17202 maps it to the openrouter provider), and
# `custom` is the "Custom…" entry of the OpenRouter sub-select. A sentinel is
# fine; the point of this test is that a *model id* cannot be UI-only.
_SENTINEL_OPTIONS = frozenset({"__or_custom__", "custom"})


def _html_model_options() -> dict[str, list[str]]:
    """`{select id: [option value, …]}` for every <select> whose id names a model."""
    html = (Path(__file__).resolve().parents[1] / "index.html").read_text("utf-8")
    out: dict[str, list[str]] = {}
    for m in re.finditer(r'<select\b([^>]*)>(.*?)</select>', html, re.DOTALL):
        attrs, body = m.group(1), m.group(2)
        sid = re.search(r'id="([^"]+)"', attrs)
        if not sid or "model" not in sid.group(1):
            continue
        values = [v for v in re.findall(r'<option[^>]*\bvalue="([^"]*)"', body)
                  if v and v not in _SENTINEL_OPTIONS]
        out[sid.group(1)] = values
    assert out, "no model <select> found in index.html"
    return out


def test_every_model_option_is_in_the_registry() -> None:
    """A model may not be offered in the UI without a MODELS entry.

    The OpenRouter group is the one deliberate exception: litellm routes
    `openrouter/*` natively so it needs no registration, and part 9's E1 made the
    estimate say "Cost varies by model" for it rather than quoting a price.
    Anything else in a model <select> must be in MODELS.
    """
    known = {m.id for m in MODELS}
    unknown: dict[str, list[str]] = {}
    for sid, values in _html_model_options().items():
        strays = [v for v in values
                  if v not in known and not v.startswith(_OPENROUTER_PREFIX)]
        if strays:
            unknown[sid] = strays
    assert not unknown, (
        "index.html offers model ids that app/models.py MODELS does not contain: "
        f"{unknown}. Add them to MODELS (they get no litellm registration and no "
        f"preflight without one), or — if they are routed like the OpenRouter "
        f"group — extend this test's documented exception."
    )


def test_the_openrouter_exception_stays_an_exception() -> None:
    """Pin the size of the carve-out so it cannot quietly become the rule.

    If a family stops needing MODELS entries, that is a decision to write down,
    not a growing list of ids this test waves through.
    """
    offered = {v for values in _html_model_options().values() for v in values}
    routed_elsewhere = sorted(v for v in offered if v.startswith(_OPENROUTER_PREFIX))
    assert len(routed_elsewhere) == 4, (
        f"the OpenRouter carve-out now covers {len(routed_elsewhere)} ids "
        f"({routed_elsewhere}) — it was 4. Confirm they are still natively routed "
        f"and unpriced by construction, then update this count."
    )


# ── 5. i18n: descriptions referenced by the cards must exist ───────────────
def test_card_i18n_keys_exist_in_en_json() -> None:
    """Every data-i18n key used by a model card must exist in en.json.

    A missing key renders the raw key string (e.g. "model.desc.gpt56sol") in the
    UI, and `npm run i18n` would propagate the gap to all 42 locales.
    """
    root = Path(__file__).resolve().parents[1]
    html = (root / "index.html").read_text(encoding="utf-8")
    en = json.loads((root / "src" / "i18n" / "locales" / "en.json").read_text("utf-8"))
    keys = set(re.findall(r'data-i18n="(model\.desc\.[^"]+|polish\.model\.desc\.[^"]+)"', html))
    missing = sorted(k for k in keys if k not in en)
    assert not missing, (
        f"Model-card data-i18n keys missing from en.json: {missing}. "
        f"Add them to src/i18n/locales/en.json, then run `npm run i18n`."
    )


def test_pricing_modal_rate_is_attached_to_the_right_model() -> None:
    """The pair-set test above passes if two models' prices are swapped. Where a
    row's label equals a model's display name, the rates on THAT row must be that
    model's. (Rows with prose labels like "Mistral Medium 3.5" are left to the
    pair-set test.)"""
    by_name = {m.display_name: PRICING[normalize_model_name(m.id)] for m in MODELS}
    checked = 0
    for name, i, o in _pricing_modal_rows():
        p = by_name.get(name)
        if p is None:
            continue
        checked += 1
        assert (i, o) == (p.input_per_mtok, p.output_per_mtok), (
            f"modal row {name!r} shows ${i}/${o} but PRICING says "
            f"${p.input_per_mtok}/${p.output_per_mtok}")
    assert checked >= 20, "the name binding matched too few rows to mean anything"
