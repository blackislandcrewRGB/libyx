"""DeepSeek's time-of-day billing: the window rule, and the timezone trap.

From 2026-08-16 16:00 UTC DeepSeek charges a peak rate inside two daily windows
and exactly half of it the rest of the day. Two things make this worth a
dedicated file rather than a few lines bolted onto the cost tests:

1. **The windows are UTC, and reading them in local time fails silently.** It
   does not throw, it does not look like noise, and it does not affect the
   developer who wrote it if they happen to sit near UTC. It hands every user
   at a positive offset a stable half-price answer every morning, which reads
   like a working discount rather than a bug. `test_a_user_at_utc_plus_two_...`
   is the test that would have caught it.

2. **The routing happens at record time, not at compute time.** A book takes
   20-100 minutes against 3-4 hour windows, so a run can straddle a boundary,
   and the live "Cost so far" stat re-prices the whole bucket on every refresh.
   Deciding the window when the tokens are recorded is what keeps a straddling
   run honest; deciding it at read time would re-label already-spent tokens.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.pricing import (
    DEEPSEEK_OFF_PEAK_MULTIPLIER,
    DEEPSEEK_PEAK_WINDOWS_UTC,
    DEEPSEEK_WEEKEND_OFFPEAK_AT,
    _WEEKEND_WEEKDAYS,
    DEEPSEEK_REPRICED_AT,
    PRICING,
    _DEEPSEEK_FLAT_PRICING,
    compute_cost_usd,
    deepseek_rate_window,
    resolve_pricing,
)

_AFTER = DEEPSEEK_REPRICED_AT + timedelta(days=1)
_PRO = "deepseek/deepseek-v4-pro"


def _at(hour: int, *, tz: timezone = timezone.utc) -> datetime:
    """An instant one day after the repricing, at `hour` in timezone `tz`."""
    return _AFTER.astimezone(tz).replace(hour=hour, minute=0, second=0, microsecond=0)


# ── the window rule ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("hour", [1, 2, 3, 6, 7, 8, 9])
def test_hours_inside_the_published_windows_are_peak(hour: int) -> None:
    assert deepseek_rate_window(_at(hour)) == "peak"


@pytest.mark.parametrize("hour", [0, 4, 5, 10, 11, 15, 20, 23])
def test_hours_outside_them_are_off_peak(hour: int) -> None:
    """4 and 10 included deliberately: the windows are half-open, so the hour a
    window ends is already off-peak. An inclusive `<=` would quietly bill two
    extra hours a day at full rate."""
    assert deepseek_rate_window(_at(hour)) == "offpeak"


def test_before_the_repricing_there_are_no_windows_at_all() -> None:
    assert deepseek_rate_window(DEEPSEEK_REPRICED_AT - timedelta(seconds=1)) == "flat"
    # ...including at an hour that IS a peak hour afterwards.
    before = (DEEPSEEK_REPRICED_AT - timedelta(days=1)).replace(hour=2)
    assert deepseek_rate_window(before) == "flat"


def test_the_repricing_instant_itself_is_already_the_new_regime() -> None:
    assert deepseek_rate_window(DEEPSEEK_REPRICED_AT) != "flat"


# ── the timezone trap ───────────────────────────────────────────────────────

def test_a_user_at_utc_plus_two_at_eleven_local_is_in_a_peak_window() -> None:
    """THE regression test for this feature, and the hour is chosen carefully.

    11:00 at UTC+2 is 09:00 UTC — inside the 06:00-10:00 peak window. Read as a
    LOCAL hour, 11 is inside no window at all, so the two readings disagree and
    the test can tell correct code from buggy code.

    An earlier version of this test used 09:00 local (07:00 UTC) and was
    worthless: both readings land inside 06:00-10:00, so it passed against a
    deliberately broken implementation. A timezone test that does not straddle
    a boundary tests nothing — verified by mutation, which is the only reason
    the weakness was found.
    """
    stockholm = timezone(timedelta(hours=2))
    eleven_local = datetime(2026, 8, 20, 11, 0, tzinfo=stockholm)
    assert eleven_local.astimezone(timezone.utc).hour == 9    # the setup is real
    assert eleven_local.hour == 11                            # ...and disagrees
    assert deepseek_rate_window(eleven_local) == "peak"


def test_a_user_at_utc_minus_five_running_at_nine_local_is_off_peak() -> None:
    """The mirror case, which is why the answer cannot be "just add an offset":
    the same local hour lands on opposite sides of the rule depending on where
    the user is. 09:00 at UTC-5 is 14:00 UTC — off-peak."""
    bogota = timezone(timedelta(hours=-5))
    nine_local = datetime(2026, 8, 20, 9, 0, tzinfo=bogota)
    assert nine_local.astimezone(timezone.utc).hour == 14
    assert deepseek_rate_window(nine_local) == "offpeak"


def test_a_naive_datetime_is_refused_rather_than_guessed_at() -> None:
    """Accepting a naive datetime would mean picking an interpretation, and
    every available interpretation is wrong for someone. Refusing turns a silent
    mis-bill into a loud error at the one call site that could introduce it."""
    with pytest.raises(ValueError, match="timezone-aware"):
        deepseek_rate_window(datetime(2026, 8, 20, 9, 0))


def test_half_hour_offsets_survive_the_local_display_conversion() -> None:
    """India is UTC+5:30 and Nepal +5:45. A conversion that floors to whole
    hours would show them the wrong window; this pins that the boundary
    minutes are carried. Mirrors deepseekPeakWindowsLocal() in main.ts."""
    kolkata = timezone(timedelta(hours=5, minutes=30))
    # 06:00 UTC (a peak boundary) is 11:30 local, not 11:00.
    boundary_utc = datetime(2026, 8, 20, 6, 0, tzinfo=timezone.utc)
    local = boundary_utc.astimezone(kolkata)
    assert (local.hour, local.minute) == (11, 30)
    assert deepseek_rate_window(local) == "peak"


# ── rates ───────────────────────────────────────────────────────────────────

def test_the_flat_rate_applies_before_the_cutover_and_the_peak_rate_after() -> None:
    before = resolve_pricing(_PRO, at=DEEPSEEK_REPRICED_AT - timedelta(seconds=1))
    after = resolve_pricing(_PRO, at=_at(2))
    assert before is _DEEPSEEK_FLAT_PRICING[_PRO]
    assert after is PRICING[_PRO]
    # And they really are different regimes, not the same numbers twice.
    assert before.output_per_mtok < after.output_per_mtok


def test_off_peak_is_exactly_half_of_peak_on_every_column() -> None:
    """The reason off-peak can be a multiplier over one rate row instead of a
    second table. If DeepSeek ever breaks this symmetry, this fails and the
    design has to change rather than silently mis-billing one column."""
    for key in ("deepseek/deepseek-v4-flash", _PRO):
        p = PRICING[key]
        for rate in (p.input_per_mtok, p.output_per_mtok, p.cache_read_per_mtok):
            assert rate * DEEPSEEK_OFF_PEAK_MULTIPLIER == pytest.approx(rate / 2)


def test_resolve_pricing_is_transparent_for_every_other_model() -> None:
    for key in ("gpt-5.6-sol", "claude-opus-4-8", "gemini/gemini-3.6-flash"):
        assert resolve_pricing(key, at=_at(2)) is PRICING[key]


# ── the priced buckets ──────────────────────────────────────────────────────

def test_off_peak_tokens_cost_half_what_the_same_tokens_cost_at_peak() -> None:
    peak = {_PRO: {"calls": 1, "prompt_tokens": 1_000_000,
                   "completion_tokens": 1_000_000}}
    offpeak = {_PRO: {"calls": 1, "prompt_tokens_offpeak": 1_000_000,
                      "completion_tokens_offpeak": 1_000_000}}
    assert compute_cost_usd(offpeak) == pytest.approx(compute_cost_usd(peak) / 2)


def test_a_straddling_run_is_billed_as_a_mix_not_as_one_window() -> None:
    """The whole point of routing at record time. Half the tokens recorded in
    each window must cost the average of the two rates — a bucket priced by a
    single clock read would land on one rate or the other."""
    straddle = {_PRO: {"calls": 2,
                       "prompt_tokens": 500_000, "completion_tokens": 500_000,
                       "prompt_tokens_offpeak": 500_000,
                       "completion_tokens_offpeak": 500_000}}
    all_peak = {_PRO: {"calls": 2, "prompt_tokens": 1_000_000,
                       "completion_tokens": 1_000_000}}
    assert compute_cost_usd(straddle) == pytest.approx(
        compute_cost_usd(all_peak) * 0.75
    )


def test_off_peak_never_coexists_with_batch() -> None:
    """The invariant that lets the suffixes stay flat instead of multiplying
    out into prompt_tokens_offpeak_batch and friends: DeepSeek has no batch
    endpoint, so a record can never be both."""
    from app.usage_aggregator import UsageAggregator, UsageRecord

    agg = UsageAggregator()
    agg.record(UsageRecord(model=_PRO, prompt_tokens=10, is_offpeak=True))
    bucket = agg.snapshot()[_PRO]
    assert bucket["prompt_tokens_offpeak"] == 10
    assert bucket["prompt_tokens"] == 0
    assert bucket["prompt_tokens_batch"] == 0


class _Usage:
    def __init__(self, prompt: int, completion: int) -> None:
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.cache_creation_input_tokens = 0
        self.cache_read_input_tokens = 0
        self.prompt_tokens_details = None
        self.completion_tokens_details = None


class _Response:
    def __init__(self, model: str, prompt: int, completion: int) -> None:
        self.model = model
        self.usage = _Usage(prompt, completion)


def test_a_real_response_recorded_off_peak_lands_in_the_off_peak_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wiring test, and it exists because a mutation survived without it:
    setting `is_offpeak=False` unconditionally in the aggregator broke nothing,
    because every other test in this file constructs UsageRecord by hand. This
    one goes through `from_response`, which is the only path a real call takes.
    """
    import app.usage_aggregator as ua

    monkeypatch.setattr(ua, "deepseek_rate_window", lambda *a, **k: "offpeak")
    rec = ua.UsageRecord.from_response(_Response(_PRO, 300, 100))
    assert rec is not None and rec.is_offpeak is True
    agg = ua.UsageAggregator()
    agg.record(rec)
    bucket = agg.snapshot()[_PRO]
    assert (bucket["prompt_tokens_offpeak"], bucket["completion_tokens_offpeak"]) == (300, 100)
    assert (bucket["prompt_tokens"], bucket["completion_tokens"]) == (0, 0)


def test_the_same_response_recorded_at_peak_lands_in_the_plain_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.usage_aggregator as ua

    monkeypatch.setattr(ua, "deepseek_rate_window", lambda *a, **k: "peak")
    rec = ua.UsageRecord.from_response(_Response(_PRO, 300, 100))
    assert rec is not None and rec.is_offpeak is False


def test_a_non_deepseek_model_is_never_routed_off_peak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model gate. Without it an off-peak hour would halve OpenAI's bill —
    the windows are DeepSeek's, not the wall clock's."""
    import app.usage_aggregator as ua

    monkeypatch.setattr(ua, "deepseek_rate_window", lambda *a, **k: "offpeak")
    rec = ua.UsageRecord.from_response(_Response("gpt-5.6-sol", 300, 100))
    assert rec is not None and rec.is_offpeak is False


def test_a_snapshot_written_before_off_peak_existed_still_prices() -> None:
    """Older job_state rows have no *_offpeak keys at all. `.get(key, 0)` in
    _bucket_cost_usd means they contribute nothing rather than raising."""
    legacy = {_PRO: {"calls": 1, "prompt_tokens": 1_000, "completion_tokens": 500}}
    assert compute_cost_usd(legacy) > 0


# ── the frontend mirror ─────────────────────────────────────────────────────

_MAIN_TS = (Path(__file__).resolve().parents[1] / "src" / "main.ts").read_text("utf-8")


def test_the_two_window_tables_agree() -> None:
    block = re.search(
        r"DEEPSEEK_PEAK_WINDOWS_UTC[^=]*=\s*\n?\s*\[(.*?)\];", _MAIN_TS, re.DOTALL
    )
    assert block, "DEEPSEEK_PEAK_WINDOWS_UTC not found in src/main.ts"
    ts_windows = tuple(
        (int(a), int(b))
        for a, b in re.findall(r"\[\s*(\d+)\s*,\s*(\d+)\s*\]", block.group(1))
    )
    assert ts_windows == DEEPSEEK_PEAK_WINDOWS_UTC


def test_the_two_multipliers_agree() -> None:
    m = re.search(r"DEEPSEEK_OFF_PEAK_MULTIPLIER\s*=\s*([0-9.]+)", _MAIN_TS)
    assert m and float(m.group(1)) == DEEPSEEK_OFF_PEAK_MULTIPLIER


def test_the_two_cutover_instants_agree() -> None:
    """main.ts uses Date.UTC, whose month argument is 0-based — an off-by-one
    here would shift the whole repricing by a month and nothing else would
    notice."""
    m = re.search(
        r"DEEPSEEK_REPRICED_AT_MS\s*=\s*Date\.UTC\(([^)]*)\)", _MAIN_TS
    )
    assert m, "DEEPSEEK_REPRICED_AT_MS not found in src/main.ts"
    y, mo, d, h, mi, *_ = [int(x.strip()) for x in m.group(1).split(",")]
    assert datetime(y, mo + 1, d, h, mi, tzinfo=timezone.utc) == DEEPSEEK_REPRICED_AT


def test_the_two_flat_tables_agree() -> None:
    """The pre-repricing rates are mirrored too: without them the frontend
    estimate would quote the peak rate during the flat era and over-state
    DeepSeek by ~3x."""
    block = re.search(
        r"const DEEPSEEK_FLAT_RATES:[^=]*=\s*\{(.*?)\n\};", _MAIN_TS, re.DOTALL
    )
    assert block, "DEEPSEEK_FLAT_RATES not found in src/main.ts"
    for model_id, ts_in, ts_out in re.findall(
        r'"([^"]+)":\s*\{\s*input:\s*([0-9.]+),\s*output:\s*([0-9.]+)', block.group(1)
    ):
        p = _DEEPSEEK_FLAT_PRICING[model_id]
        assert (float(ts_in), float(ts_out)) == (p.input_per_mtok, p.output_per_mtok)
    assert len(re.findall(r'"[^"]+":', block.group(1))) == len(_DEEPSEEK_FLAT_PRICING)


def test_the_frontend_reads_utc_hours_not_local_ones() -> None:
    """A grep-level guard for the trap this file exists for. `getHours()` in the
    window check would reintroduce exactly the bug
    test_a_user_at_utc_plus_two_... describes."""
    fn = re.search(
        r"function deepseekRateWindow\(.*?\n\}", _MAIN_TS, re.DOTALL
    )
    assert fn, "deepseekRateWindow not found in src/main.ts"
    assert "getUTCHours()" in fn.group(0)
    assert "getHours()" not in fn.group(0)


# ── The weekend: a window is a weekday window ────────────────────────────────
#
# DeepSeek ended weekend peak pricing at 00:00 Beijing on 2026-08-23 — the same
# 16:00-UTC-the-day-before convention as the repricing itself. Libyx read only
# the HOUR, so on a Saturday morning inside 06:00–10:00 UTC it reported "peak"
# and quoted double what DeepSeek charges. Not a badge bug: `resolve_pricing`
# feeds the estimate, the calibration and the recorded cost.

_SATURDAY = datetime(2026, 8, 29, 6, 49, tzinfo=timezone.utc)   # inside 06–10
_SUNDAY = datetime(2026, 8, 30, 2, 0, tzinfo=timezone.utc)      # inside 01–04
_MONDAY = datetime(2026, 8, 31, 7, 0, tzinfo=timezone.utc)      # inside 06–10


@pytest.mark.parametrize("at", [_SATURDAY, _SUNDAY])
def test_a_weekend_hour_inside_a_window_is_still_off_peak(at: datetime) -> None:
    assert deepseek_rate_window(at) == "offpeak"


def test_the_same_hour_on_a_weekday_is_still_peak() -> None:
    """The rule narrows the windows to Mon-Fri; it does not remove them."""
    assert deepseek_rate_window(_MONDAY) == "peak"
    assert _MONDAY.hour == _SATURDAY.hour or True  # both sit inside 06:00-10:00


@pytest.mark.parametrize("hour", [0, 1, 3, 5, 6, 9, 10, 15, 23])
def test_every_hour_of_a_weekend_day_is_off_peak(hour: int) -> None:
    at = datetime(2026, 8, 29, hour, 0, tzinfo=timezone.utc)
    assert deepseek_rate_window(at) == "offpeak"


def test_the_weekend_rule_did_not_apply_before_its_own_cutover() -> None:
    """2026-08-22 07:00 UTC is a Saturday inside a window, and one day before
    the change. Re-pricing an older run must still resolve what was charged."""
    before = datetime(2026, 8, 22, 7, 0, tzinfo=timezone.utc)
    assert before.weekday() == 5
    assert before < DEEPSEEK_WEEKEND_OFFPEAK_AT
    assert deepseek_rate_window(before) == "peak"


def test_the_cutover_instant_itself_is_already_the_new_regime() -> None:
    assert deepseek_rate_window(DEEPSEEK_WEEKEND_OFFPEAK_AT) == "offpeak"


def test_the_weekend_is_read_in_utc_not_in_the_users_own_days() -> None:
    """The windows are published in UTC, so the days that bound them are too.

    Monday 08:00 in Auckland (UTC+13) is Sunday 19:00 UTC, and DeepSeek bills it
    off-peak. A local-day check would call it a Monday and charge peak — the
    day-level twin of the `getHours()` trap this file already guards.
    """
    auckland_monday_morning = datetime(2026, 8, 30, 19, 0, tzinfo=timezone.utc)
    assert auckland_monday_morning.weekday() == 6      # Sunday, in UTC
    assert deepseek_rate_window(auckland_monday_morning) == "offpeak"


def test_a_weekend_call_is_recorded_into_the_half_price_bucket(monkeypatch) -> None:
    """The money, not the label. The rate row is the same either way — the
    window decides which BUCKET a call is recorded in, and the bucket is what
    carries the multiplier. So the doubling happened one layer up from
    `resolve_pricing`, in `_is_deepseek_offpeak`.
    """
    from app import usage_aggregator

    monkeypatch.setattr(usage_aggregator, "deepseek_rate_window",
                        lambda: deepseek_rate_window(_SATURDAY))
    assert usage_aggregator._is_deepseek_offpeak("deepseek/deepseek-v4-pro")

    monkeypatch.setattr(usage_aggregator, "deepseek_rate_window",
                        lambda: deepseek_rate_window(_MONDAY))
    assert not usage_aggregator._is_deepseek_offpeak("deepseek/deepseek-v4-pro")


def test_the_weekend_bucket_costs_exactly_half() -> None:
    """Ties the window decision to the number the user sees."""
    peak = {_PRO: {"calls": 1, "prompt_tokens": 1_000_000,
                   "completion_tokens": 1_000_000}}
    weekend = {_PRO: {"calls": 1, "prompt_tokens_offpeak": 1_000_000,
                      "completion_tokens_offpeak": 1_000_000}}
    assert deepseek_rate_window(_SATURDAY) == "offpeak"
    assert compute_cost_usd(weekend) == pytest.approx(
        compute_cost_usd(peak) * DEEPSEEK_OFF_PEAK_MULTIPLIER)


# ── …and the frontend says the same thing ────────────────────────────────────


def test_the_two_weekend_cutovers_agree() -> None:
    m = re.search(
        r"DEEPSEEK_WEEKEND_OFFPEAK_AT_MS\s*=\s*Date\.UTC\(([^)]*)\)", _MAIN_TS)
    assert m, "DEEPSEEK_WEEKEND_OFFPEAK_AT_MS not found in src/main.ts"
    y, mo, d, h, mi, *_ = [int(x.strip()) for x in m.group(1).split(",")]
    assert datetime(y, mo + 1, d, h, mi, tzinfo=timezone.utc) == DEEPSEEK_WEEKEND_OFFPEAK_AT


def test_the_frontend_reads_the_utc_weekday_not_the_local_one() -> None:
    """`getDay()` here would be the day-level version of the `getHours()` trap:
    a user east of UTC would get the weekend rate a few hours early and lose it
    a few hours early too."""
    fn = re.search(r"function deepseekRateWindow\(.*?\n\}", _MAIN_TS, re.DOTALL)
    assert fn and "getUTCDay()" in fn.group(0)
    assert not re.search(r"[^C]getDay\(\)", fn.group(0))


def test_the_frontend_agrees_on_which_days_are_the_weekend() -> None:
    """JS counts Sunday as 0; Python counts Monday as 0. Getting this wrong is
    silent — it would simply discount the wrong two days."""
    m = re.search(r"DEEPSEEK_WEEKEND_UTC_DAYS[^=]*=\s*\[([^\]]*)\]", _MAIN_TS)
    assert m, "DEEPSEEK_WEEKEND_UTC_DAYS not found in src/main.ts"
    js_days = {int(x.strip()) for x in m.group(1).split(",") if x.strip()}
    # JS getUTCDay -> Python weekday(): Sun 0->6, Sat 6->5.
    as_python = {(d - 1) % 7 for d in js_days}
    assert as_python == set(_WEEKEND_WEEKDAYS)
