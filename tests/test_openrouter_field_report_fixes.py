"""F3 / F4 / F5 — the three smaller fixes from the 2026-08-11 field report.

See docs/OPENROUTER_PRESET_FIELD_REPORT_INVESTIGATION.md.
"""

import logging
from types import SimpleNamespace

import pytest

from app.model_preflight import is_openrouter_preset, preflight_target
from app.translator import (
    _LAST_HEADERS_BY_PROVIDER,
    _compute_adaptive_delay,
    _DELAY_CRITICAL,
    _DELAY_FAST,
    _DELAY_MODERATE,
    _DELAY_SLOW,
    _log_reasoning_burn,
)


# ── F3: hidden reasoning tokens eating the output budget ────────────────────

def _usage(reasoning: int | None):
    details = SimpleNamespace(reasoning_tokens=reasoning) if reasoning is not None else None
    return SimpleNamespace(completion_tokens_details=details)


def test_a_reply_cut_off_with_reasoning_tokens_is_named_as_such(caplog):
    """The reporting case: completion_tokens pinned at the 16000 cap while the
    JSON came back empty. The counter was there the whole time and unread, so
    diagnosing it took character-per-token arithmetic over a 500 kB log."""
    with caplog.at_level(logging.WARNING, logger="app.translator"):
        _log_reasoning_burn(_usage(15800), 16000, "length", "openrouter/@preset/x")
    assert "hidden reasoning" in caplog.text
    assert "cut off" in caplog.text
    assert "15800" in caplog.text and "16000" in caplog.text


def test_a_cut_off_reply_warns_at_a_share_that_would_be_quiet_otherwise():
    """The two thresholds must be genuinely different. Reasoning at 20 % of a
    reply that FIT is unremarkable; the same 20 % of a reply that ran out of
    room is part of why it ran out, and it is the split cascade that follows
    (64 → 32+32 → 16+16, each a fresh full-latency request) that costs the
    user their afternoon."""
    logger = logging.getLogger("app.translator")
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    try:
        _log_reasoning_burn(_usage(200), 1000, "length", "m")   # truncated
        assert len(records) == 1, "a cut-off reply at 20 % reasoning must warn"
        _log_reasoning_burn(_usage(200), 1000, "stop", "m")     # fit fine
        assert len(records) == 1, "the same share on a reply that FIT is noise"
    finally:
        logger.removeHandler(handler)


def test_a_cut_off_reply_with_negligible_reasoning_is_not_blamed_on_reasoning():
    """An oversized batch that truncates with 5 % reasoning is a different
    problem with a different fix; saying "reasoning" there sends the user
    after the wrong lever."""
    logger = logging.getLogger("app.translator")
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    try:
        _log_reasoning_burn(_usage(50), 1000, "length", "m")
    finally:
        logger.removeHandler(handler)
    assert records == []


def test_reasoning_over_half_the_budget_warns_even_without_truncation():
    """Truncation is the loud symptom, not the condition. A reply that fit but
    spent most of its budget thinking is the same money for the same lack of
    book, and is the early warning for the next, longer chapter."""
    logger = logging.getLogger("app.translator")
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    try:
        _log_reasoning_burn(_usage(600), 1000, "stop", "m")
    finally:
        logger.removeHandler(handler)
    assert records and "hidden reasoning" in records[0].getMessage()


def test_a_modest_reasoning_share_that_finished_cleanly_stays_quiet():
    """Most reasoning models spend a little and answer fine. Warning there
    would train the user to ignore the line that matters."""
    logger = logging.getLogger("app.translator")
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    try:
        _log_reasoning_burn(_usage(100), 1000, "stop", "m")
    finally:
        logger.removeHandler(handler)
    assert records == []


@pytest.mark.parametrize("usage,completion", [
    (_usage(None), 1000),   # provider reports no details block at all
    (_usage(0), 1000),      # details present, nothing spent on reasoning
    (_usage(500), "?"),     # usage absent → completion_tokens is the "?" sentinel
    (_usage(500), 0),       # never divide by zero
])
def test_absent_or_degenerate_counters_never_raise(usage, completion):
    _log_reasoning_burn(usage, completion, "stop", "m")


# ── F4: pre-flight for ids outside MODELS ──────────────────────────────────

@pytest.mark.parametrize("model_id,expected", [
    ("claude-sonnet-5",                        ("claude-sonnet-5", "anthropic")),
    ("custom/qwen3:8b",                        ("custom/qwen3:8b", "custom")),
    # The two shapes that used to get NO check at all — a user-added OpenRouter
    # model and a preset. They are the ids most likely to be wrong, because the
    # user typed them.
    ("openrouter/deepseek/deepseek-v4-flash",
     ("openrouter/deepseek/deepseek-v4-flash", "openrouter")),
    ("openrouter/@preset/traduttore",
     ("openrouter/@preset/traduttore", "openrouter")),
    # Nothing here can check an id with no recognisable provider — say so
    # rather than inventing a provider to probe.
    ("totally-made-up",                        None),
    ("",                                       None),
])
def test_preflight_target_resolves_the_shapes_a_user_can_pick(model_id, expected):
    assert preflight_target(model_id) == expected


@pytest.mark.parametrize("model_id,is_preset", [
    ("openrouter/@preset/traduttore",          True),
    ("openrouter/deepseek/deepseek-v4-flash",  False),
    ("claude-sonnet-5",                        False),
    # Not an OpenRouter id, so not an OpenRouter preset, whatever it contains.
    ("custom/@preset/local",                   False),
])
def test_preset_detection(model_id, is_preset):
    assert is_openrouter_preset(model_id) is is_preset


def test_a_preset_never_consults_the_model_catalog():
    """A preset is a routing profile stored on the user's account, not a model
    the /models endpoint lists — so a catalog check would report EVERY preset
    dead and block a working setup. The probe (which is what catches the empty
    provider-routing case) still runs."""
    import inspect

    from app import model_preflight

    src = inspect.getsource(model_preflight.check_model)
    catalog_line = src.index("_get_catalog(provider, api_key)")
    guard = src.index("is_openrouter_preset(model_id)")
    assert guard < catalog_line, (
        "the preset guard must sit ahead of the catalog fetch, or presets are "
        "reported dead")


def test_both_preflight_call_sites_use_the_shared_resolver():
    """Four call sites inlined this as 'registry hit, else custom, else give
    up'. The give-up branch was the hole; a second inlined copy would re-open
    it in whichever site forgot."""
    import inspect

    from app import jobs

    for fn in (jobs.translate_book_job, jobs.preview_chapter_job):
        src = inspect.getsource(fn)
        assert "preflight_target(" in src, (
            f"{fn.__name__} resolves its pre-flight target inline again")


# ── F5: the adaptive brake on OpenRouter's header names ────────────────────

@pytest.fixture(autouse=True)
def _clean_headers():
    saved = dict(_LAST_HEADERS_BY_PROVIDER)
    _LAST_HEADERS_BY_PROVIDER.clear()
    yield
    _LAST_HEADERS_BY_PROVIDER.clear()
    _LAST_HEADERS_BY_PROVIDER.update(saved)


@pytest.mark.parametrize("headers,expected", [
    # OpenRouter's names — the pair that matched nothing before, so the brake
    # sat at _DELAY_FAST while 71 % of calls were being refused.
    ({"x-ratelimit-limit": "100", "x-ratelimit-remaining": "90"}, _DELAY_FAST),
    ({"x-ratelimit-limit": "100", "x-ratelimit-remaining": "30"}, _DELAY_MODERATE),
    ({"x-ratelimit-limit": "100", "x-ratelimit-remaining": "10"}, _DELAY_SLOW),
    ({"x-ratelimit-limit": "100", "x-ratelimit-remaining": "2"},  _DELAY_CRITICAL),
    # The OpenAI-shaped plural form, also previously unread.
    ({"x-ratelimit-limit-requests": "100",
      "x-ratelimit-remaining-requests": "10"}, _DELAY_SLOW),
])
def test_openrouter_style_headers_now_drive_the_brake(headers, expected):
    _LAST_HEADERS_BY_PROVIDER["openrouter"] = headers
    assert _compute_adaptive_delay("openrouter/@preset/traduttore") == expected


def test_the_anthropic_openai_pair_still_wins_when_both_are_present():
    """`-req-minute` is the per-minute request budget and stays authoritative;
    the bare names are the fallback, not a replacement. A provider that sends
    both must keep behaving exactly as it did before this change."""
    _LAST_HEADERS_BY_PROVIDER["anthropic"] = {
        "x-ratelimit-limit-req-minute": "100",
        "x-ratelimit-remaining-req-minute": "90",     # fast
        "x-ratelimit-limit": "100",
        "x-ratelimit-remaining": "1",                 # would say critical
    }
    assert _compute_adaptive_delay("claude-sonnet-5") == _DELAY_FAST


@pytest.mark.parametrize("headers", [
    {},                                                    # nothing seen yet
    {"x-ratelimit-reset": "60"},                           # no count at all
    {"x-ratelimit-remaining": "not-a-number"},             # unparseable
    {"x-ratelimit-remaining": "50"},                       # remaining, no limit
    {"x-ratelimit-remaining": "50", "x-ratelimit-limit": "0"},
])
def test_unusable_headers_fail_open_to_fast(headers):
    """Fail-open is the pre-existing contract: an unreadable header must not
    become a permanent 10 s brake on every call."""
    _LAST_HEADERS_BY_PROVIDER["openrouter"] = headers
    assert _compute_adaptive_delay("openrouter/x/y") == _DELAY_FAST
