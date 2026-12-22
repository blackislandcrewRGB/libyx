"""Custom endpoint: one pool per endpoint, and the transport numbers the user sets.

D-690 (docs/CUSTOM_ENDPOINT_TRANSPORT_INVESTIGATION.md F4, P4):
  * The concurrency limit was keyed per MODEL id, so two models behind one
    address each got a pool and together put twice the limit in flight.
  * Requests at once and seconds to wait were bundled into the local/cloud choice.

D-691 (the rest of P4): paragraphs per request, retries and the least wait before
a retry. Every setting defaults to Automatic — exactly what Libyx did before it
existed — so an untouched endpoint behaves as before.

The settings travel Settings → api_keys.json (keychain.rs) → env → Python, the
same path as the mode, so the tests below pin every hop, not just the last.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import httpx
import pytest

import app.custom_endpoint as ce
import app.translator as T
from app.jobs import _ensure_litellm

litellm = _ensure_litellm()
T._ensure_litellm()

ROOT = Path(__file__).resolve().parent.parent
KEYCHAIN_RS = (ROOT / "src-tauri" / "src" / "keychain.rs").read_text(encoding="utf-8")
LIB_RS = (ROOT / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
MAIN_TS = (ROOT / "src" / "main.ts").read_text(encoding="utf-8")
INDEX_HTML = (ROOT / "index.html").read_text(encoding="utf-8")
CUSTOM_ENDPOINT_PY = (ROOT / "app" / "custom_endpoint.py").read_text(encoding="utf-8")

OVERRIDE_ENVS = ("LIBYX_CUSTOM_TIMEOUT_S", "LIBYX_CUSTOM_PARALLEL", "LIBYX_CUSTOM_MAX_BLOCKS",
                 "LIBYX_CUSTOM_RETRIES", "LIBYX_CUSTOM_MIN_WAIT_S",
                 "LIBYX_CUSTOM_MAX_TOKENS", "LIBYX_CUSTOM_REASONING")


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.setenv("LIBYX_CUSTOM_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("LIBYX_CUSTOM_MODE", ce.MODE_CLOUD)
    for name in OVERRIDE_ENVS + ("PROVIDER_PARALLEL_OVERRIDE_CUSTOM",):
        monkeypatch.delenv(name, raising=False)
    T._LEARNED_MAX_BLOCKS.clear()
    yield monkeypatch
    T._LEARNED_MAX_BLOCKS.clear()


def _drive(exc_factory, model: str = "custom/m"):
    """One `_acompletion_with_backoff` against a stub that always raises."""
    slept: list[float] = []
    calls = {"n": 0}
    real_sleep = asyncio.sleep

    async def fake_sleep(d, *a, **k):
        slept.append(float(d))
        return await real_sleep(0)

    async def boom(**kwargs):
        calls["n"] += 1
        raise exc_factory()

    orig = litellm.acompletion
    T.asyncio.sleep = fake_sleep
    litellm.acompletion = boom
    try:
        with pytest.raises(Exception):
            asyncio.run(T._acompletion_with_backoff(
                model=model, messages=[{"role": "user", "content": "x"}], _caller="test"))
    finally:
        litellm.acompletion = orig
        T.asyncio.sleep = real_sleep
    return calls["n"], [w for w in slept if w >= 1.0]


def _unavailable():
    return litellm.ServiceUnavailableError(message="503", llm_provider="openai", model="m")


# ── one pool per endpoint ───────────────────────────────────────────────────

def test_two_models_behind_one_address_share_one_pool(endpoint):
    assert T._sem_for("custom/fast-model") is T._sem_for("custom/literary-model")


def test_built_in_models_keep_their_own_pools(endpoint):
    assert T._sem_for("custom/m") is not T._sem_for("gpt-5")


def test_the_shared_pool_holds_the_limit_the_user_set(endpoint):
    endpoint.setenv("LIBYX_CUSTOM_PARALLEL", "2")
    sem = T._sem_for("custom/a")
    assert sem is T._sem_for("custom/b")
    assert sem._value == 2  # a fresh pool: nothing in flight yet


# ── automatic is what it was ────────────────────────────────────────────────

def test_unset_means_the_mode_decides(endpoint):
    tuning = ce.endpoint_config().tuning
    assert (tuning.timeout_s, tuning.parallel, tuning.max_blocks_per_batch,
            tuning.max_output_tokens, tuning.retries, tuning.min_wait_s,
            tuning.adaptive_batch) == (600.0, 6, 32, 12000, 3, 0.0, True)
    endpoint.setenv("LIBYX_CUSTOM_MODE", ce.MODE_LOCAL)
    tuning = ce.endpoint_config().tuning
    assert (tuning.timeout_s, tuning.parallel, tuning.max_blocks_per_batch,
            tuning.max_output_tokens) == (1800.0, 1, 16, 8000)


def test_automatic_retries_are_the_whole_ladder(endpoint):
    attempts, waits = _drive(_unavailable)
    assert attempts == len(T._RATE_LIMIT_WAITS) + 1 and len(waits) == 3


def test_automatic_blocks_still_learn_from_a_524(endpoint):
    assert T._learn_gateway_batch_ceiling("custom/m", 32) == 16
    assert T._max_blocks_for("custom/m") == 16


# ── timeout and concurrency (D-690) ─────────────────────────────────────────

def test_the_user_numbers_reach_the_call(endpoint):
    endpoint.setenv("LIBYX_CUSTOM_TIMEOUT_S", "240")
    endpoint.setenv("LIBYX_CUSTOM_PARALLEL", "1")
    assert T._timeout_for("custom/m") == 240.0
    assert ce.endpoint_config().tuning.parallel == 1


@pytest.mark.parametrize("raw,expected", [
    ("5", 30.0), ("99999", 7200.0), ("  300 ", 300.0), ("abc", 600.0), ("", 600.0),
])
def test_a_hand_edited_timeout_is_held_to_its_range(endpoint, raw, expected):
    endpoint.setenv("LIBYX_CUSTOM_TIMEOUT_S", raw)
    assert ce.endpoint_config().tuning.timeout_s == expected


@pytest.mark.parametrize("raw,expected", [("0", 1), ("50", 8), ("4", 4), ("x", 6)])
def test_a_hand_edited_concurrency_is_held_to_its_range(endpoint, raw, expected):
    endpoint.setenv("LIBYX_CUSTOM_PARALLEL", raw)
    assert ce.endpoint_config().tuning.parallel == expected


# ── paragraphs per request (D-691) ──────────────────────────────────────────

def test_a_chosen_size_is_used_as_it_is(endpoint):
    """A number typed in Settings is not quietly lowered by a 524 — the batch
    that timed out still splits, but the next one starts at the chosen size."""
    endpoint.setenv("LIBYX_CUSTOM_MAX_BLOCKS", "8")
    assert T._max_blocks_for("custom/m") == 8
    assert T._learn_gateway_batch_ceiling("custom/m", 8) == 8
    assert T._max_blocks_for("custom/m") == 8
    assert T._learned_ceiling("custom/m") is None


@pytest.mark.parametrize("mode", [ce.MODE_LOCAL, ce.MODE_CLOUD])
@pytest.mark.parametrize("blocks", [4, 8, 16, 32])
def test_a_chosen_size_brings_a_ceiling_that_covers_it(endpoint, mode, blocks):
    """The pairing rule (EndpointTuning): below the batch's need the reply is cut
    mid-JSON and every block goes to paid rescue."""
    endpoint.setenv("LIBYX_CUSTOM_MODE", mode)
    endpoint.setenv("LIBYX_CUSTOM_MAX_BLOCKS", str(blocks))
    tokens, chosen = T._max_output_tokens_for("custom/m"), T._max_blocks_for("custom/m")
    assert chosen == blocks
    assert tokens / chosen >= 375
    assert tokens >= ce.TUNING[mode].max_output_tokens, "never below the mode's — glossary reads it too"


@pytest.mark.parametrize("raw,expected", [("1", 4), ("64", 32), ("16", 16), ("lots", 32)])
def test_a_hand_edited_size_is_held_to_its_range(endpoint, raw, expected):
    endpoint.setenv("LIBYX_CUSTOM_MAX_BLOCKS", raw)
    assert T._max_blocks_for("custom/m") == expected


# ── retries and the least wait (D-691) ──────────────────────────────────────

def test_zero_retries_is_one_attempt_and_no_wait(endpoint):
    endpoint.setenv("LIBYX_CUSTOM_RETRIES", "0")
    assert _drive(_unavailable) == (1, [])


def test_one_retry_is_two_attempts_and_the_first_wait(endpoint):
    endpoint.setenv("LIBYX_CUSTOM_RETRIES", "1")
    attempts, waits = _drive(_unavailable)
    assert attempts == 2 and len(waits) == 1 and 10.0 <= waits[0] <= 13.0


def test_retries_are_not_the_users_on_a_built_in_provider(endpoint):
    endpoint.setenv("LIBYX_CUSTOM_RETRIES", "0")
    attempts, _waits = _drive(_unavailable, model="claude-opus-4-8")
    assert attempts == len(T._RATE_LIMIT_WAITS) + 1


def test_the_least_wait_is_a_floor(endpoint):
    endpoint.setenv("LIBYX_CUSTOM_MIN_WAIT_S", "120")
    _attempts, waits = _drive(_unavailable)
    assert waits == [120.0, 120.0, 120.0], waits


def test_a_longer_wait_the_service_asks_for_still_wins(endpoint):
    endpoint.setenv("LIBYX_CUSTOM_MIN_WAIT_S", "30")

    def asks_for_90():
        exc = _unavailable()
        exc.litellm_response_headers = httpx.Headers({"retry-after": "90"})
        return exc

    _attempts, waits = _drive(asks_for_90)
    assert len(waits) == 3 and all(w >= 90.0 for w in waits), waits


@pytest.mark.parametrize("env,raw,field,expected", [
    ("LIBYX_CUSTOM_RETRIES", "9", "retries", 3),
    ("LIBYX_CUSTOM_RETRIES", "-2", "retries", 0),
    ("LIBYX_CUSTOM_MIN_WAIT_S", "900", "min_wait_s", 300.0),
    ("LIBYX_CUSTOM_MIN_WAIT_S", "soon", "min_wait_s", 0.0),
])
def test_hand_edited_retry_settings_are_held_to_their_ranges(endpoint, env, raw, field, expected):
    endpoint.setenv(env, raw)
    assert getattr(ce.endpoint_config().tuning, field) == expected


# ── every hop agrees ────────────────────────────────────────────────────────

@pytest.mark.parametrize("account,env", [
    ("custom_timeout_s", "LIBYX_CUSTOM_TIMEOUT_S"),
    ("custom_parallel", "LIBYX_CUSTOM_PARALLEL"),
    ("custom_max_blocks", "LIBYX_CUSTOM_MAX_BLOCKS"),
    ("custom_retries", "LIBYX_CUSTOM_RETRIES"),
    ("custom_min_wait_s", "LIBYX_CUSTOM_MIN_WAIT_S"),
    ("custom_stream", "LIBYX_CUSTOM_STREAM"),
    ("custom_max_tokens", "LIBYX_CUSTOM_MAX_TOKENS"),
    ("custom_reasoning", "LIBYX_CUSTOM_REASONING"),
])
def test_the_store_key_is_injected_as_the_variable_python_reads(account, env):
    block = re.search(r"const CUSTOM_CONFIG: &\[\(&str, &str\)\] = &\[(.*?)\];", KEYCHAIN_RS, re.S)
    assert block and f'("{account}", "{env}")' in block.group(1)
    assert f'"{env}"' in CUSTOM_ENDPOINT_PY
    save = KEYCHAIN_RS[KEYCHAIN_RS.index("pub fn save_custom_endpoint("):]
    assert f'"{account}"' in save[:save.index("\n}\n")], f"{account} is not saved or cleared"


@pytest.mark.parametrize("const,low,high,select_id", [
    ("CUSTOM_PARALLEL_RANGE", ce.PARALLEL_MIN, ce.PARALLEL_MAX, "ce-parallel-select"),
    ("CUSTOM_BLOCKS_RANGE", ce.BLOCKS_MIN, ce.BLOCKS_MAX, "ce-blocks-select"),
    ("CUSTOM_RETRIES_RANGE", ce.RETRIES_MIN, ce.RETRIES_MAX, "ce-retries-select"),
    ("CUSTOM_MIN_WAIT_RANGE", ce.MIN_WAIT_MIN_S, ce.MIN_WAIT_MAX_S, "ce-minwait-select"),
])
def test_the_bounds_are_the_same_in_rust_python_and_the_form(const, low, high, select_id):
    assert f"{const}: (u32, u32) = ({low}, {high})" in KEYCHAIN_RS
    select = re.search(rf'<select id="{select_id}".*?</select>', INDEX_HTML, re.S).group(0)
    offered = [int(v) for v in re.findall(r'value="(\d+)"', select)]
    assert offered and min(offered) >= low and max(offered) <= high
    assert 'value=""' in select, "Automatic must exist — it is the default"


def _ts_stops(const: str) -> list[int]:
    body = re.search(rf"const {const} = \[(.*?)\];", MAIN_TS, re.S).group(1)
    return [int(v) for v in body.split(",") if v.strip()]


@pytest.mark.parametrize("const,rust,low,high,mode_field", [
    ("CUSTOM_MAX_TOKENS_STOPS", "CUSTOM_MAX_TOKENS_RANGE", ce.MAX_TOKENS_MIN, ce.MAX_TOKENS_MAX,
     "max_output_tokens"),
    ("CUSTOM_TIMEOUT_STOPS", "CUSTOM_TIMEOUT_RANGE", ce.TIMEOUT_MIN_S, ce.TIMEOUT_MAX_S, "timeout_s"),
])
def test_the_slider_stops_stay_inside_the_bounds(const, rust, low, high, mode_field):
    """D-697. And every mode's Automatic is a stop, so Automatic sits on the track
    exactly rather than between two positions."""
    assert f"{rust}: (u32, u32) = ({low}, {high})" in KEYCHAIN_RS
    stops = _ts_stops(const)
    assert stops == sorted(stops) and stops[0] >= low and stops[-1] <= high
    for tuning in ce.TUNING.values():
        assert int(getattr(tuning, mode_field)) in stops, (mode_field, tuning)


def test_the_automatic_values_on_screen_are_the_ones_python_uses():
    body = MAIN_TS[MAIN_TS.index("function customTuningBlocksNeed("):]
    body = body[:body.index("function nearestStopIndex(")]
    local, cloud = ce.TUNING[ce.MODE_LOCAL], ce.TUNING[ce.MODE_CLOUD]
    assert f"local ? {local.max_output_tokens} : {cloud.max_output_tokens}" in body
    assert f"local ? {local.max_blocks_per_batch} : {cloud.max_blocks_per_batch}" in body
    assert f"local ? {int(local.timeout_s)} : {int(cloud.timeout_s)}" in body


def test_save_sends_every_setting_and_the_command_takes_every_one():
    save = re.search(r'"save_custom_endpoint",\s*\{[^}]*\}', MAIN_TS)
    assert save
    for name in ("timeoutS", "parallel", "maxBlocks", "retries", "minWaitS", "stream",
                 "maxTokens", "reasoning"):
        assert name in save.group(0), name
    command = re.search(r"async fn save_custom_endpoint\((.*?)\) ->", LIB_RS, re.S).group(1)
    for param in ("timeout_s", "parallel", "max_blocks", "retries", "min_wait_s", "stream",
                  "max_tokens", "reasoning"):
        assert f"{param}: Option<String>" in command, param


# ── longest answer and thinking (D-697) ─────────────────────────────────────

def test_a_chosen_longest_answer_is_the_ceiling(endpoint):
    endpoint.setenv("LIBYX_CUSTOM_MAX_TOKENS", "64000")
    assert T._max_output_tokens_for("custom/m") == 64000


def test_the_longest_answer_never_starves_the_batch(endpoint):
    """Below what the paragraphs need, every reply would be cut mid-JSON."""
    endpoint.setenv("LIBYX_CUSTOM_MAX_TOKENS", "4000")
    assert T._max_output_tokens_for("custom/m") == 12000
    endpoint.setenv("LIBYX_CUSTOM_MAX_BLOCKS", "8")
    assert T._max_output_tokens_for("custom/m") == 4000


@pytest.mark.parametrize("raw,expected", [("999999", 128000), ("10", 12000), ("x", 12000)])
def test_a_hand_edited_longest_answer_is_held_to_its_range(endpoint, raw, expected):
    endpoint.setenv("LIBYX_CUSTOM_MAX_TOKENS", raw)
    assert T._max_output_tokens_for("custom/m") == expected


@pytest.mark.parametrize("raw,expected", [
    ("high", {"reasoning_effort": "high"}), (" NONE ", {"reasoning_effort": "none"}),
    ("max", {}), ("", {}),
])
def test_the_thinking_level_is_sent_only_when_it_is_a_known_one(endpoint, raw, expected):
    endpoint.setenv("LIBYX_CUSTOM_REASONING", raw)
    assert ce.reasoning_body("custom/m") == expected
    assert ce.reasoning_body("claude-opus-4-8") == {}
    # Not in the routing overrides: the preflight sends those with a tiny max_tokens.
    assert "extra_body" not in ce.litellm_overrides("custom/m")


def test_the_thinking_level_rides_in_extra_body_beside_what_is_there(endpoint):
    endpoint.setenv("LIBYX_CUSTOM_REASONING", "high")
    endpoint.setenv("LIBYX_CUSTOM_RETRIES", "0")
    sent: list[dict] = []

    async def capture(**kwargs):
        sent.append(kwargs)
        raise _unavailable()

    orig = litellm.acompletion
    litellm.acompletion = capture
    caller_body = {"keep": 1}
    try:
        with pytest.raises(Exception):
            asyncio.run(T._acompletion_with_backoff(
                model="custom/m", messages=[{"role": "user", "content": "x"}],
                extra_body=caller_body, _caller="test"))
    finally:
        litellm.acompletion = orig
    assert sent and sent[0]["extra_body"] == {"keep": 1, "reasoning_effort": "high"}
    assert caller_body == {"keep": 1}, "the caller's dict must not be changed under it"


class _Refusal(Exception):
    status_code = 400


def test_a_refused_thinking_level_stops_the_run_with_its_own_error(endpoint):
    """Measured on qwen3.8-max via OpenRouter: Off comes back as this 400."""
    exc = _Refusal("Reasoning is mandatory for this endpoint and cannot be disabled.")
    assert T._custom_reasoning_refused(exc, "custom/m") is None, "no level was sent"
    endpoint.setenv("LIBYX_CUSTOM_REASONING", "none")
    refused = T._custom_reasoning_refused(exc, "custom/m")
    assert isinstance(refused, T.CustomReasoningRefused)
    assert isinstance(refused, T.ReasoningFilledOutputCap), "must stop the run, not retry"
    assert T._custom_reasoning_refused(_Refusal("model not found"), "custom/m") is None


def test_the_thinking_levels_agree_everywhere():
    assert 'CUSTOM_REASONING_LEVELS: [&str; 4] = ["none", "low", "medium", "high"]' in KEYCHAIN_RS
    assert ce.REASONING_LEVELS == ("none", "low", "medium", "high")
    select = re.search(r'<select id="ce-reasoning-select".*?</select>', INDEX_HTML, re.S).group(0)
    assert re.findall(r'value="([a-z]*)"', select) == ["", *ce.REASONING_LEVELS]


def test_a_thinking_failure_on_the_endpoint_names_the_endpoint_section():
    sidecar = (ROOT / "cli" / "sidecar.py").read_text(encoding="utf-8")
    en = __import__("json").loads((ROOT / "src/i18n/locales/en.json").read_text(encoding="utf-8"))
    for key in ("error.customReasoningRefused", "error.reasoningFilledOutputCapCustom"):
        assert f'"{key}"' in sidecar and key in en, key


# ── the Translate page section (D-695) ──────────────────────────────────────

TUNING_CONTROLS = (
    ("ce-reasoning-select", "reasoning"), ("ce-maxtokens-range", "maxTokens"),
    ("ce-timeout-range", "timeoutS"), ("ce-stream-select", "stream"),
    ("ce-parallel-select", "parallel"), ("ce-blocks-select", "maxBlocks"),
    ("ce-retries-select", "retries"), ("ce-minwait-select", "minWaitS"),
)


def _ts_function(signature: str) -> str:
    body = MAIN_TS[MAIN_TS.index(signature):]
    return body[:body.index("\n}\n")]


def test_the_translate_section_holds_and_paints_every_setting():
    """A control missing from the table would sit on Automatic over a value in force."""
    table = MAIN_TS[MAIN_TS.index("const CUSTOM_TUNING_CONTROLS"):]
    # From the array itself: the type annotation carries `number[];` of its own.
    table = table[table.index("= ["):]
    table = table[:table.index("\n];")]
    section = re.search(
        r'id="custom-tuning-section".*?<!-- /form-section: Your own endpoint: advanced -->',
        INDEX_HTML, re.S).group(0)
    for element_id, field in TUNING_CONTROLS:
        assert re.search(rf'id: "{element_id}",\s*field: "{field}"', table), element_id
        assert f'id="{element_id}"' in section, element_id


def test_settings_no_longer_carries_the_settings():
    """One copy of each control. Two would be two answers to "what is in force"."""
    card = INDEX_HTML[INDEX_HTML.index('id="custom-endpoint-section"'):]
    card = card[:card.index("</section>")]
    for element_id, _field in TUNING_CONTROLS:
        assert element_id not in card, element_id


def test_the_section_needs_your_own_and_a_saved_endpoint():
    assert 'selectedFamily === "custom" && customIsConfigured()' in _ts_function(
        "function syncCustomTuningSection(")
    assert "syncCustomTuningSection();" in _ts_function("function switchFamily(")
    assert "syncCustomTuningSection();" in _ts_function("async function refreshCustomEndpoint(")


@pytest.mark.parametrize("signature", [
    "function commitCustomTuning(", "async function flushCustomTuning(",
])
def test_a_change_is_never_saved_without_a_saved_address(signature):
    """The save re-sends the saved address, and an empty address is what Remove
    sends: keychain.rs then deletes the endpoint AND its key."""
    assert "if (!customIsConfigured()) return;" in _ts_function(signature)


def test_saving_the_address_in_settings_keeps_the_overrides():
    """The Settings card no longer has the six controls, so its Save must re-send
    them as saved — the command stores an absent field as Automatic."""
    editor = _ts_function("function wireCustomEndpointEditor(")
    assert "saveCustomEndpointConfig({ ...customEndpoint, baseUrl: base, mode: currentMode() })" in editor


@pytest.mark.parametrize("raw,expected", [("on", True), ("ON ", True), ("", False), ("yes", False)])
def test_streaming_is_on_only_when_the_store_says_on(endpoint, raw, expected):
    endpoint.setenv("LIBYX_CUSTOM_STREAM", raw)
    assert ce.endpoint_config().tuning.stream is expected
