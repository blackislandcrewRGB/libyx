"""D-728: OpenAI's 5.6/6 families report cache_write_tokens and bill them at 1.25x."""
from types import SimpleNamespace

from app.pricing import PRICING, compute_cost_usd
from app.usage_aggregator import UsageRecord


def _resp(model, prompt, completion, cached=0, written=0):
    ptd = SimpleNamespace(cached_tokens=cached, cache_write_tokens=written)
    usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion,
                            prompt_tokens_details=ptd, completion_tokens_details=None)
    return SimpleNamespace(model=model, usage=usage)


def test_a_cold_call_records_its_write():
    rec = UsageRecord.from_response(_resp("gpt-6-sol", 2863, 100, written=2860))
    assert rec.cache_creation_input_tokens == 2860
    assert rec.prompt_tokens == 2863           # inclusive, the bucket's invariant


def test_the_write_costs_one_point_two_five_times_input():
    rec = UsageRecord.from_response(_resp("gpt-6.1-sol", 200_000, 0, written=200_000))
    bucket = {"prompt_tokens": rec.prompt_tokens, "completion_tokens": 0,
              "cache_creation_input_tokens": rec.cache_creation_input_tokens,
              "cache_read_input_tokens": 0, "calls": 1}
    cost = compute_cost_usd({"gpt-6.1-sol": bucket})
    assert abs(cost - 0.50) < 1e-6, cost      # 200K x $2.50/M


def test_a_long_request_with_a_write_never_goes_negative():
    rec = UsageRecord.from_response(_resp("gpt-6-sol", 300_000, 0, written=300_000))
    assert rec.prompt_tokens == 0 and rec.prompt_tokens_long == 300_000
    assert rec.cache_creation_input_tokens == 0


def test_a_model_without_a_write_rate_does_not_get_free_writes():
    """gpt-5.5 has no write rate; promoting its field would bill the prefix at $0."""
    assert PRICING["gpt-5.5"].cache_write_1h_per_mtok == 0.0
    rec = UsageRecord.from_response(_resp("gpt-5.5", 2863, 100, written=2860))
    assert rec.cache_creation_input_tokens == 0


def test_batch_usage_records_the_write():
    from app import usage_aggregator as ua

    seen = []

    class Agg:
        def record(self, r):
            seen.append(r)

    tok = ua.set_current_aggregator(Agg())
    try:
        ua.record_batch_usage("gpt-6-luna", {"prompt_tokens": 3000, "completion_tokens": 10,
                                             "cached_tokens": 0, "cache_write_tokens": 2900})
    finally:
        ua._aggregator.reset(tok)
    assert seen and seen[0].cache_creation_input_tokens == 2900
