"""A Haiku 5.5 request whose cache pushes it past 100K must not be silent."""
import logging


def test_cached_request_over_threshold_warns(caplog) -> None:
    from app.usage_aggregator import _warn_if_cached_request_is_long

    with caplog.at_level(logging.WARNING):
        _warn_if_cached_request_is_long("claude-haiku-5-5", 10_000, 0, 100_000)
    assert any("long-context" in r.message for r in caplog.records)


def test_normal_requests_stay_quiet(caplog) -> None:
    from app.usage_aggregator import _warn_if_cached_request_is_long

    with caplog.at_level(logging.WARNING):
        _warn_if_cached_request_is_long("claude-haiku-5-5", 10_000, 0, 40_000)
        _warn_if_cached_request_is_long("claude-sonnet-5-5", 10_000, 0, 500_000)
    assert not caplog.records
