"""Unit tests for the pure logic in scripts/ab_eval.py (the N13 A/B harness).

Only the deterministic, model-free functions are covered: verdict parsing,
per-segment scoring, bootstrap CI, sampling, and aggregation. The LLM-judge
calls are not exercised here (that needs live keys + is the point of the tool).

scripts/ is not a package, so we import the module by adding it to sys.path.
ab_eval's own top-level imports are all stdlib (its app/litellm imports are lazy,
inside functions), so importing it here is cheap and side-effect-free.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import ab_eval  # noqa: E402
from ab_eval import (  # noqa: E402
    Segment,
    SegmentResult,
    bootstrap_ci,
    parse_verdict,
    sample_segments,
    summarize_results,
)


# ── parse_verdict ──────────────────────────────────────────────────────────────


def test_parse_verdict_clean_json():
    assert parse_verdict('{"winner": "1", "reason": "clearer"}') == "1"
    assert parse_verdict('{"winner": "2", "reason": "x"}') == "2"
    assert parse_verdict('{"winner": "tie", "reason": "equal"}') == "tie"


def test_parse_verdict_tolerates_fences_and_prose():
    assert parse_verdict('```json\n{"winner": "2"}\n```') == "2"
    assert parse_verdict('Here is my answer: {"winner":"1","reason":"..."}') == "1"
    assert parse_verdict('{"WINNER": "TIE"}') == "tie"  # case-insensitive


def test_parse_verdict_bare_token():
    assert parse_verdict("1") == "1"
    assert parse_verdict("`tie`") == "tie"


def test_parse_verdict_none_and_garbage():
    assert parse_verdict(None) is None
    assert parse_verdict("") is None
    assert parse_verdict("I cannot decide between these options.") is None
    assert parse_verdict('{"winner": "3"}') is None  # 3 is not a valid verdict


# ── SegmentResult.score ─────────────────────────────────────────────────────────


def _seg() -> Segment:
    return Segment(chapter="ch1", block_idx=0, source="s", a="a", b="b")


def test_segment_score_extremes_and_ties():
    assert SegmentResult(_seg(), a_votes=6, b_votes=0, tie_votes=0).score == 1.0
    assert SegmentResult(_seg(), a_votes=0, b_votes=6, tie_votes=0).score == -1.0
    assert SegmentResult(_seg(), a_votes=0, b_votes=0, tie_votes=6).score == 0.0
    # ties damp the margin toward zero (they sit in the denominator)
    assert SegmentResult(_seg(), a_votes=3, b_votes=1, tie_votes=2).score == (3 - 1) / 6


def test_segment_score_empty_total_is_zero():
    # all judge calls failed → no votes → neutral, no divide-by-zero
    assert SegmentResult(_seg(), a_votes=0, b_votes=0, tie_votes=0, failed=6).score == 0.0


# ── bootstrap_ci ─────────────────────────────────────────────────────────────────


def test_bootstrap_ci_empty():
    assert bootstrap_ci([], resamples=100, seed=0) == (0.0, 0.0, 0.0)


def test_bootstrap_ci_constant_scores_collapse():
    # every segment identical → every resample mean is identical → CI is a point
    mean, lo, hi = bootstrap_ci([0.5] * 20, resamples=500, seed=1)
    assert mean == 0.5
    assert lo == 0.5 and hi == 0.5


def test_bootstrap_ci_mean_matches_and_brackets():
    scores = [1.0, -1.0, 0.5, -0.5, 0.2, -0.2, 0.9, -0.9]
    mean, lo, hi = bootstrap_ci(scores, resamples=2000, seed=7)
    assert abs(mean - (sum(scores) / len(scores))) < 1e-9
    assert lo <= mean <= hi


def test_bootstrap_ci_all_positive_excludes_zero():
    mean, lo, hi = bootstrap_ci([0.6, 0.7, 0.8, 0.9, 0.75, 0.65], resamples=3000, seed=3)
    assert lo > 0  # a decisive one-sided sample → CI should sit above 0


def test_bootstrap_ci_deterministic_given_seed():
    scores = [0.3, -0.1, 0.7, -0.4, 0.2]
    assert bootstrap_ci(scores, resamples=1000, seed=42) == \
        bootstrap_ci(scores, resamples=1000, seed=42)


# ── sample_segments ──────────────────────────────────────────────────────────────


def _segs(n: int) -> list[Segment]:
    return [Segment(chapter="c", block_idx=i, source=f"s{i}", a="a", b="b") for i in range(n)]


def test_sample_returns_all_when_n_ge_len():
    segs = _segs(5)
    assert sample_segments(segs, 10, seed=0) == segs
    assert sample_segments(segs, 5, seed=0) == segs


def test_sample_size_and_determinism():
    segs = _segs(100)
    out1 = sample_segments(segs, 20, seed=1)
    out2 = sample_segments(segs, 20, seed=1)
    assert len(out1) == 20
    assert out1 == out2  # deterministic given the seed
    assert sample_segments(segs, 20, seed=2) != out1  # a different seed differs


# ── summarize_results ────────────────────────────────────────────────────────────


def test_summarize_counts_and_significance():
    results = [
        SegmentResult(_seg(), a_votes=6, b_votes=0, tie_votes=0),  # A
        SegmentResult(_seg(), a_votes=5, b_votes=1, tie_votes=0),  # A
        SegmentResult(_seg(), a_votes=0, b_votes=6, tie_votes=0),  # B
        SegmentResult(_seg(), a_votes=0, b_votes=0, tie_votes=6),  # tie
    ]
    s = summarize_results(results, seed=0)
    assert s["segments"] == 4
    assert s["a_preferred"] == 2
    assert s["b_preferred"] == 1
    assert s["ties"] == 1
    assert s["a_win_rate_decisive"] == 2 / 3
    assert s["mean_preference"] > 0  # net favours A


def test_summarize_all_ties_no_preference():
    results = [SegmentResult(_seg(), a_votes=0, b_votes=0, tie_votes=6) for _ in range(10)]
    s = summarize_results(results, seed=0)
    assert s["a_win_rate_decisive"] is None
    assert s["mean_preference"] == 0.0
    assert s["significant"] is False


def test_summarize_counts_judge_failures():
    results = [SegmentResult(_seg(), a_votes=4, b_votes=1, tie_votes=0, failed=1)]
    s = summarize_results(results, seed=0)
    assert s["judge_failures"] == 1
