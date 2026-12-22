"""The adaptive sub-batch cap, and the logging that keeps it honest.

No fixed cap: 0 of 1 804 polish requests below 50 blocks drifted against 12 of
414 at 50+, but every candidate cap from 10 to 61 has zero drifted requests
beneath it, so the evidence cannot pick one
(docs/POLISH_BLOCK_DRIFT_INVESTIGATION.md §7.1). The size is halved on demand
instead — free until something goes wrong, and it produces the measurement
series that would actually separate 40 from 60.

No LLM calls.
"""

import json
import logging

import pytest

from app import jobs
from app.translator import RealignResult, _log_polish_drift_evidence


class _Paths:
    def __init__(self, root):
        self.root = root


# ── the persisted per-chapter override ──────────────────────────────────

def test_override_lowers_only_the_chapter_that_misbehaved(tmp_path):
    paths = _Paths(tmp_path)
    model = "mistral/mistral-large-latest"
    base = jobs._polish_sub_batch_max_blocks(model)
    assert base == jobs._POLISH_UNCACHED_MAX_BLOCKS

    assert jobs.record_polish_cap_halving(paths, "ch_bad", 90) == 45

    assert jobs._polish_sub_batch_max_blocks(
        model, paths=paths, chapter_id="ch_bad") == 45
    assert jobs._polish_sub_batch_max_blocks(
        model, paths=paths, chapter_id="ch_fine") == base
    # A book that has never drifted is unaffected, and so is the no-paths call.
    assert jobs._polish_sub_batch_max_blocks(model) == base


def test_the_override_only_ever_ratchets_down(tmp_path):
    """A later, larger request must not raise a cap an earlier failure lowered."""
    paths = _Paths(tmp_path)
    assert jobs.record_polish_cap_halving(paths, "ch", 40) == 20
    assert jobs.record_polish_cap_halving(paths, "ch", 200) == 20
    assert jobs.record_polish_cap_halving(paths, "ch", 30) == 15
    assert json.loads(
        (tmp_path / jobs._POLISH_CAP_OVERRIDES).read_text(encoding="utf-8"))["ch"]["cap"] == 15


def test_halving_stops_at_the_floor(tmp_path):
    paths = _Paths(tmp_path)
    assert jobs.record_polish_cap_halving(paths, "ch", 10) == jobs._POLISH_CAP_FLOOR
    assert jobs.record_polish_cap_halving(paths, "ch", 1) == jobs._POLISH_CAP_FLOOR


# ── the record the log is read from ─────────────────────────────────────

def test_the_record_names_the_chapter_and_counts_the_repeats(tmp_path):
    """The submitter only needs the cap. The log needs a name a reader
    recognises, and how often it happened — neither is derivable later."""
    paths = _Paths(tmp_path)
    jobs.record_polish_cap_halving(paths, "c04", 90, chapter_name="Chapter 4")
    rec = jobs._load_polish_cap_records(paths)["c04"]
    assert rec["cap"] == 45
    assert rec["chapter"] == "Chapter 4"
    assert rec["blocks"] == 90
    assert rec["halvings"] == 1
    assert isinstance(rec["at"], float)

    # A second renumbering on the same chapter is a second event even when the
    # cap cannot fall any further — that count IS the measurement series.
    jobs.record_polish_cap_halving(paths, "c04", 44, chapter_name="Chapter 4")
    again = jobs._load_polish_cap_records(paths)["c04"]
    assert again["cap"] == 22 and again["halvings"] == 2
    jobs.record_polish_cap_halving(paths, "c04", 200, chapter_name="Chapter 4")
    ratcheted = jobs._load_polish_cap_records(paths)["c04"]
    assert ratcheted["cap"] == 22 and ratcheted["halvings"] == 3


def test_a_chapter_with_no_name_falls_back_to_its_id(tmp_path):
    paths = _Paths(tmp_path)
    jobs.record_polish_cap_halving(paths, "c04", 90)
    assert jobs._load_polish_cap_records(paths)["c04"]["chapter"] == "c04"


def test_a_legacy_bare_int_file_is_still_read(tmp_path):
    """Books polished before the record shape existed keep the old file and are
    never rewritten, so the loader has to accept an int forever. The facts that
    shape never carried stay ABSENT rather than being invented."""
    paths = _Paths(tmp_path)
    (tmp_path / jobs._POLISH_CAP_OVERRIDES).write_text('{"old": 24}')
    assert jobs._load_polish_cap_overrides(paths) == {"old": 24}
    rec = jobs._load_polish_cap_records(paths)["old"]
    assert rec == {"cap": 24}

    # And it still ratchets: a legacy entry is a halving that already happened.
    assert jobs.record_polish_cap_halving(paths, "old", 100) == 24
    assert jobs._load_polish_cap_records(paths)["old"]["halvings"] == 2


def test_anthropic_keeps_its_own_lower_cap(tmp_path):
    """The override is a min(), not a replacement: it must not raise Anthropic's
    64-block cap to something larger."""
    paths = _Paths(tmp_path)
    jobs.record_polish_cap_halving(paths, "ch", 400)      # -> 200
    assert jobs._polish_sub_batch_max_blocks(
        "claude-sonnet-5", paths=paths, chapter_id="ch"
    ) == jobs._MAX_BLOCKS_PER_BATCH


@pytest.mark.parametrize("payload", [
    "not json at all", '["a", "list"]', '{"ch": "sixty"}', '{"ch": 0}',
    # Record-shaped junk. An unusable cap drops the entry rather than
    # defaulting: a wrong cap re-bills every request for this chapter, and a
    # bool would otherwise sneak through as int(True) == 1.
    '{"ch": {}}', '{"ch": {"cap": 0}}', '{"ch": {"cap": "sixty"}}',
    '{"ch": {"cap": null}}', '{"ch": true}',
])
def test_a_broken_override_file_never_breaks_a_polish(tmp_path, payload):
    paths = _Paths(tmp_path)
    (tmp_path / jobs._POLISH_CAP_OVERRIDES).write_text(payload)
    assert jobs._polish_sub_batch_max_blocks(
        "mistral/mistral-large-latest", paths=paths, chapter_id="ch"
    ) == jobs._POLISH_UNCACHED_MAX_BLOCKS


def test_an_unwritable_target_is_logged_not_raised(tmp_path):
    """The hint is advisory. Losing it must never cost a polish job."""
    (tmp_path / jobs._POLISH_CAP_OVERRIDES).mkdir()   # a directory in its place
    assert jobs.record_polish_cap_halving(_Paths(tmp_path), "ch", 90) is None


# ── the evidence log ────────────────────────────────────────────────────

def test_evidence_log_carries_per_block_scores_not_just_the_verdict(caplog):
    """The trap this exists for: halve the cap, have the drift return as a
    two-block tail, and the >=3 verdict reads zero while the drift is still
    there. The per-block lines are what makes the series re-scorable against a
    shorter run length afterwards.
    """
    realign = RealignResult(
        blocks=[],
        segments=((20, 90, 1),),
        remapped=71,
        dropped=(20, 93),
        flagged=((20, 1, 0.02, 0.88), (21, 1, 0.00, 0.91), (22, 1, 0.03, 0.85)),
    )
    with caplog.at_level(logging.WARNING, logger="app.translator"):
        _log_polish_drift_evidence(
            "p02_c04", 90, [{"id": i, "html": ""} for i in range(94)],
            [{"id": i, "html": ""} for i in range(90)], realign,
        )
    text = caplog.text
    assert "blocks_per_request=90" in text
    assert "verdict=renumbered" in text
    for block_id, offset, own, best in realign.flagged:
        assert f"block={block_id} offset={offset:+d}" in text
        assert f"own={own:.4f}" in text
        assert f"best={best:.4f}" in text
    assert "margin=0.8600" in text


def test_isolated_flags_are_logged_but_not_called_a_renumbering(caplog):
    realign = RealignResult(blocks=[], flagged=((7, 2, 0.10, 0.40),))
    with caplog.at_level(logging.WARNING, logger="app.translator"):
        _log_polish_drift_evidence("ch", 64, [], [], realign)
    assert "verdict=isolated-flags" in caplog.text


def test_nothing_is_logged_for_a_healthy_response(caplog):
    with caplog.at_level(logging.WARNING, logger="app.translator"):
        _log_polish_drift_evidence("ch", 64, [], [], RealignResult(blocks=[]))
    assert caplog.text == ""
