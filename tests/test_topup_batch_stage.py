"""The two top-ups split into prepare / absorb, and their batch stage.

The last stage of the extraction chain, and the one carrying the most measured
weight per token: a target form is the only glossary channel measured to change
translation output (93.5 % against 81.4 % for a bare list, 65 % of the errors
removed, §5c), and it goes unfilled at scale — 681 of 1 778 library terms carry
no form, and `claude-haiku-4-5` returned 110 terms and 0 forms on *Orchards of
the Moon* at every input size tried.

TWO RULES THAT MUST SURVIVE THE MOVE, both of them D-256's

A top-up may fill a blank; it may not answer a POLICY question. An answer
identical to the source ("keep it as it is") is a keep-vs-translate decision,
which D-249 established belongs to the user via `name_policy`. Shipped without
that narrowing the name top-up made the default configuration measurably worse
on a real book — mixed renderings 0.080 → 0.153 against a 0.011 noise floor.
Both halves decline those answers, and both are pinned here by behaviour.

And `drop_inert_name_renderings` runs at the end of this stage because it runs
at the end of `build_glossary_fast`, after the top-up can add entries of its
own. That makes this the extraction's final stage by construction.
"""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from app.glossary import (
    NAME_TOPUP_CUSTOM_ID,
    TERM_TOPUP_CUSTOM_ID,
    TOPUP_MAX_TOKENS,
    FastGlossary,
    NameRendering,
    TermEntry,
    absorb_name_form_topup,
    absorb_term_form_topup,
    prepare_name_form_topup,
    prepare_term_form_topup,
)
from app.storage import BookPaths

# Captured from the inline expressions in `top_up_name_renderings` and
# `top_up_term_forms` at commit b56750b, BEFORE the split.
_GOLDEN_NAME = {
    ("Swedish", None):
        "1daf3d5a8854b9878ad2a25d1a3230a7bc185ec65152fce781670714eefe1849",
    ("Swedish", "domesticate"):
        "e38cd1c1384ad0fea6728bc7fac9c288b13130c2b5650a0108d3148603788743",
    ("Swedish", "preserve"):
        "d56b00963066b12d82a929fbbc5cbedd706b6277c2124f6f6ad4071e4001b901",
    ("Russian", None):
        "5da4349a68748d5c4ab76eb67774bc5aed1a0434b285fe43281c22f322e02a8a",
}
_GOLDEN_TERM = {
    ("Swedish", None):
        "3b9db0c3b87616034e21377816191a6e7d68ee5f82be4aae45e767a6595354d0",
    ("Swedish", "domesticate"):
        "97be7edbc18b75a3483c2cce021fd2b08bbc8d380ad650df4d41178af3b8d210",
    ("Swedish", "preserve"):
        "07f12a9a38000e3a58e1aac5435ed6579876e729b735ef00b891253cf6b287f3",
    ("Russian", None):
        "456a6bf2873d58ec7a03748aa09efabda5332cf436550e07a5db512a901f5869",
}

_FAST = "claude-haiku-4-5-20251001"


def _names_glossary(n=12):
    """Names with no forms — enough of them to clear the top-up's floor."""
    return FastGlossary(names=[f"Entity{i}" for i in range(n)], terms=[])


def _terms_glossary(n=12):
    return FastGlossary(
        names=[],
        terms=[TermEntry(term=f"coinage{i}", description=f"sense {i}")
               for i in range(n)])


# ── Neither prompt moved ─────────────────────────────────────────────────────

@pytest.mark.parametrize("args,digest", list(_GOLDEN_NAME.items()))
def test_the_name_topup_prompt_is_byte_identical(args, digest):
    target, policy = args
    plan = prepare_name_form_topup(_names_glossary(), target,
                                   name_policy=policy)
    assert plan is not None
    assert hashlib.sha256(
        plan.system_prompt.encode("utf-8")).hexdigest() == digest


@pytest.mark.parametrize("args,digest", list(_GOLDEN_TERM.items()))
def test_the_term_topup_prompt_is_byte_identical(args, digest):
    target, policy = args
    plan = prepare_term_form_topup(_terms_glossary(), target,
                                   name_policy=policy)
    assert plan is not None
    assert hashlib.sha256(
        plan.system_prompt.encode("utf-8")).hexdigest() == digest


def test_the_term_description_rides_along_with_the_term():
    """`finish` in a woodworking book and `finish` in a novel are different
    questions, and the extraction already wrote down which one this is."""
    plan = prepare_term_form_topup(_terms_glossary(), "Swedish")
    assert "coinage0 — sense 0" in plan.user_content


# ── When there is nothing to ask ─────────────────────────────────────────────

def test_no_target_language_means_no_name_topup():
    """Without a rendering instruction nothing was asked for in the first
    place, so there is no unanswered question to follow up on."""
    assert prepare_name_form_topup(_names_glossary(), "") is None


def test_too_few_blanks_asks_nothing():
    assert prepare_name_form_topup(_names_glossary(1), "Swedish") is None
    assert prepare_term_form_topup(_terms_glossary(1), "Swedish") is None


def test_a_term_that_already_has_a_form_is_not_asked_about():
    glossary = _terms_glossary()
    glossary.terms[0].suggested_translation = "nyord"
    plan = prepare_term_form_topup(glossary, "Swedish")
    assert "coinage0" not in plan.user_content
    assert "coinage1" in plan.user_content


# ── D-256: a blank is not an invitation to answer a policy question ──────────

def _name_answer(*entries):
    from app.glossary import _NameRenderingTopUp
    return _NameRenderingTopUp.model_validate({"name_renderings": list(entries)})


def _term_answer(*entries):
    from app.glossary import _TermFormTopUp
    return _TermFormTopUp.model_validate({"terms": list(entries)})


def test_a_keep_as_is_name_answer_is_declined_on_a_latin_target():
    """MEASURED harmful (§9.14): shipped without this narrowing the default
    configuration got worse — mixed renderings 0.080 → 0.153 — because seven of
    nine turned entities carried a `keep_latin` this step had manufactured. A
    partially-obeyed instruction is worse than no instruction."""
    glossary = _names_glossary()
    plan = prepare_name_form_topup(glossary, "Swedish")
    added = absorb_name_form_topup(
        plan,
        _name_answer({"source": "Entity0", "target_rendering": "Entity0",
                      "keep_latin": True}),
        glossary, "Swedish")
    assert added == 0
    assert not glossary.name_renderings


def test_the_same_answer_is_kept_on_a_non_latin_target():
    """There "keep the Latin form" is a real instruction with real content — a
    brand left in Latin script inside Cyrillic — which is the case it was built
    for."""
    glossary = _names_glossary()
    plan = prepare_name_form_topup(glossary, "Russian")
    added = absorb_name_form_topup(
        plan,
        _name_answer({"source": "Entity0", "target_rendering": "Entity0",
                      "keep_latin": True}),
        glossary, "Russian")
    assert added == 1


def test_a_term_answer_repeating_the_source_is_declined():
    """A blank is what polish renders as "(preserve exactly)", so filling one in
    flips "keep the source form" into "translate it as X"."""
    glossary = _terms_glossary()
    plan = prepare_term_form_topup(glossary, "Swedish")
    filled = absorb_term_form_topup(
        plan, _term_answer({"term": "coinage0", "description": "sense 0",
                            "suggested_translation": "coinage0"}), glossary)
    assert filled == 0
    assert glossary.terms[0].suggested_translation is None


def test_only_entries_that_were_asked_about_are_accepted():
    glossary = _terms_glossary()
    plan = prepare_term_form_topup(glossary, "Swedish")
    filled = absorb_term_form_topup(
        plan, _term_answer({"term": "Nassim Tabet", "description": "d",
                            "suggested_translation": "x"}), glossary)
    assert filled == 0


def test_a_real_answer_lands_on_the_caller_s_own_entry():
    """`asked` holds the live TermEntry objects, not copies — that is how the
    answer reaches the glossary being written."""
    glossary = _terms_glossary()
    plan = prepare_term_form_topup(glossary, "Swedish")
    filled = absorb_term_form_topup(
        plan, _term_answer({"term": "coinage0", "description": "sense 0",
                            "suggested_translation": "myntord"}), glossary)
    assert filled == 1
    assert glossary.terms[0].suggested_translation == "myntord"


# ── The stage ────────────────────────────────────────────────────────────────

def _book(tmp_path, monkeypatch, glossary):
    root = tmp_path / "bookdir"
    root.mkdir(exist_ok=True)
    paths = BookPaths(epub_id="abc123def456", root=root)
    monkeypatch.setattr("app.storage.book_paths", lambda _eid: paths)
    monkeypatch.setattr("app.storage.existing_valid_glossary",
                        lambda _p: glossary)
    return paths


def _stored(names=12, terms=12, **extra):
    out = {
        "names": [f"Entity{i}" for i in range(names)],
        "terms": [{"term": f"coinage{i}", "description": f"sense {i}"}
                  for i in range(terms)],
        "name_renderings": [],
        "extracted_by": {"names": _FAST},
    }
    out.update(extra)
    return out


def test_the_stage_sends_both_halves_when_both_are_blank(tmp_path, monkeypatch):
    import app.glossary_batch as gb

    _book(tmp_path, monkeypatch, _stored())
    reqs = gb._build_topups_requests(
        "abc123def456", {"fast_model": _FAST, "target_language": "Swedish"})

    assert [r.custom_id for r in reqs] == [NAME_TOPUP_CUSTOM_ID,
                                           TERM_TOPUP_CUSTOM_ID]
    assert all(r.model == _FAST for r in reqs)
    assert all(r.max_tokens == TOPUP_MAX_TOKENS for r in reqs)
    assert hashlib.sha256(reqs[0].system_prompt.encode()).hexdigest() == \
        _GOLDEN_NAME[("Swedish", None)]
    assert hashlib.sha256(reqs[1].system_prompt.encode()).hexdigest() == \
        _GOLDEN_TERM[("Swedish", None)]


def test_a_deselected_field_gets_no_request(tmp_path, monkeypatch):
    """A top-up for a field the user declined would answer a question they did
    not pay to ask — the same gate `build_glossary_fast` applies."""
    import app.glossary_batch as gb

    _book(tmp_path, monkeypatch, _stored())
    reqs = gb._build_topups_requests(
        "abc123def456", {"fast_model": _FAST, "target_language": "Swedish",
                         "collect_fields": ["terms"]})
    assert [r.custom_id for r in reqs] == [TERM_TOPUP_CUSTOM_ID]


def test_a_glossary_with_nothing_blank_refuses_to_send(tmp_path, monkeypatch):
    import app.glossary_batch as gb

    filled = _stored(names=0)
    for t in filled["terms"]:
        t["suggested_translation"] = "form"
    _book(tmp_path, monkeypatch, filled)
    with pytest.raises(gb.GlossaryBatchUnavailable):
        gb._build_topups_requests(
            "abc123def456", {"fast_model": _FAST,
                             "target_language": "Swedish"})


class _Fetched:
    def __init__(self, payloads=None):
        self.payload_by_custom_id = payloads if payloads is not None else {}
        self.failed_custom_ids = []
        self.truncated_custom_ids = []
        self.refused_custom_ids = []
        self.usage_records = []

    @property
    def ok_count(self):
        return len(self.payload_by_custom_id)


def _apply(tmp_path, monkeypatch, fetched, *, stored=None, meta=None):
    import app.glossary_batch as gb

    paths = _book(tmp_path, monkeypatch,
                  stored if stored is not None else _stored())
    row = {"fast_model": _FAST, "model": _FAST, "target_language": "Swedish"}
    row.update(meta or {})

    async def go():
        return await gb._apply_topups(None, "abc123def456", row, fetched)

    wrote = asyncio.run(go())
    on_disk = (json.loads(paths.glossary.read_text(encoding="utf-8"))
               if paths.glossary.exists() else None)
    return wrote, on_disk


def test_a_collected_top_up_fills_both_halves(tmp_path, monkeypatch):
    wrote, glossary = _apply(tmp_path, monkeypatch, _Fetched({
        NAME_TOPUP_CUSTOM_ID: {"name_renderings": [
            {"source": "Entity0", "target_rendering": "Enhet0"}]},
        TERM_TOPUP_CUSTOM_ID: {"terms": [
            {"term": "coinage0", "description": "sense 0", "suggested_translation": "myntord"}]},
    }))

    assert wrote
    assert glossary["name_renderings"][0]["target_rendering"] == "Enhet0"
    assert glossary["terms"][0]["suggested_translation"] == "myntord"


def test_one_half_failing_does_not_cost_the_other(tmp_path, monkeypatch):
    """They are separate requests inside one batch, and the provider fails them
    individually — so absorbing them independently is what matches reality."""
    _wrote, glossary = _apply(tmp_path, monkeypatch, _Fetched({
        TERM_TOPUP_CUSTOM_ID: {"terms": [
            {"term": "coinage0", "description": "sense 0", "suggested_translation": "myntord"}]},
    }))
    assert glossary["terms"][0]["suggested_translation"] == "myntord"


def test_the_inert_renderings_are_dropped_even_when_nothing_came_back(
        tmp_path, monkeypatch):
    """`drop_inert_name_renderings` closes the extraction; it is not part of the
    top-up. A stage whose requests all failed still has the earlier stages'
    renderings to clean — and on a Latin target nearly all of them are inert
    (117 of 118 on the run that prompted it), each one an instruction to render
    a name as itself that the translator obeys about two times in three."""
    stored = _stored()
    stored["name_renderings"] = [
        {"source": "Entity0", "target_rendering": "Entity0"},
        {"source": "Entity1", "target_rendering": "Enhet1"},
    ]
    wrote, glossary = _apply(tmp_path, monkeypatch, _Fetched(), stored=stored)
    assert wrote
    assert [r["source"] for r in glossary["name_renderings"]] == ["Entity1"]


def test_everything_outside_terms_and_forms_survives(tmp_path, monkeypatch):
    stored = _stored(formality="formal", name_policy="preserve")
    _wrote, glossary = _apply(tmp_path, monkeypatch, _Fetched({
        TERM_TOPUP_CUSTOM_ID: {"terms": [
            {"term": "coinage0", "description": "sense 0", "suggested_translation": "myntord"}]},
    }), stored=stored)
    assert glossary["formality"] == "formal"
    assert glossary["name_policy"] == "preserve"
    assert len(glossary["names"]) == 12


def test_a_stage_that_changed_nothing_does_not_rewrite_the_file(tmp_path,
                                                                monkeypatch):
    stored = _stored()
    stored["name_renderings"] = []
    wrote, glossary = _apply(tmp_path, monkeypatch, _Fetched(), stored=stored)
    assert wrote is False
    assert glossary is None


def test_topups_has_both_a_builder_and_an_applier():
    import app.glossary_batch as gb

    assert "topups" in gb._STAGE_BUILDERS
    assert "topups" in gb._STAGE_APPLIERS
    assert "topups" in gb._STAGE_LABELS
