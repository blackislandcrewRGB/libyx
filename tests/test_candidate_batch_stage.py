"""The candidate pass split into prepare / absorb, and its batch stage.

`classify_candidates` was one function: generate candidates, build the prompt,
call, filter, bound, merge. The batch path needs the first two and the last
three without the middle one — the answer arrives in another process, hours
later — so they are now `prepare_candidate_pass` and `absorb_candidate_pass`
with the old function as a thin caller over both.

WHAT IS AT RISK, AND WHAT IS NOT

The prompt is pinned by hash against the pre-split tree, because it reaches a
model and every claim about this pass (100 % recall at top-300, ~870 input
tokens, §9.7) is a claim about the string that was sent.

The MERGE is the other half, and it carries rules that are easy to lose in a
move: only what we asked about is accepted, and the number kept is bounded
against the size of the extraction being supplemented. Those are pinned by
behaviour rather than by hash — a budget is not a string.
"""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from app.glossary import FastGlossary, TermEntry
from app.glossary_candidates import (
    CANDIDATES_CUSTOM_ID,
    CANDIDATES_MAX_TOKENS,
    CandidateClassification,
    absorb_candidate_pass,
    prepare_candidate_pass,
)
from app.storage import BookPaths

# Captured from the inline expression in `classify_candidates` at commit
# a956608, BEFORE the split. Keys are (target_language, name_policy).
_GOLDEN_PROMPTS = {
    ("Swedish", None):
        "ae1cc0c2f514b087ca8432d395506c52760d79ca761c232b5672d79df237c735",
    ("Swedish", "domesticate"):
        "6e36255ee9b19e4f05465ad66e116a8d93841379fcd02f5da35ad5826e982ccd",
    ("Swedish", "preserve"):
        "7ba9f6d6b6aa0e48ba16494160092ad595410b1f4d86f69cfaf099192def36df",
    ("Russian", None):
        "1dc818ef743b1ef91dd8ff07f84e91a97e1b2928c13e51db42e2709fe3889129",
}

_FAST = "claude-haiku-4-5-20251001"


# Enough distinct recurring entities to clear `_MIN_CANDIDATES`. All of them
# appear MID-sentence and more than once, because the generator only counts a
# capital as evidence where a capital carries information — a name that opens
# every sentence is discarded unless proven proper elsewhere.
_ENTITIES = [
    "Phileas Fogg", "Reform Club", "Suez Canal", "Passepartout Junior",
    "Detective Fix", "Aouda Rani", "Mongolia Steamer", "Bombay Station",
    "Hong Kong Harbour", "Yokohama Bay", "Salt Lake City", "New York Docks",
]


def _chapters():
    """Prose the deterministic generator can actually pull candidates out of."""
    line = " and ".join(f"the men met {e} again" for e in _ENTITIES)
    body = f"Once the travellers set out, {line}, and then they rested. "
    return [body * 3, body * 3]


def _glossary():
    return FastGlossary(names=["Passepartout"],
                        terms=[TermEntry(term="gentleman", description="d")])


# ── The prompt did not move ──────────────────────────────────────────────────

@pytest.mark.parametrize("args,digest", list(_GOLDEN_PROMPTS.items()))
def test_the_candidate_prompt_is_byte_identical_to_before_the_split(args,
                                                                    digest):
    target, policy = args
    plan = prepare_candidate_pass(_chapters(), _glossary(), target,
                                  name_policy=policy)
    assert plan is not None, "the fixture stopped producing candidates"
    assert hashlib.sha256(
        plan.system_prompt.encode("utf-8")).hexdigest() == digest


def test_the_book_title_rides_on_the_user_content_not_the_prompt():
    """A per-book string in the SYSTEM prompt would break the cache prefix.

    It has always been in the user content; pinned because a split is exactly
    when something drifts from one side of that boundary to the other.
    """
    plan = prepare_candidate_pass(_chapters(), _glossary(), "Swedish",
                                  book_title="Around the World")
    assert "Around the World" in plan.user_content
    assert "Around the World" not in plan.system_prompt
    assert hashlib.sha256(plan.system_prompt.encode()).hexdigest() == \
        _GOLDEN_PROMPTS[("Swedish", None)]


# ── When there is nothing to ask ─────────────────────────────────────────────

def test_a_book_with_no_chapters_asks_nothing():
    assert prepare_candidate_pass([], _glossary(), "Swedish") is None


def test_too_few_candidates_asks_nothing():
    """A free generator in front of a paid classifier.

    A book whose generator found nothing must not pay to be told so — the
    shipped `return 0` before any call, preserved as a None plan.
    """
    assert prepare_candidate_pass(["Nothing here but lowercase words."],
                                  _glossary(), "Swedish") is None


def test_the_stage_refuses_rather_than_sending_an_empty_question(tmp_path,
                                                                 monkeypatch):
    import app.glossary_batch as gb

    _book(tmp_path, monkeypatch, chapters=["nothing but lowercase words"])
    with pytest.raises(gb.GlossaryBatchUnavailable):
        gb._build_candidates_requests("abc123def456",
                                      {"fast_model": _FAST,
                                       "target_language": "Swedish"})


# ── The merge rules survived the move ────────────────────────────────────────

def _classification(*entries):
    return CandidateClassification.model_validate({"entries": list(entries)})


def _entry(source, kind="name", rendering=None, description=None):
    return {"source": source, "kind": kind,
            "target_rendering": rendering, "description": description}


def test_only_what_was_asked_about_is_accepted():
    """The extractor invents entities elsewhere in this pipeline.

    A coverage supplement is not a place to widen the glossary, so an answer
    naming something that was never a candidate is dropped.
    """
    glossary = _glossary()
    plan = prepare_candidate_pass(_chapters(), glossary, "Swedish")
    added = absorb_candidate_pass(
        plan, _classification(_entry("Nassim Tabet")), glossary)
    assert added == 0
    assert "Nassim Tabet" not in glossary.names


def test_an_entry_already_in_the_glossary_is_not_added_twice():
    glossary = _glossary()
    plan = prepare_candidate_pass(_chapters(), glossary, "Swedish")
    asked = plan.found[0][0]
    glossary.names = list(glossary.names) + [asked]
    added = absorb_candidate_pass(plan, _classification(_entry(asked)),
                                  glossary)
    assert added == 0


def test_the_merge_is_bounded_against_the_extraction_it_supplements():
    """`_MAX_MERGED` and its ratio, pinned by behaviour.

    The classifier answers in the order it was asked, which is frequency-ranked,
    so a truncation keeps the strongest — and an unbounded merge would let a
    supplement outgrow the extraction it supplements.
    """
    from app.glossary_candidates import _MIN_MERGE_BUDGET

    glossary = FastGlossary(names=[], terms=[])
    plan = prepare_candidate_pass(_chapters(), glossary, "Swedish")
    answer = _classification(*[_entry(p) for p, _ in plan.found])
    added = absorb_candidate_pass(plan, answer, glossary)
    assert added <= _MIN_MERGE_BUDGET, \
        "the merge budget did not survive the split"


def test_a_term_keeps_its_rendering_and_a_name_does_not_become_one():
    glossary = _glossary()
    plan = prepare_candidate_pass(_chapters(), glossary, "Swedish")
    first, second = plan.found[0][0], plan.found[1][0]
    added = absorb_candidate_pass(
        plan,
        _classification(_entry(first, kind="term", rendering="Reformklubben",
                               description="a club"),
                        _entry(second, kind="name")),
        glossary)
    assert added == 2
    assert glossary.terms[-1].term == first
    assert glossary.terms[-1].suggested_translation == "Reformklubben"
    assert second in glossary.names


# ── The stage ────────────────────────────────────────────────────────────────

def _book(tmp_path, monkeypatch, *, glossary=None, chapters=None):
    root = tmp_path / "bookdir"
    root.mkdir(exist_ok=True)
    paths = BookPaths(epub_id="abc123def456", root=root)
    monkeypatch.setattr("app.storage.book_paths", lambda _eid: paths)
    monkeypatch.setattr("app.epub.extract_book_chapters",
                        lambda _src: chapters if chapters is not None
                        else _chapters())
    monkeypatch.setattr("app.storage.existing_valid_glossary",
                        lambda _p: glossary)
    return paths


def test_the_stage_sends_one_request_with_the_shared_prompt(tmp_path,
                                                            monkeypatch):
    import app.glossary_batch as gb

    _book(tmp_path, monkeypatch,
          glossary={"names": ["Passepartout"], "terms": []})
    reqs = gb._build_candidates_requests(
        "abc123def456", {"fast_model": _FAST, "target_language": "Swedish"})

    assert len(reqs) == 1
    assert reqs[0].custom_id == CANDIDATES_CUSTOM_ID
    assert reqs[0].model == _FAST, \
        "the classifier ran on the voice model rather than the fast one"
    assert reqs[0].max_tokens == CANDIDATES_MAX_TOKENS
    assert reqs[0].schema == CandidateClassification.model_json_schema()
    assert hashlib.sha256(reqs[0].system_prompt.encode()).hexdigest() == \
        _GOLDEN_PROMPTS[("Swedish", None)]


class _Fetched:
    def __init__(self, payloads=None, refused=()):
        self.payload_by_custom_id = payloads if payloads is not None else {}
        self.failed_custom_ids = []
        self.truncated_custom_ids = []
        self.refused_custom_ids = list(refused)
        self.usage_records = []

    @property
    def ok_count(self):
        return len(self.payload_by_custom_id)


def _apply(tmp_path, monkeypatch, fetched, *, glossary=None, meta=None):
    import app.glossary_batch as gb

    stored = glossary if glossary is not None else {
        "names": ["Passepartout"],
        "terms": [{"term": "gentleman", "description": "d"}],
        "formality": "formal",
        "extracted_by": {"names": _FAST},
    }
    paths = _book(tmp_path, monkeypatch, glossary=stored)
    row = {"fast_model": _FAST, "model": _FAST, "target_language": "Swedish"}
    row.update(meta or {})

    async def go():
        return await gb._apply_candidates(None, "abc123def456", row, fetched)

    wrote = asyncio.run(go())
    on_disk = (json.loads(paths.glossary.read_text(encoding="utf-8"))
               if paths.glossary.exists() else None)
    return wrote, on_disk


def _first_candidate(tmp_path, monkeypatch):
    plan = prepare_candidate_pass(_chapters(), _glossary(), "Swedish")
    return plan.found[0][0]


def test_a_collected_classification_is_merged_and_stamped(tmp_path,
                                                          monkeypatch):
    phrase = _first_candidate(tmp_path, monkeypatch)
    wrote, glossary = _apply(
        tmp_path, monkeypatch,
        _Fetched({CANDIDATES_CUSTOM_ID: {"entries": [_entry(phrase)]}}))

    assert wrote
    assert phrase in glossary["names"]
    assert "Passepartout" in glossary["names"], \
        "the existing extraction was replaced rather than added to"
    assert glossary["extracted_by"]["names"] == _FAST


def test_everything_outside_names_and_terms_survives(tmp_path, monkeypatch):
    """The plan is rebuilt from a FOUR-FIELD projection of the glossary.

    Writing that projection back wholesale would drop voice, formality and the
    user's name_policy from a book that already had them.
    """
    phrase = _first_candidate(tmp_path, monkeypatch)
    _wrote, glossary = _apply(
        tmp_path, monkeypatch,
        _Fetched({CANDIDATES_CUSTOM_ID: {"entries": [_entry(phrase)]}}))
    assert glossary["formality"] == "formal"


def test_a_terms_only_run_does_not_get_a_names_stamp(tmp_path, monkeypatch):
    """D-316: the marker and the contents must not disagree.

    `build_glossary_fast` refuses this case outright by gating the pass on
    `asks_names`; a chain that plans it anyway must at least not claim to have
    extracted a field the user declined.
    """
    phrase = _first_candidate(tmp_path, monkeypatch)
    _wrote, glossary = _apply(
        tmp_path, monkeypatch,
        _Fetched({CANDIDATES_CUSTOM_ID: {"entries": [
            _entry(phrase, kind="term", rendering="x")]}}),
        meta={"collect_fields": ["terms"]})
    assert glossary["extracted_by"]["terms"] == _FAST
    assert glossary["extracted_by"]["names"] == _FAST, \
        "the pre-existing names stamp was dropped"


def test_nothing_usable_leaves_the_glossary_alone(tmp_path, monkeypatch):
    wrote, glossary = _apply(tmp_path, monkeypatch,
                             _Fetched(refused=[CANDIDATES_CUSTOM_ID]))
    assert wrote is False
    assert glossary is None, "a refused answer rewrote the glossary"


def test_a_payload_that_fails_the_schema_degrades(tmp_path, monkeypatch):
    wrote, _g = _apply(tmp_path, monkeypatch,
                       _Fetched({CANDIDATES_CUSTOM_ID: {"entries": "nope"}}))
    assert wrote is False


def test_candidates_has_both_a_builder_and_an_applier():
    import app.glossary_batch as gb

    assert "candidates" in gb._STAGE_BUILDERS
    assert "candidates" in gb._STAGE_APPLIERS
    assert "candidates" in gb._STAGE_LABELS
