"""The line-break hyphens a book cannot decide.

What these are about: `pdf_extract._join_hyphenated` asks a book four questions
about a word broken over a line end, and about 69 times per book all four come
back empty and it guesses. Measured against the publishers' own EPUBs of the
same titles the guess is right 64.7% of the time; a model asked the same
question answers 97.0% (docs/HYPHEN_REPAIR_INVESTIGATION.md).

Nothing here touches the network. The one thing that would — `repair` — is
tested for what it does when it CANNOT reach a model, because that is the
contract: every failure keeps the rule's answer, so an import is never worse
for having tried.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.hyphen_repair import (  # noqa: E402
    ELIGIBLE_MODELS,
    MIN_MEASURED_ACCURACY,
    RULE_ACCURACY,
    SELECTABLE_MODELS,
    Candidate,
    apply,
    choose_model,
    parse,
    repair,
)


@dataclass(frozen=True)
class FakeBlock:
    text: str


@dataclass(frozen=True)
class FakeBook:
    blocks: list
    hyphen_candidates: list


def candidate(prefix: str, suffix: str, rule: str = "join") -> Candidate:
    return Candidate(prefix=prefix, suffix=suffix, before="a sentence ending in",
                     after="and carrying on", rule=rule)


# ── Which model answers ─────────────────────────────────────────────────────

def test_no_key_means_no_model():
    """A normal outcome, not an error: the user keeps the rule they have."""
    assert choose_model({}) is None
    assert choose_model({"GEMINI_API_KEY": "   "}) is None


def test_a_key_picks_the_measured_model():
    assert choose_model({"GEMINI_API_KEY": "k"}) == "gemini/gemini-3.1-flash-lite"


def test_the_translation_model_is_not_inherited():
    """The model is picked from a measured allowlist, never inherited.

    Two of the cheap models tried INVERT the task — gpt-5.4-nano scored 34.1%
    and mistral-small 53.7% against an always-join baseline of 54.4%, i.e.
    worse than not asking. Whatever was chosen for translating has no bearing.
    """
    assert choose_model({"OPENAI_API_KEY": "k", "MISTRAL_API_KEY": "k",
                         "ANTHROPIC_API_KEY": "k", "DEEPSEEK_API_KEY": "k"}) is None


def test_a_users_pick_wins_over_the_automatic_choice():
    env = {"GEMINI_API_KEY": "k", "DEEPSEEK_API_KEY": "k"}
    assert choose_model(env) == "gemini/gemini-3.1-flash-lite"
    assert choose_model(env, preferred="deepseek/deepseek-v4-flash") \
        == "deepseek/deepseek-v4-flash"


def test_a_pick_below_the_automatic_floor_is_still_honoured():
    """MIN_MEASURED_ACCURACY governs what Libyx does when nobody said.

    Claude Haiku scored 68.7% — under the 0.90 bar for the automatic choice, and
    well over the 64.7% the rule scores. A user with only an Anthropic key is
    better off asking it than not, and saying so is their call to make.
    """
    assert choose_model({"ANTHROPIC_API_KEY": "k"}) is None
    assert choose_model({"ANTHROPIC_API_KEY": "k"},
                        preferred="claude-haiku-4-5-20251001") \
        == "claude-haiku-4-5-20251001"


def test_a_pick_without_its_key_falls_back_rather_than_failing():
    """A stale setting must not cost the import its repair, or the import."""
    assert choose_model({"GEMINI_API_KEY": "k"},
                        preferred="deepseek/deepseek-v4-flash") \
        == "gemini/gemini-3.1-flash-lite"
    assert choose_model({}, preferred="deepseek/deepseek-v4-flash") is None


def test_a_pick_that_is_not_on_the_list_is_never_sent():
    """Including one that measured WORSE than the rule, key or no key."""
    for pick in ("gpt-5.4-nano", "mistral/mistral-small-latest", "not-a-model"):
        assert choose_model({"OPENAI_API_KEY": "k", "MISTRAL_API_KEY": "k"},
                            preferred=pick) is None


def test_every_selectable_model_beats_the_rule():
    """The floor for something a user may CHOOSE is the rule's own score.

    A model that answers worse than the rule is worse than not asking, so
    offering it would be offering a trap.
    """
    assert SELECTABLE_MODELS
    for variable, model, accuracy in SELECTABLE_MODELS:
        assert accuracy > RULE_ACCURACY, model
        assert variable.endswith("_API_KEY"), variable
    assert set(ELIGIBLE_MODELS) <= set(SELECTABLE_MODELS)
    # Best first: the UI shows this order and stars the head of it.
    scores = [a for _, _, a in SELECTABLE_MODELS]
    assert scores == sorted(scores, reverse=True)


# ── The list is mirrored by hand in two more places ─────────────────────────
#
# Same hazard as the target-language registry (tests/test_target_language_registry.py):
# a mirror that drifts fails quietly. Here a missing <option> is a model the user
# cannot pick, and a missing label is an option that renders as a raw key.

_ROOT = Path(__file__).resolve().parents[1]


def _dialog_option_values() -> list[str]:
    html = (_ROOT / "index.html").read_text(encoding="utf-8")
    start = html.index('<select id="pdf-hyphen-model"')
    return re.findall(r'<option value="([^"]+)"',
                      html[start:html.index("</select>", start)])


def test_the_drop_dialog_offers_exactly_the_selectable_models():
    assert _dialog_option_values() == [m for _, m, _ in SELECTABLE_MODELS]


def test_the_frontend_has_a_label_for_every_selectable_model():
    main = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    start = main.index("const PDF_HYPHEN_MODEL_LABELS")
    body = main[start:main.index("];", start)]
    rows = re.findall(r'\["([^"]+)",\s*"([^"]+)",\s*"([^"]+)"\]', body)
    assert [model for model, _, _ in rows] == [m for _, m, _ in SELECTABLE_MODELS]
    keys = json.loads((_ROOT / "src" / "i18n" / "locales" / "en.json")
                      .read_text(encoding="utf-8"))
    for _model, label, _provider in rows:
        assert label in keys, label


def test_every_listed_model_clears_the_floor():
    """The list is a measurement, so a row without one cannot be added."""
    assert ELIGIBLE_MODELS
    for variable, model, accuracy in ELIGIBLE_MODELS:
        assert accuracy >= MIN_MEASURED_ACCURACY, model
        assert variable.endswith("_API_KEY"), variable


# ── Reading the answer ──────────────────────────────────────────────────────

def test_verdicts_are_keyed_on_the_number_the_model_wrote():
    """An item it silently skips leaves a hole rather than shifting the rest.

    Answers read positionally would turn one omission into every later answer
    being wrong — the failure that is hardest to see, because the output still
    looks like a complete list.
    """
    assert parse("1 join\n3 keep\n4 join", 4) == ["join", None, "keep", "join"]


def test_anything_that_is_not_a_verdict_is_ignored():
    reply = "Here you go:\n1. join\n2. keep\nHope that helps!"
    assert parse(reply, 2) == ["join", "keep"]
    assert parse("1 maybe\n2 possibly", 2) == [None, None]


# ── Rewriting the text ──────────────────────────────────────────────────────

def test_only_a_disagreement_rewrites_anything():
    """Where the model and the rule agree there is nothing to do."""
    blocks = [FakeBlock("in the meantime we waited")]
    cands = [candidate("mean", "time", rule="join")]
    out, changed = apply(blocks, cands, {"mean-time": "join"})
    assert changed == 0
    assert out[0] is blocks[0]


def test_a_disagreement_rewrites_every_occurrence():
    """The same broken word must be spelled the same way wherever it fell."""
    blocks = [FakeBlock("the meantime and the meantime again"),
              FakeBlock("nothing to see")]
    cands = [candidate("mean", "time", rule="join")]
    out, changed = apply(blocks, cands, {"mean-time": "keep"})
    assert changed == 2
    assert out[0].text == "the mean-time and the mean-time again"
    assert out[1] is blocks[1]


def test_a_break_inside_a_longer_chain_is_still_rewritten():
    """"Rhine-" | "land-Palatinate": the candidate is the first two elements.

    Refusing to match before a hyphen left this one alone while the model had
    answered it correctly — the only way the repair can silently do nothing.
    """
    blocks = [FakeBlock("Mainz, in Rhine-land-Palatinate, serves as")]
    cands = [candidate("Rhine", "land", rule="keep")]
    out, changed = apply(blocks, cands, {"Rhine-land": "join"})
    assert changed == 1
    assert "Rhineland-Palatinate" in out[0].text


def test_a_longer_word_that_merely_contains_it_is_left_alone():
    blocks = [FakeBlock("the meantimes and meantimely nonsense")]
    cands = [candidate("mean", "time", rule="join")]
    out, changed = apply(blocks, cands, {"mean-time": "keep"})
    assert changed == 0


def test_an_answer_that_never_came_leaves_the_rule_alone():
    blocks = [FakeBlock("in the meantime we waited")]
    cands = [candidate("mean", "time", rule="join")]
    out, changed = apply(blocks, cands, {})
    assert changed == 0
    assert out[0].text == "in the meantime we waited"


# ── The contract: every failure keeps the rule ──────────────────────────────

def test_without_a_key_the_rule_stands(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    book = FakeBook(blocks=[FakeBlock("in the meantime")],
                    hyphen_candidates=[candidate("mean", "time")])
    blocks, changed = repair(book)
    assert changed == 0
    assert blocks[0].text == "in the meantime"


def test_a_refused_request_keeps_the_rule(monkeypatch):
    """An import must never fail because a model would not answer."""
    import app.hyphen_repair as module

    monkeypatch.setenv("GEMINI_API_KEY", "k")

    async def explode(model, candidates):
        raise RuntimeError("429 rate limited")

    monkeypatch.setattr(module, "decide", explode)
    book = FakeBook(blocks=[FakeBlock("in the meantime")],
                    hyphen_candidates=[candidate("mean", "time")])
    blocks, changed = repair(book)
    assert changed == 0
    assert blocks[0].text == "in the meantime"


def test_a_book_with_nothing_undecidable_asks_nothing(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    book = FakeBook(blocks=[FakeBlock("nothing broken here")],
                    hyphen_candidates=[])
    assert repair(book) == ([FakeBlock("nothing broken here")], 0)
