"""The three per-paragraph model actions in the compare view.

These are the only surface in that dialog that spends money, so the tests care
about two things above correctness of the happy path: that a paid attempt is
REPORTED even when it produced nothing usable, and that a bad answer degrades
to an error the user can read instead of into markup that reaches the book.

Nothing here calls a provider — `_acompletion_with_backoff` and the rescue
translator are patched. Mocks RECORD rather than raise, so a stale patch shows
up as an empty recording instead of as a green test that verified nothing.
"""
from __future__ import annotations

import pytest

import app.paragraph_actions as PA


class _Msg:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Msg(content)


class _Usage:
    prompt_tokens = 120
    completion_tokens = 40
    total_tokens = 160


class _Response:
    """Shaped like what litellm hands back, including a usage block."""
    def __init__(self, content):
        self.choices = [_Choice(content)]
        self.usage = _Usage()


def _patch_call(monkeypatch, content, *, record=None):
    """Stand in for the NETWORK, not for the accounting.

    The real `_acompletion_with_backoff` reports every response into the bound
    aggregator on its way out (`record_usage`, from `_log_response_diagnostics`).
    A mock that skipped that would make the cost assertions below pass on a
    module that had never metered anything.
    """
    async def fake(_caller, **kwargs):
        from app.usage_aggregator import record_usage
        if record is not None:
            record.append(kwargs)
        response = _Response(content)
        record_usage(response)
        return response
    monkeypatch.setattr("app.translator._acompletion_with_backoff", fake)


ARGS = dict(
    source_html="She went home.", current_html="Hon gick hem.",
    target_language="Swedish", source_language="English",
    model="claude-sonnet-5", glossary=None,
)


# ─── dispatch guards ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_unknown_action_is_refused():
    res = await PA.run_action(**{**ARGS, "action": "delete_everything"})
    assert not res.suggestions
    assert "Unknown action" in res.error


@pytest.mark.asyncio
async def test_a_paragraph_with_no_original_is_refused():
    res = await PA.run_action(**{**ARGS, "action": "retranslate", "source_html": "  "})
    assert "no original text" in res.error


@pytest.mark.asyncio
async def test_something_far_larger_than_a_paragraph_is_refused():
    """p99 in the reference library is 1459 characters; this is not a block."""
    res = await PA.run_action(**{**ARGS, "action": "explain",
                                 "source_html": "x" * 9000})
    assert "too long" in res.error


# ─── retranslate ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_retranslate_works_from_the_ORIGINAL_not_the_translation(monkeypatch):
    """Re-writing the existing translation would be a paraphrase of a paraphrase
    and would inherit every misreading of the first pass."""
    seen = []

    async def fake_single(html, target, model, glossary, **kw):
        seen.append((html, target, model))
        return "Hon begav sig hem."

    monkeypatch.setattr("app.translator._translate_single_block", fake_single)
    res = await PA.run_action(**{**ARGS, "action": "retranslate"})

    assert res.suggestions == ["Hon begav sig hem."]
    assert seen and seen[0][0] == "She went home."      # the source, not "Hon gick hem."
    assert seen[0][1] == "Swedish"


@pytest.mark.asyncio
async def test_a_failed_retranslate_still_reports_its_cost(monkeypatch):
    """A content-filtered or truncated attempt was paid for. A receipt that only
    appears on success under-reports exactly the runs users mind most."""
    async def fake_single(html, target, model, glossary, **kw):
        from app.usage_aggregator import record_usage
        record_usage(_Response("ignored"))       # the call happened, and billed
        return None

    monkeypatch.setattr("app.translator._translate_single_block", fake_single)
    res = await PA.run_action(**{**ARGS, "action": "retranslate"})

    assert not res.suggestions
    assert res.error
    assert res.usage_by_model, "a paid attempt reported no usage at all"


# ─── alternatives ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_alternatives_returns_the_list(monkeypatch):
    _patch_call(monkeypatch,
                '{"alternatives": ["Hon gick hem.", "Hon begav sig hem.", "Hem gick hon."]}')
    res = await PA.run_action(**{**ARGS, "action": "alternatives"})
    assert len(res.suggestions) == 3
    assert "Hem gick hon." in res.suggestions


@pytest.mark.asyncio
async def test_alternatives_survives_a_fenced_answer(monkeypatch):
    _patch_call(monkeypatch, '```json\n{"alternatives": ["A", "B"]}\n```')
    res = await PA.run_action(**{**ARGS, "action": "alternatives"})
    assert res.suggestions == ["A", "B"]


@pytest.mark.asyncio
async def test_an_unreadable_answer_becomes_an_error_not_a_suggestion(monkeypatch):
    """The failure that must never reach a paragraph: prose where JSON was asked
    for, accepted as if it were a rendering."""
    _patch_call(monkeypatch, "Sure! Here are some ideas for you.")
    res = await PA.run_action(**{**ARGS, "action": "alternatives"})
    assert res.suggestions == []
    assert res.error


@pytest.mark.asyncio
async def test_the_book_is_told_about_its_own_glossary(monkeypatch):
    """A paragraph re-done alone has none of the chapter's context; the glossary
    is the only thing keeping it on the same name for the same character."""
    calls = []
    _patch_call(monkeypatch, '{"alternatives": ["x"]}', record=calls)
    # The on-disk shape: `names` is a list of STRINGS, which is what
    # `_format_glossary` joins. Checked against a real glossary.json.
    await PA.run_action(**{**ARGS, "action": "alternatives",
                           "glossary": {"names": ["Rand al'Thor"], "terms": []}})
    system = calls[0]["messages"][0]["content"]
    assert "Rand al'Thor" in system


# ─── explain ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_explain_returns_prose_and_never_a_suggestion(monkeypatch):
    """It is the one action whose answer cannot be accepted into the book, and
    it must not arrive looking like one."""
    _patch_call(monkeypatch, "Originalet är torrare i tonen än översättningen.")
    res = await PA.run_action(**{**ARGS, "action": "explain"})
    assert res.explanation.startswith("Originalet")
    assert res.suggestions == []


@pytest.mark.asyncio
async def test_explain_answers_in_the_target_language(monkeypatch):
    calls = []
    _patch_call(monkeypatch, "text", record=calls)
    await PA.run_action(**{**ARGS, "action": "explain"})
    assert "Swedish" in calls[0]["messages"][0]["content"]


@pytest.mark.asyncio
async def test_an_empty_answer_is_an_error(monkeypatch):
    _patch_call(monkeypatch, "   ")
    res = await PA.run_action(**{**ARGS, "action": "explain"})
    assert res.error


# ─── the term sweep: one call instead of one per paragraph ──────────────────

SAMPLES = [
    {"source": "He entered the dome.", "translation": "Han gick in i domen."},
    {"source": "Two domes stood there.", "translation": "Två domer stod där."},
]

MAP_ARGS = dict(
    source_term="dome", target_term="kupol", samples=SAMPLES,
    target_language="Swedish", source_language="English",
    model="claude-sonnet-5", glossary=None,
)


@pytest.mark.asyncio
async def test_the_form_map_pairs_each_inflection(monkeypatch):
    _patch_call(monkeypatch,
                '{"forms": [{"from": "domen", "to": "kupolen"}, '
                '{"from": "domer", "to": "kupoler"}], "safe_in_place": true}')
    res = await PA.term_form_map(**MAP_ARGS)
    assert res.forms == {"domen": "kupolen", "domer": "kupoler"}
    assert res.safe_in_place is True


@pytest.mark.asyncio
async def test_an_unsafe_swap_is_reported_as_unsafe(monkeypatch):
    """THE guard. Swapping a neuter noun for a common-gender one changes the
    article and every adjective agreeing with it — `det stora valvet` must become
    `den stora kupolen`, which no word-level substitution can do. A false here is
    a hard stop, not a warning."""
    _patch_call(monkeypatch,
                '{"forms": [{"from": "domen", "to": "kupolen"}], '
                '"safe_in_place": false, "note": "gender changes"}')
    res = await PA.term_form_map(**MAP_ARGS)
    assert res.safe_in_place is False
    assert res.forms  # the map still comes back; the CALLER must not use it


@pytest.mark.asyncio
async def test_a_missing_safe_flag_is_treated_as_safe_only_when_stated(monkeypatch):
    """Absent means the model did not object. It is the explicit false that
    stops the cheap path, so absence must not silently become false and turn
    every sweep into the expensive one."""
    _patch_call(monkeypatch, '{"forms": [{"from": "domen", "to": "kupolen"}]}')
    res = await PA.term_form_map(**MAP_ARGS)
    assert res.safe_in_place is True


@pytest.mark.asyncio
async def test_a_form_that_maps_to_itself_is_dropped(monkeypatch):
    """Replacing a word with itself is not a change, and it would put a paragraph
    into the review list with nothing to review."""
    _patch_call(monkeypatch,
                '{"forms": [{"from": "kupolen", "to": "kupolen"}, '
                '{"from": "domen", "to": "kupolen"}], "safe_in_place": true}')
    res = await PA.term_form_map(**MAP_ARGS)
    assert res.forms == {"domen": "kupolen"}


@pytest.mark.asyncio
async def test_a_form_mapping_to_nothing_is_dropped(monkeypatch):
    """An empty replacement would delete the word from the book."""
    _patch_call(monkeypatch,
                '{"forms": [{"from": "domen", "to": ""}], "safe_in_place": true}')
    res = await PA.term_form_map(**MAP_ARGS)
    assert res.forms == {}
    assert res.error


@pytest.mark.asyncio
async def test_a_form_the_text_does_not_contain_is_dropped(monkeypatch):
    """The one that would have corrupted a book. Asked about `dome` → `pod` on a
    real run, the model returned `domare` → `podare` among the genuine forms —
    and `domare` is the Swedish for JUDGE, a different word sharing a stem with
    the borrowed `dom`. Applied literally it rewrites judges into nonsense.

    The map describes what THIS translation uses, so a form that was not in front
    of the model when it answered is one it made up."""
    _patch_call(monkeypatch,
                '{"forms": [{"from": "domen", "to": "poden"}, '
                '{"from": "domare", "to": "podare"}], "safe_in_place": true}')
    res = await PA.term_form_map(**MAP_ARGS)   # samples say "domen" and "domer"
    assert res.forms == {"domen": "poden"}
    assert "domare" not in res.forms


@pytest.mark.asyncio
async def test_the_map_is_built_from_a_bounded_sample(monkeypatch):
    """A book with 400 matching paragraphs must not send 400 of them: the map is
    a coupon-collector problem, and the tail is caught by re-scanning."""
    calls = []
    _patch_call(monkeypatch, '{"forms": [{"from": "a", "to": "b"}]}', record=calls)
    many = [{"source": f"s{i}", "translation": f"t{i}"} for i in range(400)]
    await PA.term_form_map(**{**MAP_ARGS, "samples": many})
    user = calls[0]["messages"][1]["content"]
    assert user.count("Swedish:") <= PA.TERM_MAP_SAMPLE
    assert "s399" not in user


@pytest.mark.asyncio
async def test_the_map_needs_both_words():
    for kwargs in ({"source_term": " "}, {"target_term": ""}):
        res = await PA.term_form_map(**{**MAP_ARGS, **kwargs})
        assert res.error


@pytest.mark.asyncio
async def test_apply_term_rewrites_one_paragraph(monkeypatch):
    _patch_call(monkeypatch, "Han gick in i kupolen.")
    res = await PA.run_action(**{**ARGS, "action": "apply_term",
                                 "source_term": "dome", "target_term": "kupol"})
    assert res.suggestions == ["Han gick in i kupolen."]


@pytest.mark.asyncio
async def test_apply_term_refuses_without_the_two_words(monkeypatch):
    _patch_call(monkeypatch, "x")
    res = await PA.run_action(**{**ARGS, "action": "apply_term",
                                 "source_term": "dome", "target_term": ""})
    assert res.error and not res.suggestions


# ─── the receipt ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_every_action_reports_what_it_spent(monkeypatch):
    """The whole reason this surface is allowed to exist beside a dialog that
    guarantees itself free: it says what it cost."""
    _patch_call(monkeypatch, '{"alternatives": ["x"]}')
    res = await PA.run_action(**{**ARGS, "action": "alternatives"})
    assert res.usage_by_model, "no usage recorded for a call that was made"
    assert res.cost_usd >= 0


@pytest.mark.asyncio
async def test_the_meter_does_not_leak_into_the_next_action(monkeypatch):
    """Two actions in a row must not have the second bill for the first —
    the aggregator binding is restored, not merely replaced."""
    from app.usage_aggregator import current_aggregator

    _patch_call(monkeypatch, '{"alternatives": ["x"]}')
    first = await PA.run_action(**{**ARGS, "action": "alternatives"})
    second = await PA.run_action(**{**ARGS, "action": "alternatives"})

    assert current_aggregator() is None
    tokens = lambda r: sum(  # noqa: E731
        m.get("prompt_tokens", 0) for m in r.usage_by_model.values())
    assert tokens(first) == tokens(second)
