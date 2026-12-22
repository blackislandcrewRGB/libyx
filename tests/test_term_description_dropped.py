"""D-314: the term description leaves the translation prompt where the arrow
already answers the question — and stays where it is the entry's only content.

MEASURED over the library's 69 glossaries through the shipped render path
(scripts/measure_description_cost.py, `prune_and_rank_glossary` over each book's
own prose, so it counts what reaches the model rather than what is stored):

    today                40 554 tokens
    strip everything     12 604   (-68.9%)  -- 504 of 1452 terms left bare
    strip when answered  21 231   (-47.6%)  <- shipped

Median 282 tokens a book, 4 575 on the worst. The block sits in the cached
prefix of every chapter call, so on a book whose prefix is re-billed per
sub-batch it prices at $7.38 against $0.75 cached
(docs/GLOSSARY_SPEND_REDUCTION_INVESTIGATION.md §4.1).

Two guards carry the change and each has a measurement behind it:
`test_a_form_less_term_keeps_its_description` (34.7% of rendered terms; a bare
word is the §2.3 failure) and `test_a_form_less_term_is_not_given_a_keep_
instruction` (D-256, 0.068 -> 0.153).
"""

from __future__ import annotations

from app.polish_prompts import _format_glossary_freeze_list
from app.translator import _format_glossary


def _rendered(**over):
    base = {"term": "Warren", "description": "a realm mages travel through",
            "suggested_translation": "Refugio"}
    base.update(over)
    return _format_glossary({"terms": [base]})


class TestTheDrop:
    def test_an_answered_term_sends_the_arrow_without_the_commentary(self):
        out = _rendered()
        assert "Warren" in out
        assert "Refugio" in out
        assert "→" in out
        assert "a realm mages travel through" not in out

    def test_the_saving_is_the_description_not_the_entry(self):
        """The entry must still be in the prompt — this is a filter on one
        field, not a second occurrence floor. `prune_and_rank_glossary` owns
        which entries are sent; this owns how much of one is."""
        with_desc = _rendered(description="x" * 400)
        without = _rendered(description="")
        assert len(with_desc) == len(without)
        assert "Warren" in without


class TestTheHalfThatMustNotDrop:
    def test_a_form_less_term_keeps_its_description(self):
        """34.7% of rendered terms carry no target form. For those the
        description is the entry's ONLY content, and a bare word with no
        instruction is exactly the shape §2.3 measured going wrong on the bare
        NAMES list: "Black Swan" translated in 102 of 104 places into Swedish
        and kept in English throughout a Slovenian run."""
        out = _format_glossary({"terms": [
            {"term": "Otataral", "description": "an ore that nullifies magic"},
        ]})
        assert "an ore that nullifies magic" in out

    def test_a_blank_rendering_counts_as_form_less(self):
        """`term_pass` stores an answer identical to the source as a BLANK on
        purpose (D-256). Both spellings of "no answer" have to take the same
        branch, or the one that arrives as "" renders a bare word."""
        for blank in (None, "", "   "):
            out = _format_glossary({"terms": [
                {"term": "Otataral", "description": "an ore",
                 "suggested_translation": blank},
            ]})
            assert "an ore" in out, repr(blank)

    def test_a_form_less_term_is_not_given_a_keep_instruction(self):
        """Polish renders a form-less term as "(preserve exactly)". Translate
        deliberately does NOT copy that: `_format_name_policy` gives the
        glossary precedence only *where the glossary states a form*, so
        manufacturing a keep-instruction for a form-less term would override a
        `domesticate` policy — the defect D-256 measured at 0.068 -> 0.153,
        where an instruction obeyed only half the time was worse than none."""
        out = _format_glossary({"terms": [
            {"term": "Otataral", "description": "an ore"},
        ]})
        assert "preserve exactly" not in out


class TestParityWithPolish:
    def test_polish_never_sent_the_description_either(self):
        """The argument that this is safe: one of the two prompts consuming this
        glossary has been running without descriptions since it was built. If
        that ever stops being true the argument needs re-making, so it is
        asserted rather than remembered."""
        block = _format_glossary_freeze_list({"terms": [
            {"term": "Warren", "description": "a realm mages travel through",
             "suggested_translation": "Refugio"},
        ]})
        assert "Warren" in block and "Refugio" in block
        assert "a realm mages travel through" not in block
