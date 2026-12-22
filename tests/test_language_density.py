"""Per-(tokenizer-family x language) output-token density table (D-186).

Guards the shared source of truth that feeds both the batch char budget
(app.batch_providers) and the cost estimate (app.translatability / main.ts).
Values are measured offline via scripts/calibrate_output_expansion.py.
"""

from __future__ import annotations

import pytest

from app.language_density import (
    _REL,
    family_of,
    relative_output_factor,
    sub_batch_budget_factor,
)


class TestFamilyOf:
    @pytest.mark.parametrize("model,family", [
        ("claude-haiku-4-5-20251001", "anthropic"),
        ("claude-sonnet-5", "anthropic"),
        ("anthropic/claude-x", "anthropic"),
        ("gpt-4.1", "openai"),
        ("gpt-5.4-mini", "openai"),
        ("o3", "openai"),
        ("gemini/gemini-2.5-flash", "google"),
        ("mistral/mistral-small-latest", "mistral"),
        ("openrouter/meta-llama/llama-4", "other"),
        ("some-unknown-model", "other"),
        ("", "other"),
    ])
    def test_family_of(self, model, family):
        assert family_of(model) == family


class TestRelativeOutputFactor:
    def test_latin_and_unknown_are_one(self):
        assert relative_output_factor("gpt-4.1", None) == 1.0
        assert relative_output_factor("gpt-4.1", "Swedish") == 1.0   # anchor
        assert relative_output_factor("gpt-4.1", "Danish") == 1.0    # not in table
        assert relative_output_factor("gpt-4.1", "Klingon") == 1.0

    def test_family_divergence(self):
        # Bengali: ~1.26x on OpenAI, ~2.70x on Anthropic, ~0.88x on Gemini.
        assert relative_output_factor("gpt-4.1", "Bengali") == 1.26
        assert relative_output_factor("claude-haiku-4-5-20251001", "Bengali") == 2.70
        assert relative_output_factor("gemini/gemini-2.5-flash", "Bengali") == 0.88

    def test_openrouter_and_unknown_take_densest(self):
        # A family not represented in a row falls back to the row max (safe).
        row_max = max(_REL["Bengali"].values())
        assert relative_output_factor("openrouter/x/y", "Bengali") == row_max
        assert relative_output_factor("mystery-model", "Bengali") == row_max


class TestSubBatchBudgetFactor:
    def test_baseline_is_one(self):
        assert sub_batch_budget_factor("gpt-4.1", None) == 1.0
        assert sub_batch_budget_factor("gpt-4.1", "German") == 1.0

    def test_dense_shrinks_inversely(self):
        # factor = min(1, 1/rel). Bengali on Anthropic: 1/2.70 ~ 0.370.
        f = sub_batch_budget_factor("claude-haiku-4-5-20251001", "Bengali")
        assert f == pytest.approx(1.0 / 2.70, abs=1e-6)

    def test_gemini_dense_script_not_shrunk(self):
        # Real Gemini tokenizes Bengali ~0.88x Swedish (better!), so its batch
        # budget must NOT shrink — the correction is family-aware, and only
        # Anthropic's 2.70x actually needs a smaller budget.
        assert sub_batch_budget_factor("gemini/gemini-2.5-flash", "Bengali") == 1.0
        assert sub_batch_budget_factor("claude-haiku-4-5-20251001", "Bengali") < 0.5

    def test_never_enlarges(self):
        # No (family, language) combination — including targets lighter than
        # Swedish (rel < 1.0, e.g. Indonesian on OpenAI) — may exceed 1.0.
        models = [
            "claude-haiku-4-5-20251001", "gpt-4.1", "gemini/gemini-2.5-flash",
            "mistral/mistral-small-latest", "openrouter/a/b", "unknown",
        ]
        langs = list(_REL) + [None, "Swedish", "Klingon"]
        for m in models:
            for lang in langs:
                f = sub_batch_budget_factor(m, lang)
                assert 0.0 < f <= 1.0, f"{m} / {lang} -> {f}"


class TestTableInvariants:
    def test_all_families_present_and_positive(self):
        for lang, row in _REL.items():
            assert set(row) == {"openai", "anthropic", "google", "mistral"}, lang
            assert all(v > 0 for v in row.values()), lang

    def test_google_and_mistral_are_distinct(self):
        # Exact per-provider tokenizers (Gemini countTokens, Mistral server
        # prompt_tokens) — NOT the old shared litellm fallback, which made the
        # columns identical. If they become identical again the table was
        # regenerated without --exact.
        assert any(row["google"] != row["mistral"] for row in _REL.values())

    def test_only_deviating_languages_listed(self):
        # Every listed language must actually deviate (max family >= 1.10);
        # near-baseline languages default to 1.0 and are intentionally absent.
        for lang, row in _REL.items():
            assert max(row.values()) >= 1.10, lang
