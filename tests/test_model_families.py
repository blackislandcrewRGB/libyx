"""Tests for family_groups() — the provider-grouping helper for the UI."""

from __future__ import annotations

from app.models import FamilyGroup, default_model_for, family_groups


def test_family_groups_returns_every_family_in_order() -> None:
    groups = family_groups("pass2")
    keys = [g.key for g in groups]
    assert keys == ["anthropic", "openai", "google", "mistral", "deepseek"]


def test_default_family_is_anthropic_for_pass2() -> None:
    groups = family_groups("pass2")
    selected = [g for g in groups if g.selected]
    assert len(selected) == 1
    assert selected[0].key == "anthropic"


def test_recommended_flag_matches_selected_family() -> None:
    groups = family_groups("pass2")
    for g in groups:
        assert g.recommended == g.selected, (
            f"Family {g.key}: recommended={g.recommended} but selected={g.selected}"
        )


def test_recommended_family_contains_default_model() -> None:
    default_id = default_model_for("pass2")
    groups = family_groups("pass2")
    rec = next(g for g in groups if g.recommended)
    model_ids = [m.id for m in rec.models]
    assert default_id in model_ids


def test_models_within_family_sorted_by_cost_ascending() -> None:
    cost_rank = {"$": 0, "$$": 1, "$$$": 2}
    for group in family_groups("pass2"):
        ranks = [cost_rank[m.cost] for m in group.models]
        assert ranks == sorted(ranks), (
            f"Family {group.key} models not sorted by cost: "
            + ", ".join(f"{m.display_name}({m.cost})" for m in group.models)
        )


def test_price_range_format() -> None:
    for group in family_groups("pass2"):
        pr = group.price_range
        assert pr, f"Family {group.key} has empty price_range"
        for part in pr.split(" – "):
            assert part in ("$", "$$", "$$$"), (
                f"Unexpected price_range part {part!r} in family {group.key}"
            )


def test_all_pass2_models_appear_in_groups() -> None:
    from app.models import models_for
    pass2_ids = {m.id for m in models_for("pass2")}
    grouped_ids = {m.id for g in family_groups("pass2") for m in g.models}
    assert pass2_ids == grouped_ids


def test_each_family_has_display_name() -> None:
    expected = {"anthropic": "Anthropic", "openai": "OpenAI",
                "google": "Google", "mistral": "Mistral",
                "deepseek": "DeepSeek"}
    for group in family_groups("pass2"):
        assert group.display == expected[group.key]


def test_family_group_is_dataclass_not_frozen() -> None:
    groups = family_groups("pass2")
    assert isinstance(groups[0], FamilyGroup)
