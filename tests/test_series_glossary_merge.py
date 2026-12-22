"""Series glossary merge (docs/SERIES_GLOSSARY_INVESTIGATION.md §4 B).

Volume two is translated against a brand-new glossary today, so every recurring
term is re-decided from scratch — measured on one real series, 5 of the 5 terms
shared between volumes came back rendered differently. These tests pin the two
rules that stop it: normalised matching, and the seed winning whole-entry.
"""

from app.glossary import Glossary, merge_series_glossary


def _term(term, suggested=None, description="d"):
    entry = {"term": term, "description": description}
    if suggested is not None:
        entry["suggested_translation"] = suggested
    return entry


def _seed(**over):
    base = {"names": [], "terms": [], "schema_version": "2.0"}
    base.update(over)
    return base


# ── The rule that matters: the earlier book wins ────────────────────────────

def test_seed_rendering_wins_over_this_books_extraction():
    merged, report = merge_series_glossary(
        _seed(terms=[_term("exultants", "Exultanter")]),
        _seed(terms=[_term("exultants", "exultanter")]),
    )
    assert [t["suggested_translation"] for t in merged["terms"]] == ["Exultanter"]
    assert len(report.conflicts) == 1
    conflict = report.conflicts[0]
    assert (conflict.field, conflict.key) == ("terms", "exultants")
    assert (conflict.kept, conflict.found) == ("Exultanter", "exultanter")


def test_seed_wins_even_when_it_is_the_worse_rendering():
    # Measured on the real series: "Increate" was left untranslated in one
    # volume and rendered "Den Oskapade" in the next. Consistency wins, and the
    # conflict is reported so the editor can offer the user the other choice.
    merged, report = merge_series_glossary(
        _seed(terms=[_term("Increate", "Increate")]),
        _seed(terms=[_term("Increate", "Den Oskapade")]),
    )
    assert merged["terms"][0]["suggested_translation"] == "Increate"
    assert report.conflicts[0].found == "Den Oskapade"


def test_matching_ignores_case_and_whitespace():
    # Without this the merge accomplishes nothing: the measured conflicts were
    # mostly a capital letter apart, and would survive as two separate entries.
    merged, _ = merge_series_glossary(
        _seed(terms=[_term("Notules", "Notuler")]),
        _seed(terms=[_term("  notules ", "notuler")]),
    )
    assert len(merged["terms"]) == 1
    assert merged["terms"][0]["term"] == "Notules"


def test_whole_entry_wins_so_a_meaningful_blank_is_not_filled():
    # An absent suggested_translation means "preserve exactly" downstream
    # (polish_prompts._format_glossary_freeze_list). Filling it from the fresh
    # entry would silently flip that into "translate it as X".
    merged, report = merge_series_glossary(
        _seed(terms=[_term("Finis Est")]),
        _seed(terms=[_term("Finis Est", "Tidens Slut")]),
    )
    assert "suggested_translation" not in merged["terms"][0]
    assert report.conflicts == []


def test_a_blank_on_either_side_is_not_a_conflict():
    merged, report = merge_series_glossary(
        _seed(terms=[_term("alzabo", "alzabo")]),
        _seed(terms=[_term("alzabo", "")]),
    )
    assert merged["terms"][0]["suggested_translation"] == "alzabo"
    assert report.conflicts == []


# ── Expansion: this volume's own finds are added ────────────────────────────

def test_new_entries_are_added_after_the_carried_ones():
    merged, report = merge_series_glossary(
        _seed(names=["Corvian"], terms=[_term("atramen", "atramen")]),
        _seed(names=["Corvian", "Baldanders"], terms=[_term("notules", "notuler")]),
    )
    assert merged["names"] == ["Corvian", "Baldanders"]
    assert [t["term"] for t in merged["terms"]] == ["atramen", "notules"]
    assert report.carried["names"] == 1 and report.added["names"] == 1
    assert report.carried["terms"] == 1 and report.added["terms"] == 1


def test_report_totals_sum_the_sections():
    _, report = merge_series_glossary(
        _seed(names=["A"], terms=[_term("t")]),
        _seed(names=["A", "B", "C"], terms=[_term("t"), _term("u")]),
    )
    assert report.total_carried == 2
    assert report.total_added == 3


def test_a_name_spelled_differently_is_deduped_and_reported():
    merged, report = merge_series_glossary(
        _seed(names=["House Absolute"]),
        _seed(names=["house absolute"]),
    )
    assert merged["names"] == ["House Absolute"]
    assert [(c.field, c.kept, c.found) for c in report.conflicts] == [
        ("names", "House Absolute", "house absolute"),
    ]


def test_every_list_section_merges():
    seed = _seed(
        character_voices=[{"name": "Corvian", "speech_traits": "formal",
                           "register": "high"}],
        idiomatic_phrases=[{"phrase": "by the Claw", "suggested_translation": "vid Klon",
                            "frequency": "frequent", "context": "oath"}],
        cultural_notes=[{"reference": "chrisos", "category": "currency",
                         "handling_advice": "keep"}],
        name_renderings=[{"source": "Corvian", "target_rendering": "Corvian"}],
    )
    fresh = _seed(
        character_voices=[{"name": "Dorcas", "speech_traits": "soft",
                           "register": "plain"}],
        idiomatic_phrases=[{"phrase": "the Sovereign wills", "suggested_translation": "x",
                            "frequency": "rare", "context": "oath"}],
        cultural_notes=[{"reference": "asimi", "category": "currency",
                         "handling_advice": "keep"}],
        name_renderings=[{"source": "Dorcas", "target_rendering": "Dorcas"}],
    )
    merged, report = merge_series_glossary(seed, fresh)
    assert [c["name"] for c in merged["character_voices"]] == ["Corvian", "Dorcas"]
    assert len(merged["idiomatic_phrases"]) == 2
    assert len(merged["cultural_notes"]) == 2
    assert len(merged["name_renderings"]) == 2
    assert report.added["character_voices"] == 1


def test_prose_sections_merge_but_never_report_conflicts():
    # A re-extracted character description differs verbatim every time; report
    # them and the handful of real disagreements drown.
    merged, report = merge_series_glossary(
        _seed(character_voices=[{"name": "Corvian", "speech_traits": "formal",
                                 "register": "high"}]),
        _seed(character_voices=[{"name": "Corvian", "speech_traits": "measured, wry",
                                 "register": "elevated"}]),
    )
    assert merged["character_voices"][0]["speech_traits"] == "formal"
    assert report.conflicts == []


def test_style_examples_are_appended_and_deduped_by_passage():
    example = {"source_passage": "p", "exemplary_translation": "t",
               "why_this_works": "w", "category": "narration"}
    other = {**example, "source_passage": "q"}
    merged, report = merge_series_glossary(
        _seed(style_examples=[example]),
        _seed(style_examples=[example, other]),
    )
    assert [e["source_passage"] for e in merged["style_examples"]] == ["p", "q"]
    assert report.added["style_examples"] == 1


# ── Single-value fields ─────────────────────────────────────────────────────

def test_user_set_formality_carries_across_volumes():
    # Never extracted — the user chose it once, and should not choose again per
    # volume. That is a good part of the point of the feature.
    merged, _ = merge_series_glossary(
        _seed(formality="formal"), _seed(formality="informal"),
    )
    assert merged["formality"] == "formal"


def test_a_missing_single_value_is_filled_from_this_book():
    merged, _ = merge_series_glossary(
        _seed(formality=None, voice_profile=None),
        _seed(formality="informal",
              voice_profile={"tone": "wry", "register": "plain",
                             "narrator_pov": "first", "sentence_rhythm": "long"}),
    )
    assert merged["formality"] == "informal"
    assert merged["voice_profile"]["tone"] == "wry"


def test_seed_voice_profile_is_not_replaced():
    seed_voice = {"tone": "elegiac", "register": "high",
                  "narrator_pov": "first", "sentence_rhythm": "long"}
    merged, _ = merge_series_glossary(
        _seed(voice_profile=seed_voice),
        _seed(voice_profile={"tone": "brisk", "register": "plain",
                             "narrator_pov": "third", "sentence_rhythm": "short"}),
    )
    assert merged["voice_profile"] == seed_voice


# ── Robustness ──────────────────────────────────────────────────────────────

def test_a_pass_1a_only_fresh_glossary_contributes_only_its_own_sections():
    # When voice and style are inherited rather than re-run, `fresh` carries no
    # character_voices at all — the seed's must survive untouched.
    seed = _seed(
        names=["Corvian"],
        character_voices=[{"name": "Corvian", "speech_traits": "formal",
                           "register": "high"}],
    )
    merged, report = merge_series_glossary(seed, _seed(names=["Corvian", "Agia"]))
    assert len(merged["character_voices"]) == 1
    assert report.added["character_voices"] == 0
    assert merged["names"] == ["Corvian", "Agia"]


def test_no_fresh_glossary_returns_the_seed_intact():
    seed = _seed(names=["Corvian"], terms=[_term("atramen", "atramen")])
    merged, report = merge_series_glossary(seed, None)
    assert merged["names"] == ["Corvian"]
    assert [t["term"] for t in merged["terms"]] == ["atramen"]
    assert report.total_added == 0


def test_junk_entries_do_not_raise():
    merged, _ = merge_series_glossary(
        _seed(names=["Corvian", 7, None, "   "], terms=["not-a-dict", _term("t")]),
        _seed(names=[None, "Agia"], terms=[None, _term("")]),
    )
    assert merged["names"] == ["Corvian", "Agia"]
    assert [t["term"] for t in merged["terms"]] == ["t"]


def test_duplicates_inside_one_volume_are_collapsed():
    merged, _ = merge_series_glossary(
        _seed(names=["Corvian", "corvian", "Corvian"]), _seed(),
    )
    assert merged["names"] == ["Corvian"]


def test_the_merge_does_not_mutate_its_inputs():
    seed = _seed(names=["Corvian"], terms=[_term("atramen", "atramen")])
    fresh = _seed(names=["Agia"], terms=[_term("notules", "notuler")])
    merge_series_glossary(seed, fresh)
    assert seed["names"] == ["Corvian"]
    assert fresh["names"] == ["Agia"]


def test_the_merged_result_still_validates_as_a_glossary():
    # It gets written to glossary.json and read back through
    # existing_valid_glossary, which rejects anything the schema refuses.
    seed = _seed(
        names=["Corvian"],
        terms=[_term("atramen", "atramen")],
        character_voices=[{"name": "Corvian", "speech_traits": "formal",
                           "register": "high"}],
        voice_profile={"tone": "elegiac", "register": "high",
                       "narrator_pov": "first", "sentence_rhythm": "long"},
        formality="formal",
    )
    fresh = _seed(
        names=["Agia"],
        terms=[_term("notules", "notuler")],
        cultural_notes=[{"reference": "chrisos", "category": "currency",
                         "handling_advice": "keep"}],
        name_renderings=[{"source": "Agia", "target_rendering": "Agia"}],
    )
    merged, _ = merge_series_glossary(seed, fresh)
    validated = Glossary.model_validate(merged)
    assert validated.names == ["Corvian", "Agia"]
    assert validated.formality == "formal"
    assert validated.schema_version == "2.0"
