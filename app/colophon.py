"""Colophon page injection for translated and polished EPUBs.

The colophon is a single XHTML page that summarises the production of the
output EPUB: which model translated/polished it, what mode (realtime vs
batch), what glossary strategy was used, how long it took, and a job-ID
footer for support/debug purposes.

This module is intentionally I/O-free at the function level — callers pass
in already-loaded dicts (meta, run_stats, prior_run_stats), and the module
returns the rendered XHTML string or mutates the EpubBook in memory.

Three rules the rest of the codebase relies on:

  1. The colophon EpubHtml item is added to `book` in memory only — it
     is never written to `paths.chapters/{sid}.xhtml`. This keeps it
     invisible to resume logic (translate_book_job's `xhtml_path.exists()`
     guard), to the source-aware polish doc-walker (which iterates
     paths.source spine), and to batch marker extraction.

  2. The colophon's epub:type is "copyright-page" — already in
     NON_TRANSLATABLE_EPUB_TYPES (app/epub.py). If a user later uploads
     the output EPUB for polish, the existing chapter_is_non_translatable
     check will skip the colophon, which is then re-injected by polish's
     own rebuild step.

  3. The id "epyx_colophon" is namespaced. A runtime collision check falls
     back to "epyx_colophon_v2", "_v3" etc. on the (extremely unlikely)
     case a publisher's source EPUB already uses this id.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from html import escape
from typing import Any

from app.epub_backend import (
    Book, TocLeaf, documents, new_document, new_resource)

logger = logging.getLogger(__name__)


# ── Public dataclass-shaped dict the caller passes in ──────────────────────
# Not a @dataclass to keep this module independent of pydantic / dataclasses
# import order. Just a documented dict shape:
#
# RunStats = {
#   "kind": "translate" | "polish",                # which pipeline produced this
#   "model": "mistral/mistral-large-latest",
#   "model_label": "Mistral Large",                # human-friendly
#   "mode": "standard" | "batch" | "polish" | "polish-source-aware",
#   "mode_label": "Realtime" | "Batch" | ...,
#   "glossary_mode": "single" | "deep" | "freeze-list" | "reused" | "none" | "unknown",
#   "glossary_label": "Standard glossary" | "Deep glossary" | ...,
#   "intensity": "light" | "standard" | "strong" | None,
#   "intensity_label": "Light" | "Standard" | "Strong" | None,
#   "started_at": float,                            # unix timestamp
#   "finished_at": float,                           # unix timestamp
#   "total_chapters": int,                          # all spine items
#   "translatable_chapters": int,                   # excluding skip-list
#   "skipped_chapters": list[str],                  # chapter_names skipped
# }
# All fields optional except "kind"; missing fields render as "—".


# ── Layout constants ──────────────────────────────────────────────────────

_COLOPHON_ID = "epyx_colophon"
_COLOPHON_HREF = "epyx_colophon.xhtml"

# BCP-47 → English display name. Unknown codes pass through verbatim so a
# Norwegian Bokmål book ("nb-NO") still renders as "nb-NO" rather than
# being silently lost.
_BCP47_TO_ENGLISH: dict[str, str] = {
    "en": "English",
    "sv": "Swedish",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "nl": "Dutch",
    # Both written standards are selectable now, so a source book that says which
    # one it is gets named precisely. "no" is the macrolanguage tag — it names
    # neither, and keeps the plain label the picker no longer shows.
    "nb": "Norwegian (Bokmål)",
    "nn": "Norwegian (Nynorsk)",
    "no": "Norwegian",
    "da": "Danish",
    "pt": "Portuguese",
    "ru": "Russian",
    "pl": "Polish",
    "cs": "Czech",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "hu": "Hungarian",
    "hi": "Hindi",
    "fi": "Finnish",
    "ja": "Japanese",
    "zh": "Mandarin (Simplified)",
    "ar": "Arabic",
    "ko": "Korean",
    "ro": "Romanian",
    "el": "Greek",
    "bg": "Bulgarian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "hr": "Croatian",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "et": "Estonian",
    "ca": "Catalan",
    "ms": "Malay",
    "id": "Indonesian",
    "vi": "Vietnamese",
    "he": "Hebrew",
    "fa": "Persian",
    "bn": "Bengali",
    "th": "Thai",
    "mr": "Marathi",
    "gl": "Galician",
    "tl": "Filipino",
    "sw": "Swahili",
    "sq": "Albanian",
    "be": "Belarusian",
    "bs": "Bosnian",
    "is": "Icelandic",
    "mk": "Macedonian",
    # A book tagged plainly "sr" does not say which alphabet it is set in, so it
    # takes the plain label — the same shape as bare "pt" and bare "zh".
    "sr": "Serbian",
    "ur": "Urdu",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
}

# Region-qualified codes that map to a language Libyx offers as its own target,
# checked before the primary-subtag lookup above. Keys are lowercased whole
# codes. Keep in sync with the bracketed entries in `app.epub._ENGLISH_TO_BCP47`.
_BCP47_VARIANT_TO_ENGLISH: dict[str, str] = {
    "pt-br": "Portuguese (Brazil)",
    "pt-pt": "Portuguese (Portugal)",
    # Script subtags, not regions, but the same rule applies: a source book that
    # declares which Han script it is written in must be labelled with it. A bare
    # "zh" still falls through to the parent label below, which names Simplified
    # — the reading world's default reading of an unqualified "zh".
    "zh-hans": "Mandarin (Simplified)",
    "zh-hant": "Mandarin (Traditional)",
    "sr-cyrl": "Serbian (Cyrillic)",
    "sr-latn": "Serbian (Latin)",
}

_RTL_LANG_CODES: frozenset[str] = frozenset({"ar", "he", "fa", "ur"})


# ── Display labels used when building run_stats in jobs.py ───────────────────
#
# Centralised here so colophon.py is the single source of truth for how
# model IDs, run modes, glossary strategies, and polish intensities are
# shown to the user. jobs._build_run_stats imports and uses these dicts
# to populate the model_label / mode_label / glossary_label /
# intensity_label fields in run_stats.
COLOPHON_MODEL_LABELS: dict[str, str] = {
    "claude-sonnet-4-6":            "Sonnet 4.6",
    "claude-sonnet-5":              "Sonnet 5",
    "claude-haiku-5-5":             "Haiku 5.5",
    "claude-sonnet-5-5":            "Sonnet 5.5",
    "claude-opus-5-6":              "Opus 5.6",
    "claude-sonnet-5-6":            "Sonnet 5.6",
    "claude-haiku-4-5-20251001":    "Haiku 4.5",
    "claude-opus-4-7":              "Opus 4.7",
    "claude-opus-4-8":              "Opus 4.8",
    "claude-opus-5":                "Opus 5",
    "mistral/mistral-small-latest": "Mistral Small",
    "mistral/mistral-medium-latest": "Mistral Medium",
    "mistral/mistral-large-latest": "Mistral Large",
    # DeepSeek echoes back the bare id, so both forms resolve (see _ALIAS_MAP).
    "deepseek/deepseek-v4-flash":   "DeepSeek V4.1 Flash",
    "deepseek-v4-flash":            "DeepSeek V4.1 Flash",
    "deepseek/deepseek-v4-pro":     "DeepSeek V4 Pro",
    "deepseek-v4-pro":              "DeepSeek V4 Pro",
    "gpt-4.1":                      "GPT-4.1",
    "gpt-4.1-mini":                 "GPT-4.1 Mini",
    "gpt-5.4":                      "GPT-5.4",
    "gpt-5.4-mini":                 "GPT-5.4 Mini",
    "gpt-5.4-nano":                 "GPT-5.4 Nano",
    "o3":                           "o3",
    "gpt-5.5":                      "GPT-5.5",
    "gpt-5.6-sol":                  "GPT-5.6 Sol",
    "gpt-5.6-terra":                "GPT-5.6 Terra",
    "gpt-5.6-luna":                 "GPT-5.6 Luna",
    "gpt-6-sol":                    "GPT-6 Sol",
    "gpt-6.1-sol":                  "GPT-6.1 Sol",
    "gpt-6.2-sol":                  "GPT-6.2 Sol",
    "gpt-6.1-terra":                "GPT-6.1 Terra",
    "gpt-6-luna":                   "GPT-6 Luna",
    "gemini/gemini-3.1-flash-lite":  "Gemini 3.1 Flash-Lite",
    "gemini-3.1-flash-lite":         "Gemini 3.1 Flash-Lite",
    "gemini/gemini-3.5-flash-lite":  "Gemini 3.5 Flash-Lite",
    "gemini/gemini-3.6-flash":       "Gemini 3.6 Flash",
    "gemini/gemini-3.8-flash":       "Gemini 3.8 Flash",
    "gemini/gemini-4-argon":         "Gemini 4 Argon",
    "gemini/gemini-4-carbon":        "Gemini 4 Carbon",
    "gemini/gemini-helium":          "Gemini Helium",
    "gemini/gemini-2.5-flash":       "Gemini 2.5 Flash",
    "gemini/gemini-2.5-pro":         "Gemini 2.5 Pro",
    "gemini-2.5-pro":                "Gemini 2.5 Pro",
    # Gemini 3.1 Pro — models.py uses "gemini/gemini-3.1-pro-preview" (D-119).
    # The old gemini-3-pro-preview forms are kept so colophons of books
    # translated before the repoint still resolve to a label.
    "gemini/gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "gemini-3.1-pro-preview":        "Gemini 3.1 Pro",
    "gemini/gemini-3-pro-preview":   "Gemini 3.1 Pro",
    "gemini-3-pro-preview":          "Gemini 3.1 Pro",
}
COLOPHON_MODE_LABELS: dict[str, str] = {
    "standard":            "Realtime",
    "batch":               "Batch (asynkron)",
    "polish":              "Polering (fristående)",
    "polish-source-aware": "Källspråksjämförelse",
    "polish-batch":        "Batch-polering (asynkron)",
}
COLOPHON_GLOSSARY_LABELS: dict[str, str] = {
    "single":      "Standardordlista",
    "deep":        "Djupanalys",
    "freeze-list": "Bevarandelista",
    "reused":      "Återanvänd ordlista",
    # A run that continued an earlier volume. Two variants, because the
    # difference is what the reader would want to know: whether this book was
    # also read for its own terms, or only inherited the previous one's.
    "series":       "Serieordlista",
    "series-carry": "Överförd serieordlista",
    "none":        "Ingen ordlista",
}
COLOPHON_INTENSITY_LABELS: dict[str, str] = {
    "light":    "Lätt",
    "standard": "Standard",
    "strong":   "Stark",
}


def bcp47_to_english_name(code: str | None) -> str:
    """Map a BCP-47 language code to an English display name.

    Strips the region subtag for primary-language lookup ("en-US" → "en")
    so regional variants share the parent's label. Unknown codes pass
    through verbatim. None renders as the em-dash placeholder used
    throughout the colophon for missing data.

    The exception is a variant Libyx itself offers as a distinct target: those
    are looked up whole first, so a "pt-BR" source is labelled "Portuguese
    (Brazil)" rather than collapsing into the parent the picker no longer
    shows. Every other regional code keeps the shared-label behaviour — the
    point is to name what a user can actually choose, not to enumerate regions.
    """
    if not code:
        return "—"
    normalized = code.strip()
    exact = _BCP47_VARIANT_TO_ENGLISH.get(normalized.lower())
    if exact:
        return exact
    primary = normalized.split("-", 1)[0].lower()
    return _BCP47_TO_ENGLISH.get(primary, code)


# ── Per-language colophon strings ─────────────────────────────────────────
#
# Add one entry per target language as you activate it in the UI.
# All callers fall back to "English" when the target language is unknown,
# so new languages can be added incrementally without breaking existing jobs.

_L10N: dict[str, dict[str, str]] = {
    "English": {
        "page_title": "About this translation",
        "lang": "en",
        # The label on the single entry `epub_safe_write` synthesises when a
        # book reaches the writer with no table of contents at all (D-619). It
        # is only reached when the document itself offers neither a <title> nor
        # a heading, so it is what most of those readers actually see: 156 of
        # the 192 books that still reach the guard after D-628, measured.
        # Filled in for all 59 blocks (D-630) — it was English-only, so every
        # non-English target shipped an English word in the one line of its
        # table of contents.
        "toc_start": "Start of book",
        "book_fallback": "this book",
        "author_fallback": "unknown author",
        "intro": "This edition of {title} by {author} was produced automatically using artificial intelligence.",
        "production_details": "Production details",
        "source_language": "Source language:",
        "target_language": "Target language:",
        "created": "Created:",
        "translation": "Translation",
        "polish": "Polish",
        "model": "Model:",
        "mode": "Mode:",
        "glossary": "Glossary:",
        "intensity": "Intensity:",
        "temperature": "Temperature:",
        "runtime": "Runtime:",
        "summary": "Summary",
        "total_runtime": "Total runtime:",
        "chapters_translated": "Chapters translated:",
        "chapters_of": "of",
        "sections_preserved": "Sections preserved:",
        "in_source_language": "(in source language)",
        # Human editing. Filled in for all 59 blocks (D-633); it was
        # English-only, and `_label` falls back to English by design, so a
        # hand-edited book credited its editor in English whatever the target
        # was. `human_edits_value` is ONE template rather than a sentence
        # assembled from separate words — see the note at the call site.
        "human_edits": "Edited by hand:",
        "human_edits_value": "{paragraphs} paragraphs across {chapters} chapters",
        "human_edits_value_one": "1 paragraph",
        "cost": "Cost:",
        "tokens": "Tokens:",
        "tokens_in": "in",
        "tokens_out": "out",
        "cache": "Cache:",
        "cache_read": "read",
        "cache_written": "written",
        "cache_saved": "saved",
        "auto_norm": "Auto-normalization:",
        "auto_norm_failed": "failed — run the tool manually if needed",
        "auto_norm_no_source": "skipped (source file unavailable — run backfill manually if needed)",
        "auto_norm_count": "{count} asterisks corrected against source",
        "seconds": "seconds",
        "second": "second",
        "minutes": "minutes",
        "minute": "minute",
        "hours": "hours",
        "hour": "hour",
    },
    "Swedish": {
        "page_title": "Om denna översättning",
        "lang": "sv",
        "toc_start": "Bokens början",
        "book_fallback": "denna bok",
        "author_fallback": "okänd författare",
        "intro": "Den här utgåvan av {title} av {author} producerades automatiskt med hjälp av artificiell intelligens.",
        "production_details": "Produktionsdetaljer",
        "source_language": "Originalspråk:",
        "target_language": "Målspråk:",
        "created": "Skapat:",
        "translation": "Översättning",
        "polish": "Polering",
        "model": "Modell:",
        "mode": "Läge:",
        "glossary": "Glossar:",
        "intensity": "Intensitet:",
        "temperature": "Temperatur:",
        "runtime": "Körtid:",
        "summary": "Sammanfattning",
        "total_runtime": "Total körtid:",
        "chapters_translated": "Kapitel översatta:",
        "chapters_of": "av",
        "sections_preserved": "Sektioner bevarade:",
        "in_source_language": "(på källspråket)",
        "human_edits": "Handredigerat:",
        "human_edits_value": "{paragraphs} stycken i {chapters} kapitel",
        "human_edits_value_one": "1 stycke",
        "cost": "Kostnad:",
        "tokens": "Tokens:",
        "tokens_in": "in",
        "tokens_out": "ut",
        "cache": "Cache:",
        "cache_read": "läst",
        "cache_written": "skapat",
        "cache_saved": "sparat",
        "auto_norm": "Auto-normalisering:",
        "auto_norm_failed": "misslyckades — kör verktyget manuellt vid behov",
        "auto_norm_no_source": "ej körd (källfil ej tillgänglig — kör backfill manuellt vid behov)",
        "auto_norm_count": "{count} asterisker rättade mot källan",
        "seconds": "sekunder",
        "second": "sekund",
        "minutes": "minuter",
        "minute": "minut",
        "hours": "timmar",
        "hour": "timme",
    },
    "Norwegian": {
        "page_title": "Om denne oversettelsen",
        "lang": "no",
        "toc_start": "Begynnelsen av boken",
        "book_fallback": "denne boken",
        "author_fallback": "ukjent forfatter",
        "intro": "Denne utgaven av {title} av {author} ble automatisk produsert ved hjelp av kunstig intelligens.",
        "production_details": "Produksjonsdetaljer",
        "source_language": "Originalspråk:",
        "target_language": "Målspråk:",
        "created": "Opprettet:",
        "translation": "Oversettelse",
        "polish": "Polering",
        "model": "Modell:",
        "mode": "Modus:",
        "glossary": "Ordliste:",
        "intensity": "Intensitet:",
        "temperature": "Temperatur:",
        "runtime": "Kjøretid:",
        "summary": "Sammendrag",
        "total_runtime": "Total kjøretid:",
        "chapters_translated": "Kapitler oversatt:",
        "chapters_of": "av",
        "sections_preserved": "Seksjoner bevart:",
        "in_source_language": "(på originalspråket)",
        "human_edits": "Håndredigert:",
        "human_edits_value": "{paragraphs} avsnitt i {chapters} kapitler",
        "human_edits_value_one": "1 avsnitt",
        "cost": "Kostnad:",
        "tokens": "Tokens:",
        "tokens_in": "inn",
        "tokens_out": "ut",
        "cache": "Cache:",
        "cache_read": "lest",
        "cache_written": "skrevet",
        "cache_saved": "spart",
        "auto_norm": "Auto-normalisering:",
        "auto_norm_failed": "mislyktes — kjør verktøyet manuelt ved behov",
        "auto_norm_no_source": "ikke kjørt (kildefil utilgjengelig — kjør backfill manuelt ved behov)",
        "auto_norm_count": "{count} asterisker rettet mot kilden",
        "seconds": "sekunder",
        "second": "sekund",
        "minutes": "minutter",
        "minute": "minutt",
        "hours": "timer",
        "hour": "time",
    },
    "Danish": {
        "page_title": "Om denne oversættelse",
        "lang": "da",
        "toc_start": "Bogens begyndelse",
        "book_fallback": "denne bog",
        "author_fallback": "ukendt forfatter",
        "intro": "Denne udgave af {title} af {author} blev automatisk produceret ved hjælp af kunstig intelligens.",
        "production_details": "Produktionsdetaljer",
        "source_language": "Originalsprog:",
        "target_language": "Målsprog:",
        "created": "Oprettet:",
        "translation": "Oversættelse",
        "polish": "Polering",
        "model": "Model:",
        "mode": "Tilstand:",
        "glossary": "Ordliste:",
        "intensity": "Intensitet:",
        "temperature": "Temperatur:",
        "runtime": "Køretid:",
        "summary": "Resumé",
        "total_runtime": "Samlet køretid:",
        "chapters_translated": "Kapitler oversat:",
        "chapters_of": "af",
        "sections_preserved": "Afsnit bevaret:",
        "in_source_language": "(på originalsprog)",
        "human_edits": "Håndredigeret:",
        "human_edits_value": "{paragraphs} afsnit i {chapters} kapitler",
        "human_edits_value_one": "1 afsnit",
        "cost": "Pris:",
        "tokens": "Tokens:",
        "tokens_in": "ind",
        "tokens_out": "ud",
        "cache": "Cache:",
        "cache_read": "læst",
        "cache_written": "skrevet",
        "cache_saved": "sparet",
        "auto_norm": "Auto-normalisering:",
        "auto_norm_failed": "mislykkedes — kør værktøjet manuelt efter behov",
        "auto_norm_no_source": "ikke kørt (kildefil utilgængelig — kør backfill manuelt efter behov)",
        "auto_norm_count": "{count} asterisker rettet mod kilden",
        "seconds": "sekunder",
        "second": "sekund",
        "minutes": "minutter",
        "minute": "minut",
        "hours": "timer",
        "hour": "time",
    },
    # machine-translated, pending native review
    "Polish": {
        "page_title": "O tym tłumaczeniu",
        "lang": "pl",
        "toc_start": "Początek książki",
        "book_fallback": "ta książka",
        "author_fallback": "nieznany autor",
        "intro": "To wydanie {title} autorstwa {author} zostało automatycznie wyprodukowane przy użyciu sztucznej inteligencji.",
        "production_details": "Szczegóły produkcji",
        "source_language": "Język źródłowy:",
        "target_language": "Język docelowy:",
        "created": "Utworzono:",
        "translation": "Tłumaczenie",
        "polish": "Korekta",
        "model": "Model:",
        "mode": "Tryb:",
        "glossary": "Słownik:",
        "intensity": "Intensywność:",
        "temperature": "Temperatura:",
        "runtime": "Czas wykonania:",
        "summary": "Podsumowanie",
        "total_runtime": "Łączny czas wykonania:",
        "chapters_translated": "Przetłumaczone rozdziały:",
        "chapters_of": "z",
        "sections_preserved": "Zachowane sekcje:",
        "in_source_language": "(w języku źródłowym)",
        "human_edits": "Edytowane ręcznie:",
        "human_edits_value": "{paragraphs} akapitów w {chapters} rozdziałach",
        "human_edits_value_one": "1 akapit",
        "cost": "Koszt:",
        "tokens": "Tokeny:",
        "tokens_in": "wejście",
        "tokens_out": "wyjście",
        "cache": "Pamięć podręczna:",
        "cache_read": "odczytano",
        "cache_written": "zapisano",
        "cache_saved": "zaoszczędzono",
        "auto_norm": "Auto-normalizacja:",
        "auto_norm_failed": "nie powiodła się — uruchom narzędzie ręcznie w razie potrzeby",
        "auto_norm_no_source": "pominięta (plik źródłowy niedostępny — uruchom backfill ręcznie w razie potrzeby)",
        "auto_norm_count": "{count} gwiazdek poprawionych względem źródła",
        "seconds": "sekundy",
        "second": "sekunda",
        "minutes": "minuty",
        "minute": "minuta",
        "hours": "godziny",
        "hour": "godzina",
    },
    # machine-translated, pending native review
    "Turkish": {
        "page_title": "Bu çeviri hakkında",
        "lang": "tr",
        "toc_start": "Kitabın başlangıcı",
        "book_fallback": "bu kitap",
        "author_fallback": "bilinmeyen yazar",
        "intro": "{author} tarafından yazılan {title} kitabının bu baskısı yapay zeka kullanılarak otomatik olarak üretilmiştir.",
        "production_details": "Üretim ayrıntıları",
        "source_language": "Kaynak dil:",
        "target_language": "Hedef dil:",
        "created": "Oluşturuldu:",
        "translation": "Çeviri",
        "polish": "Düzenleme",
        "model": "Model:",
        "mode": "Mod:",
        "glossary": "Sözlük:",
        "intensity": "Yoğunluk:",
        "temperature": "Sıcaklık:",
        "runtime": "Çalışma süresi:",
        "summary": "Özet",
        "total_runtime": "Toplam çalışma süresi:",
        "chapters_translated": "Çevrilen bölümler:",
        "chapters_of": "/",
        "sections_preserved": "Korunan bölümler:",
        "in_source_language": "(kaynak dilde)",
        "human_edits": "Elle düzenlendi:",
        "human_edits_value": "{chapters} bölümde {paragraphs} paragraf",
        "human_edits_value_one": "1 paragraf",
        "cost": "Maliyet:",
        "tokens": "Token:",
        "tokens_in": "giriş",
        "tokens_out": "çıkış",
        "cache": "Önbellek:",
        "cache_read": "okundu",
        "cache_written": "yazıldı",
        "cache_saved": "kaydedildi",
        "auto_norm": "Otomatik normalizasyon:",
        "auto_norm_failed": "başarısız oldu — gerekirse aracı manuel olarak çalıştırın",
        "auto_norm_no_source": "atlandı (kaynak dosya mevcut değil — gerekirse backfill'i manuel olarak çalıştırın)",
        "auto_norm_count": "kaynağa göre {count} yıldız işareti düzeltildi",
        "seconds": "saniye",
        "second": "saniye",
        "minutes": "dakika",
        "minute": "dakika",
        "hours": "saat",
        "hour": "saat",
    },
    # machine-translated, pending native review
    "Ukrainian": {
        "page_title": "Про цей переклад",
        "lang": "uk",
        "toc_start": "Початок книги",
        "book_fallback": "ця книга",
        "author_fallback": "невідомий автор",
        "intro": "Це видання {title} авторства {author} було автоматично створено за допомогою штучного інтелекту.",
        "production_details": "Деталі виробництва",
        "source_language": "Мова оригіналу:",
        "target_language": "Мова перекладу:",
        "created": "Створено:",
        "translation": "Переклад",
        "polish": "Редагування",
        "model": "Модель:",
        "mode": "Режим:",
        "glossary": "Глосарій:",
        "intensity": "Інтенсивність:",
        "temperature": "Температура:",
        "runtime": "Час виконання:",
        "summary": "Підсумок",
        "total_runtime": "Загальний час виконання:",
        "chapters_translated": "Перекладені розділи:",
        "chapters_of": "з",
        "sections_preserved": "Збережені розділи:",
        "in_source_language": "(мовою оригіналу)",
        "human_edits": "Відредаговано вручну:",
        "human_edits_value": "{paragraphs} абзаців у {chapters} розділах",
        "human_edits_value_one": "1 абзац",
        "cost": "Вартість:",
        "tokens": "Токени:",
        "tokens_in": "вхід",
        "tokens_out": "вихід",
        "cache": "Кеш:",
        "cache_read": "прочитано",
        "cache_written": "записано",
        "cache_saved": "збережено",
        "auto_norm": "Авто-нормалізація:",
        "auto_norm_failed": "не вдалося — запустіть інструмент вручну за потреби",
        "auto_norm_no_source": "пропущено (вихідний файл недоступний — запустіть backfill вручну за потреби)",
        "auto_norm_count": "{count} зірочок виправлено відповідно до джерела",
        "seconds": "секунди",
        "second": "секунда",
        "minutes": "хвилини",
        "minute": "хвилина",
        "hours": "години",
        "hour": "година",
    },
    # machine-translated, pending native review
    "Czech": {
        "page_title": "O tomto překladu",
        "lang": "cs",
        "toc_start": "Začátek knihy",
        "book_fallback": "tato kniha",
        "author_fallback": "neznámý autor",
        "intro": "Toto vydání {title} od {author} bylo automaticky vytvořeno pomocí umělé inteligence.",
        "production_details": "Podrobnosti o výrobě",
        "source_language": "Zdrojový jazyk:",
        "target_language": "Cílový jazyk:",
        "created": "Vytvořeno:",
        "translation": "Překlad",
        "polish": "Leštění",
        "model": "Model:",
        "mode": "Režim:",
        "glossary": "Slovník:",
        "intensity": "Intenzita:",
        "temperature": "Teplota:",
        "runtime": "Doba běhu:",
        "summary": "Shrnutí",
        "total_runtime": "Celková doba běhu:",
        "chapters_translated": "Přeložené kapitoly:",
        "chapters_of": "z",
        "sections_preserved": "Zachované oddíly:",
        "in_source_language": "(ve zdrojovém jazyce)",
        "human_edits": "Ručně upraveno:",
        "human_edits_value": "{paragraphs} odstavců v {chapters} kapitolách",
        "human_edits_value_one": "1 odstavec",
        "cost": "Náklady:",
        "tokens": "Tokeny:",
        "tokens_in": "vstup",
        "tokens_out": "výstup",
        "cache": "Cache:",
        "cache_read": "přečteno",
        "cache_written": "zapsáno",
        "cache_saved": "ušetřeno",
        "auto_norm": "Auto-normalizace:",
        "auto_norm_failed": "selhala — v případě potřeby spusťte nástroj ručně",
        "auto_norm_no_source": "přeskočena (zdrojový soubor není k dispozici — v případě potřeby spusťte backfill ručně)",
        "auto_norm_count": "{count} hvězdiček opravených oproti zdroji",
        "seconds": "sekundy",
        "second": "sekunda",
        "minutes": "minuty",
        "minute": "minuta",
        "hours": "hodiny",
        "hour": "hodina",
    },
    # machine-translated, pending native review
    "Hungarian": {
        "page_title": "Erről a fordításról",
        "lang": "hu",
        "toc_start": "A könyv eleje",
        "book_fallback": "ez a könyv",
        "author_fallback": "ismeretlen szerző",
        "intro": "A(z) {title} könyv ezen kiadása, amelyet {author} írt, automatikusan készült mesterséges intelligencia segítségével.",
        "production_details": "Gyártási részletek",
        "source_language": "Forrásnyelv:",
        "target_language": "Célnyelv:",
        "created": "Létrehozva:",
        "translation": "Fordítás",
        "polish": "Csiszolás",
        "model": "Modell:",
        "mode": "Mód:",
        "glossary": "Szószedet:",
        "intensity": "Intenzitás:",
        "temperature": "Hőmérséklet:",
        "runtime": "Futási idő:",
        "summary": "Összefoglalás",
        "total_runtime": "Teljes futási idő:",
        "chapters_translated": "Lefordított fejezetek:",
        "chapters_of": "/",
        "sections_preserved": "Megőrzött szakaszok:",
        "in_source_language": "(forrásnyelven)",
        "human_edits": "Kézzel szerkesztve:",
        "human_edits_value": "{paragraphs} bekezdés {chapters} fejezetben",
        "human_edits_value_one": "1 bekezdés",
        "cost": "Költség:",
        "tokens": "Tokenek:",
        "tokens_in": "be",
        "tokens_out": "ki",
        "cache": "Gyorsítótár:",
        "cache_read": "olvasva",
        "cache_written": "írva",
        "cache_saved": "megtakarítva",
        "auto_norm": "Auto-normalizálás:",
        "auto_norm_failed": "sikertelen — szükség esetén futtassa manuálisan az eszközt",
        "auto_norm_no_source": "kihagyva (forrásfájl nem elérhető — szükség esetén futtassa manuálisan a backfill-t)",
        "auto_norm_count": "forrással szemben {count} csillag javítva",
        "seconds": "másodperc",
        "second": "másodperc",
        "minutes": "perc",
        "minute": "perc",
        "hours": "óra",
        "hour": "óra",
    },
    # machine-translated, pending native review
    "Hindi": {
        "page_title": "इस अनुवाद के बारे में",
        "lang": "hi",
        "toc_start": "पुस्तक की शुरुआत",
        "book_fallback": "यह पुस्तक",
        "author_fallback": "अज्ञात लेखक",
        "intro": "{author} द्वारा लिखित {title} का यह संस्करण कृत्रिम बुद्धिमत्ता का उपयोग करके स्वचालित रूप से तैयार किया गया था।",
        "production_details": "उत्पादन विवरण",
        "source_language": "स्रोत भाषा:",
        "target_language": "लक्ष्य भाषा:",
        "created": "बनाया गया:",
        "translation": "अनुवाद",
        "polish": "परिष्करण",
        "model": "मॉडल:",
        "mode": "मोड:",
        "glossary": "शब्दावली:",
        "intensity": "तीव्रता:",
        "temperature": "तापमान:",
        "runtime": "रनटाइम:",
        "summary": "सारांश",
        "total_runtime": "कुल रनटाइम:",
        "chapters_translated": "अनुवादित अध्याय:",
        "chapters_of": "में से",
        "sections_preserved": "संरक्षित खंड:",
        "in_source_language": "(स्रोत भाषा में)",
        "human_edits": "हाथ से संपादित:",
        "human_edits_value": "{chapters} अध्यायों में {paragraphs} अनुच्छेद",
        "human_edits_value_one": "1 अनुच्छेद",
        "cost": "लागत:",
        "tokens": "टोकन:",
        "tokens_in": "इनपुट",
        "tokens_out": "आउटपुट",
        "cache": "कैश:",
        "cache_read": "पढ़ा गया",
        "cache_written": "लिखा गया",
        "cache_saved": "बचाया गया",
        "auto_norm": "स्वतः-सामान्यीकरण:",
        "auto_norm_failed": "विफल — यदि आवश्यक हो तो टूल को मैन्युअल रूप से चलाएं",
        "auto_norm_no_source": "छोड़ा गया (स्रोत फ़ाइल अनुपलब्ध — यदि आवश्यक हो तो backfill को मैन्युअल रूप से चलाएं)",
        "auto_norm_count": "स्रोत के विरुद्ध {count} तारांकन सुधारे गए",
        "seconds": "सेकंड",
        "second": "सेकंड",
        "minutes": "मिनट",
        "minute": "मिनट",
        "hours": "घंटे",
        "hour": "घंटा",
    },
    # machine-translated, pending native review
    "Arabic": {
        "page_title": "حول هذه الترجمة",
        "lang": "ar",
        "toc_start": "بداية الكتاب",
        "book_fallback": "هذا الكتاب",
        "author_fallback": "مؤلف مجهول",
        "intro": "تم إنتاج هذه النسخة من {title} بقلم {author} تلقائياً باستخدام الذكاء الاصطناعي.",
        "production_details": "تفاصيل الإنتاج",
        "source_language": "اللغة المصدر:",
        "target_language": "اللغة الهدف:",
        "created": "تاريخ الإنشاء:",
        "translation": "ترجمة",
        "polish": "تحرير",
        "model": "النموذج:",
        "mode": "الوضع:",
        "glossary": "المسرد:",
        "intensity": "الكثافة:",
        "temperature": "درجة الحرارة:",
        "runtime": "وقت التشغيل:",
        "summary": "ملخص",
        "total_runtime": "إجمالي وقت التشغيل:",
        "chapters_translated": "الفصول المترجمة:",
        "chapters_of": "من",
        "sections_preserved": "الأقسام المحفوظة:",
        "in_source_language": "(باللغة المصدر)",
        "human_edits": "تحرير يدوي:",
        "human_edits_value": "{paragraphs} فقرة في {chapters} فصلًا",
        "human_edits_value_one": "فقرة واحدة",
        "cost": "التكلفة:",
        "tokens": "الرموز:",
        "tokens_in": "إدخال",
        "tokens_out": "إخراج",
        "cache": "ذاكرة التخزين المؤقت:",
        "cache_read": "مقروء",
        "cache_written": "مكتوب",
        "cache_saved": "موفَّر",
        "auto_norm": "التطبيع التلقائي:",
        "auto_norm_failed": "فشل — قم بتشغيل الأداة يدوياً إذا لزم الأمر",
        "auto_norm_no_source": "تم تخطيه (الملف المصدر غير متاح — قم بتشغيل backfill يدوياً إذا لزم الأمر)",
        "auto_norm_count": "تم تصحيح {count} علامة نجمية مقابل المصدر",
        "seconds": "ثواني",
        "second": "ثانية",
        "minutes": "دقائق",
        "minute": "دقيقة",
        "hours": "ساعات",
        "hour": "ساعة",
    },
    "German": {
        "page_title": "Über diese Übersetzung",
        "lang": "de",
        "toc_start": "Anfang des Buches",
        "book_fallback": "dieses Buch",
        "author_fallback": "unbekannter Autor",
        "intro": "Diese Ausgabe von {title} von {author} wurde automatisch mithilfe von künstlicher Intelligenz erstellt.",
        "production_details": "Produktionsdetails",
        "source_language": "Originalsprache:",
        "target_language": "Zielsprache:",
        "created": "Erstellt:",
        "translation": "Übersetzung",
        "polish": "Überarbeitung",
        "model": "Modell:",
        "mode": "Modus:",
        "glossary": "Glossar:",
        "intensity": "Intensität:",
        "temperature": "Temperatur:",
        "runtime": "Laufzeit:",
        "summary": "Zusammenfassung",
        "total_runtime": "Gesamtlaufzeit:",
        "chapters_translated": "Übersetzte Kapitel:",
        "chapters_of": "von",
        "sections_preserved": "Beibehaltene Abschnitte:",
        "in_source_language": "(in der Originalsprache)",
        "human_edits": "Von Hand bearbeitet:",
        "human_edits_value": "{paragraphs} Absätze in {chapters} Kapiteln",
        "human_edits_value_one": "1 Absatz",
        "cost": "Kosten:",
        "tokens": "Tokens:",
        "tokens_in": "ein",
        "tokens_out": "aus",
        "cache": "Cache:",
        "cache_read": "gelesen",
        "cache_written": "erstellt",
        "cache_saved": "gespart",
        "auto_norm": "Auto-Normalisierung:",
        "auto_norm_failed": "fehlgeschlagen — führen Sie das Tool bei Bedarf manuell aus",
        "auto_norm_no_source": "übersprungen (Quelldatei nicht verfügbar — führen Sie backfill manuell aus)",
        "auto_norm_count": "{count} Asterisken gegen die Quelle korrigiert",
        "seconds": "Sekunden",
        "second": "Sekunde",
        "minutes": "Minuten",
        "minute": "Minute",
        "hours": "Stunden",
        "hour": "Stunde",
    },
    "French": {
        "page_title": "À propos de cette traduction",
        "lang": "fr",
        "toc_start": "Début du livre",
        "book_fallback": "ce livre",
        "author_fallback": "auteur inconnu",
        "intro": "Cette édition de {title} par {author} a été produite automatiquement à l'aide de l'intelligence artificielle.",
        "production_details": "Détails de production",
        "source_language": "Langue originale :",
        "target_language": "Langue cible :",
        "created": "Créé le :",
        "translation": "Traduction",
        "polish": "Révision",
        "model": "Modèle :",
        "mode": "Mode :",
        "glossary": "Glossaire :",
        "intensity": "Intensité :",
        "temperature": "Température :",
        "runtime": "Durée :",
        "summary": "Résumé",
        "total_runtime": "Durée totale :",
        "chapters_translated": "Chapitres traduits :",
        "chapters_of": "sur",
        "sections_preserved": "Sections conservées :",
        "in_source_language": "(en langue originale)",
        "human_edits": "Modifié à la main :",
        "human_edits_value": "{paragraphs} paragraphes dans {chapters} chapitres",
        "human_edits_value_one": "1 paragraphe",
        "cost": "Coût :",
        "tokens": "Tokens :",
        "tokens_in": "entrée",
        "tokens_out": "sortie",
        "cache": "Cache :",
        "cache_read": "lu",
        "cache_written": "créé",
        "cache_saved": "économisé",
        "auto_norm": "Auto-normalisation :",
        "auto_norm_failed": "échec — exécutez l'outil manuellement si nécessaire",
        "auto_norm_no_source": "ignoré (fichier source indisponible — exécutez le backfill manuellement)",
        "auto_norm_count": "{count} astérisques corrigés contre la source",
        "seconds": "secondes",
        "second": "seconde",
        "minutes": "minutes",
        "minute": "minute",
        "hours": "heures",
        "hour": "heure",
    },
    "Spanish": {
        "page_title": "Sobre esta traducción",
        "lang": "es",
        "toc_start": "Inicio del libro",
        "book_fallback": "este libro",
        "author_fallback": "autor desconocido",
        "intro": "Esta edición de {title} de {author} fue producida automáticamente con ayuda de inteligencia artificial.",
        "production_details": "Detalles de producción",
        "source_language": "Idioma original:",
        "target_language": "Idioma de destino:",
        "created": "Creado:",
        "translation": "Traducción",
        "polish": "Revisión",
        "model": "Modelo:",
        "mode": "Modo:",
        "glossary": "Glosario:",
        "intensity": "Intensidad:",
        "temperature": "Temperatura:",
        "runtime": "Tiempo de ejecución:",
        "summary": "Resumen",
        "total_runtime": "Tiempo total:",
        "chapters_translated": "Capítulos traducidos:",
        "chapters_of": "de",
        "sections_preserved": "Secciones conservadas:",
        "in_source_language": "(en idioma original)",
        "human_edits": "Editado a mano:",
        "human_edits_value": "{paragraphs} párrafos en {chapters} capítulos",
        "human_edits_value_one": "1 párrafo",
        "cost": "Coste:",
        "tokens": "Tokens:",
        "tokens_in": "entrada",
        "tokens_out": "salida",
        "cache": "Caché:",
        "cache_read": "leído",
        "cache_written": "creado",
        "cache_saved": "ahorrado",
        "auto_norm": "Auto-normalización:",
        "auto_norm_failed": "falló — ejecute la herramienta manualmente si es necesario",
        "auto_norm_no_source": "omitido (archivo fuente no disponible — ejecute backfill manualmente)",
        "auto_norm_count": "{count} asteriscos corregidos contra la fuente",
        "seconds": "segundos",
        "second": "segundo",
        "minutes": "minutos",
        "minute": "minuto",
        "hours": "horas",
        "hour": "hora",
    },
    # Three Portuguese entries, and the split is not cosmetic. The original
    # (bare "Portuguese", kept below for books translated before the picker
    # offered variants) was written throughout in European Portuguese —
    # "Secções", "ficheiro", "poupado" are all EP forms a Brazilian reader would
    # not write. So the Brazilian entry is a real localization, not a copy:
    # "Seções", "arquivo", "economizado".
    "Portuguese (Brazil)": {
        "page_title": "Sobre esta tradução",
        "lang": "pt-BR",
        "toc_start": "Início do livro",
        "book_fallback": "este livro",
        "author_fallback": "autor desconhecido",
        "intro": "Esta edição de {title} de {author} foi produzida automaticamente com o auxílio de inteligência artificial.",
        "production_details": "Detalhes de produção",
        "source_language": "Idioma original:",
        "target_language": "Idioma de destino:",
        "created": "Criado:",
        "translation": "Tradução",
        "polish": "Revisão",
        "model": "Modelo:",
        "mode": "Modo:",
        "glossary": "Glossário:",
        "intensity": "Intensidade:",
        "temperature": "Temperatura:",
        "runtime": "Tempo de execução:",
        "summary": "Resumo",
        "total_runtime": "Tempo total:",
        "chapters_translated": "Capítulos traduzidos:",
        "chapters_of": "de",
        "sections_preserved": "Seções preservadas:",
        "in_source_language": "(no idioma original)",
        "human_edits": "Editado à mão:",
        "human_edits_value": "{paragraphs} parágrafos em {chapters} capítulos",
        "human_edits_value_one": "1 parágrafo",
        "cost": "Custo:",
        "tokens": "Tokens:",
        "tokens_in": "entrada",
        "tokens_out": "saída",
        "cache": "Cache:",
        "cache_read": "lido",
        "cache_written": "criado",
        "cache_saved": "economizado",
        "auto_norm": "Auto-normalização:",
        "auto_norm_failed": "falhou — execute a ferramenta manualmente se necessário",
        "auto_norm_no_source": "ignorado (arquivo fonte indisponível — execute o backfill manualmente)",
        "auto_norm_count": "{count} asteriscos corrigidos contra a fonte",
        "seconds": "segundos",
        "second": "segundo",
        "minutes": "minutos",
        "minute": "minuto",
        "hours": "horas",
        "hour": "hora",
    },
    "Portuguese (Portugal)": {
        "page_title": "Sobre esta tradução",
        "lang": "pt-PT",
        "toc_start": "Início do livro",
        "book_fallback": "este livro",
        "author_fallback": "autor desconhecido",
        "intro": "Esta edição de {title} de {author} foi produzida automaticamente com o auxílio de inteligência artificial.",
        "production_details": "Detalhes de produção",
        "source_language": "Idioma original:",
        "target_language": "Idioma de destino:",
        "created": "Criado:",
        "translation": "Tradução",
        "polish": "Revisão",
        "model": "Modelo:",
        "mode": "Modo:",
        "glossary": "Glossário:",
        "intensity": "Intensidade:",
        "temperature": "Temperatura:",
        "runtime": "Tempo de execução:",
        "summary": "Resumo",
        "total_runtime": "Tempo total:",
        "chapters_translated": "Capítulos traduzidos:",
        "chapters_of": "de",
        "sections_preserved": "Secções preservadas:",
        "in_source_language": "(no idioma original)",
        "human_edits": "Editado à mão:",
        "human_edits_value": "{paragraphs} parágrafos em {chapters} capítulos",
        "human_edits_value_one": "1 parágrafo",
        "cost": "Custo:",
        "tokens": "Tokens:",
        "tokens_in": "entrada",
        "tokens_out": "saída",
        "cache": "Cache:",
        "cache_read": "lido",
        "cache_written": "criado",
        "cache_saved": "poupado",
        "auto_norm": "Auto-normalização:",
        "auto_norm_failed": "falhou — execute a ferramenta manualmente se necessário",
        "auto_norm_no_source": "ignorado (ficheiro fonte indisponível — execute o backfill manualmente)",
        "auto_norm_count": "{count} asteriscos corrigidos contra a fonte",
        "seconds": "segundos",
        "second": "segundo",
        "minutes": "minutos",
        "minute": "minuto",
        "hours": "horas",
        "hour": "hora",
    },
    "Portuguese": {
        "page_title": "Sobre esta tradução",
        "lang": "pt",
        "toc_start": "Início do livro",
        "book_fallback": "este livro",
        "author_fallback": "autor desconhecido",
        "intro": "Esta edição de {title} de {author} foi produzida automaticamente com o auxílio de inteligência artificial.",
        "production_details": "Detalhes de produção",
        "source_language": "Idioma original:",
        "target_language": "Idioma de destino:",
        "created": "Criado:",
        "translation": "Tradução",
        "polish": "Revisão",
        "model": "Modelo:",
        "mode": "Modo:",
        "glossary": "Glossário:",
        "intensity": "Intensidade:",
        "temperature": "Temperatura:",
        "runtime": "Tempo de execução:",
        "summary": "Resumo",
        "total_runtime": "Tempo total:",
        "chapters_translated": "Capítulos traduzidos:",
        "chapters_of": "de",
        "sections_preserved": "Secções preservadas:",
        "in_source_language": "(no idioma original)",
        "human_edits": "Editado à mão:",
        "human_edits_value": "{paragraphs} parágrafos em {chapters} capítulos",
        "human_edits_value_one": "1 parágrafo",
        "cost": "Custo:",
        "tokens": "Tokens:",
        "tokens_in": "entrada",
        "tokens_out": "saída",
        "cache": "Cache:",
        "cache_read": "lido",
        "cache_written": "criado",
        "cache_saved": "poupado",
        "auto_norm": "Auto-normalização:",
        "auto_norm_failed": "falhou — execute a ferramenta manualmente se necessário",
        "auto_norm_no_source": "ignorado (ficheiro fonte indisponível — execute o backfill manualmente)",
        "auto_norm_count": "{count} asteriscos corrigidos contra a fonte",
        "seconds": "segundos",
        "second": "segundo",
        "minutes": "minutos",
        "minute": "minuto",
        "hours": "horas",
        "hour": "hora",
    },
    "Russian": {
        "page_title": "Об этом переводе",
        "lang": "ru",
        "toc_start": "Начало книги",
        "book_fallback": "эта книга",
        "author_fallback": "неизвестный автор",
        "intro": "Это издание {title} автора {author} было создано автоматически с использованием искусственного интеллекта.",
        "production_details": "Сведения о производстве",
        "source_language": "Исходный язык:",
        "target_language": "Целевой язык:",
        "created": "Создано:",
        "translation": "Перевод",
        "polish": "Редактура",
        "model": "Модель:",
        "mode": "Режим:",
        "glossary": "Глоссарий:",
        "intensity": "Интенсивность:",
        "temperature": "Температура:",
        "runtime": "Время выполнения:",
        "summary": "Итоги",
        "total_runtime": "Общее время:",
        "chapters_translated": "Переведено глав:",
        "chapters_of": "из",
        "sections_preserved": "Разделы сохранены:",
        "in_source_language": "(на исходном языке)",
        "human_edits": "Отредактировано вручную:",
        "human_edits_value": "{paragraphs} абзацев в {chapters} главах",
        "human_edits_value_one": "1 абзац",
        "cost": "Стоимость:",
        "tokens": "Токены:",
        "tokens_in": "вход",
        "tokens_out": "выход",
        "cache": "Кэш:",
        "cache_read": "прочитано",
        "cache_written": "записано",
        "cache_saved": "сохранено",
        "auto_norm": "Авто-нормализация:",
        "auto_norm_failed": "ошибка — запустите инструмент вручную при необходимости",
        "auto_norm_no_source": "пропущено (исходный файл недоступен — запустите backfill вручную)",
        "auto_norm_count": "{count} звёздочек исправлено по источнику",
        "seconds": "секунд",
        "second": "секунда",
        "minutes": "минут",
        "minute": "минута",
        "hours": "часов",
        "hour": "час",
    },
    "Italian": {
        "page_title": "Informazioni su questa traduzione",
        "lang": "it",
        "toc_start": "Inizio del libro",
        "book_fallback": "questo libro",
        "author_fallback": "autore sconosciuto",
        "intro": "Questa edizione di {title} di {author} è stata prodotta automaticamente con l'ausilio dell'intelligenza artificiale.",
        "production_details": "Dettagli di produzione",
        "source_language": "Lingua originale:",
        "target_language": "Lingua di destinazione:",
        "created": "Creato:",
        "translation": "Traduzione",
        "polish": "Revisione",
        "model": "Modello:",
        "mode": "Modalità:",
        "glossary": "Glossario:",
        "intensity": "Intensità:",
        "temperature": "Temperatura:",
        "runtime": "Tempo di esecuzione:",
        "summary": "Riepilogo",
        "total_runtime": "Tempo totale:",
        "chapters_translated": "Capitoli tradotti:",
        "chapters_of": "di",
        "sections_preserved": "Sezioni preservate:",
        "in_source_language": "(nella lingua originale)",
        "human_edits": "Modificato a mano:",
        "human_edits_value": "{paragraphs} paragrafi in {chapters} capitoli",
        "human_edits_value_one": "1 paragrafo",
        "cost": "Costo:",
        "tokens": "Token:",
        "tokens_in": "input",
        "tokens_out": "output",
        "cache": "Cache:",
        "cache_read": "letto",
        "cache_written": "creato",
        "cache_saved": "risparmiato",
        "auto_norm": "Auto-normalizzazione:",
        "auto_norm_failed": "fallita — eseguire lo strumento manualmente se necessario",
        "auto_norm_no_source": "ignorata (file sorgente non disponibile — eseguire il backfill manualmente)",
        "auto_norm_count": "{count} asterischi corretti rispetto alla fonte",
        "seconds": "secondi",
        "second": "secondo",
        "minutes": "minuti",
        "minute": "minuto",
        "hours": "ore",
        "hour": "ora",
    },
    # machine-translated, pending native review
    "Japanese": {
        "page_title": "この翻訳について",
        "lang": "ja",
        "toc_start": "本の始まり",
        "book_fallback": "この本",
        "author_fallback": "著者不明",
        "intro": "{author}による{title}のこの版は、人工知能を使用して自動的に制作されました。",
        "production_details": "制作詳細",
        "source_language": "原語：",
        "target_language": "翻訳先言語：",
        "created": "作成日：",
        "translation": "翻訳",
        "polish": "校閲",
        "model": "モデル：",
        "mode": "モード：",
        "glossary": "用語集：",
        "intensity": "強度：",
        "temperature": "温度：",
        "runtime": "実行時間：",
        "summary": "概要",
        "total_runtime": "総実行時間：",
        "chapters_translated": "翻訳済み章数：",
        "chapters_of": "/",
        "sections_preserved": "保持されたセクション：",
        "in_source_language": "（原語のまま）",
        "human_edits": "手作業による編集：",
        "human_edits_value": "{chapters}章で{paragraphs}段落",
        "human_edits_value_one": "1段落",
        "cost": "費用：",
        "tokens": "トークン：",
        "tokens_in": "入力",
        "tokens_out": "出力",
        "cache": "キャッシュ：",
        "cache_read": "読み込み",
        "cache_written": "書き込み",
        "cache_saved": "節約",
        "auto_norm": "自動正規化：",
        "auto_norm_failed": "失敗 — 必要に応じて手動でツールを実行してください",
        "auto_norm_no_source": "スキップ（ソースファイルが利用できません — 手動でバックフィルを実行してください）",
        "auto_norm_count": "ソースに対して{count}個のアスタリスクを修正",
        "seconds": "秒",
        "second": "秒",
        "minutes": "分",
        "minute": "分",
        "hours": "時間",
        "hour": "時間",
    },
    # machine-translated, pending native review
    # machine-translated, pending native review
    "Korean": {
        "page_title": "이 번역에 대하여",
        "lang": "ko",
        "toc_start": "책의 시작",
        "book_fallback": "이 책",
        "author_fallback": "저자 미상",
        "intro": "{author}의 {title} 이 판은 인공 지능을 사용하여 자동으로 제작되었습니다.",
        "production_details": "제작 세부 정보",
        "source_language": "원본 언어:",
        "target_language": "대상 언어:",
        "created": "제작일:",
        "translation": "번역",
        "polish": "교정",
        "model": "모델:",
        "mode": "모드:",
        "glossary": "용어집:",
        "intensity": "강도:",
        "temperature": "온도:",
        "runtime": "실행 시간:",
        "summary": "요약",
        "total_runtime": "총 실행 시간:",
        "chapters_translated": "번역된 챕터:",
        "chapters_of": "/",
        "sections_preserved": "보존된 섹션:",
        "in_source_language": "(원본 언어로)",
        "human_edits": "직접 편집:",
        "human_edits_value": "{chapters}개 챕터에서 {paragraphs}개 단락",
        "human_edits_value_one": "1개 단락",
        "cost": "비용:",
        "tokens": "토큰:",
        "tokens_in": "입력",
        "tokens_out": "출력",
        "cache": "캐시:",
        "cache_read": "읽음",
        "cache_written": "작성됨",
        "cache_saved": "절약됨",
        "auto_norm": "자동 정규화:",
        "auto_norm_failed": "실패 — 필요한 경우 도구를 수동으로 실행하세요",
        "auto_norm_no_source": "건너뜀 (소스 파일을 사용할 수 없음 — 백필을 수동으로 실행하세요)",
        "auto_norm_count": "소스 대비 {count}개의 별표 수정",
        "seconds": "초",
        "second": "초",
        "minutes": "분",
        "minute": "분",
        "hours": "시간",
        "hour": "시간",
    },
    "Dutch": {
        "page_title": "Over deze vertaling",
        "lang": "nl",
        "toc_start": "Begin van het boek",
        "book_fallback": "dit boek",
        "author_fallback": "onbekende auteur",
        "intro": "Deze uitgave van {title} van {author} is automatisch geproduceerd met behulp van kunstmatige intelligentie.",
        "production_details": "Productiedetails",
        "source_language": "Brontaal:",
        "target_language": "Doeltaal:",
        "created": "Gemaakt:",
        "translation": "Vertaling",
        "polish": "Verfijning",
        "model": "Model:",
        "mode": "Modus:",
        "glossary": "Woordenlijst:",
        "intensity": "Intensiteit:",
        "temperature": "Temperatuur:",
        "runtime": "Looptijd:",
        "summary": "Samenvatting",
        "total_runtime": "Totale looptijd:",
        "chapters_translated": "Hoofdstukken vertaald:",
        "chapters_of": "van",
        "sections_preserved": "Secties bewaard:",
        "in_source_language": "(in de brontaal)",
        "human_edits": "Handmatig bewerkt:",
        "human_edits_value": "{paragraphs} alinea's in {chapters} hoofdstukken",
        "human_edits_value_one": "1 alinea",
        "cost": "Kosten:",
        "tokens": "Tokens:",
        "tokens_in": "in",
        "tokens_out": "uit",
        "cache": "Cache:",
        "cache_read": "gelezen",
        "cache_written": "geschreven",
        "cache_saved": "bespaard",
        "auto_norm": "Automatische normalisatie:",
        "auto_norm_failed": "mislukt — voer het hulpmiddel handmatig uit indien nodig",
        "auto_norm_no_source": "overgeslagen (bronbestand niet beschikbaar — voer handmatige backfill uit indien nodig)",
        "auto_norm_count": "{count} asterisken gecorrigeerd tegen de bron",
        "seconds": "seconden",
        "second": "seconde",
        "minutes": "minuten",
        "minute": "minuut",
        "hours": "uren",
        "hour": "uur",
    },
    # machine-translated, pending native review
    "Finnish": {
        "page_title": "Tietoa tästä käännöksestä",
        "lang": "fi",
        "toc_start": "Kirjan alku",
        "book_fallback": "tämä kirja",
        "author_fallback": "tuntematon tekijä",
        "intro": "Tämä {author}in kirjoittaman {title}-teoksen painos on tuotettu automaattisesti tekoälyn avulla.",
        "production_details": "Tuotantotiedot",
        "source_language": "Lähdekieli:",
        "target_language": "Kohdekieli:",
        "created": "Luotu:",
        "translation": "Käännös",
        "polish": "Viimeistely",
        "model": "Malli:",
        "mode": "Tila:",
        "glossary": "Sanasto:",
        "intensity": "Intensiteetti:",
        "temperature": "Lämpötila:",
        "runtime": "Ajoaika:",
        "summary": "Yhteenveto",
        "total_runtime": "Kokonaisajoaika:",
        "chapters_translated": "Käännetyt luvut:",
        "chapters_of": "/",
        "sections_preserved": "Säilytetyt osiot:",
        "in_source_language": "(lähdekielellä)",
        "human_edits": "Käsin muokattu:",
        "human_edits_value": "{paragraphs} kappaletta {chapters} luvussa",
        "human_edits_value_one": "1 kappale",
        "cost": "Hinta:",
        "tokens": "Tokenit:",
        "tokens_in": "sisään",
        "tokens_out": "ulos",
        "cache": "Välimuisti:",
        "cache_read": "luettu",
        "cache_written": "kirjoitettu",
        "cache_saved": "säästetty",
        "auto_norm": "Automaattinormalisointi:",
        "auto_norm_failed": "epäonnistui — suorita työkalu manuaalisesti tarvittaessa",
        "auto_norm_no_source": "ohitettu (lähdetiedosto ei saatavilla — suorita backfill manuaalisesti tarvittaessa)",
        "auto_norm_count": "{count} tähteä korjattu lähteen mukaan",
        "seconds": "sekuntia",
        "second": "sekunti",
        "minutes": "minuuttia",
        "minute": "minuutti",
        "hours": "tuntia",
        "hour": "tunti",
    },
    # machine-translated, pending native review
    "Mandarin (Simplified)": {
        "page_title": "关于本译文",
        "lang": "zh-Hans",
        "toc_start": "全书开始",
        "book_fallback": "本书",
        "author_fallback": "佚名",
        "intro": "{author}所著《{title}》的本版本由人工智能自动生成。",
        "production_details": "制作详情",
        "source_language": "源语言：",
        "target_language": "目标语言：",
        "created": "创建时间：",
        "translation": "翻译",
        "polish": "润色",
        "model": "模型：",
        "mode": "模式：",
        "glossary": "词汇表：",
        "intensity": "强度：",
        "temperature": "温度：",
        "runtime": "运行时间：",
        "summary": "摘要",
        "total_runtime": "总运行时间：",
        "chapters_translated": "已翻译章节：",
        "chapters_of": "/",
        "sections_preserved": "保留章节：",
        "in_source_language": "（原语言）",
        "human_edits": "手动编辑：",
        "human_edits_value": "{chapters} 章中的 {paragraphs} 个段落",
        "human_edits_value_one": "1 个段落",
        "cost": "费用：",
        "tokens": "令牌：",
        "tokens_in": "输入",
        "tokens_out": "输出",
        "cache": "缓存：",
        "cache_read": "已读取",
        "cache_written": "已写入",
        "cache_saved": "已节省",
        "auto_norm": "自动规范化：",
        "auto_norm_failed": "失败——如需要请手动运行工具",
        "auto_norm_no_source": "跳过（源文件不可用——如需要请手动运行回填）",
        "auto_norm_count": "已根据来源更正{count}个星号",
        "seconds": "秒",
        "second": "秒",
        "minutes": "分钟",
        "minute": "分钟",
        "hours": "小时",
        "hour": "小时",
    },
    # Taiwan/Hong Kong normative Traditional Chinese, not a character conversion
    # of the Simplified block above. The lexical splits are the reason the entry
    # exists at all: 快取/缓存 (cache), 檔案/文件 (file), 執行/运行 (run),
    # 人工智慧/人工智能 (AI), 正規化/规范化 (normalise), 建立/创建 (create),
    # 詞元/令牌 (token). Converting characters alone would have shipped Mainland
    # vocabulary in Traditional glyphs, which reads as a bad translation.
    "Mandarin (Traditional)": {
        "page_title": "關於本譯本",
        "lang": "zh-Hant",
        "toc_start": "全書開始",
        "book_fallback": "本書",
        "author_fallback": "佚名",
        "intro": "{author}所著《{title}》的本版本由人工智慧自動製作。",
        "production_details": "製作詳情",
        "source_language": "原文語言：",
        "target_language": "目標語言：",
        "created": "建立時間：",
        "translation": "翻譯",
        "polish": "潤稿",
        "model": "模型：",
        "mode": "模式：",
        "glossary": "詞彙表：",
        "intensity": "強度：",
        "temperature": "溫度：",
        "runtime": "執行時間：",
        "summary": "摘要",
        "total_runtime": "總執行時間：",
        "chapters_translated": "已翻譯章節：",
        "chapters_of": "/",
        "sections_preserved": "保留章節：",
        "in_source_language": "（原文語言）",
        "human_edits": "手動編輯：",
        "human_edits_value": "{chapters} 章中的 {paragraphs} 個段落",
        "human_edits_value_one": "1 個段落",
        "cost": "費用：",
        "tokens": "詞元：",
        "tokens_in": "輸入",
        "tokens_out": "輸出",
        "cache": "快取：",
        "cache_read": "已讀取",
        "cache_written": "已寫入",
        "cache_saved": "已節省",
        "auto_norm": "自動正規化：",
        "auto_norm_failed": "失敗——如有需要請手動執行工具",
        "auto_norm_no_source": "已略過（來源檔案無法使用——如有需要請手動執行回填）",
        "auto_norm_count": "已依來源修正 {count} 個星號",
        "seconds": "秒",
        "second": "秒",
        "minutes": "分鐘",
        "minute": "分鐘",
        "hours": "小時",
        "hour": "小時",
    },
    # machine-translated, pending native review
    "Romanian": {
        "page_title": "Despre această traducere",
        "lang": "ro",
        "toc_start": "Începutul cărții",
        "book_fallback": "această carte",
        "author_fallback": "autor necunoscut",
        "intro": "Această ediție a cărții {title} de {author} a fost produsă automat cu ajutorul inteligenței artificiale.",
        "production_details": "Detalii de producție",
        "source_language": "Limba sursă:",
        "target_language": "Limba țintă:",
        "created": "Creat:",
        "translation": "Traducere",
        "polish": "Rafinare",
        "model": "Model:",
        "mode": "Mod:",
        "glossary": "Glosar:",
        "intensity": "Intensitate:",
        "temperature": "Temperatură:",
        "runtime": "Timp de execuție:",
        "summary": "Rezumat",
        "total_runtime": "Timp total de execuție:",
        "chapters_translated": "Capitole traduse:",
        "chapters_of": "din",
        "sections_preserved": "Secțiuni păstrate:",
        "in_source_language": "(în limba sursă)",
        "human_edits": "Editat manual:",
        "human_edits_value": "{paragraphs} paragrafe în {chapters} capitole",
        "human_edits_value_one": "1 paragraf",
        "cost": "Cost:",
        "tokens": "Token-uri:",
        "tokens_in": "intrare",
        "tokens_out": "ieșire",
        "cache": "Cache:",
        "cache_read": "citit",
        "cache_written": "scris",
        "cache_saved": "economisit",
        "auto_norm": "Auto-normalizare:",
        "auto_norm_failed": "eșuat — rulați instrumentul manual dacă este necesar",
        "auto_norm_no_source": "omis (fișier sursă indisponibil — rulați backfill manual dacă este necesar)",
        "auto_norm_count": "{count} asteriscuri corectate față de sursă",
        "seconds": "secunde",
        "second": "secundă",
        "minutes": "minute",
        "minute": "minut",
        "hours": "ore",
        "hour": "oră",
    },
    # machine-translated, pending native review
    "Greek": {
        "page_title": "Σχετικά με αυτή τη μετάφραση",
        "lang": "el",
        "toc_start": "Αρχή του βιβλίου",
        "book_fallback": "αυτό το βιβλίο",
        "author_fallback": "άγνωστος συγγραφέας",
        "intro": "Αυτή η έκδοση του {title} από τον/την {author} παρήχθη αυτόματα με τη χρήση τεχνητής νοημοσύνης.",
        "production_details": "Λεπτομέρειες παραγωγής",
        "source_language": "Γλώσσα πηγής:",
        "target_language": "Γλώσσα στόχου:",
        "created": "Δημιουργήθηκε:",
        "translation": "Μετάφραση",
        "polish": "Γυάλισμα",
        "model": "Μοντέλο:",
        "mode": "Λειτουργία:",
        "glossary": "Γλωσσάριο:",
        "intensity": "Ένταση:",
        "temperature": "Θερμοκρασία:",
        "runtime": "Χρόνος εκτέλεσης:",
        "summary": "Περίληψη",
        "total_runtime": "Συνολικός χρόνος εκτέλεσης:",
        "chapters_translated": "Κεφάλαια που μεταφράστηκαν:",
        "chapters_of": "από",
        "sections_preserved": "Ενότητες που διατηρήθηκαν:",
        "in_source_language": "(στη γλώσσα πηγής)",
        "human_edits": "Επεξεργασία με το χέρι:",
        "human_edits_value": "{paragraphs} παράγραφοι σε {chapters} κεφάλαια",
        "human_edits_value_one": "1 παράγραφος",
        "cost": "Κόστος:",
        "tokens": "Μάρκες:",
        "tokens_in": "είσοδος",
        "tokens_out": "έξοδος",
        "cache": "Κρυφή μνήμη:",
        "cache_read": "διαβάστηκε",
        "cache_written": "γράφτηκε",
        "cache_saved": "εξοικονομήθηκε",
        "auto_norm": "Αυτόματη κανονικοποίηση:",
        "auto_norm_failed": "απέτυχε — εκτελέστε το εργαλείο χειροκίνητα εάν χρειάζεται",
        "auto_norm_no_source": "παραλείφθηκε (το αρχείο πηγής δεν είναι διαθέσιμο — εκτελέστε το backfill χειροκίνητα εάν χρειάζεται)",
        "auto_norm_count": "{count} αστερίσκοι διορθώθηκαν με βάση την πηγή",
        "seconds": "δευτερόλεπτα",
        "second": "δευτερόλεπτο",
        "minutes": "λεπτά",
        "minute": "λεπτό",
        "hours": "ώρες",
        "hour": "ώρα",
    },
    # machine-translated, pending native review
    "Bulgarian": {
        "page_title": "За този превод",
        "lang": "bg",
        "toc_start": "Начало на книгата",
        "book_fallback": "тази книга",
        "author_fallback": "неизвестен автор",
        "intro": "Това издание на {title} от {author} беше произведено автоматично с помощта на изкуствен интелект.",
        "production_details": "Производствени детайли",
        "source_language": "Изходен език:",
        "target_language": "Целеви език:",
        "created": "Създадено:",
        "translation": "Превод",
        "polish": "Шлифоване",
        "model": "Модел:",
        "mode": "Режим:",
        "glossary": "Речник:",
        "intensity": "Интензитет:",
        "temperature": "Температура:",
        "runtime": "Времетраене:",
        "summary": "Обобщение",
        "total_runtime": "Общо времетраене:",
        "chapters_translated": "Преведени глави:",
        "chapters_of": "от",
        "sections_preserved": "Запазени секции:",
        "in_source_language": "(на изходния език)",
        "human_edits": "Ръчно редактирано:",
        "human_edits_value": "{paragraphs} абзаца в {chapters} глави",
        "human_edits_value_one": "1 абзац",
        "cost": "Цена:",
        "tokens": "Токени:",
        "tokens_in": "вход",
        "tokens_out": "изход",
        "cache": "Кеш:",
        "cache_read": "прочетено",
        "cache_written": "записано",
        "cache_saved": "спестено",
        "auto_norm": "Авто-нормализация:",
        "auto_norm_failed": "неуспешно — стартирайте инструмента ръчно при необходимост",
        "auto_norm_no_source": "пропуснато (изходният файл е недостъпен — стартирайте backfill ръчно при необходимост)",
        "auto_norm_count": "{count} звездички коригирани спрямо оригинала",
        "seconds": "секунди",
        "second": "секунда",
        "minutes": "минути",
        "minute": "минута",
        "hours": "часа",
        "hour": "час",
    },
    # machine-translated, pending native review
    "Slovak": {
        "page_title": "O tomto preklade",
        "lang": "sk",
        "toc_start": "Začiatok knihy",
        "book_fallback": "táto kniha",
        "author_fallback": "neznámy autor",
        "intro": "Toto vydanie {title} od {author} bolo automaticky vytvorené pomocou umelej inteligencie.",
        "production_details": "Podrobnosti o produkcii",
        "source_language": "Zdrojový jazyk:",
        "target_language": "Cieľový jazyk:",
        "created": "Vytvorené:",
        "translation": "Preklad",
        "polish": "Leštenie",
        "model": "Model:",
        "mode": "Režim:",
        "glossary": "Slovník:",
        "intensity": "Intenzita:",
        "temperature": "Teplota:",
        "runtime": "Doba behu:",
        "summary": "Súhrn",
        "total_runtime": "Celková doba behu:",
        "chapters_translated": "Preložené kapitoly:",
        "chapters_of": "z",
        "sections_preserved": "Zachované časti:",
        "in_source_language": "(v zdrojovom jazyku)",
        "human_edits": "Ručne upravené:",
        "human_edits_value": "{paragraphs} odsekov v {chapters} kapitolách",
        "human_edits_value_one": "1 odsek",
        "cost": "Náklady:",
        "tokens": "Tokeny:",
        "tokens_in": "vstup",
        "tokens_out": "výstup",
        "cache": "Vyrovnávacia pamäť:",
        "cache_read": "prečítané",
        "cache_written": "zapísané",
        "cache_saved": "ušetrené",
        "auto_norm": "Auto-normalizácia:",
        "auto_norm_failed": "zlyhala — v prípade potreby spustite nástroj ručne",
        "auto_norm_no_source": "preskočená (zdrojový súbor nie je k dispozícii — v prípade potreby spustite backfill ručne)",
        "auto_norm_count": "{count} hviezdičiek opravených oproti zdroju",
        "seconds": "sekundy",
        "second": "sekunda",
        "minutes": "minúty",
        "minute": "minúta",
        "hours": "hodiny",
        "hour": "hodina",
    },
    # machine-translated, pending native review
    "Slovenian": {
        "page_title": "O tem prevodu",
        "lang": "sl",
        "toc_start": "Začetek knjige",
        "book_fallback": "ta knjiga",
        "author_fallback": "neznan avtor",
        "intro": "Ta izdaja {title} avtorja {author} je bila samodejno ustvarjena z uporabo umetne inteligence.",
        "production_details": "Podrobnosti o produkciji",
        "source_language": "Izvorni jezik:",
        "target_language": "Ciljni jezik:",
        "created": "Ustvarjeno:",
        "translation": "Prevod",
        "polish": "Poliranje",
        "model": "Model:",
        "mode": "Način:",
        "glossary": "Glosar:",
        "intensity": "Intenzivnost:",
        "temperature": "Temperatura:",
        "runtime": "Čas izvajanja:",
        "summary": "Povzetek",
        "total_runtime": "Skupni čas izvajanja:",
        "chapters_translated": "Prevedena poglavja:",
        "chapters_of": "od",
        "sections_preserved": "Ohranjena poglavja:",
        "in_source_language": "(v izvornem jeziku)",
        "human_edits": "Ročno urejeno:",
        "human_edits_value": "{paragraphs} odstavkov v {chapters} poglavjih",
        "human_edits_value_one": "1 odstavek",
        "cost": "Strošek:",
        "tokens": "Žetoni:",
        "tokens_in": "vhod",
        "tokens_out": "izhod",
        "cache": "Predpomnilnik:",
        "cache_read": "prebrano",
        "cache_written": "zapisano",
        "cache_saved": "prihranjen",
        "auto_norm": "Samodejna normalizacija:",
        "auto_norm_failed": "neuspešno — po potrebi zaženite orodje ročno",
        "auto_norm_no_source": "preskočeno (izvorna datoteka ni na voljo — po potrebi zaženite backfill ročno)",
        "auto_norm_count": "{count} zvezdic popravljenih glede na vir",
        "seconds": "sekunde",
        "second": "sekunda",
        "minutes": "minute",
        "minute": "minuta",
        "hours": "ure",
        "hour": "ura",
    },
    # machine-translated, pending native review
    "Croatian": {
        "page_title": "O ovom prijevodu",
        "lang": "hr",
        "toc_start": "Početak knjige",
        "book_fallback": "ova knjiga",
        "author_fallback": "nepoznati autor",
        "intro": "Ovo izdanje knjige {title} autora {author} automatski je izrađeno uz pomoć umjetne inteligencije.",
        "production_details": "Detalji produkcije",
        "source_language": "Izvorni jezik:",
        "target_language": "Ciljni jezik:",
        "created": "Izrađeno:",
        "translation": "Prijevod",
        "polish": "Poliranje",
        "model": "Model:",
        "mode": "Način:",
        "glossary": "Rječnik:",
        "intensity": "Intenzitet:",
        "temperature": "Temperatura:",
        "runtime": "Vrijeme izvođenja:",
        "summary": "Sažetak",
        "total_runtime": "Ukupno vrijeme izvođenja:",
        "chapters_translated": "Prevedena poglavlja:",
        "chapters_of": "od",
        "sections_preserved": "Očuvani dijelovi:",
        "in_source_language": "(na izvornom jeziku)",
        "human_edits": "Ručno uređeno:",
        "human_edits_value": "{paragraphs} odlomaka u {chapters} poglavlja",
        "human_edits_value_one": "1 odlomak",
        "cost": "Trošak:",
        "tokens": "Tokeni:",
        "tokens_in": "ulaz",
        "tokens_out": "izlaz",
        "cache": "Predmemorija:",
        "cache_read": "pročitano",
        "cache_written": "zapisano",
        "cache_saved": "uštedeno",
        "auto_norm": "Automatska normalizacija:",
        "auto_norm_failed": "neuspješno — po potrebi pokrenite alat ručno",
        "auto_norm_no_source": "preskočeno (izvorna datoteka nije dostupna — po potrebi pokrenite backfill ručno)",
        "auto_norm_count": "{count} zvjezdica ispravljeno prema izvoru",
        "seconds": "sekunde",
        "second": "sekunda",
        "minutes": "minute",
        "minute": "minuta",
        "hours": "sati",
        "hour": "sat",
    },
    # machine-translated, pending native review
    "Lithuanian": {
        "page_title": "Apie šį vertimą",
        "lang": "lt",
        "toc_start": "Knygos pradžia",
        "book_fallback": "ši knyga",
        "author_fallback": "nežinomas autorius",
        "intro": "Šis {author} parašytos knygos {title} leidimas buvo automatiškai sukurtas naudojant dirbtinį intelektą.",
        "production_details": "Gamybos detalės",
        "source_language": "Šaltinio kalba:",
        "target_language": "Tikslinė kalba:",
        "created": "Sukurta:",
        "translation": "Vertimas",
        "polish": "Tobulinimas",
        "model": "Modelis:",
        "mode": "Režimas:",
        "glossary": "Žodynas:",
        "intensity": "Intensyvumas:",
        "temperature": "Temperatūra:",
        "runtime": "Vykdymo laikas:",
        "summary": "Santrauka",
        "total_runtime": "Bendras vykdymo laikas:",
        "chapters_translated": "Išversti skyriai:",
        "chapters_of": "iš",
        "sections_preserved": "Išsaugoti skyriai:",
        "in_source_language": "(šaltinio kalba)",
        "human_edits": "Redaguota ranka:",
        "human_edits_value": "{paragraphs} pastraipų {chapters} skyriuose",
        "human_edits_value_one": "1 pastraipa",
        "cost": "Kaina:",
        "tokens": "Žetonai:",
        "tokens_in": "įvestis",
        "tokens_out": "išvestis",
        "cache": "Talpykla:",
        "cache_read": "perskaičiuota",
        "cache_written": "įrašyta",
        "cache_saved": "sutaupyta",
        "auto_norm": "Automatinis normalizavimas:",
        "auto_norm_failed": "nepavyko — jei reikia, paleiskite įrankį rankiniu būdu",
        "auto_norm_no_source": "praleista (šaltinio failas nepasiekiamas — jei reikia, paleiskite backfill rankiniu būdu)",
        "auto_norm_count": "{count} žvaigždučių pataisyta pagal šaltinį",
        "seconds": "sekundės",
        "second": "sekundė",
        "minutes": "minutės",
        "minute": "minutė",
        "hours": "valandos",
        "hour": "valanda",
    },
    # machine-translated, pending native review
    "Latvian": {
        "page_title": "Par šo tulkojumu",
        "lang": "lv",
        "toc_start": "Grāmatas sākums",
        "book_fallback": "šī grāmata",
        "author_fallback": "nezināms autors",
        "intro": "Šis {author} rakstītās grāmatas {title} izdevums tika automātiski sagatavots, izmantojot mākslīgo intelektu.",
        "production_details": "Ražošanas detaļas",
        "source_language": "Avota valoda:",
        "target_language": "Mērķa valoda:",
        "created": "Izveidots:",
        "translation": "Tulkojums",
        "polish": "Pulēšana",
        "model": "Modelis:",
        "mode": "Režīms:",
        "glossary": "Glosārijs:",
        "intensity": "Intensitāte:",
        "temperature": "Temperatūra:",
        "runtime": "Izpildes laiks:",
        "summary": "Kopsavilkums",
        "total_runtime": "Kopējais izpildes laiks:",
        "chapters_translated": "Tulkotās nodaļas:",
        "chapters_of": "no",
        "sections_preserved": "Saglabātās sadaļas:",
        "in_source_language": "(avota valodā)",
        "human_edits": "Rediģēts ar roku:",
        "human_edits_value": "{paragraphs} rindkopas {chapters} nodaļās",
        "human_edits_value_one": "1 rindkopa",
        "cost": "Izmaksas:",
        "tokens": "Žetoni:",
        "tokens_in": "ievade",
        "tokens_out": "izvade",
        "cache": "Kešatmiņa:",
        "cache_read": "izlasīts",
        "cache_written": "ierakstīts",
        "cache_saved": "ietaupīts",
        "auto_norm": "Automātiskā normalizācija:",
        "auto_norm_failed": "neizdevās — ja nepieciešams, palaidiet rīku manuāli",
        "auto_norm_no_source": "izlaista (avota fails nav pieejams — ja nepieciešams, palaidiet backfill manuāli)",
        "auto_norm_count": "{count} zvaigznītes labotas pret avotu",
        "seconds": "sekundes",
        "second": "sekunde",
        "minutes": "minūtes",
        "minute": "minūte",
        "hours": "stundas",
        "hour": "stunda",
    },
    # machine-translated, pending native review
    "Estonian": {
        "page_title": "Selle tõlke kohta",
        "lang": "et",
        "toc_start": "Raamatu algus",
        "book_fallback": "see raamat",
        "author_fallback": "tundmatu autor",
        "intro": "See {author} kirjutatud raamatu {title} väljaanne toodeti automaatselt tehisintellekti abil.",
        "production_details": "Tootmisandmed",
        "source_language": "Lähtekeel:",
        "target_language": "Sihtkeel:",
        "created": "Loodud:",
        "translation": "Tõlge",
        "polish": "Lihvimine",
        "model": "Mudel:",
        "mode": "Režiim:",
        "glossary": "Sõnastik:",
        "intensity": "Intensiivsus:",
        "temperature": "Temperatuur:",
        "runtime": "Käitusaeg:",
        "summary": "Kokkuvõte",
        "total_runtime": "Kogu käitusaeg:",
        "chapters_translated": "Tõlgitud peatükid:",
        "chapters_of": "/",
        "sections_preserved": "Säilinud jaotised:",
        "in_source_language": "(lähteekeeles)",
        "human_edits": "Käsitsi toimetatud:",
        "human_edits_value": "{paragraphs} lõiku {chapters} peatükis",
        "human_edits_value_one": "1 lõik",
        "cost": "Maksumus:",
        "tokens": "Märgid:",
        "tokens_in": "sisse",
        "tokens_out": "välja",
        "cache": "Vahemälu:",
        "cache_read": "loetud",
        "cache_written": "kirjutatud",
        "cache_saved": "säästetud",
        "auto_norm": "Automaatne normaliseerimine:",
        "auto_norm_failed": "ebaõnnestus — käivitage tööriist vajadusel käsitsi",
        "auto_norm_no_source": "vahele jäetud (lähtefail pole saadaval — käivitage backfill vajadusel käsitsi)",
        "auto_norm_count": "{count} tärni parandatud allika suhtes",
        "seconds": "sekundit",
        "second": "sekund",
        "minutes": "minutit",
        "minute": "minut",
        "hours": "tundi",
        "hour": "tund",
    },
    # machine-translated, pending native review
    "Catalan": {
        "page_title": "Sobre aquesta traducció",
        "lang": "ca",
        "toc_start": "Inici del llibre",
        "book_fallback": "aquest llibre",
        "author_fallback": "autor desconegut",
        "intro": "Aquesta edició de {title} per {author} s'ha produït automàticament amb intel·ligència artificial.",
        "production_details": "Detalls de producció",
        "source_language": "Llengua d'origen:",
        "target_language": "Llengua de destinació:",
        "created": "Creat:",
        "translation": "Traducció",
        "polish": "Poliment",
        "model": "Model:",
        "mode": "Mode:",
        "glossary": "Glossari:",
        "intensity": "Intensitat:",
        "temperature": "Temperatura:",
        "runtime": "Temps d'execució:",
        "summary": "Resum",
        "total_runtime": "Temps total d'execució:",
        "chapters_translated": "Capítols traduïts:",
        "chapters_of": "de",
        "sections_preserved": "Seccions preservades:",
        "in_source_language": "(en la llengua d'origen)",
        "human_edits": "Editat a mà:",
        "human_edits_value": "{paragraphs} paràgrafs en {chapters} capítols",
        "human_edits_value_one": "1 paràgraf",
        "cost": "Cost:",
        "tokens": "Tokens:",
        "tokens_in": "entrada",
        "tokens_out": "sortida",
        "cache": "Memòria cau:",
        "cache_read": "llegit",
        "cache_written": "escrit",
        "cache_saved": "estalviat",
        "auto_norm": "Autonormalització:",
        "auto_norm_failed": "ha fallat — executeu l'eina manualment si cal",
        "auto_norm_no_source": "omès (fitxer d'origen no disponible — executeu el backfill manualment si cal)",
        "auto_norm_count": "{count} asteriscs corregits respecte a l'original",
        "seconds": "segons",
        "second": "segon",
        "minutes": "minuts",
        "minute": "minut",
        "hours": "hores",
        "hour": "hora",
    },
    # machine-translated, pending native review
    "Malay": {
        "page_title": "Mengenai terjemahan ini",
        "lang": "ms",
        "toc_start": "Permulaan buku",
        "book_fallback": "buku ini",
        "author_fallback": "pengarang tidak diketahui",
        "intro": "Edisi {title} oleh {author} ini dihasilkan secara automatik menggunakan kecerdasan buatan.",
        "production_details": "Butiran pengeluaran",
        "source_language": "Bahasa sumber:",
        "target_language": "Bahasa sasaran:",
        "created": "Dicipta:",
        "translation": "Terjemahan",
        "polish": "Penggilap",
        "model": "Model:",
        "mode": "Mod:",
        "glossary": "Glosari:",
        "intensity": "Intensiti:",
        "temperature": "Suhu:",
        "runtime": "Masa jalan:",
        "summary": "Ringkasan",
        "total_runtime": "Jumlah masa jalan:",
        "chapters_translated": "Bab diterjemahkan:",
        "chapters_of": "daripada",
        "sections_preserved": "Bahagian dipelihara:",
        "in_source_language": "(dalam bahasa sumber)",
        "human_edits": "Disunting secara manual:",
        "human_edits_value": "{paragraphs} perenggan dalam {chapters} bab",
        "human_edits_value_one": "1 perenggan",
        "cost": "Kos:",
        "tokens": "Token:",
        "tokens_in": "masuk",
        "tokens_out": "keluar",
        "cache": "Cache:",
        "cache_read": "dibaca",
        "cache_written": "ditulis",
        "cache_saved": "disimpan",
        "auto_norm": "Auto-normalisasi:",
        "auto_norm_failed": "gagal — jalankan alat secara manual jika perlu",
        "auto_norm_no_source": "dilangkau (fail sumber tidak tersedia — jalankan backfill secara manual jika perlu)",
        "auto_norm_count": "{count} asterisk diperbetulkan berbanding sumber",
        "seconds": "saat",
        "second": "saat",
        "minutes": "minit",
        "minute": "minit",
        "hours": "jam",
        "hour": "jam",
    },
    # machine-translated, pending native review
    "Indonesian": {
        "page_title": "Tentang terjemahan ini",
        "lang": "id",
        "toc_start": "Awal buku",
        "book_fallback": "buku ini",
        "author_fallback": "pengarang tidak diketahui",
        "intro": "Edisi {title} oleh {author} ini diproduksi secara otomatis menggunakan kecerdasan buatan.",
        "production_details": "Detail produksi",
        "source_language": "Bahasa sumber:",
        "target_language": "Bahasa target:",
        "created": "Dibuat:",
        "translation": "Terjemahan",
        "polish": "Penghalusan",
        "model": "Model:",
        "mode": "Mode:",
        "glossary": "Glosarium:",
        "intensity": "Intensitas:",
        "temperature": "Suhu:",
        "runtime": "Waktu jalan:",
        "summary": "Ringkasan",
        "total_runtime": "Total waktu jalan:",
        "chapters_translated": "Bab diterjemahkan:",
        "chapters_of": "dari",
        "sections_preserved": "Bagian yang dipertahankan:",
        "in_source_language": "(dalam bahasa sumber)",
        "human_edits": "Disunting secara manual:",
        "human_edits_value": "{paragraphs} paragraf dalam {chapters} bab",
        "human_edits_value_one": "1 paragraf",
        "cost": "Biaya:",
        "tokens": "Token:",
        "tokens_in": "masuk",
        "tokens_out": "keluar",
        "cache": "Cache:",
        "cache_read": "dibaca",
        "cache_written": "ditulis",
        "cache_saved": "dihemat",
        "auto_norm": "Auto-normalisasi:",
        "auto_norm_failed": "gagal — jalankan alat secara manual jika perlu",
        "auto_norm_no_source": "dilewati (file sumber tidak tersedia — jalankan backfill secara manual jika perlu)",
        "auto_norm_count": "{count} tanda bintang diperbaiki terhadap sumber",
        "seconds": "detik",
        "second": "detik",
        "minutes": "menit",
        "minute": "menit",
        "hours": "jam",
        "hour": "jam",
    },
    # machine-translated, pending native review
    "Vietnamese": {
        "page_title": "Về bản dịch này",
        "lang": "vi",
        "toc_start": "Phần đầu sách",
        "book_fallback": "cuốn sách này",
        "author_fallback": "tác giả không xác định",
        "intro": "Phiên bản {title} của {author} này được tạo ra tự động bằng trí tuệ nhân tạo.",
        "production_details": "Chi tiết sản xuất",
        "source_language": "Ngôn ngữ nguồn:",
        "target_language": "Ngôn ngữ đích:",
        "created": "Đã tạo:",
        "translation": "Dịch thuật",
        "polish": "Đánh bóng",
        "model": "Mô hình:",
        "mode": "Chế độ:",
        "glossary": "Bảng chú giải:",
        "intensity": "Cường độ:",
        "temperature": "Nhiệt độ:",
        "runtime": "Thời gian chạy:",
        "summary": "Tóm tắt",
        "total_runtime": "Tổng thời gian chạy:",
        "chapters_translated": "Chương đã dịch:",
        "chapters_of": "/",
        "sections_preserved": "Các phần được giữ nguyên:",
        "in_source_language": "(bằng ngôn ngữ nguồn)",
        "human_edits": "Chỉnh sửa thủ công:",
        "human_edits_value": "{paragraphs} đoạn văn trong {chapters} chương",
        "human_edits_value_one": "1 đoạn văn",
        "cost": "Chi phí:",
        "tokens": "Token:",
        "tokens_in": "vào",
        "tokens_out": "ra",
        "cache": "Bộ nhớ đệm:",
        "cache_read": "đã đọc",
        "cache_written": "đã ghi",
        "cache_saved": "đã tiết kiệm",
        "auto_norm": "Tự động chuẩn hóa:",
        "auto_norm_failed": "thất bại — chạy công cụ thủ công nếu cần",
        "auto_norm_no_source": "bỏ qua (tệp nguồn không khả dụng — chạy backfill thủ công nếu cần)",
        "auto_norm_count": "{count} dấu hoa thị đã được sửa theo nguồn",
        "seconds": "giây",
        "second": "giây",
        "minutes": "phút",
        "minute": "phút",
        "hours": "giờ",
        "hour": "giờ",
    },
    # machine-translated, pending native review
    "Hebrew": {
        "page_title": "אודות תרגום זה",
        "lang": "he",
        "toc_start": "תחילת הספר",
        "book_fallback": "ספר זה",
        "author_fallback": "מחבר לא ידוע",
        "intro": "מהדורה זו של {title} מאת {author} הופקה באופן אוטומטי באמצעות בינה מלאכותית.",
        "production_details": "פרטי הפקה",
        "source_language": "שפת מקור:",
        "target_language": "שפת יעד:",
        "created": "נוצר:",
        "translation": "תרגום",
        "polish": "ליטוש",
        "model": "מודל:",
        "mode": "מצב:",
        "glossary": "מילון מונחים:",
        "intensity": "עצימות:",
        "temperature": "טמפרטורה:",
        "runtime": "זמן ריצה:",
        "summary": "סיכום",
        "total_runtime": "זמן ריצה כולל:",
        "chapters_translated": "פרקים שתורגמו:",
        "chapters_of": "מתוך",
        "sections_preserved": "קטעים שנשמרו:",
        "in_source_language": "(בשפת המקור)",
        "human_edits": "נערך ידנית:",
        "human_edits_value": "{paragraphs} פסקאות ב-{chapters} פרקים",
        "human_edits_value_one": "פסקה אחת",
        "cost": "עלות:",
        "tokens": "אסימונים:",
        "tokens_in": "קלט",
        "tokens_out": "פלט",
        "cache": "מטמון:",
        "cache_read": "נקרא",
        "cache_written": "נכתב",
        "cache_saved": "נחסך",
        "auto_norm": "נורמליזציה אוטומטית:",
        "auto_norm_failed": "נכשל — הפעל את הכלי ידנית במידת הצורך",
        "auto_norm_no_source": "דולג (קובץ המקור אינו זמין — הפעל backfill ידנית במידת הצורך)",
        "auto_norm_count": "{count} כוכביות תוקנו לפי המקור",
        "seconds": "שניות",
        "second": "שנייה",
        "minutes": "דקות",
        "minute": "דקה",
        "hours": "שעות",
        "hour": "שעה",
    },
    # machine-translated, pending native review
    "Persian": {
        "page_title": "درباره این ترجمه",
        "lang": "fa",
        "toc_start": "آغاز کتاب",
        "book_fallback": "این کتاب",
        "author_fallback": "نویسنده ناشناس",
        "intro": "این نسخه از {title} اثر {author} به‌طور خودکار با استفاده از هوش مصنوعی تولید شده است.",
        "production_details": "جزئیات تولید",
        "source_language": "زبان مبدا:",
        "target_language": "زبان مقصد:",
        "created": "ساخته‌شده:",
        "translation": "ترجمه",
        "polish": "پردازش",
        "model": "مدل:",
        "mode": "حالت:",
        "glossary": "واژه‌نامه:",
        "intensity": "شدت:",
        "temperature": "دما:",
        "runtime": "زمان اجرا:",
        "summary": "خلاصه",
        "total_runtime": "کل زمان اجرا:",
        "chapters_translated": "فصل‌های ترجمه‌شده:",
        "chapters_of": "از",
        "sections_preserved": "بخش‌های حفظ‌شده:",
        "in_source_language": "(به زبان مبدا)",
        "human_edits": "ویرایش دستی:",
        "human_edits_value": "{paragraphs} پاراگراف در {chapters} فصل",
        "human_edits_value_one": "1 پاراگراف",
        "cost": "هزینه:",
        "tokens": "توکن‌ها:",
        "tokens_in": "ورودی",
        "tokens_out": "خروجی",
        "cache": "حافظه‌پنهان:",
        "cache_read": "خوانده‌شد",
        "cache_written": "نوشته‌شد",
        "cache_saved": "ذخیره‌شد",
        "auto_norm": "نرمال‌سازی خودکار:",
        "auto_norm_failed": "ناموفق بود — در صورت نیاز ابزار را دستی اجرا کنید",
        "auto_norm_no_source": "رد شد (فایل منبع در دسترس نیست — در صورت نیاز backfill را دستی اجرا کنید)",
        "auto_norm_count": "{count} ستاره بر اساس منبع اصلاح شد",
        "seconds": "ثانیه",
        "second": "ثانیه",
        "minutes": "دقیقه",
        "minute": "دقیقه",
        "hours": "ساعت",
        "hour": "ساعت",
    },
    # machine-translated, pending native review
    "Bengali": {
        "page_title": "এই অনুবাদ সম্পর্কে",
        "lang": "bn",
        "toc_start": "বইয়ের শুরু",
        "book_fallback": "এই বইটি",
        "author_fallback": "অজানা লেখক",
        "intro": "{author} রচিত {title}-এর এই সংস্করণটি কৃত্রিম বুদ্ধিমত্তা ব্যবহার করে স্বয়ংক্রিয়ভাবে তৈরি হয়েছে।",
        "production_details": "উৎপাদন বিবরণ",
        "source_language": "উৎস ভাষা:",
        "target_language": "লক্ষ্য ভাষা:",
        "created": "তৈরি হয়েছে:",
        "translation": "অনুবাদ",
        "polish": "পরিমার্জন",
        "model": "মডেল:",
        "mode": "মোড:",
        "glossary": "শব্দকোষ:",
        "intensity": "তীব্রতা:",
        "temperature": "তাপমাত্রা:",
        "runtime": "রানটাইম:",
        "summary": "সারসংক্ষেপ",
        "total_runtime": "মোট রানটাইম:",
        "chapters_translated": "অনুবাদিত অধ্যায়:",
        "chapters_of": "/",
        "sections_preserved": "সংরক্ষিত অংশ:",
        "in_source_language": "(উৎস ভাষায়)",
        "human_edits": "হাতে সম্পাদিত:",
        "human_edits_value": "{chapters}টি অধ্যায়ে {paragraphs}টি অনুচ্ছেদ",
        "human_edits_value_one": "1টি অনুচ্ছেদ",
        "cost": "খরচ:",
        "tokens": "টোকেন:",
        "tokens_in": "ইনপুট",
        "tokens_out": "আউটপুট",
        "cache": "ক্যাশ:",
        "cache_read": "পড়া হয়েছে",
        "cache_written": "লেখা হয়েছে",
        "cache_saved": "সংরক্ষিত হয়েছে",
        "auto_norm": "স্বয়ংক্রিয় নরমালাইজেশন:",
        "auto_norm_failed": "ব্যর্থ হয়েছে — প্রয়োজনে হাতে চালান",
        "auto_norm_no_source": "এড়িয়ে যাওয়া হয়েছে (উৎস ফাইল পাওয়া যায়নি — প্রয়োজনে হাতে backfill চালান)",
        "auto_norm_count": "উৎসের বিপরীতে {count}টি তারকা চিহ্ন সংশোধন করা হয়েছে",
        "seconds": "সেকেন্ড",
        "second": "সেকেন্ড",
        "minutes": "মিনিট",
        "minute": "মিনিট",
        "hours": "ঘণ্টা",
        "hour": "ঘণ্টা",
    },
    # machine-translated, pending native review
    "Thai": {
        "page_title": "เกี่ยวกับการแปลนี้",
        "lang": "th",
        "toc_start": "จุดเริ่มต้นของหนังสือ",
        "book_fallback": "หนังสือเล่มนี้",
        "author_fallback": "ผู้แต่งไม่ทราบชื่อ",
        "intro": "ฉบับพิมพ์ {title} โดย {author} นี้ผลิตขึ้นโดยอัตโนมัติโดยใช้ปัญญาประดิษฐ์",
        "production_details": "รายละเอียดการผลิต",
        "source_language": "ภาษาต้นฉบับ:",
        "target_language": "ภาษาเป้าหมาย:",
        "created": "สร้างเมื่อ:",
        "translation": "การแปล",
        "polish": "การขัดเกลา",
        "model": "รุ่นโมเดล:",
        "mode": "โหมด:",
        "glossary": "อภิธานศัพท์:",
        "intensity": "ความเข้ม:",
        "temperature": "อุณหภูมิ:",
        "runtime": "เวลาทำงาน:",
        "summary": "สรุป",
        "total_runtime": "เวลาทำงานรวม:",
        "chapters_translated": "บทที่แปลแล้ว:",
        "chapters_of": "จาก",
        "sections_preserved": "ส่วนที่คงไว้:",
        "in_source_language": "(ในภาษาต้นฉบับ)",
        "human_edits": "แก้ไขด้วยตนเอง:",
        "human_edits_value": "{paragraphs} ย่อหน้าใน {chapters} บท",
        "human_edits_value_one": "1 ย่อหน้า",
        "cost": "ค่าใช้จ่าย:",
        "tokens": "โทเค็น:",
        "tokens_in": "ขาเข้า",
        "tokens_out": "ขาออก",
        "cache": "แคช:",
        "cache_read": "อ่านแล้ว",
        "cache_written": "เขียนแล้ว",
        "cache_saved": "ประหยัดได้",
        "auto_norm": "การปรับมาตรฐานอัตโนมัติ:",
        "auto_norm_failed": "ล้มเหลว — รันเครื่องมือด้วยตนเองหากจำเป็น",
        "auto_norm_no_source": "ข้าม (ไม่พบไฟล์ต้นฉบับ — รัน backfill ด้วยตนเองหากจำเป็น)",
        "auto_norm_count": "แก้ไข {count} เครื่องหมายดอกจัน เทียบกับต้นฉบับ",
        "seconds": "วินาที",
        "second": "วินาที",
        "minutes": "นาที",
        "minute": "นาที",
        "hours": "ชั่วโมง",
        "hour": "ชั่วโมง",
    },
    # machine-translated, pending native review
    "Marathi": {
        "page_title": "या भाषांतराबद्दल",
        "lang": "mr",
        "toc_start": "पुस्तकाची सुरुवात",
        "book_fallback": "हे पुस्तक",
        "author_fallback": "अज्ञात लेखक",
        "intro": "{author} यांनी लिहिलेल्या {title} चे हे संस्करण कृत्रिम बुद्धिमत्ता वापरून आपोआप तयार केले गेले.",
        "production_details": "उत्पादन तपशील",
        "source_language": "स्रोत भाषा:",
        "target_language": "लक्ष्य भाषा:",
        "created": "तयार केले:",
        "translation": "भाषांतर",
        "polish": "परिष्करण",
        "model": "मॉडेल:",
        "mode": "मोड:",
        "glossary": "शब्दकोश:",
        "intensity": "तीव्रता:",
        "temperature": "तापमान:",
        "runtime": "रनटाइम:",
        "summary": "सारांश",
        "total_runtime": "एकूण रनटाइम:",
        "chapters_translated": "भाषांतरित प्रकरणे:",
        "chapters_of": "/",
        "sections_preserved": "जतन केलेले विभाग:",
        "in_source_language": "(स्रोत भाषेत)",
        "human_edits": "हाताने संपादित:",
        "human_edits_value": "{chapters} प्रकरणांमधील {paragraphs} परिच्छेद",
        "human_edits_value_one": "1 परिच्छेद",
        "cost": "खर्च:",
        "tokens": "टोकन:",
        "tokens_in": "इनपुट",
        "tokens_out": "आउटपुट",
        "cache": "कॅश:",
        "cache_read": "वाचले",
        "cache_written": "लिहिले",
        "cache_saved": "बचत झाली",
        "auto_norm": "स्वयंचलित सामान्यीकरण:",
        "auto_norm_failed": "अयशस्वी — आवश्यक असल्यास साधन व्यक्तिचलितपणे चालवा",
        "auto_norm_no_source": "वगळले (स्रोत फाइल उपलब्ध नाही — आवश्यक असल्यास backfill व्यक्तिचलितपणे चालवा)",
        "auto_norm_count": "स्रोताशी तुलना करून {count} तारे दुरुस्त केले",
        "seconds": "सेकंद",
        "second": "सेकंद",
        "minutes": "मिनिटे",
        "minute": "मिनिट",
        "hours": "तास",
        "hour": "तास",
    },
    # machine-translated, pending native review
    "Galician": {
        "page_title": "Sobre esta tradución",
        "lang": "gl",
        "toc_start": "Inicio do libro",
        "book_fallback": "este libro",
        "author_fallback": "autor descoñecido",
        "intro": "Esta edición de {title} por {author} foi producida automaticamente con intelixencia artificial.",
        "production_details": "Detalles de produción",
        "source_language": "Lingua de orixe:",
        "target_language": "Lingua de destino:",
        "created": "Creado:",
        "translation": "Tradución",
        "polish": "Pulido",
        "model": "Modelo:",
        "mode": "Modo:",
        "glossary": "Glosario:",
        "intensity": "Intensidade:",
        "temperature": "Temperatura:",
        "runtime": "Tempo de execución:",
        "summary": "Resumo",
        "total_runtime": "Tempo total de execución:",
        "chapters_translated": "Capítulos traducidos:",
        "chapters_of": "de",
        "sections_preserved": "Seccións preservadas:",
        "in_source_language": "(na lingua de orixe)",
        "human_edits": "Editado a man:",
        "human_edits_value": "{paragraphs} parágrafos en {chapters} capítulos",
        "human_edits_value_one": "1 parágrafo",
        "cost": "Custo:",
        "tokens": "Tokens:",
        "tokens_in": "entrada",
        "tokens_out": "saída",
        "cache": "Caché:",
        "cache_read": "lido",
        "cache_written": "escrito",
        "cache_saved": "aforrado",
        "auto_norm": "Autonormalización:",
        "auto_norm_failed": "fallou — execute a ferramenta manualmente se é necesario",
        "auto_norm_no_source": "omitido (ficheiro de orixe non dispoñible — execute o backfill manualmente se é necesario)",
        "auto_norm_count": "{count} asteriscos corrixidos respecto á orixe",
        "seconds": "segundos",
        "second": "segundo",
        "minutes": "minutos",
        "minute": "minuto",
        "hours": "horas",
        "hour": "hora",
    },
    # machine-translated, pending native review
    "Filipino": {
        "page_title": "Tungkol sa pagsasaling ito",
        "lang": "tl",
        "toc_start": "Simula ng aklat",
        "book_fallback": "ang aklat na ito",
        "author_fallback": "hindi kilalang may-akda",
        "intro": "Ang edisyong ito ng {title} ni {author} ay awtomatikong ginawa gamit ang artificial intelligence.",
        "production_details": "Mga detalye ng produksyon",
        "source_language": "Wikang pinagmulan:",
        "target_language": "Wikang target:",
        "created": "Ginawa:",
        "translation": "Pagsasalin",
        "polish": "Pagpapahusay",
        "model": "Modelo:",
        "mode": "Mode:",
        "glossary": "Talahuluganan:",
        "intensity": "Intensity:",
        "temperature": "Temperatura:",
        "runtime": "Oras ng pagpapatakbo:",
        "summary": "Buod",
        "total_runtime": "Kabuuang oras ng pagpapatakbo:",
        "chapters_translated": "Mga kabanatang isinalin:",
        "chapters_of": "ng",
        "sections_preserved": "Mga seksyong napanatili:",
        "in_source_language": "(sa wikang pinagmulan)",
        "human_edits": "Inedit nang manu-mano:",
        "human_edits_value": "{paragraphs} talata sa {chapters} kabanata",
        "human_edits_value_one": "1 talata",
        "cost": "Gastos:",
        "tokens": "Mga token:",
        "tokens_in": "pasok",
        "tokens_out": "labas",
        "cache": "Cache:",
        "cache_read": "nabasa",
        "cache_written": "nasulat",
        "cache_saved": "natipid",
        "auto_norm": "Auto-normalisasyon:",
        "auto_norm_failed": "nabigo — patakbuhin ang tool nang mano-mano kung kinakailangan",
        "auto_norm_no_source": "nilaktawan (hindi available ang source file — patakbuhin ang backfill nang mano-mano kung kinakailangan)",
        "auto_norm_count": "{count} asterisk na itinama laban sa source",
        "seconds": "segundo",
        "second": "segundo",
        "minutes": "minuto",
        "minute": "minuto",
        "hours": "oras",
        "hour": "oras",
    },
    # machine-translated, pending native review
    "Swahili": {
        "page_title": "Kuhusu tafsiri hii",
        "lang": "sw",
        "toc_start": "Mwanzo wa kitabu",
        "book_fallback": "kitabu hiki",
        "author_fallback": "mwandishi asiyejulikana",
        "intro": "Toleo hili la {title} na {author} lilitengenezwa kiotomatiki kwa kutumia akili bandia.",
        "production_details": "Maelezo ya uzalishaji",
        "source_language": "Lugha ya chanzo:",
        "target_language": "Lugha lengwa:",
        "created": "Imeundwa:",
        "translation": "Tafsiri",
        "polish": "Kusafisha",
        "model": "Mfano:",
        "mode": "Hali:",
        "glossary": "Faharasa:",
        "intensity": "Ukali:",
        "temperature": "Joto:",
        "runtime": "Muda wa utekelezaji:",
        "summary": "Muhtasari",
        "total_runtime": "Jumla ya muda wa utekelezaji:",
        "chapters_translated": "Sura zilizotafsiriwa:",
        "chapters_of": "kati ya",
        "sections_preserved": "Sehemu zilizohifadhiwa:",
        "in_source_language": "(kwa lugha ya chanzo)",
        "human_edits": "Imehaririwa kwa mkono:",
        "human_edits_value": "aya {paragraphs} katika sura {chapters}",
        "human_edits_value_one": "aya 1",
        "cost": "Gharama:",
        "tokens": "Tokeni:",
        "tokens_in": "ndani",
        "tokens_out": "nje",
        "cache": "Hifadhi:",
        "cache_read": "imesomwa",
        "cache_written": "imeandikwa",
        "cache_saved": "imehifadhiwa",
        "auto_norm": "Kawaida-otomatiki:",
        "auto_norm_failed": "imeshindwa — endesha zana kwa mkono ikiwa inahitajika",
        "auto_norm_no_source": "imerukiwa (faili la chanzo halipatikani — endesha backfill kwa mkono ikiwa inahitajika)",
        "auto_norm_count": "{count} alama za nyota zimeongezwa kwa chanzo",
        "seconds": "sekunde",
        "second": "sekunde",
        "minutes": "dakika",
        "minute": "dakika",
        "hours": "saa",
        "hour": "saa",
    },
    "Albanian": {
        "page_title": "Rreth këtij përkthimi",
        "lang": "sq",
        "toc_start": "Fillimi i librit",
        "book_fallback": "ky libër",
        "author_fallback": "autor i panjohur",
        "intro": "Ky botim i {title} nga {author} u prodhua automatikisht me ndihmën e inteligjencës artificiale.",
        "production_details": "Detajet e prodhimit",
        "source_language": "Gjuha burimore:",
        "target_language": "Gjuha e synuar:",
        "created": "Krijuar:",
        "translation": "Përkthim",
        "polish": "Lëmim",
        "model": "Modeli:",
        "mode": "Mënyra:",
        "glossary": "Fjalorth:",
        "intensity": "Intensiteti:",
        "temperature": "Temperatura:",
        "runtime": "Koha e ekzekutimit:",
        "summary": "Përmbledhje",
        "total_runtime": "Koha e përgjithshme e ekzekutimit:",
        "chapters_translated": "Kapituj të përkthyer:",
        "chapters_of": "nga",
        "sections_preserved": "Pjesë të ruajtura:",
        "in_source_language": "(në gjuhën burimore)",
        "human_edits": "Redaktuar me dorë:",
        "human_edits_value": "{paragraphs} paragrafë në {chapters} kapituj",
        "human_edits_value_one": "1 paragraf",
        "cost": "Kostoja:",
        "tokens": "Token:",
        "tokens_in": "hyrje",
        "tokens_out": "dalje",
        "cache": "Cache:",
        "cache_read": "lexuar",
        "cache_written": "shkruar",
        "cache_saved": "kursyer",
        "auto_norm": "Normalizim automatik:",
        "auto_norm_failed": "dështoi — ekzekutoni mjetin manualisht nëse nevojitet",
        "auto_norm_no_source": "u anashkalua (skedari burimor nuk është i disponueshëm — ekzekutoni mbushjen manualisht nëse nevojitet)",
        "auto_norm_count": "{count} yje u korrigjuan sipas burimit",
        "seconds": "sekonda",
        "second": "sekondë",
        "minutes": "minuta",
        "minute": "minutë",
        "hours": "orë",
        "hour": "orë",
    },
    "Belarusian": {
        "page_title": "Пра гэты пераклад",
        "lang": "be",
        "toc_start": "Пачатак кнігі",
        "book_fallback": "гэтая кніга",
        "author_fallback": "невядомы аўтар",
        "intro": "Гэтае выданне кнігі {title} аўтара {author} створана аўтаматычна з дапамогай штучнага інтэлекту.",
        "production_details": "Падрабязнасці стварэння",
        "source_language": "Мова арыгінала:",
        "target_language": "Мова перакладу:",
        "created": "Створана:",
        "translation": "Пераклад",
        "polish": "Дапрацоўка",
        "model": "Мадэль:",
        "mode": "Рэжым:",
        "glossary": "Слоўнік:",
        "intensity": "Інтэнсіўнасць:",
        "temperature": "Тэмпература:",
        "runtime": "Час выканання:",
        "summary": "Зводка",
        "total_runtime": "Агульны час выканання:",
        "chapters_translated": "Перакладзеныя раздзелы:",
        "chapters_of": "з",
        "sections_preserved": "Захаваныя часткі:",
        "in_source_language": "(на мове арыгінала)",
        "human_edits": "Адрэдагавана ўручную:",
        "human_edits_value": "{paragraphs} абзацаў у {chapters} раздзелах",
        "human_edits_value_one": "1 абзац",
        "cost": "Кошт:",
        "tokens": "Токены:",
        "tokens_in": "уваход",
        "tokens_out": "выхад",
        "cache": "Кэш:",
        "cache_read": "прачытана",
        "cache_written": "запісана",
        "cache_saved": "зэканомлена",
        "auto_norm": "Аўтаматычная нармалізацыя:",
        "auto_norm_failed": "няўдала — пры неабходнасці запусціце інструмент уручную",
        "auto_norm_no_source": "прапушчана (зыходны файл недаступны — пры неабходнасці запусціце дапаўненне ўручную)",
        "auto_norm_count": "{count} зорачак выпраўлена паводле арыгінала",
        "seconds": "секунды",
        "second": "секунда",
        "minutes": "хвіліны",
        "minute": "хвіліна",
        "hours": "гадзіны",
        "hour": "гадзіна",
    },
    "Bosnian": {
        "page_title": "O ovom prijevodu",
        "lang": "bs",
        "toc_start": "Početak knjige",
        "book_fallback": "ova knjiga",
        "author_fallback": "nepoznat autor",
        "intro": "Ovo izdanje knjige {title} autora {author} automatski je izrađeno uz pomoć vještačke inteligencije.",
        "production_details": "Detalji o izradi",
        "source_language": "Izvorni jezik:",
        "target_language": "Ciljni jezik:",
        "created": "Napravljeno:",
        "translation": "Prijevod",
        "polish": "Dorada",
        "model": "Model:",
        "mode": "Način:",
        "glossary": "Rječnik:",
        "intensity": "Intenzitet:",
        "temperature": "Temperatura:",
        "runtime": "Vrijeme izvršavanja:",
        "summary": "Sažetak",
        "total_runtime": "Ukupno vrijeme izvršavanja:",
        "chapters_translated": "Prevedena poglavlja:",
        "chapters_of": "od",
        "sections_preserved": "Sačuvani dijelovi:",
        "in_source_language": "(na izvornom jeziku)",
        "human_edits": "Ručno uređeno:",
        "human_edits_value": "{paragraphs} pasusa u {chapters} poglavlja",
        "human_edits_value_one": "1 pasus",
        "cost": "Trošak:",
        "tokens": "Tokeni:",
        "tokens_in": "ulaz",
        "tokens_out": "izlaz",
        "cache": "Keš:",
        "cache_read": "pročitano",
        "cache_written": "upisano",
        "cache_saved": "ušteđeno",
        "auto_norm": "Automatska normalizacija:",
        "auto_norm_failed": "neuspješno — po potrebi pokrenite alat ručno",
        "auto_norm_no_source": "preskočeno (izvorna datoteka nije dostupna — po potrebi pokrenite dopunu ručno)",
        "auto_norm_count": "{count} zvjezdica ispravljeno prema izvoru",
        "seconds": "sekunde",
        "second": "sekunda",
        "minutes": "minute",
        "minute": "minuta",
        "hours": "sati",
        "hour": "sat",
    },
    "Icelandic": {
        "page_title": "Um þessa þýðingu",
        "lang": "is",
        "toc_start": "Upphaf bókarinnar",
        "book_fallback": "þessi bók",
        "author_fallback": "óþekktur höfundur",
        "intro": "Þessi útgáfa af {title} eftir {author} var unnin sjálfvirkt með gervigreind.",
        "production_details": "Upplýsingar um vinnsluna",
        "source_language": "Frummál:",
        "target_language": "Markmál:",
        "created": "Búið til:",
        "translation": "Þýðing",
        "polish": "Fágun",
        "model": "Líkan:",
        "mode": "Hamur:",
        "glossary": "Orðalisti:",
        "intensity": "Styrkur:",
        "temperature": "Hitastig:",
        "runtime": "Keyrslutími:",
        "summary": "Samantekt",
        "total_runtime": "Heildarkeyrslutími:",
        "chapters_translated": "Þýddir kaflar:",
        "chapters_of": "af",
        "sections_preserved": "Varðveittir hlutar:",
        "in_source_language": "(á frummálinu)",
        "human_edits": "Breytt handvirkt:",
        "human_edits_value": "{paragraphs} málsgreinar í {chapters} köflum",
        "human_edits_value_one": "1 málsgrein",
        "cost": "Kostnaður:",
        "tokens": "Tákn:",
        "tokens_in": "inn",
        "tokens_out": "út",
        "cache": "Skyndiminni:",
        "cache_read": "lesið",
        "cache_written": "skrifað",
        "cache_saved": "sparað",
        "auto_norm": "Sjálfvirk stöðlun:",
        "auto_norm_failed": "mistókst — keyrðu tólið handvirkt ef þörf krefur",
        "auto_norm_no_source": "sleppt (frumskrá ekki tiltæk — keyrðu uppfyllingu handvirkt ef þörf krefur)",
        "auto_norm_count": "{count} stjörnur leiðréttar eftir frumriti",
        "seconds": "sekúndur",
        "second": "sekúnda",
        "minutes": "mínútur",
        "minute": "mínúta",
        "hours": "klukkustundir",
        "hour": "klukkustund",
    },
    "Macedonian": {
        "page_title": "За овој превод",
        "lang": "mk",
        "toc_start": "Почеток на книгата",
        "book_fallback": "оваа книга",
        "author_fallback": "непознат автор",
        "intro": "Ова издание на книгата {title} од {author} е автоматски изработено со помош на вештачка интелигенција.",
        "production_details": "Детали за изработката",
        "source_language": "Изворен јазик:",
        "target_language": "Целен јазик:",
        "created": "Изработено:",
        "translation": "Превод",
        "polish": "Дотерување",
        "model": "Модел:",
        "mode": "Режим:",
        "glossary": "Речник:",
        "intensity": "Интензитет:",
        "temperature": "Температура:",
        "runtime": "Време на извршување:",
        "summary": "Резиме",
        "total_runtime": "Вкупно време на извршување:",
        "chapters_translated": "Преведени поглавја:",
        "chapters_of": "од",
        "sections_preserved": "Зачувани делови:",
        "in_source_language": "(на изворниот јазик)",
        "human_edits": "Рачно уредено:",
        "human_edits_value": "{paragraphs} пасуси во {chapters} поглавја",
        "human_edits_value_one": "1 пасус",
        "cost": "Трошок:",
        "tokens": "Токени:",
        "tokens_in": "влез",
        "tokens_out": "излез",
        "cache": "Кеш:",
        "cache_read": "прочитано",
        "cache_written": "запишано",
        "cache_saved": "заштедено",
        "auto_norm": "Автоматска нормализација:",
        "auto_norm_failed": "неуспешно — по потреба стартувајте ја алатката рачно",
        "auto_norm_no_source": "прескокнато (изворната датотека не е достапна — по потреба стартувајте го дополнувањето рачно)",
        "auto_norm_count": "{count} ѕвездички поправени според изворот",
        "seconds": "секунди",
        "second": "секунда",
        "minutes": "минути",
        "minute": "минута",
        "hours": "часа",
        "hour": "час",
    },
    # Serbian is written in both alphabets in Serbia itself, so the choice is
    # the user's, not a region's. The Latin block below is a strict 1:1
    # TRANSLITERATION of this one, generated rather than retranslated —
    # writing the same text twice by hand only creates the chance of the two
    # saying different things.
    "Serbian (Cyrillic)": {
        "page_title": "О овом преводу",
        "lang": "sr-Cyrl",
        "toc_start": "Почетак књиге",
        "book_fallback": "ова књига",
        "author_fallback": "непознат аутор",
        "intro": "Ово издање књиге {title} аутора {author} аутоматски је израђено помоћу вештачке интелигенције.",
        "production_details": "Детаљи о изради",
        "source_language": "Изворни језик:",
        "target_language": "Циљни језик:",
        "created": "Направљено:",
        "translation": "Превод",
        "polish": "Дотеривање",
        "model": "Модел:",
        "mode": "Режим:",
        "glossary": "Речник:",
        "intensity": "Интензитет:",
        "temperature": "Температура:",
        "runtime": "Време извршавања:",
        "summary": "Сажетак",
        "total_runtime": "Укупно време извршавања:",
        "chapters_translated": "Преведена поглавља:",
        "chapters_of": "од",
        "sections_preserved": "Очувани делови:",
        "in_source_language": "(на изворном језику)",
        "human_edits": "Ручно уређено:",
        "human_edits_value": "{paragraphs} пасуса у {chapters} поглавља",
        "human_edits_value_one": "1 пасус",
        "cost": "Трошак:",
        "tokens": "Токени:",
        "tokens_in": "улаз",
        "tokens_out": "излаз",
        "cache": "Кеш:",
        "cache_read": "прочитано",
        "cache_written": "уписано",
        "cache_saved": "уштеђено",
        "auto_norm": "Аутоматска нормализација:",
        "auto_norm_failed": "неуспешно — по потреби покрените алат ручно",
        "auto_norm_no_source": "прескочено (изворна датотека није доступна — по потреби покрените допуну ручно)",
        "auto_norm_count": "{count} звездица исправљено према извору",
        "seconds": "секунде",
        "second": "секунда",
        "minutes": "минуте",
        "minute": "минут",
        "hours": "сати",
        "hour": "сат",
    },
    "Serbian (Latin)": {
        "page_title": "O ovom prevodu",
        "lang": "sr-Latn",
        "toc_start": "Početak knjige",
        "book_fallback": "ova knjiga",
        "author_fallback": "nepoznat autor",
        "intro": "Ovo izdanje knjige {title} autora {author} automatski je izrađeno pomoću veštačke inteligencije.",
        "production_details": "Detalji o izradi",
        "source_language": "Izvorni jezik:",
        "target_language": "Ciljni jezik:",
        "created": "Napravljeno:",
        "translation": "Prevod",
        "polish": "Doterivanje",
        "model": "Model:",
        "mode": "Režim:",
        "glossary": "Rečnik:",
        "intensity": "Intenzitet:",
        "temperature": "Temperatura:",
        "runtime": "Vreme izvršavanja:",
        "summary": "Sažetak",
        "total_runtime": "Ukupno vreme izvršavanja:",
        "chapters_translated": "Prevedena poglavlja:",
        "chapters_of": "od",
        "sections_preserved": "Očuvani delovi:",
        "in_source_language": "(na izvornom jeziku)",
        "human_edits": "Ručno uređeno:",
        "human_edits_value": "{paragraphs} pasusa u {chapters} poglavlja",
        "human_edits_value_one": "1 pasus",
        "cost": "Trošak:",
        "tokens": "Tokeni:",
        "tokens_in": "ulaz",
        "tokens_out": "izlaz",
        "cache": "Keš:",
        "cache_read": "pročitano",
        "cache_written": "upisano",
        "cache_saved": "ušteđeno",
        "auto_norm": "Automatska normalizacija:",
        "auto_norm_failed": "neuspešno — po potrebi pokrenite alat ručno",
        "auto_norm_no_source": "preskočeno (izvorna datoteka nije dostupna — po potrebi pokrenite dopunu ručno)",
        "auto_norm_count": "{count} zvezdica ispravljeno prema izvoru",
        "seconds": "sekunde",
        "second": "sekunda",
        "minutes": "minute",
        "minute": "minut",
        "hours": "sati",
        "hour": "sat",
    },
    "Malayalam": {
        "page_title": "ഈ വിവർത്തനത്തെക്കുറിച്ച്",
        "lang": "ml",
        "toc_start": "പുസ്തകത്തിന്റെ തുടക്കം",
        "book_fallback": "ഈ പുസ്തകം",
        "author_fallback": "അജ്ഞാത രചയിതാവ്",
        "intro": "{author} രചിച്ച {title} എന്ന കൃതിയുടെ ഈ പതിപ്പ് നിർമ്മിതബുദ്ധിയുടെ സഹായത്തോടെ സ്വയമേവ തയ്യാറാക്കിയതാണ്.",
        "production_details": "നിർമ്മാണ വിശദാംശങ്ങൾ",
        "source_language": "ഉറവിട ഭാഷ:",
        "target_language": "ലക്ഷ്യ ഭാഷ:",
        "created": "സൃഷ്ടിച്ചത്:",
        "translation": "വിവർത്തനം",
        "polish": "മിനുക്കൽ",
        "model": "മോഡൽ:",
        "mode": "രീതി:",
        "glossary": "പദാവലി:",
        "intensity": "തീവ്രത:",
        "temperature": "താപനില:",
        "runtime": "പ്രവർത്തന സമയം:",
        "summary": "സംഗ്രഹം",
        "total_runtime": "ആകെ പ്രവർത്തന സമയം:",
        "chapters_translated": "വിവർത്തനം ചെയ്ത അധ്യായങ്ങൾ:",
        "chapters_of": "ഇൽ",
        "sections_preserved": "സംരക്ഷിച്ച ഭാഗങ്ങൾ:",
        "in_source_language": "(ഉറവിട ഭാഷയിൽ)",
        "human_edits": "കൈകൊണ്ട് തിരുത്തി:",
        "human_edits_value": "{chapters} അധ്യായങ്ങളിലായി {paragraphs} ഖണ്ഡികകൾ",
        "human_edits_value_one": "1 ഖണ്ഡിക",
        "cost": "ചെലവ്:",
        "tokens": "ടോക്കണുകൾ:",
        "tokens_in": "ഇൻപുട്ട്",
        "tokens_out": "ഔട്ട്പുട്ട്",
        "cache": "കാഷ്:",
        "cache_read": "വായിച്ചു",
        "cache_written": "എഴുതി",
        "cache_saved": "ലാഭിച്ചു",
        "auto_norm": "സ്വയമേവയുള്ള നോർമലൈസേഷൻ:",
        "auto_norm_failed": "പരാജയപ്പെട്ടു — ആവശ്യമെങ്കിൽ ഉപകരണം സ്വമേധയാ പ്രവർത്തിപ്പിക്കുക",
        "auto_norm_no_source": "ഒഴിവാക്കി (ഉറവിട ഫയൽ ലഭ്യമല്ല — ആവശ്യമെങ്കിൽ ബാക്ക്ഫിൽ സ്വമേധയാ പ്രവർത്തിപ്പിക്കുക)",
        "auto_norm_count": "ഉറവിടം അനുസരിച്ച് {count} നക്ഷത്രചിഹ്നങ്ങൾ തിരുത്തി",
        "seconds": "സെക്കൻഡുകൾ",
        "second": "സെക്കൻഡ്",
        "minutes": "മിനിറ്റുകൾ",
        "minute": "മിനിറ്റ്",
        "hours": "മണിക്കൂറുകൾ",
        "hour": "മണിക്കൂർ",
    },
    # The text is the retired "Norwegian" block verbatim — that block always WAS
    # Bokmål ("oversettelsen", "Opprettet"); only the label was silent about it.
    # Copied rather than aliased so a future edit to one cannot move the other.
    "Norwegian (Bokmål)": {
        "page_title": "Om denne oversettelsen",
        "lang": "nb",
        "toc_start": "Begynnelsen av boken",
        "book_fallback": "denne boken",
        "author_fallback": "ukjent forfatter",
        "intro": "Denne utgaven av {title} av {author} ble automatisk produsert ved hjelp av kunstig intelligens.",
        "production_details": "Produksjonsdetaljer",
        "source_language": "Originalspråk:",
        "target_language": "Målspråk:",
        "created": "Opprettet:",
        "translation": "Oversettelse",
        "polish": "Polering",
        "model": "Modell:",
        "mode": "Modus:",
        "glossary": "Ordliste:",
        "intensity": "Intensitet:",
        "temperature": "Temperatur:",
        "runtime": "Kjøretid:",
        "summary": "Sammendrag",
        "total_runtime": "Total kjøretid:",
        "chapters_translated": "Kapitler oversatt:",
        "chapters_of": "av",
        "sections_preserved": "Seksjoner bevart:",
        "in_source_language": "(på originalspråket)",
        "human_edits": "Håndredigert:",
        "human_edits_value": "{paragraphs} avsnitt i {chapters} kapitler",
        "human_edits_value_one": "1 avsnitt",
        "cost": "Kostnad:",
        "tokens": "Tokens:",
        "tokens_in": "inn",
        "tokens_out": "ut",
        "cache": "Cache:",
        "cache_read": "lest",
        "cache_written": "skrevet",
        "cache_saved": "spart",
        "auto_norm": "Auto-normalisering:",
        "auto_norm_failed": "mislyktes — kjør verktøyet manuelt ved behov",
        "auto_norm_no_source": "ikke kjørt (kildefil utilgjengelig — kjør backfill manuelt ved behov)",
        "auto_norm_count": "{count} asterisker rettet mot kilden",
        "seconds": "sekunder",
        "second": "sekund",
        "minutes": "minutter",
        "minute": "minutt",
        "hours": "timer",
        "hour": "time",
    },
    "Norwegian (Nynorsk)": {
        "page_title": "Om denne omsetjinga",
        "lang": "nn",
        "toc_start": "Byrjinga av boka",
        "book_fallback": "denne boka",
        "author_fallback": "ukjend forfattar",
        "intro": "Denne utgåva av {title} av {author} vart automatisk produsert ved hjelp av kunstig intelligens.",
        "production_details": "Produksjonsdetaljar",
        "source_language": "Originalspråk:",
        "target_language": "Målspråk:",
        "created": "Oppretta:",
        "translation": "Omsetjing",
        "polish": "Finpuss",
        "model": "Modell:",
        "mode": "Modus:",
        "glossary": "Ordliste:",
        "intensity": "Intensitet:",
        "temperature": "Temperatur:",
        "runtime": "Køyretid:",
        "summary": "Samandrag",
        "total_runtime": "Total køyretid:",
        "chapters_translated": "Kapittel omsette:",
        "chapters_of": "av",
        "sections_preserved": "Delar bevarte:",
        "in_source_language": "(på originalspråket)",
        "human_edits": "Handredigert:",
        "human_edits_value": "{paragraphs} avsnitt i {chapters} kapittel",
        "human_edits_value_one": "1 avsnitt",
        "cost": "Kostnad:",
        "tokens": "Token:",
        "tokens_in": "inn",
        "tokens_out": "ut",
        "cache": "Mellomlager:",
        "cache_read": "lese",
        "cache_written": "skrive",
        "cache_saved": "spart",
        "auto_norm": "Auto-normalisering:",
        "auto_norm_failed": "mislukkast — køyr verktøyet manuelt ved behov",
        "auto_norm_no_source": "ikkje køyrt (kjeldefila er utilgjengeleg — køyr etterfylling manuelt ved behov)",
        "auto_norm_count": "{count} stjerner retta mot kjelda",
        "seconds": "sekund",
        "second": "sekund",
        "minutes": "minutt",
        "minute": "minutt",
        "hours": "timar",
        "hour": "time",
    },
    "Tamil": {
        "page_title": "இந்த மொழிபெயர்ப்பு பற்றி",
        "lang": "ta",
        "toc_start": "புத்தகத்தின் தொடக்கம்",
        "book_fallback": "இந்தப் புத்தகம்",
        "author_fallback": "அறியப்படாத ஆசிரியர்",
        "intro": "{author} எழுதிய {title} நூலின் இந்தப் பதிப்பு செயற்கை நுண்ணறிவைப் பயன்படுத்தி தானாக உருவாக்கப்பட்டது.",
        "production_details": "தயாரிப்பு விவரங்கள்",
        "source_language": "மூல மொழி:",
        "target_language": "இலக்கு மொழி:",
        "created": "உருவாக்கப்பட்டது:",
        "translation": "மொழிபெயர்ப்பு",
        "polish": "மெருகூட்டல்",
        "model": "மாதிரி:",
        "mode": "முறை:",
        "glossary": "சொற்களஞ்சியம்:",
        "intensity": "தீவிரம்:",
        "temperature": "வெப்பநிலை:",
        "runtime": "இயக்க நேரம்:",
        "summary": "சுருக்கம்",
        "total_runtime": "மொத்த இயக்க நேரம்:",
        "chapters_translated": "மொழிபெயர்க்கப்பட்ட அத்தியாயங்கள்:",
        "chapters_of": "இல்",
        "sections_preserved": "பாதுகாக்கப்பட்ட பகுதிகள்:",
        "in_source_language": "(மூல மொழியில்)",
        "human_edits": "கையால் திருத்தப்பட்டது:",
        "human_edits_value": "{chapters} அத்தியாயங்களில் {paragraphs} பத்திகள்",
        "human_edits_value_one": "1 பத்தி",
        "cost": "செலவு:",
        "tokens": "டோக்கன்கள்:",
        "tokens_in": "உள்ளீடு",
        "tokens_out": "வெளியீடு",
        "cache": "தேக்ககம்:",
        "cache_read": "படிக்கப்பட்டது",
        "cache_written": "எழுதப்பட்டது",
        "cache_saved": "சேமிக்கப்பட்டது",
        "auto_norm": "தானியங்கு இயல்பாக்கம்:",
        "auto_norm_failed": "தோல்வியடைந்தது — தேவைப்பட்டால் கருவியை கைமுறையாக இயக்கவும்",
        "auto_norm_no_source": "தவிர்க்கப்பட்டது (மூலக் கோப்பு கிடைக்கவில்லை — தேவைப்பட்டால் பேக்ஃபில்லை கைமுறையாக இயக்கவும்)",
        "auto_norm_count": "மூலத்தின் அடிப்படையில் {count} நட்சத்திரங்கள் திருத்தப்பட்டன",
        "seconds": "வினாடிகள்",
        "second": "வினாடி",
        "minutes": "நிமிடங்கள்",
        "minute": "நிமிடம்",
        "hours": "மணிநேரம்",
        "hour": "மணிநேரம்",
    },
    "Telugu": {
        "page_title": "ఈ అనువాదం గురించి",
        "lang": "te",
        "toc_start": "పుస్తకం ప్రారంభం",
        "book_fallback": "ఈ పుస్తకం",
        "author_fallback": "తెలియని రచయిత",
        "intro": "{author} రచించిన {title} యొక్క ఈ ఎడిషన్ కృత్రిమ మేధస్సు సహాయంతో స్వయంచాలకంగా రూపొందించబడింది.",
        "production_details": "ఉత్పత్తి వివరాలు",
        "source_language": "మూల భాష:",
        "target_language": "లక్ష్య భాష:",
        "created": "సృష్టించబడింది:",
        "translation": "అనువాదం",
        "polish": "మెరుగుదల",
        "model": "మోడల్:",
        "mode": "విధానం:",
        "glossary": "పదకోశం:",
        "intensity": "తీవ్రత:",
        "temperature": "ఉష్ణోగ్రత:",
        "runtime": "అమలు సమయం:",
        "summary": "సారాంశం",
        "total_runtime": "మొత్తం అమలు సమయం:",
        "chapters_translated": "అనువదించిన అధ్యాయాలు:",
        "chapters_of": "లో",
        "sections_preserved": "భద్రపరచిన భాగాలు:",
        "in_source_language": "(మూల భాషలో)",
        "human_edits": "చేతితో సవరించబడింది:",
        "human_edits_value": "{chapters} అధ్యాయాలలో {paragraphs} పేరాలు",
        "human_edits_value_one": "1 పేరా",
        "cost": "ఖర్చు:",
        "tokens": "టోకెన్లు:",
        "tokens_in": "ఇన్‌పుట్",
        "tokens_out": "అవుట్‌పుట్",
        "cache": "కాష్:",
        "cache_read": "చదవబడింది",
        "cache_written": "వ్రాయబడింది",
        "cache_saved": "ఆదా చేయబడింది",
        "auto_norm": "స్వయంచాలక సాధారణీకరణ:",
        "auto_norm_failed": "విఫలమైంది — అవసరమైతే సాధనాన్ని మాన్యువల్‌గా అమలు చేయండి",
        "auto_norm_no_source": "దాటవేయబడింది (మూల ఫైల్ అందుబాటులో లేదు — అవసరమైతే బ్యాక్‌ఫిల్‌ను మాన్యువల్‌గా అమలు చేయండి)",
        "auto_norm_count": "మూలం ఆధారంగా {count} నక్షత్రాలు సరిచేయబడ్డాయి",
        "seconds": "సెకన్లు",
        "second": "సెకను",
        "minutes": "నిమిషాలు",
        "minute": "నిమిషం",
        "hours": "గంటలు",
        "hour": "గంట",
    },
    "Urdu": {
        "page_title": "اس ترجمے کے بارے میں",
        "lang": "ur",
        "toc_start": "کتاب کا آغاز",
        "book_fallback": "یہ کتاب",
        "author_fallback": "نامعلوم مصنف",
        "intro": "{author} کی کتاب {title} کا یہ ایڈیشن مصنوعی ذہانت کی مدد سے خودکار طور پر تیار کیا گیا۔",
        "production_details": "تیاری کی تفصیلات",
        "source_language": "ماخذ زبان:",
        "target_language": "ہدف زبان:",
        "created": "تخلیق کیا گیا:",
        "translation": "ترجمہ",
        "polish": "نکھار",
        "model": "ماڈل:",
        "mode": "طریقہ:",
        "glossary": "لغت:",
        "intensity": "شدت:",
        "temperature": "درجہ حرارت:",
        "runtime": "دورانیہ:",
        "summary": "خلاصہ",
        "total_runtime": "کل دورانیہ:",
        "chapters_translated": "ترجمہ شدہ ابواب:",
        "chapters_of": "از",
        "sections_preserved": "محفوظ حصے:",
        "in_source_language": "(ماخذ زبان میں)",
        "human_edits": "دستی طور پر ترمیم شدہ:",
        "human_edits_value": "{chapters} ابواب میں {paragraphs} پیراگراف",
        "human_edits_value_one": "1 پیراگراف",
        "cost": "لاگت:",
        "tokens": "ٹوکن:",
        "tokens_in": "داخل",
        "tokens_out": "خارج",
        "cache": "کیش:",
        "cache_read": "پڑھا گیا",
        "cache_written": "لکھا گیا",
        "cache_saved": "بچایا گیا",
        "auto_norm": "خودکار معیاری بندی:",
        "auto_norm_failed": "ناکام — ضرورت ہو تو ٹول دستی طور پر چلائیں",
        "auto_norm_no_source": "چھوڑ دیا گیا (ماخذ فائل دستیاب نہیں — ضرورت ہو تو بیک فل دستی طور پر چلائیں)",
        "auto_norm_count": "{count} ستارے ماخذ کے مطابق درست کیے گئے",
        "seconds": "سیکنڈ",
        "second": "سیکنڈ",
        "minutes": "منٹ",
        "minute": "منٹ",
        "hours": "گھنٹے",
        "hour": "گھنٹہ",
    },
}


_L10N_FALLBACK = _L10N["English"]


def _get_l10n(target_language: str) -> dict[str, str]:
    """Return the colophon strings for target_language, English as fallback."""
    return _L10N.get(target_language, _L10N_FALLBACK)


def _label(l10n: dict[str, str], key: str) -> str:
    """A colophon label, falling back to English for a key this language's block
    does not carry yet.

    The 59 language blocks in `_L10N` are hand-maintained, so a newly added row
    exists in English first and is filled in for the rest as a batch. Reading
    `l10n[key]` directly would turn that lag into a KeyError that fails the whole
    EPUB build over one caption; this degrades to an English word instead — the
    same thing that already happens for any target language absent from the table.
    """
    value = l10n.get(key)
    if value:
        return value
    return _L10N_FALLBACK.get(key, key)

# Colophon CSS. Conservative typography that works in any reader, with no
# dependency on the book's own stylesheet.
#
# This ships as a REAL stylesheet item linked from <head>, not as an inline
# <style> block (C1). ebooklib's EpubHtml.get_content() rebuilds <head> from
# scratch on every write — it emits only <title> and the item's own `links`,
# and drops whatever the content string had. An inline <style> is therefore
# discarded on the way out; every colophon shipped before this fix rendered
# unstyled. `inject_colophon` registers the stylesheet and calls add_link(),
# which is the one route through that rebuild.
_CSS = """\
body { font-family: Georgia, serif; line-height: 1.6; padding: 2em 1.5em; max-width: 36em; margin: 0 auto; }
h1 { font-size: 1.4em; text-align: center; letter-spacing: 0.1em; margin-bottom: 2em; font-weight: normal; }
h2 { font-size: 0.95em; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 2em; margin-bottom: 0.6em; color: #555; font-weight: normal; }
.intro { font-style: italic; margin-bottom: 1em; }
dl { margin: 0; }
dt { float: left; clear: left; width: 11em; font-weight: normal; color: #444; }
dd { margin-left: 11em; margin-bottom: 0.4em; }
hr { border: none; border-top: 1px solid #ccc; margin: 2.5em 0 1em; }
.footer { font-size: 0.8em; color: #888; text-align: center; margin-top: 1em; line-height: 1.4; }
.footer code { font-family: 'Courier New', monospace; font-size: 0.95em; }
"""

# RTL overrides, appended to _CSS for right-to-left targets. Mirrors the
# dt/dd two-column layout; the reading direction itself rides on the item's
# `direction` attribute (see _colophon_is_rtl).
_RTL_CSS = """\
body { direction: rtl; text-align: right; }
dt { float: right; clear: right; }
dd { margin-left: 0; margin-right: 11em; }
"""


def _colophon_is_rtl(target_language: str) -> bool:
    """True when the colophon page must be laid out right-to-left."""
    return _get_l10n(target_language)["lang"] in _RTL_LANG_CODES


def colophon_css(target_language: str) -> str:
    """Stylesheet body for a colophon in `target_language`.

    Single source for both the standalone document `build_colophon_xhtml`
    returns and the stylesheet item `inject_colophon` writes into the book,
    so the two can never drift apart.
    """
    return _CSS + (_RTL_CSS if _colophon_is_rtl(target_language) else "")


# ── Public API ─────────────────────────────────────────────────────────────

def build_colophon_xhtml(
    *,
    meta: dict[str, Any],
    epub_id: str,
    target_language: str,
    translate_stats: dict[str, Any] | None,
    polish_stats: dict[str, Any] | None,
    preview_info: dict[str, Any] | None = None,
) -> str:
    """Render the colophon page as a complete XHTML document.

    `translate_stats` is the run_stats dict from the original translation.
    `polish_stats` is the run_stats from the polish pass (None for translate-only output).

    For a polished EPUB, BOTH should be supplied — the colophon shows the
    full production chain. If translate_stats is missing for a polish run
    (e.g., the prior production_summary.json was lost), the TRANSLATION
    section is omitted but the page still renders.

    `preview_info`, when provided, renders a "PREVIEW" banner above the page
    title with the chapter selection reason and which toggles were active.
    Expected keys: "chapter_name" (str), "selection_reason" (str),
    "word_count" (int), "toggles" (list[str]).

    Pure function — no I/O, no exceptions on missing fields. Anything not
    available renders as "—". Returns a complete XHTML document string.
    """
    l10n = _get_l10n(target_language)
    title_attr = escape(meta.get("title") or l10n["book_fallback"])
    author_attr = escape(meta.get("author") or l10n["author_fallback"])
    # As named in the picker, not `.capitalize()`d: that lower-cased everything
    # after the first letter and printed "Mandarin (simplified)", "Serbian
    # (cyrillic)", "Norwegian (bokmål)" on the page (docs/I18N_INVESTIGATION.md F7.2).
    target_lang_label = (target_language or "").strip() or "—"

    # Source language. Preferred: meta["language"] (BCP-47 code populated
    # by storage.extract_epub_metadata). Fallback: the legacy
    # source_language_label string if some older meta.json carries it.
    # Both routes end up at "—" when nothing is known. Always shown in
    # English so the label is consistent regardless of target language.
    if meta.get("language"):
        source_lang_label = bcp47_to_english_name(meta["language"])
    else:
        source_lang_label = meta.get("source_language_label") or "—"

    # Created date — prefer the latest finish among the runs we have stats for.
    finished_ts = max(
        (r.get("finished_at") or 0)
        for r in (translate_stats, polish_stats) if r
    ) if (translate_stats or polish_stats) else 0
    created_label = _fmt_date(finished_ts) if finished_ts else "—"

    sections_html: list[str] = []

    # Production details block — always shown
    sections_html.append(f"""\
<h2>{escape(l10n["production_details"])}</h2>
<dl>
  <dt>{escape(l10n["source_language"])}</dt><dd>{escape(source_lang_label)}</dd>
  <dt>{escape(l10n["target_language"])}</dt><dd>{escape(target_lang_label)}</dd>
  <dt>{escape(l10n["created"])}</dt><dd>{escape(created_label)}</dd>
</dl>""")

    # Translation block — present iff translate_stats exists
    if translate_stats:
        sections_html.append(_render_run_section(
            l10n["translation"],
            translate_stats,
            include_intensity=False,
            l10n=l10n,
        ))

    # Polish block — present iff polish_stats exists
    if polish_stats:
        sections_html.append(_render_run_section(
            l10n["polish"],
            polish_stats,
            include_intensity=True,
            l10n=l10n,
        ))

    # Summary block — total runtime + chapter counts
    summary_html = _render_summary_section(translate_stats, polish_stats, l10n)
    if summary_html:
        sections_html.append(summary_html)

    # Footer — job id + creation timestamp
    epub_id_safe = escape(epub_id)
    if finished_ts:
        utc_label = datetime.fromtimestamp(finished_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    else:
        utc_label = "—"
    footer_html = f"""\
<hr/>
<div class="footer">
Job ID: <code>{epub_id_safe}</code> · {escape(utc_label)}
</div>"""

    page_title = l10n["page_title"]
    lang_attr = l10n["lang"]
    intro = l10n["intro"].format(title=title_attr, author=author_attr)

    # Preview banner — shown above the title when this is a preview EPUB
    preview_banner_html = ""
    if preview_info:
        ch_name = escape(str(preview_info.get("chapter_name") or "—"))
        reason_raw = preview_info.get("selection_reason", "")
        if reason_raw == "first_chapter_meeting_threshold":
            reason_label = "first chapter meeting length threshold"
        elif reason_raw == "longest_available_no_chapter_met_threshold":
            reason_label = "longest available chapter (no chapter met threshold)"
        else:
            reason_label = escape(reason_raw) if reason_raw else "—"
        wc = preview_info.get("word_count", 0)
        toggles = preview_info.get("toggles") or []
        toggles_label = escape(", ".join(toggles)) if toggles else "none"
        preview_banner_html = f"""\
<div class="preview-banner">
<p><strong>⚠ PREVIEW — single chapter test</strong></p>
<p>Chapter: {ch_name} (~{wc} words, {reason_label})</p>
<p>Active toggles: {toggles_label}</p>
</div>"""

    # The whole page sits inside <section epub:type="copyright-page">, not
    # just on <body> (C1). ebooklib's get_content() copies the body's
    # CHILDREN into a freshly-built <body> and never carries its attributes
    # over, so a marker on <body> alone does not survive the write — and
    # `chapter_is_non_translatable` then reads the shipped page as ordinary
    # translatable prose. Its layer 3 checks the first <section>/<nav>/<aside>
    # inside the body (app/epub.py:786), which a child element reaches.
    body_inner = f"""\
<section epub:type="copyright-page">
{preview_banner_html}<h1>{escape(page_title)}</h1>
<p class="intro">{intro}</p>
{chr(10).join(sections_html)}
{footer_html}
</section>"""

    # Full XHTML document. The <style> block and the dir attribute below are
    # for callers that render this string directly (preview, tests) — both
    # are dropped by ebooklib on write, and `inject_colophon` re-establishes
    # them as item state (linked stylesheet + item.direction) so the shipped
    # page keeps them. Same _CSS either way, via colophon_css().
    is_rtl = _colophon_is_rtl(target_language)
    dir_attr = ' dir="rtl"' if is_rtl else ""
    doc = f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="{lang_attr}" xml:lang="{lang_attr}"{dir_attr}>
<head>
  <title>{escape(page_title)}</title>
  <meta http-equiv="default-style" content="text/html; charset=utf-8"/>
  <style type="text/css">{colophon_css(target_language)}</style>
</head>
<body epub:type="copyright-page">
{body_inner}
</body>
</html>
"""
    return doc


def inject_colophon(
    book: Book,
    *,
    xhtml: str,
    target_language: str = "English",
    spine_position: int = 1,
) -> bool:
    """Inject the colophon page into an in-memory EpubBook.

    Adds an EpubHtml item with id `epyx_colophon` (or _v2/_v3 if collision),
    inserts at `spine_position` (default 1, just after cover), and prepends
    a Link to book.toc.

    Also registers the colophon stylesheet and links it from the page, and
    sets the item's `direction` for RTL targets. Both have to be item state
    rather than markup: ebooklib rebuilds <head> and <body> on write and
    keeps only `title`, `links` and `direction` (C1).

    Returns True on success, False on any failure (caller logs and continues
    without the colophon — the EPUB build must never fail because of this).

    Mutates `book` in place. Must be called BEFORE _ensure_toc_uids() so
    the new TOC entry is included if uid backfill is needed (though we set
    an explicit uid here, so the backfill is a no-op for our entry).
    """
    try:
        # 1. Resolve a non-colliding id
        item_id = _resolve_unique_id(book, _COLOPHON_ID)
        href = f"{item_id}.xhtml" if item_id != _COLOPHON_ID else _COLOPHON_HREF

        # 2. Build the EpubHtml item. The page's <section> carries
        # epub:type="copyright-page" so chapter_is_non_translatable will
        # pick it up on any future polish round-trip.
        l10n = _get_l10n(target_language)
        colophon_item = new_document(
            uid=item_id,
            file_name=href,
            title=l10n["page_title"],
            lang=l10n["lang"],
        )
        from app.epub import fit_injected_page
        colophon_item.set_content(
            fit_injected_page(xhtml, book).encode("utf-8"))

        # 2b. Stylesheet + reading direction as item state, so they survive
        # ebooklib's head/body rebuild. Keyed off item_id so a collision-
        # resolved colophon gets its own stylesheet rather than sharing one.
        _attach_colophon_assets(book, colophon_item, item_id, target_language)

        # 3. Add to the book's items
        book.add_item(colophon_item)

        # 4. Insert into spine. Spine is a list of (idref, linear) tuples.
        # spine_position=1 places it after spine[0] (typically cover/titlepage).
        # Guard against degenerate spines.
        spine = list(book.spine)
        pos = max(0, min(spine_position, len(spine)))
        spine.insert(pos, (item_id, "yes"))
        book.spine = spine

        # 5. Prepend a TOC leaf with explicit uid (avoids `ensure_toc_uids`
        # synthesising one with a less-readable name).
        toc_leaf = TocLeaf(href, l10n["page_title"], item_id)
        book.toc = [toc_leaf] + list(book.toc)

        logger.info(
            "Injected colophon page (id=%s, spine pos=%d) into output EPUB",
            item_id, pos,
        )
        return True

    except Exception as exc:
        logger.warning(
            "Colophon injection failed (%s) — building output without it",
            exc,
        )
        return False


def replace_colophon_in_book(
    book: Book,
    *,
    paths,  # BookPaths — typed loosely to avoid a circular import
    target_language: str,
    translate_stats: dict[str, Any] | None,
    polish_stats: dict[str, Any] | None,
) -> bool:
    """Re-render and replace the colophon item in an already-built EpubBook.

    Used by the auto-normalisation pipeline step in app/jobs.py: the
    initial write produced a colophon without normalisation stats; after
    normalize ran, we replace the colophon's content with one that
    includes the new fields. Identifies the existing colophon by item id
    (or filename for older builds with the synthesised id variants
    `epyx_colophon_v2`, etc.).

    Returns True if a colophon item was found and replaced, False if the
    book has no colophon (defensive — every pipeline job injects one,
    but we don't want to crash on the rare case where injection failed).

    Idempotent: calling with the same stats twice produces the same XHTML.
    """
    # Late import to avoid a hard storage dependency in this module.
    from app.storage import enrich_meta_if_needed

    try:
        meta = enrich_meta_if_needed(paths)
    except Exception as exc:
        logger.warning("Could not load meta to update colophon (%s)", exc)
        return False

    new_xhtml = build_colophon_xhtml(
        meta=meta,
        epub_id=paths.epub_id,
        target_language=target_language,
        translate_stats=translate_stats,
        polish_stats=polish_stats,
    )

    # Find the colophon item: id starts with "epyx_colophon" (covers
    # _v2, _v3 collision-resolved ids too).

    for item in documents(book):
        item_id = getattr(item, "id", None) or getattr(item, "uid", None) or ""
        if str(item_id).startswith(_COLOPHON_ID):
            from app.epub import fit_injected_page
            item.set_content(
                fit_injected_page(new_xhtml, book).encode("utf-8"))
            # Re-attach stylesheet + direction. This path is reached with a
            # book read back from the just-written EPUB
            # (`_finalise_colophon_after_normalize`), and ebooklib does not
            # parse <head> back into `item.links` on read — so without this
            # the second write would drop the stylesheet the first one
            # established. Idempotent on the in-memory-book path (C1).
            _attach_colophon_assets(book, item, str(item_id), target_language)
            logger.info("Updated colophon item %r in place", item_id)
            return True

    logger.info(
        "No colophon item found in book (id starts with %r) — auto-"
        "normalisering line will not be visible in this EPUB. "
        "Pipeline state updated regardless.",
        _COLOPHON_ID,
    )
    return False


# ── Internal helpers ───────────────────────────────────────────────────────

def _attach_colophon_assets(
    book: Book,
    colophon_item,
    item_id: str,
    target_language: str,
) -> None:
    """Give `colophon_item` the state ebooklib preserves across a write.

    `EpubHtml.get_content()` builds a fresh <head> holding only <title> and
    the item's own `links`, and a fresh <body> whose only inherited content
    is the old body's children — attributes and inline <style> are dropped.
    So the stylesheet must be a linked item and the reading direction must
    be `item.direction`; expressing either in the markup ships nothing (C1).

    Idempotent: re-attaching on an item that already links the stylesheet
    replaces nothing and adds no duplicate manifest entry, so the
    re-render path (`replace_colophon_in_book`) can call it unconditionally.
    """
    css_href = f"{item_id}.css"

    # Manifest entry — add once. get_item_with_href is the cheap existence
    # check; a book re-read from disk already carries the item from the
    # previous write.
    if book.get_item_with_href(css_href) is None:
        book.add_item(new_resource(
            uid=f"{item_id}_css",
            file_name=css_href,
            media_type="text/css",
            content=colophon_css(target_language).encode("utf-8"),
        ))

    # <link rel="stylesheet"> — add once. A re-read item has an empty
    # `links` list (ebooklib does not parse <head> back on read), which is
    # exactly the case this guard has to let through.
    links = getattr(colophon_item, "links", None)
    if links is None:
        colophon_item.links = links = []
    if not any(lnk.get("href") == css_href for lnk in links):
        colophon_item.add_link(href=css_href, rel="stylesheet", type="text/css")

    if _colophon_is_rtl(target_language):
        colophon_item.direction = "rtl"


def _resolve_unique_id(book: Book, base: str) -> str:
    """Return base, base_v2, base_v3, ... — whichever is unused."""
    existing_ids: set[str] = set()
    try:
        for item in book.get_items():
            iid = getattr(item, "id", None) or getattr(item, "uid", None)
            if iid:
                existing_ids.add(iid)
    except Exception:
        # If iteration fails, just use the base name; collision is extremely rare.
        return base
    if base not in existing_ids:
        return base
    n = 2
    while f"{base}_v{n}" in existing_ids:
        n += 1
    return f"{base}_v{n}"


def _render_run_section(
    heading: str,
    stats: dict[str, Any],
    *,
    include_intensity: bool,
    l10n: dict[str, str],
) -> str:
    """Render a single translation / polish block as <h2><dl>."""
    rows: list[tuple[str, str]] = []
    rows.append((l10n["model"], stats.get("model_label") or _model_fallback(stats.get("model"))))

    mode_label = stats.get("mode_label")
    if mode_label:
        rows.append((l10n["mode"], mode_label))

    glossary_label = stats.get("glossary_label")
    if glossary_label:
        rows.append((l10n["glossary"], glossary_label))

    if include_intensity:
        intensity_label = stats.get("intensity_label")
        if intensity_label:
            rows.append((l10n["intensity"], intensity_label))

    # Translate-pass sampling temperature. Polish is locked at 1.0 by design
    # (D-022) and is not user-tunable, so we don't render it for polish runs.
    if not include_intensity:
        temperature = stats.get("translate_temperature")
        # A model that ignores sampling would print a number that did nothing.
        if temperature is not None and stats.get("model"):
            from app.translator import gemini_ignores_sampling
            if gemini_ignores_sampling(str(stats["model"])):
                temperature = None
        if temperature is not None:
            rows.append((l10n["temperature"], _fmt_temperature(float(temperature))))

    runtime_label = _fmt_runtime(stats.get("started_at"), stats.get("finished_at"), l10n)
    rows.append((l10n["runtime"], runtime_label))

    dl_inner = "\n  ".join(
        f"<dt>{escape(k)}</dt><dd>{escape(v)}</dd>"
        for k, v in rows
    )
    return f"<h2>{escape(heading)}</h2>\n<dl>\n  {dl_inner}\n</dl>"


def _render_summary_section(
    translate_stats: dict[str, Any] | None,
    polish_stats: dict[str, Any] | None,
    l10n: dict[str, str],
) -> str:
    """Compose the summary block from one or both run-stats."""
    rows: list[tuple[str, str]] = []

    # Total runtime — sum of both runs' durations if both present
    total_seconds = 0.0
    have_runtime = False
    for r in (translate_stats, polish_stats):
        if not r:
            continue
        s, f = r.get("started_at"), r.get("finished_at")
        if s and f and f > s:
            total_seconds += (f - s)
            have_runtime = True
    if have_runtime:
        rows.append((l10n["total_runtime"], _fmt_seconds(total_seconds, l10n)))

    # Chapter counts — pull from whichever stats has them (translate is canonical
    # since polish runs on translate's output)
    canonical = translate_stats or polish_stats or {}
    total = canonical.get("total_chapters")
    translatable = canonical.get("translatable_chapters")
    if total is not None and translatable is not None:
        rows.append((l10n["chapters_translated"], f"{translatable} {l10n['chapters_of']} {total}"))

    skipped = canonical.get("skipped_chapters") or []
    if skipped:
        joined = ", ".join(str(s) for s in skipped)
        rows.append((l10n["sections_preserved"], f"{joined} {l10n['in_source_language']}"))

    # Cost + token breakdown rows — appended after the runtime/chapter rows
    # so the section reads "how long it took, how many chapters, what it cost".
    cost_rows = _build_cost_rows(translate_stats, polish_stats, l10n)
    rows.extend(cost_rows)

    # Human editing. A book someone rewrote paragraphs in is no longer purely
    # machine-made, and a colophon that lists only the models is not false so
    # much as incomplete — it credits every contributor except the person. The
    # row appears only when there is something to report; an unedited book reads
    # exactly as it did before.
    edited = canonical.get("human_edits") or 0
    edited_chapters = canonical.get("human_edit_chapters") or 0
    if edited:
        # ONE template for the whole value, not a sentence assembled from
        # separate words. Assembling it borrowed `chapters_of` from the target
        # language while the nouns fell back to English, and a Swedish colophon
        # read "1 paragraphs av 1 chapters" — half-translated is worse than
        # either language alone. A single key is English until the block is
        # filled in, and then it is Swedish; never both.
        key = "human_edits_value_one" if edited == 1 else "human_edits_value"
        template = _label(l10n, key)
        try:
            value = template.format(paragraphs=edited, chapters=edited_chapters)
        except (KeyError, IndexError, ValueError):
            value = _L10N_FALLBACK[key].format(
                paragraphs=edited, chapters=edited_chapters)
        rows.append((_label(l10n, "human_edits"), value))

    if not rows:
        return ""

    dl_inner = "\n  ".join(
        f"<dt>{escape(k)}</dt><dd>{escape(v)}</dd>"
        for k, v in rows
    )
    return f"<h2>{escape(l10n['summary'])}</h2>\n<dl>\n  {dl_inner}\n</dl>"


# ── Cost / token breakdown rendering ────────────────────────────────────────


def _merge_usage(
    *stats_list: dict[str, Any] | None,
) -> dict[str, dict[str, int]]:
    """Sum usage_by_model dicts from multiple run-stats.

    For a polish output, both translate_stats and polish_stats can carry
    their own usage_by_model. Same model in both → buckets are summed.
    Models unique to one side → carried through unchanged.

    Translate-side stats may also carry `glossary_usage_by_model` (the
    glossary pass's per-model token tally, attached at production_summary
    save time). It is merged into the same dict so a Sonnet glossary +
    Sonnet translate sums into one bucket and a Sonnet+Opus
    glossary_two_pass renders as two distinct rows in the token breakdown.
    """
    merged: dict[str, dict[str, int]] = {}
    for s in stats_list:
        if not s:
            continue
        for source_key in ("usage_by_model", "glossary_usage_by_model"):
            ubm = s.get(source_key) or {}
            for model_id, bucket in ubm.items():
                dest = merged.setdefault(model_id, {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                })
                for key in dest:
                    dest[key] += int(bucket.get(key, 0) or 0)
                # Fold the pricing-routed variants back into the display
                # totals: *_long (long-context surcharge routing) and
                # *_batch (batch-discount routing, H6) are split out for
                # cost math only — the colophon's "Tokens: X in / Y out"
                # rows must show the whole job.
                dest["prompt_tokens"] += (
                    int(bucket.get("prompt_tokens_long", 0) or 0)
                    + int(bucket.get("prompt_tokens_batch", 0) or 0)
                    + int(bucket.get("prompt_tokens_long_batch", 0) or 0)
                )
                dest["completion_tokens"] += (
                    int(bucket.get("completion_tokens_long", 0) or 0)
                    + int(bucket.get("completion_tokens_batch", 0) or 0)
                    + int(bucket.get("completion_tokens_long_batch", 0) or 0)
                )
                dest["cache_creation_input_tokens"] += int(
                    bucket.get("cache_creation_input_tokens_batch", 0) or 0
                )
                dest["cache_read_input_tokens"] += int(
                    bucket.get("cache_read_input_tokens_batch", 0) or 0
                )
    return merged


# Non-breaking space — keeps thousand-separated numbers from line-breaking
# in the middle of the digits ("87 225" stays together visually).
_NBSP = " "


def _fmt_usd(amount: float) -> str:
    """Always 2 decimals prefixed with "$". Colophon is stationary so
    precision matters more than glance-readability."""
    return f"${amount:.2f}"


def _model_label_for_id(stats_list: tuple[dict[str, Any] | None, ...], model_id: str) -> str:
    """Look up a friendly label for a usage_by_model key. Both translate_stats
    and polish_stats already carry a model_label for *their* model — but a
    polish run can use a different model from translate, so the label
    might not match. Pick the first matching stats entry whose `model`
    field equals the model_id. Final fallback: model id tail.
    """
    for s in stats_list:
        if s and s.get("model") == model_id and s.get("model_label"):
            return s["model_label"]
    # Fallback: split off provider prefix ("mistral/mistral-large-latest" →
    # "mistral-large-latest"). Better than rendering the full id.
    return model_id.split("/", 1)[-1] if model_id else "—"


def _build_cost_rows(
    translate_stats: dict[str, Any] | None,
    polish_stats: dict[str, Any] | None,
    l10n: dict[str, str],
) -> list[tuple[str, str]]:
    """Build the cost / tokens / cache-savings rows for SAMMANFATTNING.

    Returns an empty list when no usage_by_model data is available (gamla
    jobb innan B1+B2 landade — backwards-compatible). Single-model output
    collapses to one "Tokens:" row; multi-model output expands to one
    "Tokens (Label):" row per model so the breakdown is auditable.
    """
    merged = _merge_usage(translate_stats, polish_stats)
    if not merged:
        return []

    # Sum cost + savings across both run-stats. Each stats dict has its
    # own precomputed cost_usd (from _build_run_stats), so we just add them.
    # Translate-side stats may also carry `glossary_cost_usd` + savings —
    # the glossary pass is part of producing the translation, so it
    # belongs in the visible total.
    total_cost = 0.0
    total_savings = 0.0
    cost_unpriceable = False
    for s in (translate_stats, polish_stats):
        if not s:
            continue
        # An explicit None means the run used a model with no PRICING entry, so
        # no honest total exists (see _build_run_stats). A *missing* key is an
        # old record predating cost tracking — that keeps contributing 0.0, as
        # before. Only the explicit sentinel suppresses the row.
        if s.get("cost_usd", 0.0) is None:
            cost_unpriceable = True
        total_cost += float(s.get("cost_usd") or 0.0)
        total_cost += float(s.get("glossary_cost_usd") or 0.0)
        total_savings += float(s.get("cache_savings_usd") or 0.0)
        total_savings += float(s.get("glossary_cache_savings_usd") or 0.0)

    rows: list[tuple[str, str]] = []
    # Omit the cost line entirely when it cannot be computed. Rendering "$0.00"
    # would understate real spend; rendering "unknown" would put a non-fact in
    # the delivered book. The token and cache rows below still carry the run's
    # measurable facts.
    if not cost_unpriceable:
        rows.append((l10n["cost"], _fmt_usd(total_cost)))

    # Tokens — one line for single-model runs, one per model for multi-model.
    if len(merged) == 1:
        bucket = next(iter(merged.values()))
        prompt = int(bucket.get("prompt_tokens", 0) or 0)
        completion = int(bucket.get("completion_tokens", 0) or 0)
        rows.append((
            l10n["tokens"],
            f"{_fmt_int(prompt)} {l10n['tokens_in']} / {_fmt_int(completion)} {l10n['tokens_out']}",
        ))
    else:
        # Stable order: largest spend first so the colophon reads
        # "biggest contributor at the top" rather than dict-iteration order.
        ordered = sorted(
            merged.items(),
            key=lambda kv: int(kv[1].get("prompt_tokens", 0) or 0)
                         + int(kv[1].get("completion_tokens", 0) or 0),
            reverse=True,
        )
        stats_tuple = (translate_stats, polish_stats)
        for model_id, bucket in ordered:
            label = _model_label_for_id(stats_tuple, model_id)
            prompt = int(bucket.get("prompt_tokens", 0) or 0)
            completion = int(bucket.get("completion_tokens", 0) or 0)
            rows.append((
                f"{l10n['tokens'][:-1]} ({label}):",
                f"{_fmt_int(prompt)} {l10n['tokens_in']} / {_fmt_int(completion)} {l10n['tokens_out']}",
            ))

    # Cache row — only if any cache activity happened, and only show the
    # savings parenthetical when net savings ≥ $0.01 (rounding to
    # $0.00 on tiny jobs would render "($0.00 saved)" which looks broken).
    total_cache_read = sum(
        int(b.get("cache_read_input_tokens", 0) or 0) for b in merged.values()
    )
    total_cache_write = sum(
        int(b.get("cache_creation_input_tokens", 0) or 0) for b in merged.values()
    )
    if total_cache_read or total_cache_write:
        cache_text = (
            f"{_fmt_int(total_cache_read)} {l10n['cache_read']}, "
            f"{_fmt_int(total_cache_write)} {l10n['cache_written']}"
        )
        # Savings come from the same unpriced rates as the cost total — if the
        # total is unpriceable, so is this parenthetical. The read/written token
        # counts are measured, not priced, so the row itself still renders.
        if not cost_unpriceable and total_savings >= 0.01:
            cache_text += f" ({_fmt_usd(total_savings)} {l10n['cache_saved']})"
        rows.append((l10n["cache"], cache_text))

    # Auto-normalisering row — surfaces whether the asterisk auto-fix step
    # ran, succeeded, was skipped (no source available — standalone polish),
    # or crashed (warning). Three states, mutually exclusive; rendered only
    # for the most recent pass (translate or polish — not aggregated, since
    # each pass is independent and the user wants the current job's status).
    norm_row = _build_normalisation_row(translate_stats, polish_stats, l10n)
    if norm_row is not None:
        rows.append(norm_row)

    return rows


def _build_normalisation_row(
    translate_stats: dict[str, Any] | None,
    polish_stats: dict[str, Any] | None,
    l10n: dict[str, str],
) -> tuple[str, str] | None:
    """Render the auto-normalization row, or None to suppress it.

    The MOST RECENT pass's normalisation state wins (polish if both are
    present; translate otherwise). Pipeline-idempotency: each pass
    normalises against its own source, so the current pass's stats are
    what the user wants to see — not an aggregate across both runs.
    """
    most_recent = polish_stats if polish_stats else translate_stats
    if not most_recent:
        return None
    count = most_recent.get("asterisks_normalised")
    warning = most_recent.get("normalisation_warning")
    skipped = most_recent.get("normalisation_skipped")

    if warning:
        return (l10n["auto_norm"], l10n["auto_norm_failed"])
    if skipped == "no_original_available":
        return (l10n["auto_norm"], l10n["auto_norm_no_source"])
    if isinstance(count, int) and count > 0:
        return (l10n["auto_norm"], l10n["auto_norm_count"].format(count=count))
    # count == 0 with no warning/skip: silent success — clean translation,
    # no markup defects to fix. Don't pollute the colophon with a no-op row.
    return None


def _model_fallback(model_id: str | None) -> str:
    if not model_id:
        return "—"
    return model_id.split("/", 1)[-1]


def _fmt_runtime(started: float | None, finished: float | None, l10n: dict[str, str]) -> str:
    if not started or not finished or finished <= started:
        return "—"
    return _fmt_seconds(finished - started, l10n)


def _fmt_temperature(value: float) -> str:
    """Format a sampling temperature as a single-decimal string ('0.3')."""
    return f"{value:.1f}"


def _fmt_seconds(seconds: float, l10n: dict[str, str]) -> str:
    if seconds < 60:
        n = int(seconds)
        unit = l10n["second"] if n == 1 else l10n["seconds"]
        return f"{n} {unit}"
    minutes = int(seconds // 60)
    remaining_seconds = int(seconds % 60)
    if minutes < 60:
        if remaining_seconds == 0:
            unit = l10n["minute"] if minutes == 1 else l10n["minutes"]
            return f"{minutes} {unit}"
        return f"{minutes} min {remaining_seconds} s"
    hours = minutes // 60
    minutes = minutes % 60
    if minutes == 0:
        unit = l10n["hour"] if hours == 1 else l10n["hours"]
        return f"{hours} {unit}"
    return f"{hours} h {minutes} min"


def _fmt_int(n: int) -> str:
    """Format an integer with non-breaking space as thousands separator."""
    return f"{int(n):,}".replace(",", _NBSP)


_MONTHS_EN = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _fmt_date(ts: float) -> str:
    """Render a unix timestamp as e.g. '13 May 2026' (locale-independent)."""
    try:
        dt = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone()
    except (OSError, OverflowError, ValueError):
        return "—"
    return f"{dt.day} {_MONTHS_EN[dt.month - 1]} {dt.year}"
