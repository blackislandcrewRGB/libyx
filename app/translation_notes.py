"""Reader-facing translation-analysis afterword.

Surfaces the critic/reviewer's findings — which Libyx already computes during
the polish pass (or a standalone review pass) and persists to
``polish_chapters/{sid}.critic.json`` — as an optional back-matter
"About this translation" page in the output EPUB.

The reviewer's job is to spot where idiom, cultural reference, subtext or
register made the translation a judgment call. Today those findings only steer
polish and are then discarded; this module turns the same data into a
transparent note for the reader.

Pure builders live here. The page is injected in-memory at EPUB-assembly time
and is **never** written into the canonical chapter XHTML on disk — mirrors
``app/colophon.py`` so a later polish/translate round-trip reads pristine
chapters. See ``docs/LITERARY_FIDELITY_INVESTIGATION.md`` §10–§11.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from html import escape

from app.epub_backend import Book, TocLeaf, new_document

from app.critic import CriticIssue, CriticResult

logger = logging.getLogger(__name__)

# Semantically an afterword. The integration layer adds this token to
# epub.NON_TRANSLATABLE_EPUB_TYPES so a future round-trip skips the page.
_AFTERWORD_EPUB_TYPE = "afterword"
_AFTERWORD_ID = "libyx_analysis"

# Issue types surfaced in the reader-facing afterword. Every critic type is
# included (the "translation notes" page reports any significant judgment call
# or miss — accuracy and literary alike); the severity floor below keeps it to
# the ones worth a reader's attention.
DEFAULT_NOTE_TYPES: frozenset[str] = frozenset({
    "cultural_miss", "lost_subtext", "register_mismatch", "voice_drift",
    "dialogue_flat", "mistranslation", "omission", "addition", "literalism",
    "awkward_prose",
})

_SEVERITY_RANK: dict[str, int] = {"minor": 1, "moderate": 2, "critical": 3}
DEFAULT_MIN_SEVERITY = "moderate"


# ── Data model ────────────────────────────────────────────────────────


@dataclass
class ChapterNotes:
    """The reader-relevant issues kept for one chapter."""

    chapter_name: str
    issues: list[CriticIssue]


@dataclass
class AnalysisNotes:
    """Filtered, spine-ordered notes ready to render as an afterword."""

    chapters: list[ChapterNotes] = field(default_factory=list)
    chapters_reviewed: int = 0
    critic_model: str | None = None

    @property
    def total_notes(self) -> int:
        return sum(len(c.issues) for c in self.chapters)

    @property
    def has_content(self) -> bool:
        return self.total_notes > 0


# ── Build (pure) ──────────────────────────────────────────────────────


def build_analysis_notes(
    per_chapter: "list[tuple[str, CriticResult | None]]",
    *,
    note_types: frozenset[str] = DEFAULT_NOTE_TYPES,
    min_severity: str = DEFAULT_MIN_SEVERITY,
) -> AnalysisNotes:
    """Filter per-chapter critic results down to reader-relevant notes.

    ``per_chapter`` is a spine-ordered list of ``(chapter_name, result)`` where
    ``result`` is a ``CriticResult`` or ``None`` (chapter never reviewed —
    e.g. too short, or the critic call failed). Keeps only issues whose type is
    in ``note_types`` and whose severity is at least ``min_severity``; chapters
    with no surviving issues are dropped. Pure — no I/O.
    """
    min_rank = _SEVERITY_RANK.get(min_severity, _SEVERITY_RANK[DEFAULT_MIN_SEVERITY])
    chapters: list[ChapterNotes] = []
    reviewed = 0
    model: str | None = None

    for name, result in per_chapter:
        if result is None:
            continue
        reviewed += 1
        if model is None and result.critic_model:
            model = result.critic_model
        kept = [
            iss
            for iss in result.issues
            if iss.issue_type in note_types
            and _SEVERITY_RANK.get(iss.severity, 0) >= min_rank
        ]
        if kept:
            chapters.append(ChapterNotes(chapter_name=name, issues=kept))

    return AnalysisNotes(
        chapters=chapters, chapters_reviewed=reviewed, critic_model=model
    )


# ── Localisation ──────────────────────────────────────────────────────
#
# Page scaffolding (title / intro / category labels). English default; Swedish
# included because it is the dominant target language. Extend as needed — the
# issue `explanation` text itself comes from the critic in whatever language it
# produced (typically English); that is a known limitation, not handled here.

_L10N: dict[str, dict[str, str]] = {
    "en": {
        "lang": "en",
        "page_title": "About this translation",
        "intro": (
            "An automated reviewer read this translation and flagged the "
            "passages below — places where it made a judgment call or where the "
            "translation could be tightened. They are shared for transparency: "
            "the translation may well handle them, these are simply the moments "
            "worth a second thought."
        ),
        "none": "The reviewer flagged no significant difficulties.",
        "footer": "Generated by Libyx automated review",
    },
    "sv": {
        "lang": "sv",
        "page_title": "Om den här översättningen",
        "intro": (
            "En automatisk granskare läste den här översättningen och "
            "markerade passagerna nedan — ställen där den gjorde en "
            "bedömningsfråga eller där översättningen kunde stramas åt. De "
            "delas för öppenhetens skull: översättningen kan mycket väl hantera "
            "dem, det här är helt enkelt ögonblicken värda en extra tanke."
        ),
        "none": "Granskaren markerade inga betydande svårigheter.",
        "footer": "Genererad av Libyx automatiska granskning",
    },
}

_TYPE_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "cultural_miss": "Cultural reference",
        "lost_subtext": "Subtext & nuance",
        "register_mismatch": "Tone & register",
        "voice_drift": "Authorial voice",
        "dialogue_flat": "Dialogue",
        "mistranslation": "Mistranslation",
        "omission": "Omission",
        "addition": "Added text",
        "literalism": "Too literal",
        "awkward_prose": "Awkward phrasing",
        "glossary_violation": "Glossary term",
    },
    "sv": {
        "cultural_miss": "Kulturell referens",
        "lost_subtext": "Undertext & nyans",
        "register_mismatch": "Ton & register",
        "voice_drift": "Berättarröst",
        "dialogue_flat": "Dialog",
        "mistranslation": "Felöversättning",
        "omission": "Utelämnande",
        "addition": "Tillagd text",
        "literalism": "För ordagrant",
        "awkward_prose": "Tafatt formulering",
        "glossary_violation": "Ordlisteterm",
    },
}


def _l10n_for(target_language: str) -> dict[str, str]:
    key = (target_language or "").strip().lower()
    if key.startswith("sv") or key in ("swedish", "svenska"):
        return _L10N["sv"]
    return _L10N["en"]


# ── Render (pure) ─────────────────────────────────────────────────────

_CSS = """\
body { font-family: Georgia, serif; line-height: 1.6; padding: 2em 1.5em; max-width: 36em; margin: 0 auto; }
h1 { font-size: 1.4em; text-align: center; letter-spacing: 0.06em; margin-bottom: 0.4em; font-weight: normal; }
.intro { font-style: italic; color: #555; margin-bottom: 2em; text-align: center; }
h2 { font-size: 1.05em; margin-top: 1.8em; margin-bottom: 0.6em; font-weight: normal; border-bottom: 1px solid #ddd; padding-bottom: 0.2em; }
.note { margin: 0 0 1.1em; }
.note .cat { font-size: 0.75em; text-transform: uppercase; letter-spacing: 0.06em; color: #888; }
.note blockquote { margin: 0.3em 0; padding-left: 0.8em; border-left: 2px solid #ccc; color: #444; font-style: italic; }
.note p { margin: 0.2em 0; }
.footer { font-size: 0.8em; color: #999; text-align: center; margin-top: 2.5em; }
"""


def build_afterword_xhtml(
    notes: AnalysisNotes,
    *,
    target_language: str = "English",
) -> str:
    """Render the analysis afterword as a complete XHTML document.

    Pure — no I/O. The body carries ``epub:type="afterword"`` so a future
    polish/translate round-trip can classify it as non-translatable. When
    ``notes`` has no chapters the page still renders, stating that nothing was
    flagged (callers normally skip injection in that case — see
    ``AnalysisNotes.has_content``).
    """
    l10n = _l10n_for(target_language)
    labels = _TYPE_LABELS.get(l10n["lang"], _TYPE_LABELS["en"])
    lang_attr = l10n["lang"]
    page_title = escape(l10n["page_title"])

    if notes.chapters:
        intro_html = f'<p class="intro">{escape(l10n["intro"])}</p>'
        sections: list[str] = []
        for ch in notes.chapters:
            items = []
            for iss in ch.issues:
                cat = escape(labels.get(iss.issue_type, iss.issue_type))
                span_html = (
                    f"<blockquote>«{escape(iss.span)}»</blockquote>"
                    if iss.span
                    else ""
                )
                items.append(
                    f'<div class="note"><span class="cat">{cat}</span>'
                    f"{span_html}<p>{escape(iss.explanation)}</p></div>"
                )
            sections.append(
                f"<h2>{escape(ch.chapter_name)}</h2>\n" + "\n".join(items)
            )
        body_core = "\n".join(sections)
    else:
        intro_html = ""
        body_core = f'<p class="intro">{escape(l10n["none"])}</p>'

    footer_html = f'<div class="footer">{escape(l10n["footer"])}</div>'

    return f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="{lang_attr}" xml:lang="{lang_attr}">
<head>
  <title>{page_title}</title>
  <meta http-equiv="default-style" content="text/html; charset=utf-8"/>
  <style type="text/css">{_CSS}</style>
</head>
<body epub:type="{_AFTERWORD_EPUB_TYPE}">
<h1>{page_title}</h1>
{intro_html}
{body_core}
{footer_html}
</body>
</html>
"""


# ── Inject (mutates EpubBook) ─────────────────────────────────────────


def _unique_id(book: Book, base: str) -> str:
    existing = {it.get_id() for it in book.get_items()}
    if base not in existing:
        return base
    i = 2
    while f"{base}_v{i}" in existing:
        i += 1
    return f"{base}_v{i}"


def inject_afterword(
    book: Book,
    xhtml: str,
    *,
    target_language: str = "English",
) -> bool:
    """Append the analysis afterword as the last spine item (best-effort).

    Mirrors ``app.colophon.inject_colophon`` but places the page at the **end**
    of the spine (back matter) and **appends** to the TOC. Returns False on any
    failure so the EPUB build never fails because of this. Mutates ``book``.
    """
    try:
        item_id = _unique_id(book, _AFTERWORD_ID)
        href = f"{item_id}.xhtml"
        l10n = _l10n_for(target_language)
        item = new_document(
            uid=item_id,
            file_name=href,
            title=l10n["page_title"],
            lang=l10n["lang"],
        )
        from app.epub import fit_injected_page
        item.set_content(fit_injected_page(xhtml, book).encode("utf-8"))
        book.add_item(item)

        spine = list(book.spine)
        spine.append((item_id, "yes"))
        book.spine = spine

        book.toc = list(book.toc) + [TocLeaf(href, l10n["page_title"], item_id)]

        logger.info("Injected analysis afterword (id=%s) into output EPUB", item_id)
        return True
    except Exception as exc:
        logger.warning(
            "Afterword injection failed (%s) — building output without it", exc
        )
        return False
