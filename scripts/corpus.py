"""Where the diagnostic scripts find real books.

Every `scripts/` and `scripts/diag/` probe that measures Libyx against real
EPUBs used to carry the developer's own library path and, in the RTL scripts,
the titles of the six non-Latin books that made up the test matrix. Neither
belongs in a public repository (D-598), and neither was ever useful to anyone
else: the paths only resolved on one machine.

So the corpus is named by the environment instead:

    LIBYX_CORPUS        one or more directories, `os.pathsep`-separated, each
                        scanned recursively for .epub files. Required.
    LIBYX_SAMPLE_EPUB   the single book the one-book probes use. Optional;
                        without it they take the first EPUB the corpus offers.

A script that needs "a Hebrew book" asks for one by language rather than by
name — `by_language("he")` reads `dc:language` out of each OPF. That is both
what the probe actually means and the reason it can run on someone else's
shelf.
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import sys
import zipfile
from pathlib import Path
from urllib.parse import unquote

_CACHE = Path(
    os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "libyx" / "corpus-languages.json"

#: Versioned in the NAME, so that changing the classifier retires the cache
#: instead of leaving a shelf classified by rules that no longer exist. The
#: first version of `script_of` called an English book Japanese; a cache that
#: survived the fix would have kept saying so.
_SCRIPT_CACHE = _CACHE.with_name("corpus-scripts-v3.json")

_DC_LANGUAGE = re.compile(rb"<dc:language[^>]*>\s*([a-zA-Z][a-zA-Z\-]*)", re.I)

_TAGS = re.compile(r"<[^>]+>")


def roots() -> list[Path]:
    """The corpus directories, or a clear exit if the caller has not set one."""
    raw = os.environ.get("LIBYX_CORPUS", "").strip()
    if not raw:
        sys.exit(
            "LIBYX_CORPUS is not set. Point it at one or more directories of "
            "EPUBs, separated by " + repr(os.pathsep) + ", e.g.\n"
            "    LIBYX_CORPUS=~/Books python3 " + " ".join(sys.argv))
    found = [Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip()]
    missing = [p for p in found if not p.is_dir()]
    if missing:
        sys.exit("LIBYX_CORPUS names directories that do not exist: "
                 + ", ".join(str(p) for p in missing))
    return found


def epubs(where: list[Path] | None = None, *, unique_names: bool = True) -> list[Path]:
    """Every EPUB under the corpus roots, in a stable order.

    `unique_names` drops a book that appears in two roots under the same file
    name, which is what a sorted shelf and an unsorted one usually mean.
    """
    out: list[Path] = []
    seen: set[str] = set()
    for root in (where if where is not None else roots()):
        for path in sorted(root.rglob("*.epub")):
            if unique_names:
                if path.name in seen:
                    continue
                seen.add(path.name)
            out.append(path)
    return out


def sample_book() -> Path:
    """The book a one-book probe should use."""
    override = os.environ.get("LIBYX_SAMPLE_EPUB", "").strip()
    if override:
        path = Path(override).expanduser()
        if not path.is_file():
            sys.exit(f"LIBYX_SAMPLE_EPUB does not exist: {path}")
        return path
    found = epubs()
    if not found:
        sys.exit("No EPUBs under LIBYX_CORPUS.")
    return found[0]


def language_of(path: Path) -> str | None:
    """The book's `dc:language`, lowercased, or None if it declares none."""
    try:
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if name.lower().endswith(".opf"):
                    hit = _DC_LANGUAGE.search(zf.read(name))
                    if hit:
                        return hit.group(1).decode("ascii", "replace").lower()
    except (zipfile.BadZipFile, OSError, KeyError):
        return None
    return None


def _language_index() -> dict[str, str]:
    """path -> language, cached; a book is read once per machine."""
    cache: dict[str, str] = {}
    if _CACHE.is_file():
        try:
            cache = json.loads(_CACHE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
    changed = False
    for path in epubs():
        key = str(path)
        if key not in cache:
            cache[key] = language_of(path) or ""
            changed = True
    if changed:
        _CACHE.parent.mkdir(parents=True, exist_ok=True)
        _CACHE.write_text(json.dumps(cache, indent=0), encoding="utf-8")
    return cache


def by_language(tag: str, *, limit: int = 1) -> list[Path]:
    """Books whose `dc:language` is `tag` or a region variant of it."""
    tag = tag.lower()
    hits = [Path(p) for p, lang in sorted(_language_index().items())
            if lang == tag or lang.startswith(tag + "-")]
    return [p for p in hits if p.is_file()][:limit]


def one_by_language(tag: str) -> Path:
    """The first book in `tag`, or a clear exit naming what is missing."""
    hits = by_language(tag)
    if not hits:
        sys.exit(f"No book with dc:language={tag!r} under LIBYX_CORPUS.")
    return hits[0]


# ── writing systems ─────────────────────────────────────────────────────────
#
# `dc:language` is what a book CLAIMS, and on 2026-09-09 that turned out not to
# be good enough to gate on. The sorted shelf holds exactly one book whose tag
# is not a Latin-script language — `ru` — and its first four documents carry 0
# Cyrillic characters against 1 541 Latin ones. A coverage check reading tags
# alone would have reported Cyrillic as covered and been wrong, which is the
# precise failure this module exists to stop: every §6 backend criterion was
# measured on a shelf its own numbers implied was broader than it was
# (docs/NONLATIN_BACKEND_INVESTIGATION.md §1).
#
# So the system is read out of the TEXT, and the tag is kept only to report
# where the two disagree.

#: Unicode ranges, most specific first — kana before Han, because a Japanese
#: book is mostly Han characters and only kana tells it apart from Chinese.
_RANGES: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("kana",       ((0x3040, 0x30FF),)),
    ("hangul",     ((0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F))),
    ("han",        ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF))),
    ("arabic",     ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF),
                    (0xFE70, 0xFEFF))),
    ("hebrew",     ((0x0590, 0x05FF), (0xFB1D, 0xFB4F))),
    ("cyrillic",   ((0x0400, 0x04FF),)),
    ("greek",      ((0x0370, 0x03FF),)),
    ("thai",       ((0x0E00, 0x0E7F),)),
    ("devanagari", ((0x0900, 0x097F),)),
)

#: The writing systems a backend measurement has to have seen. Mirrors the
#: matrix in `scripts/diag/rtl_e2e_all.py` — the two are pinned together by
#: `tests/test_corpus_script_coverage.py`, because a required set that can
#: silently shrink is the same defect in a different file.
#:
#: `latin-vi` is in the list and is not a script. Vietnamese is Latin-script
#: and left-to-right, and it is here because it means something entirely
#: different by `text-align: right` than an RTL book does — it is the case that
#: proves the direction flip stays narrow. It is the one entry keyed off
#: `dc:language` rather than off codepoints, for the obvious reason.
REQUIRED_SYSTEMS: tuple[str, ...] = (
    "han", "kana", "hangul", "arabic", "hebrew", "latin-vi",
)


def _content_docs(zf: zipfile.ZipFile) -> list[str]:
    """The book's content documents, in spine order.

    **Not by file extension.** 56 of 1 003 books on the reference shelf name
    their chapters `.xml` — Feedbooks editions, whose manifest is entirely
    correct and whose text an extension guess cannot see at all. They came back
    `unknown`, which understates coverage: the safe direction, but still wrong.

    Spine order also makes "the middle of the book" mean what it says. A zip's
    entry order is arbitrary, so the previous middle was the middle of nothing.

    Falls back to the extension guess when there is no readable OPF, which is
    the only case left where a name is all there is to go on.
    """
    import xml.etree.ElementTree as ET

    opfs = [n for n in zf.namelist() if n.lower().endswith(".opf")]
    if opfs:
        try:
            root = ET.fromstring(zf.read(opfs[0]))
            ns = {"opf": "http://www.idpf.org/2007/opf"}
            base = posixpath.dirname(opfs[0])
            manifest = {
                item.get("id"): posixpath.normpath(
                    posixpath.join(base, unquote(item.get("href") or "")))
                for item in root.iterfind(".//opf:manifest/opf:item", ns)
                if item.get("media-type") == "application/xhtml+xml"
            }
            names = [manifest[ref.get("idref")]
                     for ref in root.iterfind(".//opf:spine/opf:itemref", ns)
                     if manifest.get(ref.get("idref"))]
            present = set(zf.namelist())
            names = [n for n in names if n in present]
            if names:
                return names
        except (ET.ParseError, OSError, KeyError, ValueError):
            pass
    return [n for n in zf.namelist()
            if n.lower().endswith((".xhtml", ".html", ".htm"))]


#: A system has to hold this share of a book's letters to be called the book's
#: system. Measured need, not a guess: at "any occurrence at all" the reference
#: shelf reported one Japanese book, and it was an `en-us` title carrying a
#: handful of kana in a quotation. A gate that counts a stray glyph as coverage
#: reports a writing system as tested when nothing tested it, which is the
#: exact failure this module exists to prevent, in the dangerous direction.
_SHARE = 0.10


def script_of(path: Path, *, sample_docs: int = 8) -> str:
    """The dominant writing system in a book's text, read from codepoints.

    Returns one of `_RANGES`' names, `latin`, or `unknown` for a book that
    cannot be opened or holds no letters at all. Markup is stripped first: an
    XHTML file is mostly ASCII tag names whatever language it is written in,
    and counting those makes every book Latin.

    Documents are sampled from the MIDDLE of the spine order. The first few
    files in an EPUB are cover, title page and copyright — often an image and
    barely a word — and sampling from the front returned `unknown` for 56 of
    1 003 books that plainly have text in them.
    """
    try:
        with zipfile.ZipFile(path) as zf:
            names = _content_docs(zf)
            if not names:
                return "unknown"
            mid = max(0, len(names) // 2 - sample_docs // 2)
            raw = b"".join(zf.read(n) for n in names[mid:mid + sample_docs])
    except (zipfile.BadZipFile, OSError, KeyError):
        return "unknown"
    text = _TAGS.sub(" ", raw.decode("utf-8", "replace"))
    counts: dict[str, int] = {}
    latin = 0
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        for name, spans in _RANGES:
            if any(lo <= cp <= hi for lo, hi in spans):
                counts[name] = counts.get(name, 0) + 1
                break
        else:
            if cp < 0x0250:
                latin += 1
    total = sum(counts.values()) + latin
    if not total:
        return "unknown"
    counts = {k: v for k, v in counts.items() if v >= _SHARE * total}
    # Japanese prose is roughly half kana and half Han, so kana clears the
    # share threshold in any real Japanese book — and only Han would win on
    # weight, filing every one of them under Chinese.
    if "kana" in counts:
        return "kana"
    if not counts:
        return "latin"
    top = max(counts, key=lambda k: counts[k])
    return top if counts[top] >= latin else "latin"


def _script_index() -> dict[str, str]:
    """path -> writing system, cached; a book is read once per machine."""
    cache: dict[str, str] = {}
    if _SCRIPT_CACHE.is_file():
        try:
            cache = json.loads(_SCRIPT_CACHE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
    changed = False
    for path in epubs():
        key = str(path)
        if key not in cache:
            cache[key] = script_of(path)
            changed = True
    if changed:
        _SCRIPT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _SCRIPT_CACHE.write_text(json.dumps(cache, indent=0), encoding="utf-8")
    return cache


def script_census() -> dict[str, int]:
    """How many books of each writing system the corpus holds.

    `latin-vi` is counted alongside the codepoint-derived systems, from
    `dc:language`; a Vietnamese book is also counted under `latin`, because it
    is one.

    **Counts only books under the CURRENT roots.** Both indexes are caches
    keyed by absolute path and they outlive any one value of `LIBYX_CORPUS`, so
    a shelf measured last week is still in the file. Left unfiltered, the
    census reported Vietnamese as covered while pointed at a shelf holding no
    Vietnamese book at all — coverage claimed for a book the run could not have
    opened.
    """
    here = {str(p) for p in epubs()}
    scripts = _script_index()
    out: dict[str, int] = {}
    for path, system in scripts.items():
        if path in here:
            out[system] = out.get(system, 0) + 1
    vi = sum(1 for p in by_language("vi", limit=10_000) if str(p) in here)
    if vi:
        out["latin-vi"] = vi
    return out


def mislabelled() -> list[tuple[str, str, str]]:
    """Books whose `dc:language` claims a system the text does not show.

    `(name, tag, actual system)`. Only non-Latin claims are checked — a book
    tagged `en` that is really Swedish is not this function's business, and
    `und` claims nothing at all.
    """
    claims = {
        "ru": "cyrillic", "uk": "cyrillic", "bg": "cyrillic",
        "zh": "han", "ja": "kana", "ko": "hangul",
        "ar": "arabic", "fa": "arabic", "he": "hebrew",
        "el": "greek", "th": "thai", "hi": "devanagari",
    }
    here = {str(p) for p in epubs()}
    langs, scripts = _language_index(), _script_index()
    out = []
    for path, tag in sorted(langs.items()):
        if path not in here:
            continue
        base = (tag or "").split("-")[0]
        want = claims.get(base)
        if want and scripts.get(path, "unknown") not in (want, "unknown"):
            out.append((Path(path).name, tag, scripts.get(path, "unknown")))
    return out


def missing_systems(required: "tuple[str, ...]" = REQUIRED_SYSTEMS) -> list[str]:
    """Which of `required` the corpus cannot supply a single book for."""
    have = script_census()
    return [s for s in required if not have.get(s)]
