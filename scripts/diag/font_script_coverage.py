"""Embedded fonts in the corpus, and whether they can spell the target scripts.

Read-only probe for `docs/SCRIPT_COVERAGE_INVESTIGATION.md`. Answers, over
every EPUB `LIBYX_CORPUS` offers:

  Q1  which books embed fonts (manifest media-type, manifest extension, and
      archive extension — three counts, because they do not agree);
  Q2  whether an embedded family is applied to body prose or only to
      decoration — an APPROXIMATION of the cascade: for every text node the
      nearest ancestor-or-self that any `font-family` rule matches decides,
      and a rule naming an embedded family on that element wins over one
      that does not. No specificity, no `!important`, no inline `style`
      (counted separately), no `@import`;
  Q3  cmap coverage of each embedded font against the letters and marks the
      56 UI locale catalogs contain — a SAMPLE of each language, not its
      alphabet;
  Q4a which books carry `META-INF/encryption.xml`, and what it declares;
  Q4d which books would take D-639's identifier backfill;
  Q6  which families the no-font majority names in its CSS.

Runs under a throwaway venv that has fontTools (MIT) and brotli — neither is
a project dependency, and this script must never become the reason one is.

    LIBYX_CORPUS=<shelf> <scratch venv>/bin/python \
        scripts/diag/font_script_coverage.py --jobs 6 --out <file.json>
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import posixpath
import re
import sys
import time
import unicodedata
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
LOCALES = REPO / "src" / "i18n" / "locales"

FONT_MEDIA = {
    "application/font-sfnt", "application/font-woff", "application/font-woff2",
    "application/x-font-ttf", "application/x-font-otf", "application/x-font-truetype",
    "application/x-font-opentype", "application/vnd.ms-opentype", "application/x-truetype-font",
    "font/ttf", "font/otf", "font/woff", "font/woff2", "font/sfnt", "font/opentype",
    "font/truetype", "application/octet-stream",  # octet-stream only counts with a font extension
}
FONT_EXT = (".ttf", ".otf", ".woff", ".woff2", ".ttc")
IDPF_OBF = "http://www.idpf.org/2008/embedding"
ADOBE_OBF = "http://ns.adobe.com/pdf/enc#RC"
KOBO_BUILTIN = {"amasis", "avenir next", "caecilia", "georgia", "gill sans", "kobo nickel",
                "malabar", "gothic", "ryumin", "dyslexie", "opendyslexic"}
GENERIC = {"serif", "sans-serif", "monospace", "cursive", "fantasy", "system-ui",
           "inherit", "initial", "unset", "ui-serif", "ui-sans-serif", "ui-monospace"}
PROSE_SELECTORS = {"body", "html", "*", "p", "div", "body p", "html body"}

NS = {"opf": "http://www.idpf.org/2007/opf", "dc": "http://purl.org/dc/elements/1.1/",
      "c": "urn:oasis:names:tc:opendocument:xmlns:container",
      "enc": "http://www.w3.org/2001/04/xmlenc#", "x": "http://www.w3.org/1999/xhtml"}

_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_URL = re.compile(r"""url\(\s*['"]?([^'")]+)['"]?\s*\)""", re.I)
_FAMILY_DECL = re.compile(r"(?:^|;|\{)\s*font-family\s*:\s*([^;}]+)", re.I)
_FONT_SHORTHAND = re.compile(r"(?:^|;|\{)\s*font\s*:\s*([^;}]+)", re.I)


# ── CSS, approximately ──────────────────────────────────────────────────────

def _split_rules(css: str):
    """Yield (selector_text, declarations) for every rule, flattening @media.

    A hand parser: the question is which selectors name which family, and a
    real CSS parser would add a dependency to answer it."""
    css = _COMMENT.sub("", css)
    i, n = 0, len(css)
    while i < n:
        j = css.find("{", i)
        if j == -1:
            return
        head = css[i:j].strip()
        depth, k = 1, j + 1
        while k < n and depth:
            if css[k] == "{":
                depth += 1
            elif css[k] == "}":
                depth -= 1
            k += 1
        body = css[j + 1:k - 1]
        i = k
        if not head:
            continue
        if head.startswith("@"):
            low = head.lower()
            if low.startswith(("@media", "@supports", "@document")):
                yield from _split_rules(body)
            elif low.startswith("@font-face"):
                yield ("@font-face", body)
            # @page, @import, @charset, @namespace, @keyframes: nothing to say
            continue
        yield (head, body)


def _families(decl_value: str) -> list[str]:
    out = []
    for part in decl_value.split(","):
        fam = part.strip().strip("'\"").strip()
        if fam.lower().endswith("!important"):
            fam = fam[:-10].strip()
        if fam:
            out.append(fam)
    return out


def _family_of_decls(body: str) -> list[str]:
    fams: list[str] = []
    for m in _FAMILY_DECL.finditer(body):
        fams.extend(_families(m.group(1)))
    for m in _FONT_SHORTHAND.finditer(body):        # `font: 1em/1.4 "X", serif`
        tail = m.group(1).split("/")[-1]
        tokens = tail.split(None, 1)
        if len(tokens) == 2 and ("," in tokens[1] or '"' in tokens[1] or "'" in tokens[1]):
            fams.extend(_families(tokens[1]))
    return fams


# ── the archive ─────────────────────────────────────────────────────────────

def _opf_path(zf: zipfile.ZipFile) -> str:
    from lxml import etree
    root = etree.fromstring(zf.read("META-INF/container.xml"))
    el = root.find(".//c:rootfile", NS)
    return el.get("full-path") if el is not None else ""


def _resolve(base_entry: str, href: str) -> str:
    return posixpath.normpath(posixpath.join(posixpath.dirname(base_entry), unquote(href.split("#")[0])))


def _letters(text: str) -> set[str]:
    return {ch for ch in text if unicodedata.category(ch)[0] in ("L", "M")}


#: The script each catalog is written in, as the prefix of the Unicode
#: character name. A Tamil catalog still carries "OK", "API" and product
#: names in Latin letters; counting those would credit a Latin-only font with
#: 40 % Tamil coverage (measured on the first smoke run).
_SCRIPT_OF_LOCALE = {
    "ar": ("ARABIC",), "fa": ("ARABIC",), "ur": ("ARABIC",),
    "he": ("HEBREW",), "el": ("GREEK",),
    "be": ("CYRILLIC",), "bg": ("CYRILLIC",), "mk": ("CYRILLIC",), "ru": ("CYRILLIC",),
    "sr-Cyrl": ("CYRILLIC",), "uk": ("CYRILLIC",),
    "bn": ("BENGALI",), "hi": ("DEVANAGARI",), "mr": ("DEVANAGARI",),
    "ml": ("MALAYALAM",), "ta": ("TAMIL",), "te": ("TELUGU",), "th": ("THAI",),
    "ja": ("CJK", "HIRAGANA", "KATAKANA", "IDEOGRAPHIC"),
    "ko": ("HANGUL", "CJK"),
    "zh-Hans": ("CJK", "IDEOGRAPHIC"), "zh-Hant": ("CJK", "IDEOGRAPHIC"),
}


def _in_script(ch: str, locale: str) -> bool:
    prefixes = _SCRIPT_OF_LOCALE.get(locale, ("LATIN", "COMBINING"))
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return False
    return name.startswith(prefixes)


def _locale_sets() -> dict[str, set[str]]:
    """Letters and marks of every UI catalog, in the catalog's own script:
    a sample of each language, never its alphabet."""
    out: dict[str, set[str]] = {}
    for path in sorted(LOCALES.glob("*.json")):
        chars: set[str] = set()

        def walk(v):
            if isinstance(v, str):
                chars.update(_letters(v))
            elif isinstance(v, dict):
                for x in v.values():
                    walk(x)
            elif isinstance(v, list):
                for x in v:
                    walk(x)
        walk(json.loads(path.read_text(encoding="utf-8")))
        out[path.stem] = {c for c in chars if _in_script(c, path.stem)}
    return out


def _deobfuscate(data: bytes, algorithm: str, uid: str) -> bytes:
    if algorithm == IDPF_OBF:
        key = hashlib.sha1(re.sub(r"[ \t\r\n]", "", uid).encode("utf-8")).digest()
        span = 1040
    elif algorithm == ADOBE_OBF:
        hexed = re.sub(r"[^0-9a-fA-F]", "", uid.replace("urn:uuid:", ""))
        key = bytes.fromhex(hexed[:32]) if len(hexed) >= 32 else b""
        span = 1024
    else:
        return data
    if not key:
        return data
    head = bytes(b ^ key[i % len(key)] for i, b in enumerate(data[:span]))
    return head + data[span:]


def _cmap(data: bytes) -> set[int] | str:
    from fontTools.ttLib import TTFont
    try:
        font = TTFont(io.BytesIO(data), lazy=True, fontNumber=0)
        table = font.getBestCmap() or {}
        return set(table)
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {str(exc)[:80]}"


def one(job) -> dict:
    path_str, want_cmap = job
    from lxml import etree
    from cssselect import GenericTranslator, SelectorError

    path = Path(path_str)
    row: dict = {"book": path.name, "error": None}
    try:
        zf = zipfile.ZipFile(path)
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"zip: {type(exc).__name__}"
        return row
    with zf:
        names = set(zf.namelist())
        try:
            opf_path = _opf_path(zf)
            opf = etree.fromstring(zf.read(opf_path))
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"opf: {type(exc).__name__}"
            return row
        row["version"] = opf.get("version", "")
        # ── identifiers (Q4d) ───────────────────────────────────────────
        wanted = (opf.get("unique-identifier") or "").strip()
        ids = [(el.get("id") or "", (el.text or "").strip())
               for el in opf.findall(".//dc:identifier", NS)]
        declared = [v for _i, v in ids if v]
        named = next((v for i, v in ids if i == wanted), None)
        row["uid"] = named or ""
        row["uid_usable"] = bool(named)
        row["backfill_source"] = ("none" if named else
                                  "another-identifier" if declared else
                                  "unique-identifier-attr" if wanted and wanted != "id" else
                                  "urn:libyx-digest")
        # ── manifest (Q1) ───────────────────────────────────────────────
        manifest = opf.find("opf:manifest", NS)
        items = [] if manifest is None else manifest.findall("opf:item", NS)
        fonts_media, fonts_ext, css_items, docs = [], [], [], []
        for it in items:
            href, mt = it.get("href") or "", (it.get("media-type") or "").lower()
            entry = _resolve(opf_path, href)
            ext = posixpath.splitext(entry.lower())[1]
            if mt in FONT_MEDIA and (mt != "application/octet-stream" or ext in FONT_EXT):
                fonts_media.append(entry)
            if ext in FONT_EXT:
                fonts_ext.append(entry)
            if mt == "text/css":
                css_items.append(entry)
            if mt == "application/xhtml+xml":
                docs.append(entry)
        archive_fonts = [n for n in names if n.lower().endswith(FONT_EXT)]
        row["fonts_by_media"] = len(fonts_media)
        row["fonts_by_ext"] = len(fonts_ext)
        row["fonts_in_archive"] = len(archive_fonts)
        font_entries = sorted(set(fonts_media) | set(fonts_ext) | set(archive_fonts))
        row["font_entries"] = len(font_entries)
        row["font_bytes"] = sum(zf.getinfo(n).file_size for n in font_entries if n in names)
        row["font_media_types"] = sorted({(it.get("media-type") or "").lower() for it in items
                                          if _resolve(opf_path, it.get("href") or "") in set(fonts_ext)})
        # ── encryption.xml (Q4a) ────────────────────────────────────────
        row["encryption"] = None
        if "META-INF/encryption.xml" in names:
            algos: list[tuple[str, str]] = []
            try:
                enc = etree.fromstring(zf.read("META-INF/encryption.xml"))
                for ed in enc.iter("{%s}EncryptedData" % NS["enc"]):
                    m = ed.find("enc:EncryptionMethod", NS)
                    ref = ed.find(".//enc:CipherReference", NS)
                    algos.append(((m.get("Algorithm") if m is not None else "?"),
                                  (ref.get("URI") if ref is not None else "?")))
            except Exception as exc:  # noqa: BLE001
                algos.append((f"unparseable: {type(exc).__name__}", "?"))
            kinds = Counter("idpf" if a == IDPF_OBF else "adobe" if a == ADOBE_OBF else "other"
                            for a, _u in algos)
            font_refs = [u for a, u in algos if a in (IDPF_OBF, ADOBE_OBF)]
            row["encryption"] = {"entries": len(algos), "kinds": dict(kinds),
                                 "other_algorithms": sorted({a for a, _u in algos
                                                             if a not in (IDPF_OBF, ADOBE_OBF)}),
                                 "obfuscated_fonts": len(font_refs),
                                 "obfuscated_not_in_archive": sum(1 for u in font_refs
                                                                  if unquote(u) not in names)}
            row["obf_algorithm"] = {unquote(u): a for a, u in algos}
        else:
            row["obf_algorithm"] = {}
        # ── CSS: @font-face and who uses the families (Q2, Q6) ──────────
        face_family_to_entries: dict[str, set[str]] = {}
        family_rules: list[tuple[str, list[str], str]] = []   # (selector, families, where)
        named_families: Counter = Counter()

        def scan_css(text: str, base: str, where: str):
            for head, body in _split_rules(text):
                if head == "@font-face":
                    fams = _family_of_decls(body)
                    srcs = [_resolve(base, u) for u in _URL.findall(body)]
                    for fam in fams:
                        face_family_to_entries.setdefault(fam.lower(), set()).update(
                            s for s in srcs if s in names)
                    continue
                fams = _family_of_decls(body)
                if fams:
                    for fam in fams:
                        if fam.lower() not in GENERIC:
                            named_families[fam.lower()] += 1
                    for sel in head.split(","):
                        family_rules.append((sel.strip(), fams, where))

        for entry in css_items:
            if entry in names:
                scan_css(zf.read(entry).decode("utf-8", "replace"), entry, "css")
        inline_style_docs = 0
        doc_trees: dict[str, object] = {}
        for entry in docs:
            if entry not in names:
                continue
            try:
                tree = etree.fromstring(zf.read(entry), etree.XMLParser(recover=True, huge_tree=True))
            except Exception:  # noqa: BLE001
                continue
            if tree is None:
                continue
            doc_trees[entry] = tree
            for st in tree.iter("{%s}style" % NS["x"]):
                if st.text:
                    inline_style_docs += 1
                    scan_css(st.text, entry, "inline-style")
        row["css_items"] = len(css_items)
        row["inline_style_docs"] = inline_style_docs
        row["fontface_families"] = sorted(face_family_to_entries)
        embedded = {fam for fam, ents in face_family_to_entries.items() if ents}
        row["embedded_families"] = sorted(embedded)
        row["fontface_without_file"] = sorted(set(face_family_to_entries) - embedded)
        row["named_families"] = named_families.most_common(12)
        row["names_kobo_builtin"] = sorted({f for f in named_families if f in KOBO_BUILTIN})

        # ── Q2: prose share, approximately ──────────────────────────────
        row["prose"] = None
        if embedded and doc_trees:
            tr = GenericTranslator()
            emb_rules, other_rules = [], []
            for sel, fams, _w in family_rules:
                first_named = next((f for f in fams if f.lower() not in GENERIC), None)
                kind = "embedded" if any(f.lower() in embedded for f in fams) else "other"
                try:
                    xp = tr.css_to_xpath(sel, prefix="descendant-or-self::")
                except SelectorError:
                    continue
                (emb_rules if kind == "embedded" else other_rules).append((sel, xp, first_named))
            total = emb_chars = inline_emb = 0
            emb_selectors: Counter = Counter()
            for entry, tree in doc_trees.items():
                body = tree.find(".//{%s}body" % NS["x"])
                if body is None:
                    continue
                marks: dict = {}
                for sel, xp, _f in emb_rules:
                    try:
                        for el in _select(body, xp):
                            marks[el] = "embedded"
                            emb_selectors[sel] += 1
                    except Exception:  # noqa: BLE001
                        continue
                for sel, xp, _f in other_rules:
                    try:
                        for el in _select(body, xp):
                            marks.setdefault(el, "other")
                    except Exception:  # noqa: BLE001
                        continue
                for el in body.iter():
                    style = el.get("style") or ""
                    if "font-family" in style.lower():
                        fams = _family_of_decls("{" + style + "}")
                        marks[el] = "embedded" if any(f.lower() in embedded for f in fams) else "other"
                        if marks[el] == "embedded":
                            inline_emb += 1
                for el in body.iter():
                    if not isinstance(el.tag, str) or el.tag.endswith(("}script", "}style")):
                        continue
                    for text in (el.text, el.tail):
                        if not text or not text.strip():
                            continue
                        owner = el if text is el.text else el.getparent()
                        n = len(text.strip())
                        total += n
                        node = owner
                        while node is not None and node is not body.getparent():
                            k = marks.get(node)
                            if k:
                                if k == "embedded":
                                    emb_chars += n
                                break
                            node = node.getparent()
            share = (emb_chars / total) if total else 0.0
            row["prose"] = {"total_chars": total, "embedded_chars": emb_chars,
                            "share": round(share, 4),
                            "cell": ("body" if share >= 0.5 else "partial" if share > 0 else "decoration"),
                            "top_selectors": emb_selectors.most_common(8),
                            "prose_selector_named": sorted({s for s, _x, _f in emb_rules
                                                            if s.strip().lower() in PROSE_SELECTORS}),
                            "inline_embedded_marks": inline_emb,
                            "rules_embedded": len(emb_rules), "rules_other": len(other_rules)}
        # ── Q3: cmap coverage ───────────────────────────────────────────
        row["fonts"] = []
        if want_cmap and embedded:
            locale_sets = _LOCALES
            for fam in sorted(embedded):
                for entry in sorted(face_family_to_entries[fam]):
                    data = zf.read(entry)
                    algo = row["obf_algorithm"].get(entry)
                    if algo:
                        data = _deobfuscate(data, algo, row["uid"])
                    cm = _cmap(data)
                    frow = {"family": fam, "entry": posixpath.basename(entry), "bytes": len(data),
                            "obfuscated": algo is not None, "ok": not isinstance(cm, str)}
                    if isinstance(cm, str):
                        frow["error"] = cm
                    else:
                        frow["glyph_codepoints"] = len(cm)
                        frow["coverage"] = {loc: round(len({ord(c) for c in req} & cm) / len(req), 3)
                                            for loc, req in locale_sets.items() if req}
                    row["fonts"].append(frow)
    return row


def _select(body, xpath: str):
    return body.xpath(xpath, namespaces={"x": NS["x"]})


_LOCALES: dict[str, set[str]] = {}


def _init():
    global _LOCALES
    _LOCALES = _locale_sets()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--books", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-cmap", action="store_true")
    args = ap.parse_args()

    books = corpus.epubs()
    if args.books:
        books = books[:args.books]
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init) as pool:
        rows = list(pool.map(one, [(str(b), not args.no_cmap) for b in books], chunksize=4))
    elapsed = time.time() - started
    locale_sets = _locale_sets()
    meta = {"corpus": len(books), "elapsed_s": round(elapsed, 1), "jobs": args.jobs,
            "locale_sample_sizes": {k: len(v) for k, v in sorted(locale_sets.items())}}
    Path(args.out).write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=0))
    ok = [r for r in rows if not r.get("error")]
    print(f"{len(books)} books, {len(ok)} readable, {elapsed:.0f}s → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
