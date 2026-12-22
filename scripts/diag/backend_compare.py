"""Two backends' output over the corpus, difference by difference.

Zero-diff is not the gate here and cannot be: the replacement is *supposed* to
produce different bytes, and every difference the investigation lists is the
point. `docs/EPUB_BACKEND_CONTRACT.md` §1 states what the gate is instead, and
this measures three of its four clauses:

  1. **chapter text**, as the pipeline reads it — `translator._parse_xhtml`
     then `_find_paragraphs`, the definition of a block for translation,
     polish, drift, rescue and the estimate alike. A book whose body text
     changes outside the set `scripts/diag/text_rebuild_diff.py` enumerates is
     a regression;
  2. **structure**, every difference classified rather than counted: an
     unclassified difference is a stop, so each one gets a name here or the
     run reports it as unknown;
  3. the books one backend writes and the other does not.

epubcheck is clause 2 of the gate and lives in `epubcheck_sample.py --dir`,
because a JVM per book is a different kind of run.

    .venv/bin/python scripts/diag/backend_compare.py A_DIR B_DIR \
        [--jobs N] [--out FILE]

`A_DIR` is the reference arm (ebooklib) and `B_DIR` the candidate (libyx);
"gained" and "lost" are said from B's point of view.
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import posixpath
import re
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

_WS = re.compile(r"\s+")
_DOC = (".xhtml", ".html", ".htm")
_BODY_ATTRS = re.compile(rb"<body([^>]*)>", re.I)
_PACKAGE_VERSION = re.compile(rb'<package[^>]*\bversion="([^"]*)"')


def _text(raw: bytes) -> list[str]:
    from app.translator import _find_paragraphs, _parse_xhtml

    root = _parse_xhtml(raw)
    if root is None:
        return []
    out = []
    for element in _find_paragraphs(root):
        tag = str(getattr(element, "tag", "")).rsplit("}", 1)[-1].lower()
        if tag == "title":
            continue          # the head-title arm — counted, not compared
        out.append(_WS.sub(" ", "".join(element.itertext())).strip())
    return out


_ROOTFILE = re.compile(rb'full-path="([^"]+)"')
_MANIFEST_ITEM = re.compile(
    rb'<item\b[^>]*?\bid="([^"]*)"[^>]*?\bhref="([^"]*)"[^>]*?>|'
    rb'<item\b[^>]*?\bhref="([^"]*)"[^>]*?\bid="([^"]*)"[^>]*?>', re.I)
_ITEMREF = re.compile(rb'<itemref\b[^>]*?\bidref="([^"]*)"', re.I)
_PROPERTIES = re.compile(rb'properties="([^"]*)"', re.I)


def spine_document_keys(path: Path) -> set[str]:
    """The basenames of the documents in reading order, nav excluded.

    **Read from the OPF, not from a backend**, so the same rule applies to both
    arms and neither library's opinion of the file gets a vote.

    The nav document is excluded for the reason `spine_documents_from_book`
    excludes it: it is navigation, not a chapter. Comparing it as chapter text
    is what made the first run of this script report 67 unpredicted text
    changes — ebooklib regenerates the whole nav document and Libyx's backend
    keeps the publisher's, so every book with a nav in its spine looked like a
    text regression. The difference is real and it is classified under
    structure; it is not the text a reader reads.
    """
    with zipfile.ZipFile(path) as zf:
        try:
            found = _ROOTFILE.search(zf.read("META-INF/container.xml"))
            opf = zf.read(found.group(1).decode("utf-8", "replace"))
        except Exception:  # noqa: BLE001
            return set()
    by_id, nav_ids = {}, set()
    for chunk in re.findall(rb"<item\b[^>]*>", opf, re.I):
        ident = re.search(rb'\bid="([^"]*)"', chunk)
        href = re.search(rb'\bhref="([^"]*)"', chunk)
        if not (ident and href):
            continue
        key = ident.group(1).decode("utf-8", "replace")
        by_id[key] = href.group(1).decode("utf-8", "replace")
        props = _PROPERTIES.search(chunk)
        if props and b"nav" in props.group(1).split():
            nav_ids.add(key)
    out = set()
    for idref in _ITEMREF.findall(opf):
        key = idref.decode("utf-8", "replace")
        if key in nav_ids or key not in by_id:
            continue
        href = by_id[key].split("#", 1)[0]
        out.add(posixpath.normpath(href).lower())
    return out


def _entries(path: Path) -> dict:
    with zipfile.ZipFile(path) as zf:
        return {i.filename: (i.CRC, i.compress_type, i.date_time,
                             zf.read(i.filename)) for i in zf.infolist()}


def opf_dir(path: Path) -> str:
    """The container-relative directory the OPF sits in, or `""`."""
    try:
        with zipfile.ZipFile(path) as zf:
            found = _ROOTFILE.search(zf.read("META-INF/container.xml"))
        return posixpath.dirname(found.group(1).decode("utf-8", "replace")) if found else ""
    except Exception:  # noqa: BLE001
        return ""


def keyed(names, root: str) -> dict:
    """Zip entries keyed by their path RELATIVE TO THE OPF DIRECTORY.

    **Not by basename**, which is what the first version of this script did and
    what made it wrong twice over. The two arms re-root differently — one
    writes `OEBPS/01-body-1/index2.html` and the other
    `EPUB/01-body-1/index2.html` — so a key has to drop the root; but a book
    with `01-body-1/index2.html` and `02-body-2/index2.html` has two entries
    with one basename, and dropping the whole path pairs the first arm's copy
    of one with the second arm's copy of the other. Measured: that produced a
    text difference in a book that has none, and hid one in a book that has.

    The path inside the OPF directory is the book's own and is stable across
    any re-rooting either backend does.
    """
    prefix = root + "/" if root else ""
    out = {}
    for name in names:
        key = name[len(prefix):] if prefix and name.startswith(prefix) else name
        out[key.lower()] = name
    return out


def _base(name: str) -> str:
    """Basename, for the places where only the extension matters."""
    return name.rsplit("/", 1)[-1].lower()


def _nav_differs(a: dict, a_by: dict, b: dict, b_by: dict, spine: set) -> bool:
    """Whether a document that is NOT in the spine differs in text.

    Almost always the navigation document, and it is reported as its own class
    rather than folded into chapter text — the two backends disagree about it
    by design (one regenerates the whole thing, the other keeps the
    publisher's), and that disagreement must be visible without pretending it
    is prose a reader lost.
    """
    for key, a_name in a_by.items():
        if not key.endswith(_DOC) or key in spine:
            continue
        b_name = b_by.get(key)
        if b_name is None:
            continue
        if a[a_name][3] != b[b_name][3] and _text(a[a_name][3]) != _text(b[b_name][3]):
            return True
    return False


def one(job: tuple[str, str]) -> dict:
    a_path, b_path = Path(job[0]), Path(job[1])
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    row: dict = {"book": a_path.name}
    try:
        a, b = _entries(a_path), _entries(b_path)
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
        return row

    a_by = keyed(a, opf_dir(a_path))
    b_by = keyed(b, opf_dir(b_path))
    # The OPF is renamed by one arm and kept by the other, so it would read as
    # one entry gained and one lost. It is one difference — a rename — and it
    # gets its own class rather than inflating both sides of the ledger.
    a_opf = next((k for k in a_by if k.endswith(".opf")), None)
    b_opf = next((k for k in b_by if k.endswith(".opf")), None)
    row["opf_renamed"] = bool(a_opf and b_opf and a_opf != b_opf)
    if row["opf_renamed"]:
        a_by.pop(a_opf, None)
        b_by.pop(b_opf, None)
    row["entries"] = (len(a), len(b))
    row["gained_entries"] = sorted(set(b_by) - set(a_by))
    row["lost_entries"] = sorted(set(a_by) - set(b_by))

    spine = spine_document_keys(a_path) | spine_document_keys(b_path)
    row["spine_documents"] = len(spine)
    docs_a = {k: v for k, v in a_by.items() if k.endswith(_DOC) and k in spine}
    row["nav_text_differs"] = _nav_differs(a, a_by, b, b_by, spine)
    bytes_differ = text_differ = 0
    whitespace_only = 0
    body_attrs_kept = body_attrs_lost = 0
    for key, a_name in docs_a.items():
        b_name = b_by.get(key)
        if b_name is None:
            continue
        a_raw, b_raw = a[a_name][3], b[b_name][3]
        if a_raw == b_raw:
            continue
        bytes_differ += 1
        ta, tb = _text(a_raw), _text(b_raw)
        if ta != tb:
            text_differ += 1
            if "".join(ta).replace(" ", "") == "".join(tb).replace(" ", ""):
                whitespace_only += 1
        am = _BODY_ATTRS.search(a_raw)
        bm = _BODY_ATTRS.search(b_raw)
        if am and bm:
            if bm.group(1).strip() and not am.group(1).strip():
                body_attrs_kept += 1
            elif am.group(1).strip() and not bm.group(1).strip():
                body_attrs_lost += 1
    row.update(documents=len(docs_a), doc_bytes_differ=bytes_differ,
               doc_text_differ=text_differ, doc_text_whitespace_only=whitespace_only,
               body_attrs_kept=body_attrs_kept, body_attrs_lost=body_attrs_lost)

    opf_a = next((n for n in a if n.lower().endswith(".opf")), None)
    opf_b = next((n for n in b if n.lower().endswith(".opf")), None)
    def version(entries, name):
        if not name:
            return ""
        found = _PACKAGE_VERSION.search(entries[name][3])
        return found.group(1).decode("utf-8", "replace") if found else ""
    row["version"] = (version(a, opf_a), version(b, opf_b))

    shared = set(a_by) & set(b_by)
    row["compress_differs"] = sorted(
        k for k in shared if a[a_by[k]][1] != b[b_by[k]][1])
    a_order = list(keyed(a, opf_dir(a_path)))
    b_order = list(keyed(b, opf_dir(b_path)))
    row["order_differs"] = a_order != b_order
    row["clock_pinned_both"] = (
        len({v[2] for v in a.values()}) == 1 and len({v[2] for v in b.values()}) == 1)
    row["clock_same"] = (
        next(iter(a.values()))[2] == next(iter(b.values()))[2] if a and b else False)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a_dir", type=Path)
    ap.add_argument("b_dir", type=Path)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--expect", type=Path,
                    help="file of book names predicted to differ in BODY TEXT")
    args = ap.parse_args()

    a_files = {p.name: p for p in args.a_dir.glob("*.epub")}
    b_files = {p.name: p for p in args.b_dir.glob("*.epub")}
    shared = sorted(set(a_files) & set(b_files))
    only_a = sorted(set(a_files) - set(b_files))
    only_b = sorted(set(b_files) - set(a_files))

    started = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(one, [(str(a_files[n]), str(b_files[n]))
                                   for n in shared], chunksize=4))
    elapsed = time.time() - started

    ok = [r for r in rows if "error" not in r]
    text_changed = sorted(r["book"] for r in ok if r["doc_text_differ"])
    ws_only = sorted(r["book"] for r in ok
                     if r["doc_text_differ"]
                     and r["doc_text_differ"] == r["doc_text_whitespace_only"])
    classes = collections.Counter()
    for r in ok:
        classes["doc bytes differ"] += bool(r["doc_bytes_differ"])
        classes["body attributes kept by B"] += bool(r["body_attrs_kept"])
        classes["body attributes lost by B"] += bool(r["body_attrs_lost"])
        classes["entries gained by B"] += bool(r["gained_entries"])
        classes["entries lost by B"] += bool(r["lost_entries"])
        classes["package version differs"] += r["version"][0] != r["version"][1]
        classes["compression differs"] += bool(r["compress_differs"])
        classes["entry order differs"] += bool(r["order_differs"])
        classes["clock pinned in both"] += bool(r["clock_pinned_both"])
        classes["clock identical"] += bool(r["clock_same"])
        classes["OPF renamed by A"] += bool(r.get("opf_renamed"))
        classes["non-spine document text differs (usually the nav)"] += bool(
            r.get("nav_text_differs"))
    gained = collections.Counter(
        e.rsplit(".", 1)[-1] for r in ok for e in r["gained_entries"])
    lost = collections.Counter(
        e.rsplit(".", 1)[-1] for r in ok for e in r["lost_entries"])
    named_gained = collections.Counter(e for r in ok for e in r["gained_entries"])
    named_lost = collections.Counter(e for r in ok for e in r["lost_entries"])

    result = {
        "_meta": {"a": str(args.a_dir), "b": str(args.b_dir),
                  "compared": len(shared), "only_a": only_a, "only_b": only_b,
                  "jobs": args.jobs, "seconds": round(elapsed, 1)},
        "failed": [r for r in rows if "error" in r],
        "classes": dict(classes),
        "text_changed": text_changed,
        "text_whitespace_only": ws_only,
        "entries_gained_by_ext": dict(gained),
        "entries_lost_by_ext": dict(lost),
        "entries_gained_named": dict(named_gained.most_common(60)),
        "entries_lost_named": dict(named_lost.most_common(60)),
    }
    expected = set()
    if args.expect:
        expected = {ln.strip() for ln in args.expect.read_text().splitlines()
                    if ln.strip() and not ln.startswith("#")}
        result["text_unpredicted"] = sorted(set(text_changed) - expected)
        result["text_predicted_but_identical"] = sorted(expected - set(text_changed))
    if args.out:
        args.out.write_text(json.dumps(result, indent=0, ensure_ascii=False,
                                       sort_keys=True), encoding="utf-8")

    print(f"compared {len(shared)} books · only in A {len(only_a)} · "
          f"only in B {len(only_b)} · {elapsed:.0f} s on {args.jobs} processes")
    for name, count in sorted(classes.items(), key=lambda kv: -kv[1]):
        print(f"   {count:5d}  {name}")
    print(f"   body text differs in {len(text_changed)} books "
          f"({len(ws_only)} whitespace-only)")
    if args.expect:
        print(f"   UNPREDICTED text changes: {len(result['text_unpredicted'])}")
        for n in result["text_unpredicted"][:15]:
            print(f"      !! {n}")
        print(f"   predicted but identical: "
              f"{len(result['text_predicted_but_identical'])}")
        raise SystemExit(1 if result["text_unpredicted"] else 0)


if __name__ == "__main__":
    main()
