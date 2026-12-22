"""End-to-end probe through the REAL rebuild path: does an RTL source translated
to English ship a left-to-right book?

Mirrors jobs.py:3215-3227 (set_content per document) -> epub_safe_write
(-> apply_translation_metadata) -> reinject_heads_in_output_epub, with the
"translation" being the source bytes unchanged so no model is called. Read-only
against the corpus; the output goes to the scratchpad.
"""
import os, re, sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402
from app.epub_backend import documents

from app.epub import (apply_translation_metadata, epub_safe_write,
                      reinject_heads_in_output_epub, safe_read_epub)

OUT = Path(os.environ.get("TMPDIR", "/tmp")) / "libyx-rtl-e2e"
OUT.mkdir(parents=True, exist_ok=True)
# By dc:language, not by title -- see scripts/corpus.py and D-610.
BOOKS = {"Arabic": corpus.one_by_language("ar"),
         "Hebrew": corpus.one_by_language("he")}
PAT = {
    "spine_ppd": (re.compile(rb"page-progression-direction\s*=\s*[\"']rtl", re.I), "opf"),
    "html_dir":  (re.compile(rb"<html[^>]*\bdir\s*=\s*[\"']rtl", re.I), "doc"),
    "body_dir":  (re.compile(rb"<body[^>]*\bdir\s*=\s*[\"']rtl", re.I), "doc"),
    "inner_dir": (re.compile(rb"<(?!/?(?:html|body)\b)[a-zA-Z]+[^>]*\bdir\s*=\s*[\"']rtl", re.I), "doc"),
    "css_dir":   (re.compile(rb"direction\s*:\s*rtl", re.I), "css"),
    "css_align": (re.compile(rb"text-align\s*:\s*right", re.I), "css"),
    "css_wmode": (re.compile(rb"writing-mode\s*:\s*(?:rl-tb|vertical-rl)", re.I), "css"),
}

def probe(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        n = z.namelist()
        opf = next((x for x in n if x.lower().endswith(".opf")), None)
        buckets = {
            "opf": z.read(opf) if opf else b"",
            "doc": b"".join(z.read(x) for x in n
                            if x.lower().endswith((".xhtml", ".html", ".htm"))),
            "css": b"".join(z.read(x) for x in n if x.lower().endswith(".css")),
        }
        buckets["css"] += buckets["doc"]      # inline <style> counts too
        return {k: bool(p.search(buckets[b])) for k, (p, b) in PAT.items()}

for label, src in BOOKS.items():
    src_p = Path(src)
    book = safe_read_epub(str(src_p))
    # "Translated": the source bytes, unchanged -- this probe is about
    # direction metadata, not prose.
    for item in documents(book):
        item.set_content(item.get_content())
    out = OUT / f"{label}_to_english.epub"
    epub_safe_write(book, out, target_language="English")
    reinject_heads_in_output_epub(out, src_p)

    before, after = probe(src_p), probe(out)
    print(f"\n=== {label} -> English ===")
    print(f"{'signal':>11}  {'source':>7}  {'output':>7}   verdict")
    for k in PAT:
        v = ("cleared" if before[k] and not after[k] else
             "SURVIVES" if before[k] and after[k] else
             "ADDED" if after[k] else "-")
        print(f"{k:>11}  {('rtl' if before[k] else '.'):>7}  "
              f"{('rtl' if after[k] else '.'):>7}   {v}")
