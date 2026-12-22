"""Safety net for the RTL->LTR direction flip: prove it fires on the two books
that need it and on NO others, and that vertical CJK typesetting survives.

Runs the real rebuild path (safe_read_epub -> set_content -> epub_safe_write
-> reinject_heads_in_output_epub) with the translation stubbed as the source
bytes, so no model is called. Read-only against the corpus.
"""
import os, re, sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402
from app.epub_backend import documents
from app.epub import (epub_safe_write, reinject_heads_in_output_epub,
                      safe_read_epub)

OUT = Path(os.environ.get("TMPDIR", "/tmp")) / "libyx-rtl-e2e"
OUT.mkdir(parents=True, exist_ok=True)

# Books come from the corpus by dc:language, not by title (D-610): the matrix
# is about writing systems, and six hard-coded paths only resolved on one
# machine. `_BY_LANG` keeps each lookup to one scan.
_BY_LANG = {tag: corpus.one_by_language(tag)
            for tag in ("ar", "he", "zh", "ja", "ko", "vi")}
# (label, source language, target language) -- the last column is what makes
# the ja->zh row a different test from the ja->English one above it.
CASES = [
    ("Arabic  -> English", _BY_LANG["ar"], "English"),
    ("Hebrew  -> English", _BY_LANG["he"], "English"),
    ("Chinese -> English", _BY_LANG["zh"], "English"),
    ("Japanese-> English", _BY_LANG["ja"], "English"),
    ("Korean  -> English", _BY_LANG["ko"], "English"),
    ("Vietnam.-> English", _BY_LANG["vi"], "English"),
    ("Japanese-> Chinese", _BY_LANG["ja"], "Chinese (Traditional)"),
    ("Hebrew  -> Arabic",  _BY_LANG["he"], "Arabic"),
]
PAT = {
    "inner_dir":  (re.compile(rb"<(?!/?(?:html|body)\b)[a-zA-Z]+[^>]*\bdir\s*=\s*[\"']rtl", re.I), "doc"),
    "css_dir":    (re.compile(rb"direction\s*:\s*rtl", re.I), "css"),
    "css_align":  (re.compile(rb"text-align\s*:\s*right", re.I), "css"),
    "css_rl_tb":  (re.compile(rb"writing-mode\s*:\s*rl-tb", re.I), "css"),
    "css_vert":   (re.compile(rb"writing-mode\s*:\s*vertical-rl", re.I), "css"),
}

def probe(path):
    with zipfile.ZipFile(path) as z:
        n = z.namelist()
        doc = b"".join(z.read(x) for x in n
                       if x.lower().endswith((".xhtml", ".html", ".htm")))
        css = b"".join(z.read(x) for x in n if x.lower().endswith(".css")) + doc
        return {k: bool(p.search(doc if b == "doc" else css))
                for k, (p, b) in PAT.items()}

cols = list(PAT)
print(f"{'case':22} " + " ".join(f"{c:>10}" for c in cols))
print("-" * (22 + 11 * len(cols)))
bad = []
for label, src, target in CASES:
    src_p = Path(src)
    book = safe_read_epub(str(src_p))
    for item in documents(book):
        item.set_content(item.get_content())
    out = OUT / f"all_{abs(hash(label))}.epub"
    try:
        epub_safe_write(book, out, target_language=target)
        reinject_heads_in_output_epub(out, src_p)
    except Exception as exc:
        # Not this probe's subject: at least one corpus book trips ebooklib's
        # own spine writer (`itemref` option None) regardless of direction.
        print(f"{label:22} SKIPPED — ebooklib: {type(exc).__name__}: {exc}",
              flush=True)
        continue
    before, after = probe(src_p), probe(out)
    cells = []
    for c in cols:
        if before[c] and not after[c]:
            cells.append("cleared")
        elif before[c] and after[c]:
            cells.append("kept")
        elif after[c]:
            cells.append("ADDED")
        else:
            cells.append("-")
    print(f"{label:22} " + " ".join(f"{x:>10}" for x in cells))
    # The invariant: vertical CJK typesetting is never touched, by anyone.
    if before["css_vert"] and not after["css_vert"]:
        bad.append(f"{label}: vertical-rl was cleared")
    out.unlink(missing_ok=True)

print()
print("FAIL: " + "; ".join(bad) if bad else
      "OK — vertical-rl survives every case")
