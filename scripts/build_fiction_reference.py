"""Build a literary reference frequency table from the user's own EPUB collection.
Read-only: opens each book, counts words, writes one aggregate table. No book text
is retained — the output is counts only."""
from __future__ import annotations
import json, sys, time, warnings
from collections import Counter
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402
import simplemma
from app.glossary_candidates import _TOKEN_RE, _POSSESSIVE_RE, _CONTRACTION_RE
from app.epub_backend import read_book, is_document
from lxml import html as lhtml

SRC = corpus.roots()[0]
OUT = Path(__file__).with_name("ref_fiction.json")
_L = {}
def norm(w):
    v = _L.get(w)
    if v is None:
        x = _CONTRACTION_RE.sub("", _POSSESSIVE_RE.sub("", w))
        try: x = simplemma.lemmatize(x, lang="en")
        except Exception: pass
        _L[w] = v = x
    return v

ref = Counter(); books = 0; t0 = time.time()
files = sorted(SRC.rglob("*.epub"))
print(f"{len(files)} epubs found", flush=True)
for i, f in enumerate(files, 1):
    if time.time() - t0 > 2400: 
        print("time guard hit", flush=True); break
    try:
        bk = read_book(f, ignore_ncx=False)
        txt = []
        for it in bk.get_items():
            if is_document(it):
                try: txt.append(lhtml.fromstring(it.get_content()).text_content())
                except Exception: pass
        text = "\n".join(txt)
        if len(text) < 20000: continue
        toks = [norm(m.group(0).lower()) for m in _TOKEN_RE.finditer(text)]
        if len(toks) < 5000: continue
        ref.update(toks); books += 1
    except Exception:
        continue
    if i % 100 == 0:
        print(f"  {i}/{len(files)}  books={books}  tokens={sum(ref.values())/1e6:.0f}M", flush=True)

OUT.write_text(json.dumps({"books": books, "total": sum(ref.values()),
                           "counts": {w: c for w, c in ref.items() if c >= 3}}), encoding="utf-8")
print(f"DONE: {books} books, {sum(ref.values())/1e6:.1f} M tokens, "
      f"{len(ref)} types → {OUT.stat().st_size/1e6:.0f} MB")
