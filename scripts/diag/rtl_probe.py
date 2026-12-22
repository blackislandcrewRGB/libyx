"""Read-only probe: where does reading direction actually live in the six real
non-Latin sources -- spine PPD, root <html dir>, <body dir>, inner dir, or CSS?

Decides whether D-599's fix (spine PPD + item.direction) is enough to make an
RTL source translate into a genuinely left-to-right output, or whether the
source stylesheet, restored verbatim by reinject_heads_in_output_epub, keeps
the translated text right-justified regardless.
"""
import re, sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402

# One book per script, taken from the corpus by dc:language rather than by
# title: what the probe is asking about is the writing system, and naming six
# specific books only made it run on one machine (D-610).
BOOKS = [corpus.one_by_language(tag) for tag in ("zh", "ar", "he", "vi", "ko", "ja")]

PAT = {
    "spine_ppd":  re.compile(rb"page-progression-direction\s*=\s*[\"']rtl", re.I),
    "html_dir":   re.compile(rb"<html[^>]*\bdir\s*=\s*[\"']rtl", re.I),
    "body_dir":   re.compile(rb"<body[^>]*\bdir\s*=\s*[\"']rtl", re.I),
    "inner_dir":  re.compile(rb"<(?!/?(?:html|body)\b)[a-zA-Z]+[^>]*\bdir\s*=\s*[\"']rtl", re.I),
    "css_dir":    re.compile(rb"direction\s*:\s*rtl", re.I),
    "css_align":  re.compile(rb"text-align\s*:\s*right", re.I),
    "css_wmode":  re.compile(rb"writing-mode\s*:\s*(?:rl-tb|vertical-rl)", re.I),
}
DCLANG = re.compile(rb"<dc:language[^>]*>\s*([a-zA-Z\-]+)", re.I)

cols = list(PAT)
rows = []
for b in BOOKS:
    p = Path(b)
    if not p.exists():
        print(f"MISSING: {p}", file=sys.stderr); continue
    with zipfile.ZipFile(p) as z:
        names = z.namelist()
        opf = next((n for n in names if n.lower().endswith(".opf")), None)
        opf_b = z.read(opf) if opf else b""
        m = DCLANG.search(opf_b)
        lang = m.group(1).decode().lower() if m else "?"
        css = b"".join(z.read(n) for n in names if n.lower().endswith(".css"))
        docs = b"".join(z.read(n) for n in names
                        if n.lower().endswith((".xhtml", ".html", ".htm")))
        # Where each pattern is looked for: spine in the OPF, dir in documents,
        # the rest in stylesheets. Inline <style> also counts as CSS.
        hay = {"spine_ppd": opf_b, "html_dir": docs, "body_dir": docs,
               "inner_dir": docs, "css_dir": css + docs,
               "css_align": css + docs, "css_wmode": css + docs}
        rows.append({"file": p.stem[:34], "lang": lang,
                     **{c: bool(PAT[c].search(hay[c])) for c in cols}})

w = 36
hdr = f"{'book':{w}} {'lang':6} " + " ".join(f"{c:>10}" for c in cols)
print(hdr); print("-" * len(hdr))
for r in rows:
    print(f"{r['file']:{w}} {r['lang']:6} " +
          " ".join(f"{('YES' if r[c] else '.'):>10}" for c in cols))
print()
for c in cols:
    print(f"{c:>10}: {sum(1 for r in rows if r[c])}/{len(rows)}")
