"""Build a page that shows how a real RTL chapter renders in a compare column,
with no `dir`, with `dir="auto"`, and with `dir` set from the language.

The app renders `body.innerHTML` and nothing else (`extractXhtmlBody`), so a
chapter arrives stripped of its document's own `dir`. This makes the
consequence visible rather than argued.

Usage (the website server is the only static host the repo already has):
    python scripts/diag/rtl_column_render.py
    cp /tmp/.../rtl_columns.html website/_rtl_probe.html   # then serve, then DELETE

Measured in a real WebKit view, first line of prose per column:

    Hebrew, no dir     container ltr, text rtl   -> starts RIGHT (by accident:
                                                    131 per-paragraph dir attrs)
    Hebrew, dir=rtl    container rtl, text rtl   -> starts RIGHT
    Arabic, no dir     container ltr, text LTR   -> starts LEFT   <- the bug
    Arabic, dir=auto   container rtl, text rtl   -> starts RIGHT
    Arabic, dir=rtl    container rtl, text rtl   -> starts RIGHT

The Hebrew book is not fully correct without the fix either: its prose flows
right-to-left off the paragraph attributes, but any element WITHOUT one -- its
`**` scene break, for instance -- still aligns left.
"""
import json
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402

OUT = Path("/tmp/rtl_columns.html")
# By dc:language, not by title -- see scripts/corpus.py and D-610.
BOOKS = [("Hebrew", corpus.one_by_language("he")),
         ("Arabic", corpus.one_by_language("ar"))]

cells = []
for label, path in BOOKS:
    p = Path(path)
    if not p.exists():
        print(f"missing: {p}", file=sys.stderr)
        continue
    with zipfile.ZipFile(p) as z:
        for name in z.namelist():
            if not name.lower().endswith((".xhtml", ".html")):
                continue
            text = z.read(name).decode("utf-8", "replace")
            m = re.search(r"<body[^>]*>(.*?)</body>", text, re.S)
            if not m or len(m.group(1)) < 1500:
                continue
            body = m.group(1)[:3000]
            break
        else:
            continue
    for key, attr, note in (
        ("none", "", "TODAY — no dir attribute at all"),
        ("auto", ' dir="auto"', 'fallback when the language is unknown'),
        ("rtl", ' dir="rtl"', "the fix — dir from the language"),
    ):
        cells.append(
            f'<section><h3>{label} — {note}</h3>'
            f'<div class="compare-col" id="{label}-{key}"{attr}>{body}</div>'
            f"</section>"
        )

OUT.write_text(
    '<meta charset="utf-8"><title>RTL column probe</title><style>'
    "body{font:14px system-ui;margin:0;padding:16px}section{margin-bottom:18px}"
    ".compare-col{font-family:Georgia,serif;font-size:16px;line-height:1.65;"
    "padding:12px 20px 20px;border:1px solid #ccc;height:120px;overflow:auto;"
    "background:#fff}h3{font:600 12px system-ui;margin:0 0 4px;color:#444}"
    "</style>" + "".join(cells),
    encoding="utf-8",
)
print(f"wrote {OUT} ({len(cells)} columns)")
