"""How do publishers' own EPUBs set a paragraph — first-line indent, or a gap?

Read-only probe for docs/PDF_TYPOGRAPHY_INVESTIGATION.md. A PDF import writes
no stylesheet at all, so every reader falls back to its own default. Before
choosing what Libyx writes instead, this asks what the books that exist in BOTH
formats do in their publisher EPUB — the same pair corpus the paragraph harness
uses (`scripts/measure_pdf_paragraphs.py --discover`).

Heuristic, and worded as one: for each book it finds the class most used on
body `<p>` elements, then collects `text-indent` and `margin-top`/`margin-bottom`
from every CSS rule whose selector could match a `p` of that class (`p`,
`.cls`, `p.cls`, with or without a leading descendant chain). It also counts
the sibling rules (`p + p`, `h? + p`, `:first-child`) that publishers use to
drop the indent after a heading or a break.

    python scripts/diag/publisher_paragraph_style.py PDF_DIR EPUB_DIR [EPUB_DIR…]

Prints one line per book and a tally. No paths or titles are written anywhere.
"""

from __future__ import annotations

import posixpath
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lxml import etree  # noqa: E402

from measure_pdf_paragraphs import discover  # noqa: E402

_RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
_DECL = re.compile(r"(text-indent|margin-top|margin-bottom|margin)\s*:\s*([^;]+)", re.I)
_ZERO = re.compile(r"^\s*0(\.0+)?\s*(px|pt|em|rem|%)?\s*(!important)?\s*$", re.I)


def _css_of(z: zipfile.ZipFile) -> str:
    out = []
    for name in z.namelist():
        if name.lower().endswith(".css"):
            out.append(z.read(name).decode("utf-8", "replace"))
    for name in z.namelist():
        if name.lower().endswith((".xhtml", ".html", ".htm")):
            text = z.read(name).decode("utf-8", "replace")
            out.extend(re.findall(r"<style[^>]*>(.*?)</style>", text, re.S | re.I))
    return re.sub(r"/\*.*?\*/", "", "\n".join(out), flags=re.S)


def _body_class(z: zipfile.ZipFile) -> str:
    """The class most used on `<p>`, or "" for bare paragraphs."""
    counts: Counter = Counter()
    for name in z.namelist():
        if not name.lower().endswith((".xhtml", ".html", ".htm")):
            continue
        try:
            root = etree.fromstring(z.read(name), etree.HTMLParser())
        except Exception:  # noqa: BLE001
            continue
        if root is None:
            continue
        for p in root.iter("p"):
            if len("".join(p.itertext())) < 200:
                continue  # body prose, not captions or headings set as p
            counts[(p.get("class") or "").split()[0] if p.get("class") else ""] += 1
    return counts.most_common(1)[0][0] if counts else ""


def _matches(selector: str, cls: str) -> bool:
    last = selector.strip().split()[-1] if selector.strip() else ""
    if "+" in selector or ":" in last:
        return False
    if cls:
        return last in (f".{cls}", f"p.{cls}") or last == "p"
    return last == "p"


def _vertical(decls: dict) -> str:
    vals = [decls.get("margin-top"), decls.get("margin-bottom")]
    if "margin" in decls:
        parts = decls["margin"].split()
        if parts:
            vals = [parts[0], parts[2] if len(parts) > 2 else parts[0]]
    vals = [v for v in vals if v]
    if not vals:
        return "unset"
    return "zero" if all(_ZERO.match(v) for v in vals) else "gap"


def probe(epub: Path) -> dict:
    with zipfile.ZipFile(epub) as z:
        css = _css_of(z)
        cls = _body_class(z)
    decls: dict = {}
    for selectors, body in _RULE.findall(css):
        if any(_matches(s, cls) for s in selectors.split(",")):
            for prop, value in _DECL.findall(body):
                decls[prop.lower()] = value.strip()
    indent = decls.get("text-indent")
    return {
        "indent": "unset" if indent is None else ("zero" if _ZERO.match(indent) else "indent"),
        "vertical": _vertical(decls),
        "sibling_rules": len(re.findall(r"\+\s*p\b|:first-child|:first-of-type", css)),
        "blockquote_rule": bool(re.search(r"(^|[\s,}])blockquote\b[^{]*\{", css)),
        "has_css": bool(css.strip()),
    }


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    pairs = discover(Path(sys.argv[1]).expanduser(),
                     [Path(p).expanduser() for p in sys.argv[2:]])
    tally: Counter = Counter()
    for n, (_score, _pdf, epub) in enumerate(pairs, 1):
        try:
            r = probe(Path(epub))
        except Exception as exc:  # noqa: BLE001
            print(f"book {n:2}: unreadable ({type(exc).__name__})")
            continue
        print(f"book {n:2}: indent={r['indent']:6} vertical={r['vertical']:5} "
              f"sibling-rules={r['sibling_rules']:3} blockquote-rule={r['blockquote_rule']} "
              f"css={r['has_css']}")
        tally[(r["indent"], r["vertical"])] += 1
        tally["blockquote_rule"] += r["blockquote_rule"]
        tally["sibling_rules>0"] += r["sibling_rules"] > 0
    print(f"\n{len(pairs)} books")
    for key, value in sorted(tally.items(), key=lambda kv: str(kv[0])):
        print(f"  {key}: {value}")
    return 0



def agreement(pdf_dir: str, epub_dirs: list[str]) -> None:
    """Does the PDF's own measured signal predict the publisher's EPUB style?

    `measure_typography` already decides, per book, whether paragraphs open
    with an indent and whether some are separated by extra space. If that
    answer agrees with what the publisher's EPUB does, the stylesheet Libyx
    writes can simply follow it.

        python -c "import sys; sys.path[:0]=['scripts','scripts/diag','.'];
                   import publisher_paragraph_style as P;
                   P.agreement(PDF_DIR, [EPUB_DIR, …])"
    """
    from app.pdf_extract import extract_book

    pairs = discover(Path(pdf_dir).expanduser(), [Path(p).expanduser() for p in epub_dirs])
    rows: Counter = Counter()
    for n, (_s, pdf, epub) in enumerate(pairs, 1):
        try:
            typo = extract_book(pdf, page_numbers=list(range(20, 80))).typography
        except Exception as exc:  # noqa: BLE001
            print(f"book {n:2}: pdf unreadable ({type(exc).__name__})")
            continue
        r = probe(Path(epub))
        pdf_style = ("indent" if "indent" in typo.signals else
                     "gap" if "gap" in typo.signals else "none")
        pub_style = ("indent" if r["indent"] == "indent" else
                     "gap" if r["vertical"] == "gap" else "unknown")
        print(f"book {n:2}: pdf={pdf_style:6} signals={','.join(typo.signals):18} "
              f"publisher={pub_style}")
        rows[(pdf_style, pub_style)] += 1
    print()
    for key, value in sorted(rows.items()):
        print(f"  pdf={key[0]:6} publisher={key[1]:7} {value}")


if __name__ == "__main__":
    raise SystemExit(main())
