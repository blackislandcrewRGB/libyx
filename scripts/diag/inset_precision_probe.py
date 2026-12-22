"""Are the newly found inset blocks quotations? Ask the publisher's EPUB.

Companion to `inset_margin_probe.py`. For each pair book, every block the
variant marks inset that today's rule does not is looked up in the publisher's
own EPUB by its opening words, and counted as CONFIRMED when the element that
holds those words — or an ancestor — is a `blockquote`, or carries a class a
publisher uses for set-off matter (quote, extract, epigraph, poem, verse,
list, indent…). The same is done for today's inset blocks, so the two
precisions can be compared on the same yardstick.

A proxy, and worded as one: a publisher that marks quotations with an
unguessable class name scores as a miss for both rules alike. Nothing from the
books is printed — only counts, per book number.

    ONLY=11,17,19,22,25 python scripts/diag/inset_precision_probe.py PDF_DIR EPUB_DIR…
"""

from __future__ import annotations

import logging
import os
import re
import sys
import warnings
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lxml import etree  # noqa: E402

import inset_margin_probe as P  # noqa: E402

_SETOFF = re.compile(r"quot|extract|ext\b|ext\d|epigr|poem|poetry|verse|list|indent|"
                     r"inset|block|excerpt|letter|dialog|bq|cite|disp", re.I)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z]+", "", text.lower())


def publisher_index(epub: Path) -> list[tuple[str, bool]]:
    out = []
    with zipfile.ZipFile(epub) as z:
        for name in z.namelist():
            if not name.lower().endswith((".xhtml", ".html", ".htm")):
                continue
            try:
                root = etree.fromstring(z.read(name), etree.HTMLParser())
            except Exception:  # noqa: BLE001
                continue
            if root is None:
                continue
            for el in root.iter("p", "div", "li", "blockquote"):
                if len(el) and el.tag in ("div", "blockquote") and el.find(".//p") is not None:
                    continue
                text = _norm("".join(el.itertext()))
                if len(text) < 20:
                    continue
                setoff = False
                node = el
                while node is not None and node.tag not in ("body", "html"):
                    if node.tag in ("blockquote", "li") or _SETOFF.search(node.get("class") or ""):
                        setoff = True
                        break
                    node = node.getparent()
                out.append((text, setoff))
    return out


def verdict(block_text: str, index) -> str:
    key = _norm(block_text)[:40]
    if len(key) < 20:
        return "short"
    for text, setoff in index:
        if key in text:
            return "yes" if setoff else "no"
    return "unfound"


def main() -> int:
    from collections import Counter

    from measure_pdf_paragraphs import discover

    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    only = {int(x) for x in os.environ.get("ONLY", "").split(",") if x}
    pairs = discover(Path(sys.argv[1]).expanduser(), [Path(p).expanduser() for p in sys.argv[2:]])
    total = {"today": Counter(), "new": Counter()}
    for n, (_s, pdf, epub) in enumerate(pairs, 1):
        if only and n not in only:
            continue
        index = publisher_index(Path(epub))
        today = P.run(Path(pdf), "today")
        variant = P.run(Path(pdf), "abc")
        before = {b.text[:60] for b in today["book"].blocks if b.inset}
        old = Counter(verdict(b.text, index) for b in today["book"].blocks if b.inset)
        new = Counter(verdict(b.text, index) for b in variant["book"].blocks
                      if b.inset and b.text[:60] not in before)
        total["today"].update(old)
        total["new"].update(new)
        print(f"book {n:2}: today {dict(old)}   new {dict(new)}", flush=True)
    for k, c in total.items():
        judged = c["yes"] + c["no"]
        share = c["yes"] / judged if judged else 0
        print(f"{k:5}: {dict(c)}  confirmed {share:.0%} of {judged} found in the publisher's book")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
