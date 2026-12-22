"""`_item_to_text`: the shipped join against the naive one it replaced.

Backs docs/GLOSSARY_ZERO_COUNTS_INVESTIGATION.md §6 and its fix. Read-only, no
model calls, nothing written.

    python3 scripts/diag/epub_inline_split.py

`_item_to_text` used to render a block with `" ".join(el.itertext())`, which put
a space at EVERY child-element boundary — so any element wrapping part of a word
split that word in two: `Candrak<span class="accent">ī</span>rti` came out as
`Candrak ī rti`, a drop cap as `T he`, a ligature span as `o ff`. The glossary is
extracted from this text and every occurrence probe is counted against it, so a
broken word was invisible to both.

This runs the OLD renderer beside the shipped one over the whole library and
answers the two questions the fix has to survive:

  1. are the breaks gone — do the fragments (`T`, `he`, a bare `.`) disappear
     and the whole words appear;
  2. did anything get MERGED that the space-join rightly kept apart? Two checks,
     because the interesting failure is silent: the LINE COUNT must not move
     (those newlines feed `select_representative_samples`), and the number of
     tokens longer than 30 characters must not jump.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.epub_backend import documents
from lxml import etree                                   # noqa: E402

from app.epub import (_TEXT_BLOCK_TAGS, _item_to_text,   # noqa: E402
                      _local_name, safe_read_epub)
from app.paths import work_dir                           # noqa: E402

LONG = 30


def old_item_to_text(item) -> str:
    """`_item_to_text` exactly as it stood before the fix. Kept here rather than
    described, so the comparison cannot drift into comparing the fix with a
    paraphrase of what it replaced."""
    content = item.get_content()
    if not content:
        return ""
    for parser in (etree.XMLParser(resolve_entities=False, no_network=True),
                   etree.HTMLParser()):
        try:
            root = etree.fromstring(content, parser)
        except Exception:
            continue
        full = " ".join(" ".join(root.itertext()).split())

        def has_block_ancestor(el) -> bool:
            cur = el.getparent()
            while cur is not None:
                if isinstance(cur.tag, str) and _local_name(cur) in _TEXT_BLOCK_TAGS:
                    return True
                cur = cur.getparent()
            return False

        lines = []
        for el in root.iter():
            if not isinstance(el.tag, str):
                continue
            if _local_name(el) not in _TEXT_BLOCK_TAGS or has_block_ancestor(el):
                continue
            text = " ".join(" ".join(el.itertext()).split())
            if text:
                lines.append(text)
        if not lines:
            return full
        joined = "\n".join(lines)
        return full if len(joined) < 0.8 * len(full) else joined
    return ""


def main() -> None:
    w = work_dir()
    appeared: Counter = Counter()
    vanished: Counter = Counter()
    long_old = long_new = 0
    line_delta = char_delta = 0
    books = docs = 0
    worst: list[tuple[int, str]] = []

    for d in sorted(p for p in w.iterdir() if p.is_dir()):
        src = d / "source.epub"
        if not src.exists():
            continue
        try:
            book = safe_read_epub(src)
        except Exception as exc:                          # a bad EPUB is data
            print(f"  !! {d.name}: {exc}", file=sys.stderr)
            continue
        books += 1
        changed = 0
        for item in documents(book):
            old, new = old_item_to_text(item), _item_to_text(item)
            if old == new:
                continue
            docs += 1
            changed += 1
            line_delta += new.count("\n") - old.count("\n")
            char_delta += len(new) - len(old)
            oc, nc = Counter(old.split()), Counter(new.split())
            for tok, n in (nc - oc).items():
                appeared[tok] += n
                if len(tok) > LONG:
                    long_new += n
            for tok, n in (oc - nc).items():
                vanished[tok] += n
                if len(tok) > LONG:
                    long_old += n
        if changed:
            worst.append((changed, d.name))
        print(f"  {d.name} {changed} doc(s) changed", file=sys.stderr)

    print(f"\n{books} books, {docs} documents rendered differently")
    print(f"char delta {char_delta:+,d}")
    print(f"\nLINE-COUNT DELTA {line_delta:+d}  "
          f"(must be 0 — the newlines feed select_representative_samples)")
    print(f"tokens longer than {LONG} chars: old {long_old}, new {long_new}  "
          f"(a jump means words merged across a boundary)")
    print(f"\nfragments that DISAPPEARED, {len(vanished)} distinct:")
    for t, n in vanished.most_common(16):
        print(f"   {t!r:26s} x{n}")
    print(f"\nwhole tokens that APPEARED, {len(appeared)} distinct:")
    for t, n in appeared.most_common(16):
        print(f"   {t!r:26s} x{n}")


if __name__ == "__main__":
    main()
