"""How many real books carry an XML comment inside <spine>?

ebooklib's `_load_spine` iterates every child node of <spine>, so a comment
becomes a phantom `(None, None)` spine entry -- and `_write_opf_spine` then
raises TypeError building an `itemref` with idref=None. A book like that can
be read but never written, which for Libyx means it can be registered and
translated and then dies at the final write.
"""
import re, sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402

ROOTS = corpus.roots()
SPINE = re.compile(rb"<spine\b.*?</spine>", re.S | re.I)

seen: set[bytes] = set()
scanned = affected = 0
hits: list[tuple[str, int]] = []
for root in ROOTS:
    for p in sorted(root.rglob("*.epub")):
        try:
            with zipfile.ZipFile(p) as z:
                opf = next((n for n in z.namelist()
                            if n.lower().endswith(".opf")), None)
                if not opf:
                    continue
                raw = z.read(opf)
        except Exception:
            continue
        key = raw[:4096]
        if key in seen:        # the two trees overlap; count each book once
            continue
        seen.add(key)
        scanned += 1
        m = SPINE.search(raw)
        if not m:
            continue
        n = len(re.findall(rb"<!--", m.group(0)))
        if n:
            affected += 1
            hits.append((p.name[:60], n))

print(f"scanned {scanned} unique EPUBs")
print(f"{affected} carry a comment inside <spine> "
      f"({affected / scanned:.1%}) — each one cannot be written back out\n")
for name, n in sorted(hits, key=lambda x: -x[1])[:20]:
    print(f"  {n:>3} comment(s)  {name}")
