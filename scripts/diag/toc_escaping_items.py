"""Incoming references to each manifest item whose href escapes the OPF directory.

This is the measurement D-634's rule is built on: an item nothing points at can
be moved inside the OPF's directory without breaking anything, and an item
something points at cannot be moved at all. Run it before changing the rule —
the counts are a property of the books, and the rule is only as good as they are.


Counted the way a reader counts them: every reference is resolved against the
directory of the document that carries it, then compared with the item's own
container-relative path. Sources: the spine (by idref), the OPF manifest's
own properties, the nav document and the NCX (they are documents like any
other, so their hrefs are covered by the markup scan), and src/href/xlink:href
in every XHTML/CSS/NCX/OPF entry of the archive.

Read-only; operates on the SOURCE zip, because the reference set is a property
of the book, not of what ebooklib does to it.
"""
from __future__ import annotations
import json, pathlib, posixpath, re, sys, zipfile
from urllib.parse import unquote, urldefrag

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import corpus

REF = re.compile(rb'(?:src|href|xlink:href)\s*=\s*["\']([^"\']+)["\']', re.I)
ITEM = re.compile(r'<item\b[^>]*>', re.I)
ATTR = lambda tag, name: (re.search(rf'{name}="([^"]*)"', tag) or [None, None])[1]
TEXTUAL = (".xhtml", ".html", ".htm", ".opf", ".ncx", ".css", ".xml", ".svg")

out = {}
for p in corpus.epubs():
    try:
        with zipfile.ZipFile(p) as zf:
            names = zf.namelist()
            container = zf.read("META-INF/container.xml").decode("utf-8", "replace")
            opf = re.search(r'full-path="([^"]+)"', container).group(1)
            opf_dir = posixpath.dirname(opf)
            raw = zf.read(opf).decode("utf-8", "replace")
            escaping = []
            for tag in ITEM.findall(raw):
                href = ATTR(tag, "href")
                if href and ".." in unquote(href).split("/"):
                    escaping.append({
                        "id": ATTR(tag, "id"),
                        "href": unquote(href),
                        "path": posixpath.normpath(
                            posixpath.join(opf_dir, unquote(href))),
                    })
            if not escaping:
                continue
            targets = {e["path"]: e for e in escaping}
            counts = {e["path"]: {"markup": 0, "spine": 0, "where": []} for e in escaping}
            # spine, by idref
            spine_ids = set(re.findall(r'<itemref\b[^>]*idref="([^"]+)"', raw))
            for e in escaping:
                if e["id"] in spine_ids:
                    counts[e["path"]]["spine"] += 1
            # every textual entry's own references
            for name in names:
                if not name.lower().endswith(TEXTUAL):
                    continue
                try:
                    body = zf.read(name)
                except Exception:
                    continue
                here = posixpath.dirname(name)
                for m in REF.findall(body):
                    ref = unquote(urldefrag(m.decode("utf-8", "replace"))[0])
                    if not ref or ref.startswith(("http:", "https:", "data:", "mailto:")):
                        continue
                    landed = posixpath.normpath(posixpath.join(here, ref))
                    if landed in counts:
                        # the OPF's own manifest line is the declaration, not a use
                        if name == opf:
                            continue
                        counts[landed]["markup"] += 1
                        if len(counts[landed]["where"]) < 3:
                            counts[landed]["where"].append(f"{name} -> {ref}")
            out[p.name] = [{**targets[k], **v,
                            "incoming": v["markup"] + v["spine"]}
                           for k, v in counts.items()]
    except Exception as exc:
        continue

print(json.dumps(out, indent=1, ensure_ascii=False))
zero = [(b, e["href"]) for b, items in out.items() for e in items if e["incoming"] == 0]
print(f"\nbooks with an escaping item: {len(out)}")
print(f"items with ZERO incoming references: {len(zero)}")
for b, h in zero:
    print(f"   {b.split(' - ')[0].split('_')[0][:24]!r}: {h}")
json.dump(sorted({b for b, items in out.items()
                  if all(e["incoming"] == 0 for e in items)}),
          open(sys.argv[1], "w"))
