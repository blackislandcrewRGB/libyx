#!/usr/bin/env python3
"""Rewrite every version literal in website/index.html — and refuse if one survives.

This is the release's website gate, and it runs in two places from ONE copy of
the rules:

  * before tagging, as a check:   python scripts/check_release_website.py 0.3.6
  * inside the publish job:       python scripts/check_release_website.py 0.3.6 --write

The rules used to live inline in `.github/workflows/release.yml`, which meant the
only way to find out whether a release would publish was to tag it and wait for
three platform builds to pass first. 0.3.6 failed exactly that way: all three
builds went green, and publish then stopped on a version number sitting inside a
JavaScript comment (`renderWhatsNew`, added with the What's new card). Twenty
minutes of build time to learn something a regex could have said in three
seconds.

**Two guards, and they fail for opposite reasons.**

A rule that matches NOTHING means the markup moved and the rewrite quietly did
nothing — that is how this rotted before: the page shipped a version literal one
release behind, further behind each release, and D-275 eventually found two of
them three versions out of date. They were fixed by hand and were stale again by
the next release, which is why the fix is a rule here rather than a habit.

A literal that SURVIVES every rule means somebody added a version number in a
place no rule covers. It might be a live link or it might be prose; this cannot
tell, and deliberately does not try. A version number in this file is wrong next
release either way.

`<svg>` elements are excluded from the stray scan only: path data is full of
coordinate triples that read as versions (3.2.6, 4.86.016). The exclusion does
not touch what is written to disk.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

V = r"\d+\.\d+\.\d+"

#: The single source of truth for where a version number legitimately appears.
#: Add a rule here when the page grows a new one — and the stray guard below is
#: what makes "add a rule" the only option instead of a silent miss.
def rules(ver: str) -> list[tuple[str, str, str]]:
    return [
        (rf"Libyx_{V}_",                                f"Libyx_{ver}_",     "download URLs"),
        (rf'(<span id="version-text">){V}(</span>)',    rf"\g<1>{ver}\g<2>", "version span"),
        (rf'(<span id="footer-version">v){V}(</span>)', rf"\g<1>{ver}\g<2>", "footer version"),
        (rf'("softwareVersion":\s*"){V}(")',            rf"\g<1>{ver}\g<2>", "JSON-LD softwareVersion"),
        (rf'(buildUrls\("){V}("\))',                    rf"\g<1>{ver}\g<2>", "offline CTA fallback"),
    ]


def apply_rules(html: str, ver: str) -> tuple[str, list[str]]:
    """Rewrite in memory. Returns the new text and the labels that matched nothing."""
    missed: list[str] = []
    for pat, rep, label in rules(ver):
        html, n = re.subn(pat, rep, html)
        print(f"  {label}: {n} replacement(s)")
        if n == 0:
            missed.append(label)
    return html, missed


def strays(html: str, ver: str) -> list[str]:
    probe = re.sub(r"<svg\b.*?</svg>", "", html, flags=re.S)
    return sorted({m for m in re.findall(V, probe) if m != ver})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("version", help="version without the v prefix, e.g. 0.3.6")
    ap.add_argument("--write", action="store_true",
                    help="write the rewritten file (the publish job). Without it "
                         "nothing is touched and this is a pre-tag check.")
    ap.add_argument("--path", default="website/index.html")
    args = ap.parse_args()

    ver = args.version.lstrip("v").strip()
    if not re.fullmatch(V, ver):
        print(f"Not a version: {args.version!r}", file=sys.stderr)
        return 2

    p = pathlib.Path(args.path)
    html = p.read_text(encoding="utf-8")
    new, missed = apply_rules(html, ver)

    if missed:
        print("Refusing to publish: nothing matched for " + ", ".join(missed),
              file=sys.stderr)
        return 1

    # Order matters and mirrors the job it replaces: the file is written before
    # the stray scan, so a release that fails here leaves the rewritten page on
    # disk exactly as it did before. The scan reads the rewritten text either
    # way, so --write and the pre-tag check always reach the same verdict.
    if args.write:
        p.write_text(new, encoding="utf-8")

    found = strays(new, ver)
    if found:
        print(f"Refusing to publish: stale version literal(s) {found} in "
              f"{args.path} that no rule above updates. Add a rule.",
              file=sys.stderr)
        return 1

    print(f"{'Updated' if args.write else 'Checked'} {args.path}  →  {ver}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
