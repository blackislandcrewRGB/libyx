"""Compare two `toc_fingerprint.py` runs and say what moved.

A full-corpus fingerprint is ~35 MB of JSON. `diff -q` on it answers "did
anything change", which is the same answer a 175-book sample gives — it reduces
full coverage to sampled coverage one level down. This says *which book, which
field, which direction, and the values*, so a predicted diff can be checked
against the prediction entry by entry and an unpredicted one is visible
immediately rather than after an hour of grepping.

The `zip` field is compared entry by entry, because "the archive changed" is
not a finding and "nav.xhtml changed in these 3 books" is.

`_meta.git` is ignored by default and reported as ignored: the two runs of a
before/after pair are by construction on different commits. Everything else in
`_meta` is compared, including the sample counts — a proof whose sample silently
changed size is not a proof.

`_prompts` is compared and reported FIRST when it differs. It is not a TOC
field: it is the prompt-cache prefix that a TOC edit must never move, and a
change there invalidates cache hits on every installed copy.

Usage:

    .venv/bin/python scripts/diag/toc_fingerprint_diff.py before.json after.json
    .venv/bin/python scripts/diag/toc_fingerprint_diff.py a.json b.json --expect expected.txt

`--expect` takes a file of book names predicted to differ (one per line, `#`
comments ignored) and splits the report into PREDICTED / UNPREDICTED /
PREDICTED-BUT-IDENTICAL. The last two are failures of the prediction, which is
the whole point of making one. It applies to the `_all` sweep as well as to the
deep sample; without it, any movement in either is unpredicted.

Exit status: 0 when the two runs agree with the prediction (no prediction means
"expected identical"), 1 otherwise. So it can gate a script.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

IGNORED = {("_meta", "git")}


def render(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(
        value, ensure_ascii=False, sort_keys=True, default=str)


def short(value: Any, width: int = 90) -> str:
    text = render(value)
    return text if len(text) <= width else text[:width - 1] + "…"


def pair(x: Any, y: Any, width: int = 90) -> tuple[str, str]:
    """Two values truncated around WHERE THEY DIFFER, not around their start.

    Truncating from the left is the obvious thing and it is wrong here: two
    long strings that share a prefix — a path, an exception class, a JSON
    preamble — print as two identical lines, and a comparator whose output
    cannot show the difference is the same as one that only says "differs".
    """
    a, b = render(x), render(y)
    if len(a) <= width and len(b) <= width:
        return a, b
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    start = max(0, i - width // 3)
    head = "…" if start else ""
    cut = lambda s: head + s[start:start + width] + ("…" if len(s) > start + width else "")  # noqa: E731
    return cut(a), cut(b)


def zip_delta(a: Any, b: Any) -> list[str]:
    """Which archive entries differ, by name.

    A `zip` field is not always a list of entries. A book whose write or
    re-read fails records an error string in place of the whole block, so one
    side can be absent, a string, or a dict — and indexing `e[0]` on a string
    took the comparator down with an `IndexError` that named nothing. That is
    a report crashing on the interesting case: the run it happened on was the
    one where three books' `written` blocks went from an error to real bytes.
    """
    if not isinstance(a, list) or not isinstance(b, list):
        return [f"{'a list of entries' if isinstance(a, list) else short(a, 40)}"
                f" -> {'a list of entries' if isinstance(b, list) else short(b, 40)}"]
    da = {e[0]: tuple(e[1:]) for e in a if isinstance(e, (list, tuple)) and e}
    db = {e[0]: tuple(e[1:]) for e in b if isinstance(e, (list, tuple)) and e}
    out = []
    for name in sorted(set(da) | set(db)):
        if da.get(name) == db.get(name):
            continue
        if name not in da:
            out.append(f"+{name}")
        elif name not in db:
            out.append(f"-{name}")
        else:
            out.append(f"~{name}")
    return out


def walk(a: Any, b: Any, path: tuple) -> list[tuple[tuple, Any, Any]]:
    """Every leaf where the two differ, deepest-named."""
    if path in IGNORED:
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            if key not in a:
                out.append((path + (key,), "<absent>", b[key]))
            elif key not in b:
                out.append((path + (key,), a[key], "<absent>"))
            else:
                out.extend(walk(a[key], b[key], path + (key,)))
        return out
    if a == b:
        return []
    return [(path, a, b)]


def read_expect(path) -> set[str]:
    return {ln.strip() for ln in open(path, encoding="utf-8")
            if ln.strip() and not ln.lstrip().startswith("#")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--expect", help="file of book names predicted to differ")
    ap.add_argument("--max-fields", type=int, default=12,
                    help="fields printed per book (default 12)")
    ap.add_argument("--max-books", type=int, default=40)
    args = ap.parse_args()

    a = json.load(open(args.before, encoding="utf-8"))
    b = json.load(open(args.after, encoding="utf-8"))
    expect = read_expect(args.expect) if args.expect else set()

    # ── the prompt-cache prefix, first and loudest ──────────────────────────
    if a.get("_prompts") != b.get("_prompts"):
        print("!! _prompts CHANGED — the prompt-cache prefix moved.")
        for p, x, y in walk(a.get("_prompts"), b.get("_prompts"), ("_prompts",)):
            bx, by = pair(x, y, 60)
            print(f"     {'.'.join(p)}: {bx} -> {by}")
        print()

    # ── meta and the whole-corpus sweep ─────────────────────────────────────
    meta = walk(a.get("_meta"), b.get("_meta"), ("_meta",))
    if meta:
        print("_meta:")
        for p, x, y in meta:
            bx, by = pair(x, y, 60)
            print(f"  {'.'.join(p[1:])}: {bx} -> {by}")
        print()

    sweep_a, sweep_b = a.get("_all") or {}, b.get("_all") or {}
    sweep_changed = sorted(k for k in set(sweep_a) | set(sweep_b)
                           if sweep_a.get(k) != sweep_b.get(k))
    # `--expect` reaches the sweep too. It used to not, and that made a
    # correctly predicted change read as a failure: a change that touches the
    # read side moves `_all` for the same books it moves in the deep sample,
    # the prediction named them, and the verdict still said "NOT as predicted"
    # because any `_all` movement failed unconditionally. An instrument that
    # cannot express a prediction it was given teaches you to ignore its
    # verdict, which is worse than not having one.
    sweep_unpredicted = [k for k in sweep_changed if k not in expect]
    if sweep_changed:
        print(f"_all (read-side sweep): {len(sweep_changed)} of "
              f"{len(set(sweep_a) | set(sweep_b))} books differ"
              + (f" — {len(sweep_unpredicted)} unpredicted"
                 if expect else ""))
        for name in sweep_changed[:args.max_books]:
            flag = "  " if not expect or name in expect else "!!"
            for p, x, y in walk(sweep_a.get(name), sweep_b.get(name), ()):
                bx, by = pair(x, y, 60)
                print(f"{flag}{name} > {'.'.join(p)}: {bx} -> {by}")
        print()

    # ── the deep sample ─────────────────────────────────────────────────────
    keys = {k for k in set(a) | set(b) if not k.startswith("_")}
    changed: dict[str, list] = {}
    for name in sorted(keys):
        fa, fb = a.get(name), b.get(name)
        if fa == fb:
            continue
        rows = []
        for field in sorted(set(fa or {}) | set(fb or {})):
            va, vb = (fa or {}).get(field), (fb or {}).get(field)
            if va == vb:
                continue
            for p, x, y in walk(va, vb, (field,)):
                if p[-1] == "zip":
                    rows.append((".".join(p), zip_delta(x, y), None))
                else:
                    rows.append((".".join(p), x, y))
        changed[name] = rows

    field_counts: dict[str, int] = {}
    for rows in changed.values():
        for label, _x, _y in rows:
            field_counts[label] = field_counts.get(label, 0) + 1

    predicted = {n for n in changed if n in expect}
    unpredicted = {n for n in changed if n not in expect}
    missing = {n for n in expect if n not in changed and n in keys}
    unknown = {n for n in expect if n not in keys}

    print(f"deep sample: {len(changed)} of {len(keys)} books differ")
    if field_counts:
        print("by field:")
        for label, n in sorted(field_counts.items(), key=lambda kv: -kv[1]):
            print(f"  {n:5}  {label}")
    print()

    def dump(title: str, names: set[str]) -> None:
        if not names:
            return
        print(f"── {title} ({len(names)}) " + "─" * max(0, 50 - len(title)))
        for name in sorted(names)[:args.max_books]:
            print(f"  {name}")
            for label, x, y in changed[name][:args.max_fields]:
                if y is None:                       # a zip delta
                    print(f"      {label}: {len(x)} entries -> {short(x, 120)}")
                else:
                    bx, by = pair(x, y)
                    print(f"      {label}:")
                    print(f"          before {bx}")
                    print(f"          after  {by}")
            if len(changed[name]) > args.max_fields:
                print(f"      … {len(changed[name]) - args.max_fields} more fields")
        if len(names) > args.max_books:
            print(f"  … {len(names) - args.max_books} more books")
        print()

    if expect:
        dump("PREDICTED to differ, and did", predicted)
        dump("UNPREDICTED — stop and report", unpredicted)
        if missing:
            print(f"── PREDICTED to differ but IDENTICAL — stop and report "
                  f"({len(missing)})")
            for name in sorted(missing):
                print(f"  {name}")
            print()
        if unknown:
            print(f"── named in the prediction but not in either run ({len(unknown)})")
            for name in sorted(unknown):
                print(f"  {name}")
            print()
        ok = not unpredicted and not missing and not unknown
    else:
        dump("books that differ", set(changed))
        ok = not changed

    ok = (ok and a.get("_prompts") == b.get("_prompts")
          and not sweep_unpredicted and not meta)
    print("VERDICT:", "as predicted" if ok else "NOT as predicted — stop")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
