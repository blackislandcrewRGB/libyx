"""Index every blob in the git history, with the paths it appeared under.

The working tree is one commit. A public repository publishes all of them, so
the questions D-610 asks about `git ls-files` have to be asked about
`git rev-list --all --objects` too — and the answers differ, because a file
deleted in a later commit is still published.

This writes a TSV the other history probes read, one row per unique blob:

    <oid>  <size>  <home-directory hits>  <path>|<path>|…

The home-directory count is folded in here rather than left to a second pass
because it is the one signal that needs every blob's bytes anyway, and a second
`cat-file --batch` over 9 000 blobs costs more than the column does.

Read-only: it never writes to the repository, only to `--out`.

    python3 scripts/diag/blob_index.py --out /tmp/blobs.tsv
"""

from __future__ import annotations

import argparse
import collections
import re
import subprocess
import sys
from pathlib import Path

# `/Users/<name>` — the shape a macOS home directory takes in a path, a
# traceback or a log line. The negative lookahead keeps the redactor's own
# placeholder (`/Users/<name>/`) from counting as a leak.
_HOME = re.compile(rb"/Users/(?!<)[A-Za-z0-9._-]+")


def _paths_by_oid() -> dict[str, set[str]]:
    """Every object reachable from any ref, mapped to the paths it appeared under.

    One blob can live at several paths (a rename, or the same content committed
    twice), which is why the value is a set and not a string.
    """
    out = subprocess.run(
        ["git", "rev-list", "--all", "--objects"],
        capture_output=True, text=True, check=True).stdout
    paths: dict[str, set[str]] = collections.defaultdict(set)
    for line in out.splitlines():
        oid, _, path = line.partition(" ")
        if path:
            paths[oid].add(path)
    return paths


def _blobs(paths: dict[str, set[str]]) -> list[tuple[str, int]]:
    """The subset of those objects that are blobs, with their sizes."""
    check = subprocess.run(
        ["git", "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize)"],
        input="\n".join(paths) + "\n", capture_output=True, text=True, check=True).stdout
    return [(oid, int(size))
            for oid, kind, size in (l.split() for l in check.splitlines())
            if kind == "blob"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path,
                    help="where to write the TSV (keep it outside the repo)")
    args = ap.parse_args()

    paths = _paths_by_oid()
    blobs = _blobs(paths)
    print(f"unique blobs: {len(blobs)}", file=sys.stderr)

    names: collections.Counter[str] = collections.Counter()
    rows: list[tuple[str, int, int, str]] = []
    # One long-lived `cat-file --batch` instead of a process per blob: the same
    # 9 000 reads take seconds this way and minutes the other.
    proc = subprocess.Popen(["git", "cat-file", "--batch"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert proc.stdin and proc.stdout
    for oid, size in blobs:
        proc.stdin.write((oid + "\n").encode())
        proc.stdin.flush()
        header = proc.stdout.readline()
        data = proc.stdout.read(int(header.split()[2]))
        proc.stdout.read(1)  # the trailing newline batch writes after each object
        hits = _HOME.findall(data)
        for hit in set(hits):
            names[hit.decode(errors="replace")] += 1
        rows.append((oid, size, len(hits), "|".join(sorted(paths[oid]))))
    proc.stdin.close()
    proc.wait()

    args.out.write_text("".join("\t".join(map(str, r)) + "\n" for r in rows))
    with_home = [r for r in rows if r[2]]
    print(f"blobs naming a home directory: {len(with_home)}", file=sys.stderr)
    print(f"paths involved: {len({p for r in with_home for p in r[3].split('|')})}",
          file=sys.stderr)
    print(f"distinct names: {sorted(names)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
