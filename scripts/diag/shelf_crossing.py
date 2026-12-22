"""Does anything in this repository name a book that is actually on the shelf?

D-610's method, kept runnable. You cannot find a leaked book title by reading —
there are too many files and the titles look like ordinary prose. You find them
by crossing the repository against the corpus: every EPUB file name in
`LIBYX_CORPUS` becomes a set of candidate phrases, and every phrase is looked
up in the repository's text.

Two scopes, because a public repository publishes both:

    --tree     the working tree (what `git ls-files` returns)
    --history  every unique blob, via the TSV `blob_index.py` writes

and three passes, because one is not enough. The n-gram pass alone reported a
clean tree twice while sixty files still named real books (D-612):

    (default)  n-gram — every 2..6-word phrase from a corpus file name
    --titles   each corpus title, verbatim — a one-word or hyphenated title
               cannot be represented as a two-word phrase at all
    --authors  each corpus surname, case-insensitively, minus anything in
               /usr/share/dict/words — catches `ALSO BY <NAME>` in upper case,
               and a real author left standing next to an invented title

Run all three. They fail differently, and the tail only the last two see is
where the sweep that thought it was finished actually was not.

The lookup is deliberately not a regex alternation over 11 000 phrases: that
form is quadratic in practice and took twelve minutes at 100 % CPU on this
corpus. Instead each text's own runs of capitalised words are n-grammed and
looked up in a set, which is linear and finishes in under a minute.

The output names books, so it belongs outside the repository — `--out` is
required and the summary printed to stderr carries counts only.

    LIBYX_CORPUS=~/Books python3 scripts/diag/shelf_crossing.py \
        --tree --out /tmp/shelf_tree.tsv

A hit is not automatically a leak. Five prompt examples are named on purpose
(D-610) and are listed in ALLOW below; an invented title that shares words with
a real one — the house style, e.g. *Antibrittle* for a real book about
disorder — also matches, and is not a leak either. Read the hits before acting.
"""

from __future__ import annotations

import argparse
import collections
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402

# Named on purpose: prompt examples whose bytes carry the cache prefix, and one
# historical fact about Swedish translation practice. Not the shelf. (D-610)
ALLOW = {
    "The Black Swan", "Bear Tower", "Dead Horse Camp", "Whiskeyjack",
    "Terminus Est", "The Lord of the Rings", "Nikolai Gogol", "The Eye",
}

_WORD = re.compile(r"[A-ZÅÄÖ][\w'’-]+")
# A run of two or more capitalised words — the shape a title takes in prose.
_RUN = re.compile(r"[A-ZÅÄÖ][\w'’-]+(?: [A-ZÅÄÖ][\w'’-]+)+")

MIN_LEN = 8   # "Of A" is not a title
MAX_WORDS = 6


def phrases() -> set[str]:
    """Every 2..6-word phrase that appears in a corpus file name."""
    out: set[str] = set()
    for path in corpus.epubs():
        words = _WORD.findall(path.stem)
        for n in range(2, MAX_WORDS + 1):
            for i in range(len(words) - n + 1):
                phrase = " ".join(words[i:i + n])
                if len(phrase) >= MIN_LEN:
                    out.add(phrase)
    return out - ALLOW


def _found(text: str, known: set[str]) -> set[str]:
    hits: set[str] = set()
    for match in _RUN.finditer(text):
        words = match.group(0).split(" ")
        for n in range(2, MAX_WORDS + 1):
            for i in range(len(words) - n + 1):
                phrase = " ".join(words[i:i + n])
                if phrase in known:
                    hits.add(phrase)
    return hits


def scan_tree(known: set[str]) -> dict[str, dict[str, int]]:
    hits: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: collections.defaultdict(int))
    tracked = subprocess.run(["git", "ls-files"],
                             capture_output=True, text=True, check=True).stdout.split("\n")
    for name in filter(None, tracked):
        path = Path(name)
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "\0" in text[:8000]:
            continue
        for phrase in _found(text, known):
            hits[phrase][name] += 1
    return hits


def scan_history(known: set[str], index: Path) -> dict[str, dict[str, int]]:
    hits: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: collections.defaultdict(int))
    rows = [l.rstrip("\n").split("\t") for l in index.read_text().splitlines()]
    proc = subprocess.Popen(["git", "cat-file", "--batch"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert proc.stdin and proc.stdout
    for oid, size, _home, paths in rows:
        if int(size) > 12_000_000:   # generated caches; no prose in them
            continue
        proc.stdin.write((oid + "\n").encode())
        proc.stdin.flush()
        header = proc.stdout.readline()
        data = proc.stdout.read(int(header.split()[2]))
        proc.stdout.read(1)
        if b"\0" in data[:8000]:
            continue
        for phrase in _found(data.decode("utf-8", "replace"), known):
            for path in paths.split("|"):
                hits[phrase][path] += 1
    proc.stdin.close()
    proc.wait()
    return hits


def titles() -> set[str]:
    """Each corpus file's leading title chunk, whole."""
    out = set()
    for path in corpus.epubs():
        title = re.split(r"\s+-\s+|\s+by\s+|\s*\(|_", path.stem, maxsplit=1)[0].strip()
        if len(title) >= MIN_LEN and 1 <= len(title.split()) <= 8:
            out.add(title)
    return out - ALLOW


def surnames() -> set[str]:
    """Last word of each author-ish segment, minus ordinary English words.

    Without the dictionary filter this is unusable: a title's last word lands in
    the set too, and the scan then reports `with`, `future` and `updated` as
    authors.
    """
    words = {w.strip().lower()
             for w in Path("/usr/share/dict/words").read_text(errors="replace").splitlines()}
    out: set[str] = set()
    for path in corpus.epubs():
        for part in re.split(r"\s+-\s+|\s+by\s+|[()_,;]", path.stem):
            found = re.findall(r"[A-ZÅÄÖ][a-zåäöéèü'’-]{3,}", part)
            if 2 <= len(found) <= 4:
                out.add(found[-1].lower())
    return {s for s in out if s not in words and s.rstrip("s") not in words}


def scan_verbatim(needles: set[str], *, fold: bool) -> dict[str, dict[str, int]]:
    """Each needle looked up whole, in the working tree."""
    hits: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: collections.defaultdict(int))
    tracked = subprocess.run(["git", "ls-files"],
                             capture_output=True, text=True, check=True).stdout.split("\n")
    texts: dict[str, str] = {}
    for name in filter(None, tracked):
        path = Path(name)
        if not path.is_file() or name.startswith("src/i18n/locales/"):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "\0" in text[:8000]:   # a JPEG read as text still yields "words"
            continue
        texts[name] = text.lower() if fold else text
    if fold:
        # word-set membership, not 700 regex searches over every file
        word = re.compile(r"[a-zåäöéèü'’-]{4,}")
        for name, text in texts.items():
            for hit in set(word.findall(text)) & needles:
                hits[hit][name] += 1
    else:
        for needle in needles:
            for name, text in texts.items():
                if needle in text:
                    hits[needle][name] += text.count(needle)
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tree", action="store_true", help="scan the working tree")
    mode.add_argument("--history", type=Path, metavar="BLOBS_TSV",
                      help="scan every blob, using blob_index.py's output")
    pas = ap.add_mutually_exclusive_group()
    pas.add_argument("--titles", action="store_true",
                     help="verbatim corpus titles instead of n-grams (--tree only)")
    pas.add_argument("--authors", action="store_true",
                     help="verbatim corpus surnames, case-folded (--tree only)")
    ap.add_argument("--out", required=True, type=Path,
                    help="where to write the hits (keep it outside the repo — it names books)")
    args = ap.parse_args()

    if (args.titles or args.authors) and not args.tree:
        ap.error("--titles and --authors scan the working tree; pass --tree")

    if args.titles:
        known = titles()
        print(f"corpus titles: {len(known)}", file=sys.stderr)
        hits = scan_verbatim(known, fold=False)
    elif args.authors:
        known = surnames()
        print(f"corpus surnames: {len(known)}", file=sys.stderr)
        hits = scan_verbatim(known, fold=True)
    else:
        known = phrases()
        print(f"corpus phrases: {len(known)}", file=sys.stderr)
        hits = scan_tree(known) if args.tree else scan_history(known, args.history)

    with args.out.open("w") as fh:
        for phrase, where in sorted(hits.items(), key=lambda kv: -sum(kv[1].values())):
            for path, count in sorted(where.items(), key=lambda kv: -kv[1]):
                fh.write(f"{phrase}\t{path}\t{count}\n")
    print(f"phrases hit: {len(hits)}", file=sys.stderr)
    print(f"paths involved: {len({p for w in hits.values() for p in w})}", file=sys.stderr)
    print(f"hits written to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
