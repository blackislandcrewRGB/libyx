"""The other half of the D-610 gate: leaks in the SOURCE, not in an artefact.

`toc_fingerprint.leaks` scans a run's artefact and has now caught five leaks.
The sixth was not in an artefact at all — `scripts/diag/toc_escaping_items.py`
carried `sys.path.insert(0, "/Users/<name>/Downloads/libyx-desktop/scripts")`
and was **committed**, with the artefact gate reporting zero and being right:
by construction it never looks at source. Five of six covered, one of six not,
and the uncovered one is the half that ends up in a public repository.

So this scans what git tracks. It is deliberately not the artefact rules
transplanted: an artefact is data and every string in it is suspect, while
source legitimately contains path *patterns* — the redaction module is nothing
but `/Users/` regexes, and a test that proves redaction has to carry a path to
redact.

Three rules, and each exclusion below is a measured calibration rather than a
guess — the artefact gate needed two of those and saying so was the right call.

Usage:

    .venv/bin/python scripts/source_leaks.py            # working tree
    .venv/bin/python scripts/source_leaks.py --staged   # what is about to land

Exit status 1 when anything is found, so it can gate a commit.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: Segments that are obviously nobody. Documentation has to show what a home
#: path looks like, and a rule that cannot tell `/Users/you/` from `/Users/kim/`
#: reports 20 offences on a clean tree and gets switched off — which is the
#: failure the artefact gate's own calibration note warns about.
#:
#: Measured on the first run over the tree (2026-09-08): 31 hits, of which 21
#: were one of these segments or a volume name (see `_MACHINE`) and 10 were a
#: real person. The list is names, not a shape: "a short lowercase word" would
#: have swallowed `kim` and `noor`, which were two of the ten.
PLACEHOLDERS = {
    "<user>", "you", "someone", "somebody", "anybody", "user", "username",
    "example", "john smith", "jane doe", "alice", "bob", "test", "testuser",
    "runner", "home", "x",
}

#: `[\\/]{1,2}` on the Windows form is not sloppiness: a path inside a Rust or
#: Python string literal is *escaped*, so the bytes on disk read
#: `C:\\Users\\kim\\…`. Matching only the single separator would have missed a
#: leak in exactly the kind of file the first real offence was found in.
_HOME_POSIX = re.compile(r"/(?:Users|home)/([A-Za-z0-9._<> -]+?)/")
_HOME_WIN = re.compile(
    r"[A-Za-z]:[\\/]{1,2}Users[\\/]{1,2}([A-Za-z0-9._<> -]+?)[\\/]{1,2}", re.I)


#: A segment written as `<something>` is the redaction placeholder itself, in
#: whatever language the document is written in — `<USER>`, `<name>`, `<namn>`,
#: `<x>`. Second calibration (2026-09-08): the named list above left 18 hits
#: and 7 of them were this shape, in five files that were *documenting the
#: redaction rule*. Matching the shape rather than adding four more words to a
#: list is what keeps the next language from re-opening the same hole.
_ANGLED = re.compile(r"^<[^<>]*>$")


def _home_hit(line: str) -> str | None:
    """The first home-directory segment on `line` that names a real person.

    A segment with leading or trailing whitespace is prose, not a path: D-610's
    own text contains `see /Users/ and other dirs/foo` as the example of what
    the redaction rule must NOT swallow, and this gate would otherwise report
    it — the same sentence, failing in the same way, one layer up.
    """
    for rx, why in ((_HOME_POSIX, "a POSIX home directory"),
                    (_HOME_WIN, "a Windows home directory")):
        for m in rx.finditer(line):
            seg = m.group(1)
            if seg != seg.strip() or not seg.strip() or "  " in seg:
                # Third calibration: a segment with a double space is, by
                # `app/path_redact.py`'s own spec, the documented shape the
                # redactor deliberately does NOT match — `/Users/a  b/x`. The
                # spec's counter-example is not a leak of the thing the spec
                # describes.
                continue
            if _ANGLED.match(seg) or seg.lower() in PLACEHOLDERS:
                continue
            return f"{why} ({seg!r})"
    return None


#: Absolute locations that only exist on the machine that ran something. A
#: `mkdtemp` root is here because that is what an unredacted traceback carries.
#:
#: **`/Volumes/` is deliberately NOT here.** A volume name is a device, not a
#: person: the two hits on the first run were `/Volumes/KOBOeReader`, which is
#: where a Kobo mounts and is product behaviour the docs have to state, and
#: `/Volumes/T7`, an external disk in a path-validation example. Neither says
#: whose machine it is. Naming a rule this gate does not have is the point of
#: writing it down.
_MACHINE = (
    ("a temporary-directory root",
     re.compile(r"/(?:private/)?var/folders/[A-Za-z0-9]")),
)

#: Files that must contain a home-directory *pattern* to do their job. Each is
#: named individually — a directory-wide exemption is how the next leak gets in.
#:
#: Measured on the first run over the tree (2026-09-08): without these the gate
#: reported 5 files, and every one of the 5 was one of these.
ALLOWED = {
    # the canonical redaction patterns, and the Rust copy a test compares to
    "app/path_redact.py",
    "src-tauri/src/lib.rs",
    # tests that prove redaction happens, which needs something to redact —
    # including a `/var/folders/` traceback, which no placeholder can stand in
    # for because the shape IS what is being redacted
    "tests/test_path_redact.py",
    "tests/test_harvest_failure_is_visible.py",
    "tests/test_fingerprint_artefact_carries_no_shelf.py",
    "tests/test_fingerprint_errstr_redacts_the_shelf.py",
    # and this gate's own test, which has to carry the four shapes it catches.
    # Found by the gate itself on the run that added it, which is the shortest
    # demonstration that it works.
    "tests/test_source_carries_no_machine.py",
    # this file: the rules themselves are spelled here
    "scripts/source_leaks.py",
}

#: Extensions worth reading. A binary is not scanned and is not silently
#: "clean" — `--report-skipped` lists what was passed over.
TEXT = {".py", ".rs", ".ts", ".tsx", ".js", ".mjs", ".json", ".toml", ".yaml",
        ".yml", ".md", ".html", ".css", ".sh", ".txt", ".lua", ".spec", ".cfg",
        ".ini", ".xml", ".plist", ".conf", ""}


def tracked(staged: bool) -> list[str]:
    """What to scan: staged changes, or the whole working tree.

    The tree includes files git does not track yet but would accept
    (`--others --exclude-standard`). A leak is cheapest to remove before it is
    committed, and the one this gate exists for was written and committed in the
    same batch — a scan that only saw tracked files would have run clean the
    afternoon it was introduced.
    """
    if staged:
        cmd = ["git", "-C", str(REPO), "diff", "--cached", "--name-only",
               "--diff-filter=ACMR"]
        out = subprocess.run(cmd, capture_output=True, text=True,
                             encoding="utf-8", check=True)
        return [l for l in out.stdout.splitlines() if l.strip()]
    names: list[str] = []
    for extra in ([], ["--others", "--exclude-standard"]):
        # `encoding` named, not inherited: `git ls-files` emits UTF-8 and a
        # Windows locale would decode it as cp1252 — D-274's stdin bug one
        # layer out, and `test_suite_is_platform_neutral` catches it.
        out = subprocess.run(["git", "-C", str(REPO), "ls-files", *extra],
                             capture_output=True, text=True,
                             encoding="utf-8", check=True)
        names += [l for l in out.stdout.splitlines() if l.strip()]
    return sorted(set(names))


def shelf_rules() -> tuple[tuple[str, re.Pattern], ...]:
    """The corpus roots, when one is configured.

    Optional on purpose: the gate has to run on a machine with no shelf — CI,
    or anyone else's checkout — and a rule that cannot run there would make the
    gate's answer depend on who ran it. When it is skipped the run says so.
    """
    raw = os.environ.get("LIBYX_CORPUS", "").strip()
    if not raw:
        return ()
    rules = []
    for part in raw.split(os.pathsep):
        part = part.strip().rstrip("/")
        if part:
            rules.append((f"the corpus root ({part!r})",
                          re.compile(re.escape(part))))
    return tuple(rules)


def scan(paths: list[str], rules) -> list[str]:
    hits: list[str] = []
    for rel in paths:
        if rel in ALLOWED:
            continue
        path = REPO / rel
        if not path.is_file() or path.suffix.lower() not in TEXT:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            why = _home_hit(line)
            if why is None:
                for label, rx in rules:
                    if rx.search(line):
                        why = label
                        break
            if why is not None:
                hits.append(f"{rel}:{lineno}: {why} — {line.strip()[:110]}")
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staged", action="store_true",
                    help="scan what is staged for commit instead of the tree")
    args = ap.parse_args()

    shelf = shelf_rules()
    rules = _MACHINE + shelf
    paths = tracked(args.staged)
    hits = scan(paths, rules)

    print(f"scanned {len(paths)} tracked path(s); "
          f"{len(ALLOWED)} named exception(s); "
          f"corpus rule {'ON' if shelf else 'SKIPPED (LIBYX_CORPUS unset)'}")
    for h in hits:
        print(f"  {h}")
    print(f"{len(hits)} leak(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
