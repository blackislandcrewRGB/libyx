"""The D-610 gate's third half: whose prose is in the fixtures?

`toc_fingerprint.leaks` reads artefacts. `source_leaks` reads paths in source.
Neither can see the category D-640 measured and left uncovered: **third-party
prose reproduced in a tracked file**. A paragraph of a real magazine article
sat in a doc and a PDF fixture the whole time both gates ran clean.

**This is not a classifier, and it deliberately does not try to be one.** Four
attempts were measured before this design was chosen, and each either exploded
or missed the thing it was written for [measured 2026-09-08]:

| rule | candidates |
|---|---:|
| any prose span ≥ 25 words in tracked source | 10 539 in 799 files |
| …excluding docstrings, i18n catalogues and UI copy | 306 in 208 files |
| word-runs with no code punctuation, in fixtures and quoted doc blocks | 1 045 in 154 files |
| 8-word runs shared between a `tests/` file and a `docs/` file | 716 file pairs |

The reason is not that the rules were bad. It is that **a thirteen-word English
sentence written by a journalist and a thirteen-word English sentence written
as a test assertion are the same object to any rule that can be written here**,
and the known offence is thirteen words long.

So the gate is an **inventory with declared provenance**. It finds every
tracked file under `tests/` carrying a prose run of at least
`MIN_WORDS` words — a threshold chosen so the set is small enough for a person
to actually review, currently nine files — and requires each to be declared in
`PROVENANCE` below with one of:

  * `generated`      — produced by a script in this repository;
  * `public-domain`  — out of copyright, and the source named;
  * `own`            — written for this repository;
  * `third-party`    — someone else's. **This value fails the gate.**

A file that carries substantial prose and is not declared also fails. That is
the whole mechanism: it cannot tell whose words they are, so it makes somebody
say.

## What it does not cover, stated so it is not mistaken for coverage

* **Short quotations.** The magazine sentence D-640 found is 13 words; the
  threshold is 40. Nothing mechanical closes that gap — see the table above.
* **`docs/`.** Every investigation in this repository quotes tool output, user
  messages and its own argument in fenced blocks; the candidate set there does
  not converge. Docs are covered by review, not by this rule.
* **Prose outside `tests/`**, including prompt strings in `app/`. Those were
  swept once by hand (the literary-excerpt replacement) and are not re-swept
  here.

Usage:

    .venv/bin/python scripts/prose_provenance.py

Exit status 1 when a file is undeclared or declared `third-party`.
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: Long enough that the set is reviewable. Measured: 55 files at 25 words, 9 at
#: 40. The gap between those two numbers is the cost of a rule a person can
#: actually keep, and it is stated in the module docstring rather than hidden.
MIN_WORDS = 40

_WORD = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’]*")
#: A run of ordinary words and ordinary punctuation with NO code punctuation —
#: no brackets, braces, angle brackets, equals, slashes, backticks. That is
#: what separates a sentence from an expression.
_RUN = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’,;:.!?—–\- ]{40,}")

#: Every file the scan finds, and whose words they are. Adding a file here is a
#: claim; the value is the claim.
PROVENANCE: dict[str, tuple[str, str]] = {
    "tests/fixtures/build_polish_drift.py": (
        "generated", "a Swedish word bank this script recombines; the real "
                     "batch output it replaced was copyrighted (D-598)"),
    "tests/test_polish_drift_realign.py": (
        "generated", "the same word bank, via build_polish_drift.py"),
    "tests/test_preflight_unreachable_prose.py": (
        "public-domain", "Lorem ipsum — Cicero, De finibus, 45 BC"),
    "tests/fixtures/smoke_epub.py": (
        "own", "'The Garden at the End of the Lane', written for this fixture"),
    "tests/test_roundtrip_wrong_language_retry.py": (
        "own", "the same fixture text as smoke_epub.py"),
    "tests/test_language_check.py": (
        "own", "pastiche written for the guard's tests, not a quotation"),
    "tests/test_wrong_language_surfacing.py": (
        "own", "the same pastiche as test_language_check.py"),
    "tests/test_langcheck_one_book_cannot_disarm_the_guard.py": (
        "own", "pastiche written for this test"),
    "tests/test_text_intake.py": (
        "own", "a Swedish and an English paragraph written for the detection "
               "and Markdown tests (D-683), not a quotation"),
    "tests/test_pdf_magazine.py": (
        "public-domain", "Thoreau, Walden (1854) — replaced the real "
                         "magazine's prose in D-643"),
    # This gate's own test, found by the gate on the commit that added it —
    # the shortest demonstration that it works, and the same self-reference
    # `source_leaks.ALLOWED` had to absorb.
    "tests/test_prose_provenance.py": (
        "public-domain", "Thoreau, Walden (1854), as the fixture the run "
                         "detector is exercised on"),
}

VALID = {"generated", "public-domain", "own", "third-party"}


def _longest_run(text: str) -> int:
    best = 0
    for m in _RUN.finditer(text):
        best = max(best, len(_WORD.findall(m.group(0))))
    return best


def _python_literals(text: str) -> int:
    """The longest prose run in a NON-docstring string literal.

    Docstrings are the project's own prose by construction — they are what a
    Libyx module is mostly made of — so including them would put every file in
    `app/` and `tests/` in the inventory and make it meaningless.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return 0
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if (isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                docs.add(id(first.value))
    best = 0
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in docs):
            best = max(best, _longest_run(node.value))
    return best


def scan() -> dict[str, int]:
    """Every file under `tests/` carrying a long prose run.

    Untracked-but-not-ignored files are included. They were not, at first, and
    the gate then found its own test file on the commit that added it rather
    than on the run before it — the failure arrived one step too late, which is
    the whole thing this gate exists to avoid. `source_leaks.tracked()` had
    already learned it.
    """
    names: list[str] = []
    for extra in ([], ["--others", "--exclude-standard"]):
        names += subprocess.run(
            ["git", "-C", str(REPO), "ls-files", *extra, "tests"],
            capture_output=True, text=True, encoding="utf-8",
            check=True).stdout.splitlines()
    names = sorted(set(names))
    found: dict[str, int] = {}
    for rel in names:
        if not rel.strip():
            continue
        path = REPO / rel
        if not path.is_file() or path.suffix not in {
                ".py", ".json", ".xhtml", ".txt", ".md", ".html", ".opf", ".ncx"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        words = (_python_literals(text) if path.suffix == ".py"
                 else _longest_run(text))
        if words >= MIN_WORDS:
            found[rel] = words
    return found


def check() -> list[str]:
    problems = []
    found = scan()
    for rel, words in sorted(found.items()):
        claim = PROVENANCE.get(rel)
        if claim is None:
            problems.append(
                f"{rel}: {words} words of prose and no provenance declared — "
                f"add it to PROVENANCE in scripts/prose_provenance.py")
        elif claim[0] == "third-party":
            problems.append(f"{rel}: declared third-party — {claim[1]}")
        elif claim[0] not in VALID:
            problems.append(f"{rel}: unknown provenance {claim[0]!r}")
    for rel in sorted(set(PROVENANCE) - set(found)):
        problems.append(
            f"{rel}: declared in PROVENANCE but the scan no longer finds prose "
            f"in it — remove the entry, or the inventory is claiming nothing")
    return problems


def main() -> int:
    found = scan()
    problems = check()
    print(f"{len(found)} file(s) under tests/ carry a prose run of "
          f"{MIN_WORDS}+ words; {len(PROVENANCE)} declared")
    for p in problems:
        print(f"  {p}")
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
