""""Show in Finder" on a file that is gone must say so (D-703 §4.1).

Every reveal call site ended in a bare `.catch(() => {})`, and db.rs says in two
places what that cost: the Library renders the button "from the mere presence of
`output_path`" — a record of where a run WROTE, not a promise the file is still
there — "and swallows `reveal_in_finder`'s failure in a bare catch". A user who
had moved or deleted the file got a click that did nothing, indistinguishable
from one that worked.

It is also what made Ron's report so hard to read from outside: with one book's
file overwritten by another run, both cards opened the same folder and nothing
said why. The collision is refused at start now; this is the half that stops the
aftermath from being a mystery.

The check lives in Rust (`reveal_target_exists`) rather than in the opener,
because "what happens for a path that is not there" is not the same answer on
each platform — Explorer opens the folder and selects nothing. Its own test is
in `src-tauri/src/lib.rs`; this file covers the frontend half.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_TS = _ROOT / "src" / "main.ts"
_EN = _ROOT / "src" / "i18n" / "locales" / "en.json"


def _ts() -> str:
    return _TS.read_text(encoding="utf-8")


def _fn(name: str) -> str:
    src = _ts()
    start = src.index(f"function {name}(")
    return src[start:src.index("\n}\n", start)] + "\n}\n"


needs_node = pytest.mark.skipif(
    not shutil.which("node"), reason="node not on PATH")


def _run(cases: list[dict]) -> list[list]:
    """Execute the app's own `revealOrExplain` against stubbed surroundings."""
    body = "async " + _fn("revealOrExplain").replace(
        "function revealOrExplain(path: string | null | undefined): Promise<void> {",
        "function revealOrExplain(path) {")
    script = (
        "let calls = [];\n"
        "let failWith = null;\n"
        "async function invoke(cmd, args) {\n"
        "  calls.push(['invoke', cmd, args.path]);\n"
        "  if (failWith) throw new Error(failWith);\n"
        "}\n"
        "function t(key, params) { return JSON.stringify([key, params]); }\n"
        "function log(s) { calls.push(['log', s]); }\n"
        "async function tauriMessage(body, opts) {\n"
        "  calls.push(['message', JSON.parse(body), JSON.parse(opts.title), opts.kind]);\n"
        "}\n"
        + body
        + "const cases = " + json.dumps(cases) + ";\n"
        + "(async () => {\n"
        + "  const out = [];\n"
        + "  for (const c of cases) {\n"
        + "    calls = []; failWith = c.fail ?? null;\n"
        + "    await revealOrExplain(c.path);\n"
        + "    out.push(calls);\n"
        + "  }\n"
        + "  console.log(JSON.stringify(out));\n"
        + "})();\n"
    )
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True,
                         encoding="utf-8", timeout=30, check=True)
    return json.loads(out.stdout.strip())


@needs_node
def test_a_missing_file_is_explained_not_swallowed():
    [calls] = _run([{"path": "D:/shelf/Ax (Swedish).epub",
                     "fail": "reveal:missing: D:/shelf/Ax (Swedish).epub"}])
    kinds = [c[0] for c in calls]
    assert "message" in kinds, f"the failure was swallowed: {calls}"

    msg = next(c for c in calls if c[0] == "message")
    body_key, body_params = msg[1]
    title_key, _ = msg[2]
    assert body_key == "reveal.missing.body"
    assert title_key == "reveal.missing.title"
    assert body_params["path"] == "D:/shelf/Ax (Swedish).epub", \
        "the message must name the file the user asked for"
    assert msg[3] == "warning"


@needs_node
def test_any_other_failure_gets_its_own_message_and_carries_the_cause():
    """A missing file and a broken file manager are different problems.

    Telling a user their file is gone when the opener simply failed would send
    them looking for a file that is sitting right there.
    """
    [calls] = _run([{"path": "D:/shelf/Ax.epub", "fail": "opener exploded"}])
    msg = next(c for c in calls if c[0] == "message")
    body_key, body_params = msg[1]
    assert body_key == "reveal.failed.body"
    assert msg[2][0] == "reveal.failed.title"
    assert "opener exploded" in body_params["error"]


@needs_node
def test_a_reveal_that_works_says_nothing():
    """The quiet path stays quiet — this must not become a click that nags."""
    [calls] = _run([{"path": "D:/shelf/Ax.epub"}])
    assert calls == [["invoke", "reveal_in_finder", "D:/shelf/Ax.epub"]]


@needs_node
@pytest.mark.parametrize("path", [None, ""])
def test_no_path_at_all_is_not_an_error_to_report(path):
    """Callers pass `b.output_path` straight in, which is nullable."""
    [calls] = _run([{"path": path}])
    assert calls == []


# ── the swallow is gone everywhere, not just where it was noticed ───────────

def test_every_reveal_goes_through_the_explaining_helper():
    src = _ts()
    direct = [m.start() for m in re.finditer(r'invoke\("reveal_in_finder"', src)]
    assert len(direct) == 1, (
        "reveal_in_finder is invoked outside revealOrExplain — every call site "
        "has to go through the one that can explain a missing file"
    )
    # …and the one that remains IS the helper's own.
    helper = _fn("revealOrExplain")
    assert 'invoke("reveal_in_finder"' in helper


def test_no_reveal_call_site_swallows_its_failure():
    src = _ts()
    assert '.catch(() => {})' not in _fn("revealOrExplain")
    for line in src.splitlines():
        if "revealOrExplain(" in line:
            assert ".catch(" not in line, f"the swallow came back: {line.strip()}"


def test_the_sentinel_matches_the_one_rust_sends():
    """Two files, one marker. A reworded prose message must not break the branch."""
    rust = (_ROOT / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
    sentinel = re.search(r'REVEAL_MISSING: &str = "([^"]+)"', rust).group(1)
    assert f'raw.includes("{sentinel}")' in _ts()


def test_both_messages_are_translatable_and_name_what_they_are_about():
    en = json.loads(_EN.read_text(encoding="utf-8"))
    assert "{{path}}" in en["reveal.missing.body"]
    assert "{{path}}" in en["reveal.failed.body"]
    assert "{{error}}" in en["reveal.failed.body"]
    for key in ("reveal.missing.title", "reveal.failed.title"):
        assert en[key].strip()
