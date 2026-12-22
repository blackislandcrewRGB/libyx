"""One way in: the universal intake.

`docs/COLLECT_REDESIGN_INVESTIGATION.md`. The Collect view had three entry
points — two corner links and a drop target nothing marked. It now has one
field, and what is in it decides what happens: a link is fetched and cleaned,
anything else is the text of an article and becomes one as it stands. Both go
through `compose`, the door a paste has always used, so nothing below it can
tell the three apart (D-478).

What is asserted here:

1. **The URL test errs toward the fetch, never toward filing an address as an
   article.** A heuristic that quietly turns a pasted link into a one-line
   chapter is unrecoverable-looking; a fetch that refuses says so out loud.
2. **A refusal never becomes a clipping.** `app/article_fetch.py` recognises a
   bot challenge before extraction and 401/403/429/451 get the refusal's own
   sentence — which is what makes it safe to file a fetch straight into the
   pile rather than putting it in front of the reader first, the road D-482
   took when the fetch was the only thing in the field.
3. **A rich paste is not silently flattened.** A one-line `<input>` is handed
   plain text by the browser — pictures and emphasis gone — so a paste that is
   plainly an article opens the dialog that can hold one instead. This is why
   "Paste text…" survives as a named action rather than being replaced by the
   field.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_TS = _ROOT / "src" / "main.ts"
_HTML = _ROOT / "index.html"
_EN = _ROOT / "src" / "i18n" / "locales" / "en.json"


def _ts() -> str:
    return _TS.read_text(encoding="utf-8")


def _fn(name: str) -> str:
    src = _ts()
    start = src.index(f"function {name}(")
    return src[start:src.index("\n}\n", start)]


def _collect_view() -> str:
    html = _HTML.read_text(encoding="utf-8")
    start = html.index('<div id="view-collect"')
    return html[start:html.index("<!-- /#view-collect -->", start)]


# ── Is it an address, or is it the article? ──────────────────────────────────
#
# Run against the app's OWN function rather than a copy of the rule: a second
# copy of a regex in a test is a second rule, and this repo has shipped that
# defect (D-240's mirror, the five-place language list).

_CASES = [
    ("https://kyla.substack.com/p/friction", True),
    ("http://a.io", True),
    ("example.com", True),                    # the plainest bare domain there is
    ("kyla.substack.com", True),
    ("www.bbc.co.uk/news/a-b", True),
    ("sub.domain.example.org/path?q=1#frag", True),
    ("Notes on the death of the open web", False),
    ("The Medicalization of the Economy", False),
    ("hello world", False),
    ("mailto:someone@example.com", False),    # a scheme, but not one to fetch
    ("localhost:3000", False),
    ("a.b", False),                           # a one-letter TLD is not one
    ("e.g.", False),
    ("", False),
    ("   ", False),
]


@pytest.mark.skipif(not __import__("shutil").which("node"), reason="node not on PATH")
def test_the_url_test_is_the_app_s_own():
    # `_fn` stops before the closing brace, and node does not read TypeScript
    # — so the signature is untyped and the brace put back. The BODY is
    # untouched, which is the whole point: the rule under test is the one that
    # ships, not a copy of it in this file.
    body = (_fn("looksLikeUrl")
            .replace("function looksLikeUrl(text: string): boolean {",
                     "function looksLikeUrl(text) {")) + "\n}\n"
    script = (
        body
        + "\nconst cases = " + json.dumps([c for c, _ in _CASES]) + ";\n"
        + "console.log(JSON.stringify(cases.map(looksLikeUrl)));\n"
    )
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8",
                         timeout=30, check=True)
    got = json.loads(out.stdout.strip())
    wrong = [(c, want, was) for (c, want), was in zip(_CASES, got) if want != was]
    assert not wrong, f"the URL test disagrees on: {wrong}"


def test_whitespace_settles_it_before_anything_else():
    """No address has any, and prose has nothing but."""
    fn = _fn("looksLikeUrl")
    assert re.search(r"if \(!s \|\| /\\\\s/\.test\(s\)\) return false;", fn) \
        or "/\\s/.test(s)) return false" in fn


# ── The two branches ─────────────────────────────────────────────────────────

def test_a_link_without_a_scheme_still_gets_fetched():
    fn = _fn("addUrlToPile")
    assert "`https://${raw}`" in fn


def test_a_refusal_never_becomes_a_clipping():
    fn = _fn("addUrlToPile")
    body = fn[fn.index("if (!got?.ok"):]
    stop = body.index("return;")
    assert "collectToast" in body[:stop]
    assert "compose" not in body[:stop], \
        "a refused fetch goes on to build an article out of nothing"


def test_a_reply_that_is_not_one_does_not_throw():
    """The command hands back parsed JSON; a null would take the branch down
    with a TypeError instead of a message."""
    fn = _fn("addUrlToPile")
    assert "!got?.ok" in fn and "got?.error" in fn


def test_both_branches_use_the_one_door():
    """A second ingestion path is the thing D-478 exists to prevent."""
    src = _ts()
    url_fn = _fn("addUrlToPile")
    intake = _fn("intakeAdd")
    assert "composeIntoPile(" in url_fn and "composeIntoPile(" in intake
    compose = _fn("composeIntoPile")
    assert 'pileCall("compose"' in compose
    # …and exactly one place says `compose` to the backend from the intake.
    assert len(re.findall(r'pileCall\("compose"', src)) == 2, \
        "a third compose call site — the intake and the paste dialog are the two"


def test_plain_text_keeps_the_only_structure_it_has():
    fn = _fn("textAsArticleHtml")
    assert "split(/\\n\\s*\\n/)" in fn
    assert "escapeHtml(p)" in fn, "typed text goes into markup unescaped"


def test_the_field_is_cleared_before_the_work_starts():
    """Otherwise a second Enter while the first is in flight fetches twice."""
    fn = _fn("intakeAdd")
    assert "if (pileBusy) return;" in fn
    assert fn.index('collectIntakeIn.value = ""') < fn.index("looksLikeUrl(raw)")


# ── A rich paste is not flattened ────────────────────────────────────────────

def test_an_article_pasted_into_the_field_opens_the_dialog_that_can_hold_one():
    wire = _fn("wireCollect")
    paste = wire[wire.index('collectIntakeIn.addEventListener("paste"'):]
    assert 'getData("text/html")' in paste
    assert "openPasteDialog()" in paste
    assert "pasteScrub(html)" in paste, "markup would arrive unscrubbed"


def test_a_link_pasted_into_the_field_stays_in_the_field():
    fn = _fn("looksLikeArticleText")
    assert "/\\n/.test(text)" in fn and "300" in fn


def test_paste_text_survives_as_a_named_action():
    """The field can only be handed plain text by the browser, so the way in
    for an article WITH its pictures has to remain reachable."""
    view = _collect_view()
    assert 'id="collect-paste-btn"' in view
    assert 'id="collect-add-btn"' in view
    # …and both moved into the intake card rather than staying corner links.
    intake = view[view.index('id="collect-intake"'):view.index('id="collect-list"')]
    assert 'id="collect-paste-btn"' in intake and 'id="collect-add-btn"' in intake


# ── The drop target ──────────────────────────────────────────────────────────

def test_the_whole_view_takes_the_drop_and_the_right_target_says_so():
    """The highlight goes on the target the file TYPE will reach, so the answer
    to "where does this go?" is given before the file is let go of."""
    src = _ts()
    assert '(picture ? collectCover : collectIntake).classList.add("is-dragover")' in src
    # Cleared on both of the two ways a drag ends, or the target stays lit.
    for el in ("collectIntake", "collectCover"):
        assert len(re.findall(el + r'\.classList\.remove\("is-dragover"\)', src)) >= 2


# ── Strings ──────────────────────────────────────────────────────────────────

def test_every_intake_string_is_translatable():
    keys = set(json.loads(_EN.read_text(encoding="utf-8")))
    view = _collect_view()
    used = set(re.findall(r'data-i18n="(?:\[[^\]]+\])?([^"]+)"', view))
    for fn in ("intakeAdd", "addUrlToPile", "composeIntoPile"):
        used |= set(re.findall(r't\("([^"]+)"', _fn(fn)))
    missing = sorted(k for k in used if k not in keys)
    assert not missing, f"the intake asks for keys en.json does not have: {missing}"
