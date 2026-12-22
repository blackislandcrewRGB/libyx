"""Collect: articles already in the right language, and Markdown in (D-683).

docs/COLLECT_KEEP_ORIGINAL_INVESTIGATION.md. The backend half — the renderer,
the file door, detection, the stored flag — is pinned in test_text_intake.py.
This file pins the frontend decisions a refactor could quietly undo:

  1. Pasted plain text that is Markdown is recognised by the app's OWN rule
     (run under node, not a copy of it) and rendered by the sidecar, the same
     renderer a dropped `.md` uses.
  2. A bind takes the ticked articles when any are ticked, else the pile — and
     when every article in it is kept, the flow stops at the EPUB file. It never
     hands an all-kept book to Translate, which would refuse it
     (AllChaptersSkippedError).
  3. A mixed bind unticks exactly the kept articles' chapters, using the merge's
     `a{NNN}_` naming, and only rows made wholly of kept documents.
  4. Kept articles are in the book but not in the bill.
  5. The detector only SUGGESTS; nothing sets the flag but a click.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_TS = (_ROOT / "src" / "main.ts").read_text(encoding="utf-8")
_HTML = (_ROOT / "index.html").read_text(encoding="utf-8")
_EN = json.loads((_ROOT / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))
_MERGE = (_ROOT / "app" / "epub_merge.py").read_text(encoding="utf-8")


def _fn(name: str) -> str:
    head = re.search(rf"(?:async )?function {name}\(", _TS)
    assert head, f"{name} not found"
    return _TS[head.start():_TS.index("\n}\n", head.start())]


# ── 1. Markdown pastes ───────────────────────────────────────────────────────

_MD_CASES = [
    ("# A Title\n\nBody text.", True),
    ("```\nprint(1)\n```", True),
    ("| a | b |\n|---|---|\n| 1 | 2 |", True),
    ("Intro with **bold** words.\n\n- and a list item", True),
    ("See [the site](https://example.org) and **this**.", True),
    ("Some prose.\n\nMore prose, in a second paragraph.", False),
    ("- one item\n- another item", False),          # a list alone is ordinary text
    ("#hashtag is not a heading\n\nordinary words", False),
    ("Price 5 * 3 = 15 and that is all.", False),
]


@pytest.mark.skipif(not shutil.which("node"), reason="node not on PATH")
def test_markdown_is_recognised_by_the_app_s_own_rule():
    body = (_fn("looksLikeMarkdown")
            .replace("function looksLikeMarkdown(text: string): boolean {",
                     "function looksLikeMarkdown(text) {")
            .replace("new Set<string>()", "new Set()")) + "\n}\n"
    script = (body + "\nconst cases = " + json.dumps([c for c, _ in _MD_CASES]) + ";\n"
              + "console.log(JSON.stringify(cases.map(looksLikeMarkdown)));\n")
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True,
                         encoding="utf-8", timeout=30, check=True)
    got = json.loads(out.stdout.strip())
    wrong = [(c, want, was) for (c, want), was in zip(_MD_CASES, got) if want != was]
    assert not wrong, f"looksLikeMarkdown disagrees on: {wrong}"


def test_both_plain_text_paste_doors_render_markdown_through_the_sidecar():
    wire = _fn("wireCollect")
    intake = wire[wire.index('collectIntakeIn.addEventListener("paste"'):]
    intake = intake[:intake.index("\n  });")]
    dialog = wire[wire.index('pasteBody.addEventListener("paste"'):]
    dialog = dialog[:dialog.index("\n  });")]
    for door in (intake, dialog):
        assert "looksLikeMarkdown(text)" in door and "pasteMarkdownIntoDialog(text)" in door
    # HTML on the clipboard still wins — Markdown detection is for plain text only.
    assert dialog.index('getData("text/html")') < dialog.index("looksLikeMarkdown")
    render = _fn("pasteMarkdownIntoDialog")
    assert 'pileCall("render"' in render
    assert "pasteScrub(" in render, "rendered Markdown must be parked like any HTML paste"
    assert "textAsArticleHtml(text)" in render, "a failed render must not lose the text"


def test_dropped_and_picked_text_files_use_the_text_door():
    add = _fn("addToPile")
    assert 'pileCall("add-text"' in add and "PILE_TEXT_FILE.test(path)" in add
    pick = _fn("pickForPile")
    for ext in ('"epub"', '"md"', '"markdown"', '"txt"'):
        assert ext in pick


# ── 2. What a bind takes, and where an all-kept bind stops ───────────────────

def test_a_bind_takes_the_ticked_articles_or_the_pile():
    bind_set = _fn("pileBindSet")
    assert "pilePicked.has(c.id)" in bind_set and "picked.length ? picked : pile" in bind_set
    bind = _fn("bindPile")
    assert "const set = pileBindSet();" in bind
    assert bind.count('pileCall("bind", ids') == 2, "a bind that ignores the selection"


def test_an_all_kept_bind_stops_at_the_file():
    bind = _fn("bindPile")
    kept_branch = bind[bind.index("if (kept.length === set.length) {"):]
    kept_branch = kept_branch[:kept_branch.index("\n      return;\n    }") + 20]
    assert 'switchTab("translate")' not in kept_branch, \
        "an all-kept book was handed to Translate, which refuses a run with every chapter skipped"
    assert "save_preview_copy" in kept_branch and "showCollectBound(" in kept_branch
    # …and the branch comes BEFORE the translate hand-off, not after it.
    assert bind.index("if (kept.length === set.length)") < bind.index('switchTab("translate")')


def test_the_book_panel_names_the_all_kept_action():
    panel = _fn("renderBookPanel")
    assert 'setI18nText(collectBindBtn, allKept ? "collect.bindKept" : "collect.bind")' in panel


# ── 3. A mixed bind ──────────────────────────────────────────────────────────

def test_kept_chapters_are_unticked_by_the_merge_s_own_naming():
    # The merge's prefix, read from the merge — if it changes, this fails first.
    assert 'prefix = f"a{index:03d}"' in _MERGE
    preset = _fn("presetKeptChapters")
    assert 'padStart(3, "0")' in preset and "`a${" in preset
    assert "entry.ids.every(isKept)" in preset, \
        "a coalesced row with one translated document would lose it"
    assert "setRowSelected(entry, false)" in preset
    bind = _fn("bindPile")
    assert bind.index("await assessmentSettled();") < bind.index("presetKeptChapters(set)"), \
        "acceptEpubPath clears overrides — presetting before the assessment is undone"


# ── 4. The bill ──────────────────────────────────────────────────────────────

def test_kept_articles_are_in_the_book_but_not_in_the_bill():
    panel = _fn("renderBookPanel")
    assert "const translated = set.filter((c) => !c.keep_original);" in panel
    assert "const chars = translated.reduce" in panel
    assert "const words = set.reduce" in panel


# ── 5. Suggest, never set ────────────────────────────────────────────────────

def test_the_detector_only_suggests():
    row = _fn("renderPile")
    suggest = row[row.index("clippingInTargetLanguage(clip)"):]
    suggest = suggest[:suggest.index("meta.appendChild(suggest);")]
    assert 'addEventListener("click"' in suggest, "the suggestion must wait for a click"
    # Nothing outside a click handler calls the setter.
    for match in re.finditer(r"setKeepOriginal\(", _TS):
        line = _TS[_TS.rfind("\n", 0, match.start()):match.start()]
        if line.rstrip().endswith("function"):
            continue                                    # the declaration itself
        before = _TS[match.start() - 160:match.start()]
        assert "=>" in before and 'addEventListener("click"' in before, \
            "setKeepOriginal called outside a user action"


def test_every_new_string_exists_and_the_markup_is_mirrored():
    used = set()
    for fn in ("renderPile", "renderPileSelection", "renderBookPanel", "bindPile",
               "pasteMarkdownIntoDialog", "clippingSource"):
        # `t(` as a call, not the tail of `createElement(`.
        used |= set(re.findall(r'(?<![A-Za-z0-9_$.])t\("([^"]+)"', _fn(fn)))
    used |= {"collect.bindKept", "collect.bind"}
    # A count key lives in en.json as its plural forms.
    missing = sorted(k for k in used if k not in _EN and f"{k}_one" not in _EN)
    assert not missing, f"keys missing from en.json: {missing}"
    for key in ("collect.sel.keep", "collect.sel.translate"):
        m = re.search(rf'data-i18n="{re.escape(key)}">([^<]+)<', _HTML)
        assert m and m.group(1) == _EN[key]
