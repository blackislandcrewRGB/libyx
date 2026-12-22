"""The structure pass over a whole book, as Proof & Fix runs it.

`test_structure_pass.py` pins what the pass does to one document. This pins
what changes once it runs over a book, from a button:

  * the reader chooses the chapters, and an unchosen chapter is not SENT — the
    choice is the main lever on the price, so it must be real, not cosmetic;
  * the navigation document and Libyx's own colophon are never read, whatever
    was ticked (a run over a finished book demoted the colophon's headings);
  * the book's words are the same words afterwards, counted over the book;
  * a key that is rejected stops the run after a few windows, not fifty;
  * the result is written with BOTH ways back kept — the import backup and a
    snapshot the pass's own Undo restores — and "Put the book back" retires
    the snapshot;
  * reasoning is held at none/low: DeepSeek's job-level default (`high`) is
    bound to `off`, because this is not a job;
  * the Rust command is gated like `edit_source` and is the one command on
    this view that injects keys.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import pytest

from app import structure_pass as SP

REPO = Path(__file__).resolve().parents[1]
RUST = (REPO / "src-tauri/src/lib.rs").read_text(encoding="utf-8")
MAIN = (REPO / "src/main.ts").read_text(encoding="utf-8")

_OPF = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:identifier id="id">x</dc:identifier>
<dc:title>T</dc:title><dc:language>en</dc:language></metadata>
<manifest>
<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
<item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
<item id="ch2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
<item id="epyx_colophon" href="epyx_colophon.xhtml" media-type="application/xhtml+xml"/>
</manifest>
<spine><itemref idref="nav"/><itemref idref="ch1"/><itemref idref="ch2"/><itemref idref="epyx_colophon"/></spine>
</package>"""


def _doc(body: str) -> str:
    return ('<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title></head>'
            f"<body>{body}</body></html>")


# Invented text in the shape of the fault: a heading the import set as prose,
# a sentence a page break cut in two, and a false heading that is a verse line.
CH1 = _doc("<h2>One</h2><p>The weather was cold and</p><p>wet all week.</p>"
           "<h2>A line of verse</h2><p>Plain prose.</p>")
CH2 = _doc("<p>Second chapter opens</p><p>here and goes on.</p>")
NAV = _doc('<nav><ol><li><a href="ch1.xhtml">One</a></li></ol></nav>')
COLOPHON = _doc("<h1>About this translation</h1><h2>Details</h2>")


def _epub() -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr("META-INF/container.xml",
                   '<?xml version="1.0"?><container version="1.0" '
                   'xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                   '<rootfiles><rootfile full-path="EPUB/content.opf" '
                   'media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("EPUB/content.opf", _OPF)
        z.writestr("EPUB/nav.xhtml", NAV)
        z.writestr("EPUB/ch1.xhtml", CH1)
        z.writestr("EPUB/ch2.xhtml", CH2)
        z.writestr("EPUB/epyx_colophon.xhtml", COLOPHON)
    return out.getvalue()


def _read(epub: bytes, name: str) -> str:
    with zipfile.ZipFile(io.BytesIO(epub)) as z:
        return z.read(name).decode("utf-8")


def _words(epub: bytes) -> Counter:
    from lxml import etree

    words: Counter = Counter()
    with zipfile.ZipFile(io.BytesIO(epub)) as z:
        for name in z.namelist():
            if name.endswith(".xhtml"):
                root = etree.fromstring(z.read(name))
                words.update(" ".join(root.itertext()).split())
    return words


class _Model:
    """Answers every window by rule, and records what it was shown."""

    def __init__(self):
        self.seen: list[str] = []

    async def __call__(self, **kw):
        user = kw["user_content"]
        self.seen.append(user)
        rows = []
        for m in re.finditer(r"^\[(\d+)\](   \[context only\])? (.*)$", user, re.M):
            if m.group(2):
                continue
            i, text = int(m.group(1)), m.group(3)
            role = "heading" if text in ("One",) else "verse" if text.startswith("A line") else "para"
            joins = text[:1].islower() and i > 0
            rows.append({"id": i, "role": role, "joins_prev": joins, "join": "space"})
        return {"labels": rows}


@pytest.fixture
def model(monkeypatch):
    fake = _Model()
    monkeypatch.setattr("app.glossary._call_json_schema", fake, raising=False)
    return fake


# ── which documents are read ─────────────────────────────────────────────────

def test_nav_and_colophon_are_never_read():
    ids = [i for i, _n in SP.spine_documents(_epub())]
    assert ids == ["ch1", "ch2"]


def test_an_unchosen_chapter_is_not_sent(model):
    res = asyncio.run(SP.restructure_epub(_epub(), model="m", chapter_ids={"ch2"}))
    shown = "\n".join(model.seen)
    assert "Second chapter opens" in shown
    assert "weather" not in shown, "a chapter the reader unticked was sent"
    # Its text and markup are untouched; the book-wide stylesheet link is the
    # one addition every document gets (app/pdf_style.py).
    link = '<link href="libyx.css" rel="stylesheet" type="text/css"/>'
    assert _read(res.epub_bytes, "EPUB/ch1.xhtml").replace(link, "") == CH1
    assert res.documents == 1


def test_the_progress_total_matches_the_requests_made(model):
    ticks: list[tuple[int, int]] = []
    asyncio.run(SP.restructure_epub(_epub(), model="m",
                                    on_progress=lambda d, t: ticks.append((d, t))))
    assert len(model.seen) == SP.window_count(_epub())
    assert ticks[-1] == (len(model.seen), len(model.seen))


# ── what it does to the book ─────────────────────────────────────────────────

def test_the_book_keeps_every_word(model):
    before = _epub()
    res = asyncio.run(SP.restructure_epub(before, model="m"))
    assert res.changed == 2
    assert _words(res.epub_bytes) == _words(before)


def test_the_labels_are_applied(model):
    res = asyncio.run(SP.restructure_epub(_epub(), model="m"))
    ch1 = _read(res.epub_bytes, "EPUB/ch1.xhtml")
    assert "The weather was cold and wet all week." in ch1
    assert '<p class="libyx-verse">A line of verse</p>' in ch1
    assert res.tally["joined"] == 2 and res.tally["demoted"] == 1


def test_the_colophon_and_nav_come_out_untouched(model):
    res = asyncio.run(SP.restructure_epub(_epub(), model="m"))
    assert _read(res.epub_bytes, "EPUB/epyx_colophon.xhtml") == COLOPHON
    assert _read(res.epub_bytes, "EPUB/nav.xhtml") == NAV


def test_the_prolog_survives(model):
    """A document that loses its doctype is one a strict reader may render in
    quirks mode — the pass writes into the book, not into Libyx's own files."""
    res = asyncio.run(SP.restructure_epub(_epub(), model="m"))
    assert _read(res.epub_bytes, "EPUB/ch1.xhtml").startswith(
        '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>')


def test_mimetype_stays_first_and_stored(model):
    res = asyncio.run(SP.restructure_epub(_epub(), model="m"))
    with zipfile.ZipFile(io.BytesIO(res.epub_bytes)) as z:
        first = z.infolist()[0]
    assert first.filename == "mimetype" and first.compress_type == zipfile.ZIP_STORED


# ── failing ──────────────────────────────────────────────────────────────────

def test_a_rejected_key_stops_the_run_early(monkeypatch):
    calls = []

    async def refuse(**kw):
        calls.append(1)
        raise RuntimeError("AuthenticationError: invalid x-api-key")

    monkeypatch.setattr("app.glossary._call_json_schema", refuse, raising=False)
    monkeypatch.setattr(SP, "WINDOW", 1)
    monkeypatch.setattr(SP, "CONCURRENCY", 1)
    res = asyncio.run(SP.restructure_epub(_epub(), model="m"))
    assert res.stopped and res.judged == 0
    assert len(calls) == SP.GIVE_UP_AFTER
    assert "invalid x-api-key" in res.error
    assert res.epub_bytes == _epub()


# ── the sidecar command ──────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def sidecar():
    spec = importlib.util.spec_from_file_location("sc_structure", REPO / "cli/sidecar.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def folder(tmp_path, sidecar, monkeypatch):
    (tmp_path / "source.epub").write_bytes(_epub())
    monkeypatch.setattr(sidecar, "_compare_impl",
                        lambda epub_id, root=None: {"ok": True, "chapters": []})
    return tmp_path


def test_the_command_writes_the_book_and_keeps_both_ways_back(sidecar, folder, model):
    from app.source_edit import BACKUP_NAME, STRUCTURE_SNAPSHOT_NAME

    res = sidecar._structure_pass_impl("", str(folder), "m", None)
    assert res["ok"] is True, res
    assert res["structure"]["changed"] == 2
    assert (folder / BACKUP_NAME).read_bytes() == _epub()
    assert (folder / STRUCTURE_SNAPSHOT_NAME).read_bytes() == _epub()
    assert (folder / "source.epub").read_bytes() != _epub()


def test_undo_puts_back_the_book_from_before_the_pass(sidecar, folder, model):
    from app.source_edit import STRUCTURE_SNAPSHOT_NAME

    sidecar._structure_pass_impl("", str(folder), "m", None)
    res = sidecar._edit_source_impl("", str(folder), [{"op": "undo_structure"}])
    assert res["ok"] is True
    assert (folder / "source.epub").read_bytes() == _epub()
    assert not (folder / STRUCTURE_SNAPSHOT_NAME).exists(), "a second Undo would repeat it"
    again = sidecar._edit_source_impl("", str(folder), [{"op": "undo_structure"}])
    assert again["ok"] is False


def test_putting_the_book_back_retires_the_snapshot(sidecar, folder, model):
    from app.source_edit import STRUCTURE_SNAPSHOT_NAME

    sidecar._structure_pass_impl("", str(folder), "m", None)
    sidecar._edit_source_impl("", str(folder), [{"op": "revert_all"}])
    assert not (folder / STRUCTURE_SNAPSHOT_NAME).exists()


def test_nothing_judged_is_an_error_and_writes_nothing(sidecar, folder, monkeypatch):
    async def refuse(**kw):
        raise RuntimeError("quota exhausted")

    monkeypatch.setattr("app.glossary._call_json_schema", refuse, raising=False)
    res = sidecar._structure_pass_impl("", str(folder), "m", None)
    assert res["ok"] is False and "quota exhausted" in res["error"]
    assert (folder / "source.epub").read_bytes() == _epub()


def test_an_empty_choice_is_refused(sidecar, folder):
    assert sidecar._structure_pass_impl("", str(folder), "m", [])["ok"] is False
    assert sidecar._structure_pass_impl("", str(folder), "", None)["ok"] is False


def test_a_translated_book_is_refused(sidecar, folder, model):
    (folder / "chapters").mkdir()
    (folder / "chapters" / "a.xhtml").write_text("x")
    from app.storage import BookPaths

    assert BookPaths(epub_id="", root=folder).chapters == folder / "chapters"
    res = sidecar._structure_pass_impl("", str(folder), "m", None)
    assert res["ok"] is False
    assert model.seen == [], "a refused book must not be sent anywhere"


def test_deepseek_runs_without_thinking(sidecar, folder, monkeypatch):
    """No job binds DeepSeek's level here, and its default is `high` — which
    on an extraction-shaped call has been measured to return no JSON at all."""
    from app.translator import deepseek_effort

    levels = []

    async def spy(**kw):
        levels.append(deepseek_effort())
        return {"labels": []}

    monkeypatch.setattr("app.glossary._call_json_schema", spy, raising=False)
    sidecar._structure_pass_impl("", str(folder), "deepseek/deepseek-v4-flash", None)
    assert levels and set(levels) == {"off"}


def test_the_subcommand_is_registered(sidecar):
    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    assert '"structure-pass"' in src
    assert "_run_structure_pass(args.epub_id, args.root, args.request_json_path)" in src


# ── the Rust command and the UI ──────────────────────────────────────────────

def _rust_fn(name: str) -> str:
    body = RUST[RUST.index(f"async fn {name}("):]
    return body[: body.index("\n}\n")]


def test_the_rust_command_is_gated_keyed_and_registered():
    body = _rust_fn("structure_pass")
    assert "is_editable_root(std::path::Path::new(&root))" in body
    assert "is_epub_id(&epub_id)" in body
    assert "inject_keychain_keys" in body, "the pass cannot reach a provider without keys"
    assert "parse_progress_ticks" in body
    assert "            structure_pass,\n" in RUST


def test_the_rest_of_the_view_stays_keyless():
    """Only this command may spend. Its neighbours are the free half of the view."""
    for name in ("edit_source", "export_source", "get_source_preview", "proof_dismiss_flags"):
        assert "inject_keychain_keys" not in _rust_fn(name), name


def test_the_dialog_sends_the_choice():
    body = MAIN[MAIN.index("async function tidyRun("):]
    body = body[: body.index("\n}\n")]
    assert 'invoke<' in body and '"structure_pass"' in body
    for arg in ("model,", "chapterIds,", "channel: progress"):
        assert arg in body
    assert '{ op: "undo_structure" }' in body, "the pass must be one step on the undo stack"


def test_the_model_list_is_the_apps_own():
    """Cloned from #model-select: two lists of the same models drift."""
    body = MAIN[MAIN.index("function tidyFillModels("):]
    body = body[: body.index("\n}\n")]
    assert 'getElementById("model-select")' in body
    assert "keyStatuses[modelToProvider(" in body


def test_the_card_is_on_the_structure_panel():
    body = MAIN[MAIN.index("function proofRenderPanel("):]
    body = body[: body.index("\n}\n")]
    assert "proofTidyCard()" in body


def test_request_file_shape_matches_the_rust_side():
    """Rust writes {"model", "chapter_ids"}; Python reads exactly those."""
    assert 'json!({ "model": model, "chapter_ids": chapter_ids })' in _rust_fn("structure_pass")
    src = (REPO / "cli/sidecar.py").read_text(encoding="utf-8")
    fn = src[src.index("def _run_structure_pass("):]
    fn = fn[: fn.index("\ndef ", 1)]
    assert 'raw.get("model")' in fn and 'raw.get("chapter_ids")' in fn
    json.dumps({"model": "m", "chapter_ids": None})
