"""The page-progress channel a PDF import reports itself through.

Four layers have to agree for a bar to move — the reading loop, the CLI's
stderr line, the Rust drain, and the dialog — and three of the four are in
different languages. What is pinned here is the JOIN between them: the prefix
both ends spell, the shape of the line, and the fact that a reporting fault
cannot fail an import that is otherwise fine.

The measurement behind it: `read_pages` is 90–97% of a conversion's wall clock
(21.7s of 23.1s on a 968-page novel), which is what makes a page count a bar
for the whole import rather than for one step of it.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from cli.sidecar import CONVERT_PROGRESS_PREFIX, _emit_convert_progress

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from fixtures.build_pdf import book_pages, build_pdf  # noqa: E402

LIB_RS = (ROOT / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
MAIN_TS = (ROOT / "src" / "main.ts").read_text(encoding="utf-8")
INDEX = (ROOT / "index.html").read_text(encoding="utf-8")


# ── 1. The two ends spell the marker the same way ───────────────────────────

def test_rust_looks_for_the_prefix_python_writes():
    """A silent rename on either side is a bar that never moves, with no error
    anywhere: the lines still stream, Rust just stops recognizing them."""
    m = re.search(r'const CONVERT_PROGRESS_PREFIX: &str = "([^"]*)";', LIB_RS)
    assert m, "the Rust side must name the prefix in one place"
    assert m.group(1) == CONVERT_PROGRESS_PREFIX


def test_the_prefix_is_needed_because_the_channel_is_shared():
    """`_run_convert_pdf` points fd 1 at fd 2, so pdfminer's warnings and the
    whole import chain's logging come out of the same pipe. A bare JSON line
    would be indistinguishable from a book that logs one."""
    assert "os.dup2(2, 1)" in (ROOT / "cli" / "sidecar.py").read_text(encoding="utf-8")
    assert "strip_prefix(CONVERT_PROGRESS_PREFIX)" in LIB_RS


# ── 2. What the line says ───────────────────────────────────────────────────

def _lines(capsys) -> list[dict]:
    err = capsys.readouterr().err
    return [json.loads(line[len(CONVERT_PROGRESS_PREFIX):])
            for line in err.splitlines()
            if line.startswith(CONVERT_PROGRESS_PREFIX)]


def test_a_tick_carries_phase_done_and_total(capsys):
    report = _emit_convert_progress()
    report(1, 100)
    (tick,) = _lines(capsys)
    assert tick == {"phase": "reading", "done": 1, "total": 100}


def test_the_first_and_last_page_always_report(capsys):
    """The bar has to start where the reader is looking and finish full. Page 1
    and page N are the two the percent filter would otherwise swallow — page 1
    because 1/968 rounds to the same 0% as page 0, page N because it shares a
    percent with the page before it."""
    report = _emit_convert_progress()
    for page in range(1, 969):
        report(page, 968)
    ticks = _lines(capsys)
    assert ticks[0]["done"] == 1
    assert ticks[-1]["done"] == 968


def test_one_line_per_percent_not_one_per_page(capsys):
    """968 pages is 968 crossings of a pipe, a Tauri channel and a DOM write to
    move a bar by a tenth of a pixel."""
    report = _emit_convert_progress()
    for page in range(1, 969):
        report(page, 968)
    assert len(_lines(capsys)) <= 105


def test_a_book_of_one_page_still_reports(capsys):
    report = _emit_convert_progress()
    report(1, 1)
    assert _lines(capsys) == [{"phase": "reading", "done": 1, "total": 1}]


def test_no_total_does_not_divide_by_zero(capsys):
    report = _emit_convert_progress()
    report(0, 0)
    assert _lines(capsys)[0]["total"] == 0


# ── 3. Watching an import must not be able to break it ──────────────────────

def test_a_raising_callback_does_not_fail_the_conversion(tmp_path):
    """The callback crosses into the caller's process. A book that reads
    perfectly well has no business failing because the thing WATCHING it did."""
    from app import pdf_extract

    calls: list[tuple[int, int]] = []

    def explode(done: int, total: int) -> None:
        calls.append((done, total))
        raise RuntimeError("the watcher fell over")

    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(build_pdf(book_pages(4, paragraphs_per_page=3)))
    book = pdf_extract.extract_book(pdf, on_progress=explode)
    assert calls, "the callback must actually have been reached"
    assert book.blocks, "and the book must have come out anyway"


def test_the_callback_counts_pages_read_against_pages_there_are(tmp_path):
    """The denominator is the count `extract_book` already takes to decide the
    furniture, so reporting it costs nothing."""
    from app import pdf_extract

    seen: list[tuple[int, int]] = []
    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(build_pdf(book_pages(6, paragraphs_per_page=2)))
    pdf_extract.extract_book(pdf, on_progress=lambda d, t: seen.append((d, t)))
    assert seen == [(1, 6), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6)]


def test_reading_the_same_book_twice_gives_the_same_blocks(tmp_path):
    """The window must not be a switch: watching an import cannot change what
    comes out of it."""
    from app import pdf_extract

    pdf = tmp_path / "book.pdf"
    pdf.write_bytes(build_pdf(book_pages(5, paragraphs_per_page=3)))
    quiet = pdf_extract.extract_book(pdf)
    watched = pdf_extract.extract_book(pdf, on_progress=lambda d, t: None)
    assert [b.text for b in quiet.blocks] == [b.text for b in watched.blocks]


def test_reading_without_a_callback_is_the_old_path():
    """`on_page=None` must not change a single byte of what is read — the
    parameter is a window, never a switch."""
    import inspect

    from app import pdf_extract

    src = inspect.getsource(pdf_extract.read_pages)
    assert "if on_page is not None:" in src, (
        "the callback must be guarded, not called unconditionally")
    sig = inspect.signature(pdf_extract.read_pages)
    assert sig.parameters["on_page"].default is None


# ── 4. The dialog stays up for the whole import ─────────────────────────────

def test_the_mode_dialog_becomes_the_progress_view():
    """The complaint this answers: the dialog closed on the choice and the app
    went back to Translate with nothing to say it was working."""
    for element in ("pdf-mode-working", "pdf-working-phase",
                    "pdf-working-bar", "pdf-working-count",
                    "pdf-mode-question", "pdf-mode-footer"):
        assert f'id="{element}"' in INDEX, f"{element} missing from index.html"


def test_choosing_a_mode_does_not_close_the_dialog():
    body = MAIN_TS[MAIN_TS.find("function askPdfMode"):]
    body = body[:body.find("\n}\n")]
    assert 'finish(answerOf("book"), false)' in body, (
        "the choice must hand the dialog to the progress view, not close it")
    assert "const onCancel   = () => finish(null);" in body, (
        "…but a cancel still closes it")


def test_every_exit_from_an_import_puts_the_dialog_back():
    """A modal left open on a failed import is a locked app."""
    body = MAIN_TS[MAIN_TS.find("async function acceptDroppedPath"):]
    body = body[:body.find("\nasync function acceptEpubPath")]
    assert body.count("pdfWorkingEnd()") >= 3, (
        "the refusal, the hand-off to Detect chapters and the catch all need it")
    assert "} catch (e) {\n    // Unconditional" in body


def test_esc_cannot_dismiss_a_running_import():
    """There is no way to stop the conversion — the sidecar is a one-shot with
    no interrupt — so an Esc that dismissed the dialog would leave the work
    running invisibly and pop Detect chapters out of a clear sky."""
    assert 'dialog.addEventListener("cancel", pdfSwallowEsc)' in MAIN_TS
    assert "const pdfSwallowEsc = (e: Event) => e.preventDefault();" in MAIN_TS


def test_the_last_page_is_not_called_the_end():
    """Reading is 90–97% of the conversion, not all of it: measuring typography,
    mending broken words and writing the EPUB all come after the last page."""
    assert 'done >= total && total > 0\n    ? t("pdf.working.assembling")' in MAIN_TS


def test_a_step_with_no_denominator_sweeps_rather_than_sitting_at_zero():
    """`appearance: none` costs WebKit its own indeterminate animation, so an
    unmeasured step would sit as a dead grey track — which reads as stalled."""
    css = (ROOT / "src" / "styles.css").read_text(encoding="utf-8")
    assert ".update-progress-bar:indeterminate" in css
    assert "animation: pdf-sweep" in css
    assert 'bar.removeAttribute("value")' in MAIN_TS
