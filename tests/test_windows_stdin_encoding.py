"""The sidecar's command channel must be UTF-8 regardless of the OS locale.

Rust writes commands to stdin as UTF-8 (serde_json emits raw non-ASCII;
`child.write(json.as_bytes())` sends it unescaped). Python used to read them
through `sys.stdin`'s text layer, which CPython gives the platform's *locale*
encoding — the ANSI code page on Windows. On a Brazilian install that is cp1252,
so `Área de Trabalho` (the localized Desktop) arrived as `Ã` + U+DC81, and the
error handler CPython picks on Windows — `surrogateescape`, unconditionally —
made it silent instead of raising at the read.

The forced-cp1252 subprocess below is the load-bearing test: it fails on the
pre-fix code and passes after it. Everything else here guards the two layers
that hid the failure downstream (ebooklib swallowing write errors, and every
OSError being labelled "disk full") and the recovery for books that already
carry a corrupted path on disk.

Full chain and measurement: docs/WINDOWS_STDIN_ENCODING_INVESTIGATION.md
"""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from app.epub_backend import new_book, new_document, new_ncx, new_nav, TocLink

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Reads one command through the real _read_line and reports what it got. Reports
# in pure ASCII via stdout.buffer so no second encoding hop can distort the
# evidence — the first version of this experiment mangled its own output that
# way and briefly indicted the wrong character.
_DRIVER = """
import asyncio, json, sys
from cli.sidecar import _read_line
loop = asyncio.new_event_loop()
line = loop.run_until_complete(_read_line(loop))
sys.stdout.buffer.write(json.dumps({"line": line}, ensure_ascii=True).encode("ascii"))
"""

# Both halves of the reported path: an OS-supplied folder name and an
# app-generated filename whose language label comes from the localized UI
# (src/main.ts builds `<name> (<targetLabel>).epub`). They corrupt identically
# because they cross the channel as one string.
_ACCENTED_PATH = (
    "C:\\Users\\user\\OneDrive\\Área de Trabalho\\"
    "A Sample Book (Português (Brasil)).epub"
)


def _read_one_command(payload_bytes: bytes, tmp_path: Path, io_encoding: str) -> dict:
    """Feed raw bytes to a subprocess running the real _read_line."""
    env = {
        **os.environ,
        "PYTHONIOENCODING": io_encoding,
        "PYTHONPATH": str(_REPO_ROOT),
        # Stale bytecode has produced green tests here before; never cache.
        "PYTHONDONTWRITEBYTECODE": "1",
        "LIBYX_WORK_DIR": str(tmp_path / "work"),
        "LIBYX_STATE_DB": str(tmp_path / "work" / "state.db"),
    }
    proc = subprocess.run(
        [sys.executable, "-c", _DRIVER],
        input=payload_bytes, capture_output=True, env=env, cwd=str(_REPO_ROOT),
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"driver exited {proc.returncode}\n"
        f"stderr:\n{proc.stderr.decode('utf-8', 'replace')}"
    )
    return json.loads(proc.stdout.decode("ascii"))


# ── the bug ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "io_encoding",
    [
        # What Windows gives a piped stdin on a Western install. The error
        # handler is the reason the corruption was silent rather than loud.
        "cp1252:surrogateescape",
        # Japanese Windows — a different code page, same class of failure.
        "cp932:surrogateescape",
        # POSIX default, for the case that already worked.
        "utf-8",
    ],
)
def test_command_survives_a_non_utf8_locale(tmp_path: Path, io_encoding: str) -> None:
    """Every non-ASCII field must arrive exactly as Rust sent it."""
    command = {
        "cmd": "start_batch",
        "job_id": "enc-test",
        "output_path": _ACCENTED_PATH,
        "epub_path": "C:\\Users\\user\\Área de Trabalho\\A Sample Book.epub",
        # Free user text, and the field with the quietest failure mode: a
        # corrupted instruction reaches the model and costs a paid run.
        "translate_custom_instructions": "Använd ålderdomlig svenska. Ça va sans dire. 日本語も。",
    }
    wire = (json.dumps(command, ensure_ascii=False) + "\n").encode("utf-8")

    got = json.loads(_read_one_command(wire, tmp_path, io_encoding)["line"])

    assert got == command, (
        f"command corrupted under PYTHONIOENCODING={io_encoding}\n"
        f"  sent: {command}\n  got : {got}"
    )
    for field, value in got.items():
        assert not any(0xD800 <= ord(ch) <= 0xDFFF for ch in str(value)), (
            f"{field} carries a lone surrogate: {value!r}"
        )


def test_the_exact_reported_path_round_trips(tmp_path: Path) -> None:
    """Regression pinned to the reported failure, not a synthetic equivalent.

    `Á` is one of only five bytes undefined in cp1252 (0x81 0x8D 0x8F 0x90
    0x9D), which is why this particular path crashed while ordinary mojibake
    passes through silently — and it is the first letter of the PT-BR Desktop.
    """
    wire = (json.dumps({"cmd": "start_batch", "output_path": _ACCENTED_PATH},
                       ensure_ascii=False) + "\n").encode("utf-8")

    got = json.loads(_read_one_command(wire, tmp_path, "cp1252:surrogateescape")["line"])

    assert got["output_path"] == _ACCENTED_PATH
    assert "Área de Trabalho" in got["output_path"]
    assert "Português (Brasil)" in got["output_path"]


def test_undecodable_bytes_skip_the_line_instead_of_killing_the_process(
    tmp_path: Path,
) -> None:
    """A malformed command must not take the sidecar and every job with it.

    Same contract as the JSON-decode failure it feeds into: log and keep
    serving. "" is the skip signal; None means EOF.
    """
    result = _read_one_command(b"\xff\xfe not utf-8 at all\n", tmp_path, "utf-8")
    assert result["line"] == "", result


def test_eof_still_reports_shutdown(tmp_path: Path) -> None:
    """EOF must stay distinguishable from a skipped line."""
    assert _read_one_command(b"", tmp_path, "utf-8")["line"] is None


# ── the layers that hid it ──────────────────────────────────────────────────


def _minimal_book():

    book = new_book()
    book.set_identifier("enc-test")
    book.set_title("Test")
    book.set_language("sv")
    item = new_document(uid="ch1", file_name="ch1.xhtml", title="Ch", lang="sv")
    item.set_content(b"<html><body><p>Hej</p></body></html>")
    book.add_item(item)
    book.spine = [item]
    book.toc = [TocLink("ch1.xhtml", "Ch", uid="ch1")]
    book.add_item(new_ncx())
    book.add_item(new_nav())
    return book


def test_epub_safe_write_reports_the_step_that_actually_failed(tmp_path: Path) -> None:
    """ebooklib's write_epub ends in `except IOError: pass`.

    So a failed write returns normally and the *next* statement is the first to
    notice — which is how a missing output folder surfaced as a zipfile error
    inside the nav-path-separator fixer. The error must name the write.
    """
    from app.epub import epub_safe_write

    missing_dir = tmp_path / "does-not-exist"
    with pytest.raises(OSError) as caught:
        epub_safe_write(_minimal_book(), missing_dir / "out.epub")

    assert caught.value.errno == errno.ENOENT
    assert "EPUB write produced no file" in str(caught.value)
    assert "does-not-exist" in str(caught.value)


@pytest.mark.parametrize(
    "code,expected",
    [
        (errno.ENOSPC, "Disk full"),
        (errno.ENOENT, "output folder no longer exists"),
        (errno.EACCES, "No permission"),
        (errno.EPERM, "No permission"),
        (errno.EROFS, "read-only"),
        (None, "Write error"),
    ],
)
def test_write_failures_are_named_not_guessed(code, expected: str) -> None:
    """Every OSError used to be labelled "Disk full or write error".

    Three of the four common causes are not disk-full, and the guess cost a
    reporter the first half of their bug report.
    """
    from app.jobs import _write_error_message

    exc = OSError(code, "boom") if code is not None else OSError("boom")
    message = _write_error_message(exc)

    assert expected.lower() in message.lower(), message
    if code != errno.ENOSPC:
        assert "disk full" not in message.lower(), (
            f"errno {code} must not be reported as a full disk: {message}"
        )


@pytest.mark.parametrize("wrapper", ["_finalize_batch_job_safe",
                                     "_finalize_polish_batch_job_safe"])
def test_both_finalize_wrappers_route_through_the_named_message(
    make_runner, wrapper: str,
) -> None:
    """The helper is only worth having if both wrappers actually call it.

    Testing the helper alone would stay green if a wrapper went back to the
    hardcoded "Disk full or write error" — which is the state this replaced,
    in both wrappers.
    """
    import asyncio
    from unittest.mock import patch

    from app import jobs

    inner = {"_finalize_batch_job_safe": "finalize_batch_job",
             "_finalize_polish_batch_job_safe": "finalize_polish_batch_job"}[wrapper]
    runner = make_runner()

    async def _run():
        await runner.start()
        with _quiet_jobs_errors(), \
             patch.object(jobs, inner,
                          side_effect=OSError(errno.ENOENT, "no such dir", "/gone")):
            return await getattr(jobs, wrapper)(
                runner, job_id="wrapper-job", epub_id="wrapper-book",
            )

    result = asyncio.run(_run())

    assert "output folder no longer exists" in result["error"], result
    assert "disk full" not in result["error"].lower(), result


# ── recovery for books already carrying a corrupted path ────────────────────


class _quiet_jobs_errors:
    """Silence the expected ERROR log without pulling in the caplog fixture."""

    def __enter__(self):
        import logging
        self._logger = logging.getLogger("app.jobs")
        self._prev = self._logger.level
        self._logger.setLevel(logging.CRITICAL)
        return self

    def __exit__(self, *_exc):
        self._logger.setLevel(self._prev)
        return False


def test_has_lone_surrogate_identifies_an_unopenable_path() -> None:
    from app.storage import has_lone_surrogate

    corrupted = "C:\\Users\\user\\OneDrive\\Ã\udc81rea de Trabalho\\book.epub"
    assert has_lone_surrogate(corrupted)
    assert not has_lone_surrogate(_ACCENTED_PATH), (
        "a correctly-decoded accented path must not be treated as corrupt"
    )
    assert not has_lone_surrogate("")


def test_finalize_falls_back_when_the_stored_path_cannot_be_opened(
    tmp_path: Path, make_runner,
) -> None:
    """A book translated by a pre-fix Windows build has the broken path on disk.

    finalize reads the destination back from meta, so without this the retry
    budget is spent re-attempting a path that can never open — the batch is paid
    for and the chapters are already written. The fallback is deliberately
    narrow: only an unopenable path, not any ENOENT.
    """
    import asyncio
    from unittest.mock import patch

    sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
    from build_epub import build_epub_with_landmarks  # noqa: E402

    from app import jobs
    from app.batch_providers import BatchFetchResult
    from app.storage import BookPaths

    epub_id = "surrogate-path-test"
    book_root = tmp_path / "work" / epub_id
    (book_root / "chapters").mkdir(parents=True)
    (book_root / "source.epub").write_bytes(
        build_epub_with_landmarks([("bodymatter", "html/ch1.xhtml", "Chapter 1")])
    )

    corrupted_output = (
        "C:\\Users\\user\\OneDrive\\Ã\udc81rea de Trabalho\\A Sample Book.epub"
    )
    (book_root / "batch_metadata.json").write_text(
        json.dumps({
            "epub_id": epub_id,
            "job_id": "surrogate-job",
            "provider": "anthropic",
            "provider_batch_id": "fake-surrogate",
            "model": "claude-sonnet-4-6",
            "target_language": "svenska",
            "submitted_at": 0.0,
            "next_check_at": 0.0,
            "poll_step": 0,
            "total_chapters": 1,
            "custom_id_map": {"cust_0001": "chap1"},
            "status": "ready_to_finalize",
            "output_path": corrupted_output,
        }),
        encoding="utf-8",
    )

    fake_paths = BookPaths(epub_id=epub_id, root=book_root)
    runner = make_runner()
    written_to: list[Path] = []

    async def _run():
        await runner.start()
        with patch("app.jobs.book_paths", return_value=fake_paths), \
             patch("app.jobs.get_api_key", return_value="fake-key"), \
             patch("app.jobs.fetch_batch_results", return_value=BatchFetchResult(
                 text_by_custom_id={"cust_0001": "⟦P0⟧Hej⟦/P0⟧"}, usage_records=[])), \
             patch("app.jobs._save_production_summary"), \
             patch("app.jobs._try_inject_colophon"), \
             patch("app.jobs._try_normalize_asterisks", return_value=None), \
             patch("app.jobs._post_normalize_finalise", return_value=None), \
             patch("app.jobs.epub_safe_write",
                   side_effect=lambda _book, p, **_kw: written_to.append(Path(p))):
            return await jobs.finalize_batch_job(
                runner, job_id="surrogate-job", epub_id=epub_id,
            )

    with _quiet_jobs_errors():
        asyncio.run(_run())

    assert written_to, "finalize never reached the EPUB write"
    destination = written_to[-1]
    assert not any(0xD800 <= ord(ch) <= 0xDFFF for ch in str(destination)), (
        f"finalize still wrote to the unopenable path: {destination!r}"
    )
    assert destination.parent == book_root, (
        f"expected the fallback to land in the book folder, got {destination}"
    )
