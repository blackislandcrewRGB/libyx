"""Pillow stays out of the bundle, and nothing quietly starts needing it.

It was never a dependency of Libyx. It is an *extra* of pdfminer.six
(`Pillow; extra == "image"`), reached only through `pdfminer.image.ImageWriter`
— the class that writes extracted images to disk, which nothing here calls.
It reached the shipped app anyway: `scripts/build_app.sh` freezes with the
SYSTEM python, that interpreter happened to have Pillow installed for an
unrelated reason, and PyInstaller collected what it found. 17 MB of a 206 MB
app — 11 for Pillow, 6 for the image codecs that ride along with it.

Two halves, because either one alone would let it back:

  * the spec must keep excluding it, or the next build on a machine with
    Pillow installed silently ships it again;
  * no Libyx path may import it, or the exclude turns a working feature into
    an `ImportError` that only appears in the built app.

The second is normally enforced by accident — `.venv` has no Pillow, so an
import would fail the suite outright — but that holds only until someone's
environment differs, which is exactly how this arrived.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "libyx-sidecar.spec"


def test_the_spec_excludes_pillow() -> None:
    text = SPEC.read_text(encoding="utf-8")
    excludes = text.split("excludes=[", 1)[1].split("]", 1)[0]
    assert '"PIL"' in excludes, (
        "libyx-sidecar.spec no longer excludes PIL; a build on a machine with "
        "Pillow installed will ship ~17 MB of image libraries the pipeline "
        "never opens")


def test_no_libyx_path_imports_pillow() -> None:
    """Import what the sidecar imports and check Pillow never appears.

    `app.pdf_classify` is the only module in reach of pdfminer, and it reads
    `LTImage` layout boxes rather than pixels — verified against real PDFs,
    including a scanned one whose every page is an image.
    """
    probe = (
        "import sys\n"
        "import app.pdf_classify, app.epub, app.storage, app.jobs\n"
        "leaked = sorted(m for m in sys.modules if m == 'PIL' "
        "or m.startswith('PIL.'))\n"
        "print(','.join(leaked))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], cwd=REPO,
        capture_output=True, text=True, encoding="utf-8")
    assert out.returncode == 0, out.stderr[-2000:]
    leaked = [m for m in out.stdout.strip().split(",") if m]
    assert not leaked, (
        f"a Libyx import path now pulls in Pillow ({leaked}) — the spec "
        "excludes it, so this would be an ImportError in the built app and "
        "nowhere else")
