# -*- mode: python ; coding: utf-8 -*-
#
# PyInstaller spec for the Libyx Tauri sidecar (production entry).
#
# Entry point: cli/sidecar.py — stdin JSON command dispatcher.
#
# See D-009 §6.2 and PYINSTALLER_NOTES.md §Session 4 for rationale.
#
# Hidden-imports / data: sidecar.py imports from app.jobs which imports
# litellm, lxml, google.genai, etc. — see collect_submodules below.

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

litellm_submodules = collect_submodules("litellm")
litellm_datas = collect_data_files("litellm")

# google-genai 2.2.0 is pure HTTP/REST (no grpc/protobuf). collect_submodules
# is needed because google.genai uses dynamic imports under _interactions/_api_module;
# PyInstaller's static import scan misses them. google.auth is pulled in by
# google.genai but only its public surface is touched, so the explicit collect
# guards against a future genai release that lazy-loads more auth modules.
# Exclude google.genai's bundled test suite. The google-genai wheel ships its
# full pytest suite as the importable subpackage google.genai.tests.*, which
# collect_submodules would otherwise pull into the PYZ. Production code never
# imports it. The underscore-prefixed google.genai._test_api_client IS a real
# product module — the filter below does not match it, so it is kept.
genai_submodules = collect_submodules(
    "google.genai",
    filter=lambda name: name != "google.genai.tests"
                        and not name.startswith("google.genai.tests."),
)
genai_datas = collect_data_files("google.genai")
google_auth_submodules = collect_submodules("google.auth")
google_auth_datas = collect_data_files("google.auth")

tiktoken_hidden = ["tiktoken_ext.openai_public"]

# py3langid ships its naive-Bayes model as package data (data/model.plzma,
# ~716 KB). PyInstaller's static scan sees the import but not the data file, and
# without it the wrong-language guard degrades to "unknown" at runtime — which
# fails open, so the loss would be silent. Collected explicitly for that reason.
langid_datas = collect_data_files("py3langid")

# pdfminer.six ships 150 gzipped CMap tables (~7.5 MB) as package data. They are
# loaded by filename at runtime, so PyInstaller's static scan never sees them —
# the same failure shape as py3langid's model above, and quieter: without them a
# PDF using any CJK or Identity encoding raises mid-classification instead of
# returning a verdict. The classifier's whole job is to answer before money is
# spent, so it must not be the thing that throws.
pdfminer_datas = collect_data_files("pdfminer")

a = Analysis(
    ["cli/sidecar.py"],
    pathex=["."],
    binaries=[],
    datas=(litellm_datas + genai_datas + google_auth_datas
           + langid_datas + pdfminer_datas),
    hiddenimports=(
        litellm_submodules
        + tiktoken_hidden
        + genai_submodules
        + google_auth_submodules
    ),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "fastapi",
        "uvicorn",
        "starlette",
        "sse_starlette",
        "arq",
        "redis",
        "fastapi.testclient",
        "google.genai.tests",  # safety net — also filtered out of collect_submodules above
        # numpy arrives with py3langid and is used only for the classifier's
        # matrix ops. Its Fortran wrapper generator, test suite and interactive
        # helpers are never reached from that path.
        "numpy.f2py",
        "numpy.testing",
        "numpy.distutils",
        # Pillow, and it was never a dependency — it is an *extra* of
        # pdfminer.six (`Pillow; extra == "image"`), needed only by
        # `pdfminer.image.ImageWriter`, which writes extracted images to disk.
        # Libyx never calls it: `app/pdf_classify.py` reads `LTImage` layout
        # boxes and no pixels, verified against real PDFs including a scanned
        # one whose every page is an image.
        #
        # It reached the bundle because `scripts/build_app.sh` freezes with the
        # SYSTEM python, which happens to have Pillow installed for something
        # else entirely, and PyInstaller collected what it found. `.venv` has no
        # Pillow at all and the whole suite is green there.
        #
        # Worth 17 MB of a 206 MB app — 11 for Pillow and 6 more for the image
        # codecs that ride along (libavif, libharfbuzz, libfreetype), all of
        # them decoding formats no EPUB pipeline opens.
        # `tests/test_bundle_excludes_pillow.py` holds both halves of this.
        "PIL",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="libyx-sidecar",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="libyx-sidecar",
)
