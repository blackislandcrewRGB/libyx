"""The suite must be runnable on both machines that build Libyx.

THE DEFECT, measured 2026-09-03 on the Windows release machine. `pytest` did
not report a single failure — it never got that far:

    tests/test_compare_editor_wiring.py:16: in <module>
        MAIN_TS = (... / "src" / "main.ts").read_text()
    UnicodeDecodeError: 'charmap' codec can't decode byte 0x9d
    !!!! Interrupted: 1 error during collection !!!!

One module-level read with no encoding aborted all 8001 tests. The same line
is fine on macOS, where the platform default is UTF-8; on Windows CPython
defaults to the OS code page (cp1252 here). That is D-274's defect one floor
up: the app's command channel was fixed to read bytes, and the suite that
guards it kept reading with the OS alphabet.

Three more shapes of the same assumption were behind it, each invisible on
macOS and each fatal here:

  * `subprocess.run(..., text=True)` decodes the child's stdout with the OS
    code page. node and git both write UTF-8, so a Swedish name came back
    mojibake and a byte-for-byte prompt comparison failed.
  * A module handed to node by absolute path: `/Users/<name>/…` is a specifier
    node accepts, `C:\\Users\\…` reads as a URL scheme and is refused
    (ERR_UNSUPPORTED_ESM_URL_SCHEME — 39 tests).
  * The drivers that slice `src/main.ts` by markers read the file with
    node's own `readFileSync`, which does not translate line endings. The
    Windows checkout is CRLF by repo policy (`.gitattributes`, D-103), the
    markers are LF, and every slice came back null (56 tests).

None of this is a bug in shipped code — `app/` and `cli/` name an encoding at
every read. All of it is a bug in the *suite*, which is worse in one specific
way: a suite that cannot run is a gate that cannot fail, and this one guards
the machine that signs the Windows binaries.

These tests are greps with a sensitivity check. A grep that finds nothing
because the pattern rotted would pass silently, so each one first asserts it
can still see the call sites it is judging.
"""

import ast
from pathlib import Path

HERE = Path(__file__).resolve()
TESTS = HERE.parent
# This file quotes the very patterns it bans, so it never judges itself.
SUITE = sorted(p for p in TESTS.glob("*.py") if p.resolve() != HERE)


def _calls(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            yield node


def test_every_read_in_the_suite_names_its_encoding() -> None:
    """A bare `read_text()` means "the OS code page" — UTF-8 on the Mac,
    cp1252 on the Windows box, so the same test reads two different files.
    A positional argument counts: the first parameter *is* the encoding."""
    seen, offenders = 0, []
    for path in SUITE:
        for node in _calls(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node.func, ast.Attribute) or node.func.attr != "read_text":
                continue
            seen += 1
            if not node.args and not any(k.arg == "encoding" for k in node.keywords):
                offenders.append(f"{path.name}:{node.lineno}")

    assert seen > 500, f"the walker found only {seen} reads — it stopped seeing them"
    assert not offenders, (
        "read_text() without an encoding is a different file on Windows: "
        + ", ".join(offenders[:20]))


def test_every_subprocess_that_reads_text_names_its_encoding() -> None:
    """`text=True` alone decodes with the OS code page. Every child this suite
    runs — node, git — writes UTF-8."""
    seen, offenders = 0, []
    for path in SUITE:
        for node in _calls(ast.parse(path.read_text(encoding="utf-8"))):
            kw = {k.arg: k for k in node.keywords if k.arg}
            t = kw.get("text")
            if t is None or not (isinstance(t.value, ast.Constant) and t.value.value is True):
                continue
            seen += 1
            if "encoding" not in kw:
                offenders.append(f"{path.name}:{t.lineno}")

    assert seen > 20, f"the walker found only {seen} text=True calls — it stopped seeing them"
    assert not offenders, (
        "text=True without encoding decodes UTF-8 output as cp1252 on Windows: "
        + ", ".join(offenders[:20]))


def test_a_module_handed_to_node_is_handed_as_a_file_url() -> None:
    """An absolute path is not a portable ESM specifier. `Path.as_uri()` is."""
    drivers = [p for p in SUITE if "--input-type=module" in p.read_text(encoding="utf-8")]
    assert drivers, "no test drives node with an ESM eval any more — this check is blind"

    # The `import` token is NOT required on the same line, and requiring it was
    # this check's blind spot: v0.4.0's gate went red on nine tests whose
    # harness kept `await import({worker})` in a template string and its
    # `json.dumps(str(WORKER))` in the .format() call two lines down, so no
    # single line carried both. JSON-encoding a str(Path) inside a file that
    # drives node is the smell on its own — the only thing that string is for
    # is a specifier, and a portable one comes from as_uri().
    offenders = [
        f"{p.name}:{n}"
        for p in drivers
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if "json.dumps(str(" in line
    ]
    assert not offenders, (
        "a bare absolute path in an import specifier is ERR_UNSUPPORTED_ESM_URL_SCHEME "
        "on Windows; use Path.as_uri(): " + ", ".join(offenders))


def test_a_driver_that_slices_main_ts_strips_the_carriage_returns() -> None:
    """Python's own reads translate CRLF; node's do not, and the markers these
    drivers slice by are LF."""
    reads, unstripped = 0, []
    for path in SUITE:
        lines = path.read_text(encoding="utf-8").splitlines()
        for n, line in enumerate(lines, 1):
            if "fs.readFileSync" not in line or "src/main.ts" not in line:
                continue
            reads += 1
            window = " ".join(lines[n - 1:n + 1])
            if "String.fromCharCode(13)" not in window:
                unstripped.append(f"{path.name}:{n}")

    assert reads > 10, f"only {reads} drivers read main.ts — this check is looking at nothing"
    assert not unstripped, (
        "a CRLF checkout makes every LF marker miss; strip the CRs after readFileSync: "
        + ", ".join(unstripped))
