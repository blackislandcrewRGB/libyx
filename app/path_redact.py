"""Redact OS user-home path prefixes so traces can appear in shareable bug reports.

Replaces `/Users/<name>/`, `/home/<name>/` and `<drive>:\\Users\\<name>\\`
prefixes with a `<USER>` placeholder. Uses regex rather than
`os.path.expanduser` so the helper scrubs *any* user — not just the currently
logged-in one — which matters for PyInstaller-bundled tracebacks that may
reference build-machine paths or shared-machine multi-user scenarios.

**Mirrored in Rust** — `src-tauri/src/lib.rs::redact_paths` is the copy the
bug-report command actually runs, and this module is the canonical spelling with
no production caller of its own. The two drifted once: the Windows patterns were
pinned to drive `C:` here long after the Rust side had been widened to any drive
letter (Rust even grew a test for it), and each side's own suite stayed green
throughout. `tests/test_path_redact.py::test_the_rust_mirror_uses_the_same_patterns`
now reads the four literals out of `lib.rs` and compares them, so the pair can
only drift deliberately.

Spec:
  - The prefix must include the trailing separator. Bare `/Users/alice` (no
    trailing slash) is left untouched by design.
  - Any drive letter, either separator: `D:\\Users\\…`, `C:/Users/…`. A
    forward-slash Windows path is also caught incidentally by the POSIX
    `/Users/` pattern, which is unanchored; the dedicated pattern is what
    covers `<drive>:/Users/` when the POSIX one has already run.
  - The user segment may carry **single internal spaces** (`C:\\Users\\John
    Smith\\`), which is a common Windows profile-folder shape — the default
    when an account is named "First Last". A segment cannot *start* with a
    space, which is what keeps prose such as `see /Users/ and other dirs/foo`
    from being swallowed as if it were a path. A name containing two
    consecutive spaces is deliberately not matched: allowing runs of whitespace
    is where over-redaction starts, and the trade favours leaving one exotic
    name unmasked over mangling ordinary log lines.
"""

from __future__ import annotations

import re

# Compile once at import time. Order does not matter — patterns are disjoint.
#
# `[^/\s]+(?: [^/\s]+)*` is one path segment that may contain single internal
# spaces; see the module docstring for why it is spelled this way rather than
# `[^/]+`. Keep these four literals byte-identical to lib.rs's (modulo the
# `(?i)` / re.IGNORECASE spelling) — a test asserts it.
_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(/Users/)[^/\s]+(?: [^/\s]+)*(/)"),
    re.compile(r"(/home/)[^/\s]+(?: [^/\s]+)*(/)"),
    re.compile(r"([A-Za-z]:\\Users\\)[^\\\s]+(?: [^\\\s]+)*(\\)", re.IGNORECASE),
    re.compile(r"([A-Za-z]:/Users/)[^/\s]+(?: [^/\s]+)*(/)", re.IGNORECASE),
)


def redact_paths(text: str) -> str:
    """Replace user-home path prefixes with `<USER>` placeholder.

    >>> redact_paths("/Users/alice/foo.epub")
    '/Users/<USER>/foo.epub'
    >>> redact_paths(r"C:\\Users\\John Smith\\foo.epub")
    'C:\\\\Users\\\\<USER>\\\\foo.epub'
    """
    for pat in _PATTERNS:
        text = pat.sub(r"\1<USER>\2", text)
    return text
