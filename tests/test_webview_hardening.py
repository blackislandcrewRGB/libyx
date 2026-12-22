"""The two things that keep a book from running code in the webview.

Neither can be proved here. Proving the sanitiser needs a DOM, and the only
DOM that answers the question is the engine that ships — that is
`scripts/diag/sanitizer_mxss_probe.swift`, which runs in a real `WKWebView`
and is macOS-only, so it cannot be the gate on a Windows CI.

What these tests do instead is hold the SHAPE that the measurement depended on.
They are cheap, they run everywhere, and each one fails on the exact edit that
would quietly undo the fix:

  * a sanitiser that stops being a fixed point,
  * a raw-text element coming back into the allowed set,
  * a CSP that returns to `null`,
  * an inline `<script>` that `script-src 'self'` would block,
  * the probe drifting away from the function it claims to test.

Background: docs/PUBLIC_REPO_PHASE1_INVESTIGATION.md §2.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
INDEX_HTML = (REPO / "index.html").read_text(encoding="utf-8")
PROBE = (REPO / "scripts" / "diag" / "sanitizer_mxss_probe.swift").read_text(encoding="utf-8")
TAURI_CONF = json.loads(
    (REPO / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))
CSP: str = TAURI_CONF["app"]["security"]["csp"]


def _directive(name: str) -> list[str]:
    """The sources listed for one CSP directive, or [] when it is absent."""
    for part in CSP.split(";"):
        tokens = part.split()
        if tokens and tokens[0] == name:
            return tokens[1:]
    return []


# ── the sanitiser's shape ───────────────────────────────────────────────────

def test_the_sanitiser_cleans_more_than_once():
    """The fix is the fixed point, and a single pass is what was measured to
    fail. `sanitizeHtmlFragment` must feed its own output back through
    `sanitizeHtmlOnce` and only return when a round changes nothing — so that
    the caller's `.innerHTML` parse cannot find anything the walk did not."""
    body = MAIN_TS.split("function sanitizeHtmlFragment(")[1].split("\nfunction ")[0]
    assert body.count("sanitizeHtmlOnce(") >= 1, (
        "sanitizeHtmlFragment no longer re-cleans its own output")
    assert "=== current" in body or "!== current" in body, (
        "the fixed-point comparison is gone — one pass is not enough (§2)")
    assert "return body.innerHTML" not in body, (
        "sanitizeHtmlFragment went back to returning a single pass's markup")


@pytest.mark.parametrize("element", ["style", "noscript", "template", "xmp"])
def test_raw_text_elements_are_dropped(element):
    """Their content is text to the parser and markup to the serialiser, which
    is the whole trick: `<style>` swallowed the `<img onerror>` so the walk
    never saw an attribute, and the caller's parse handed it back as one."""
    dropped = MAIN_TS.split("const SANITIZE_DROP =")[1].split(";")[0]
    assert re.search(rf"\b{element}\b", dropped), (
        f"<{element}> is no longer removed; the MathML payload in §2 works again")


def test_comments_are_removed_too():
    """`-->` inside a comment ends it early on a re-parse, so what the walk saw
    as inert can come back as markup."""
    once = MAIN_TS.split("function sanitizeHtmlOnce(")[1].split("\nfunction ")[0]
    assert "SHOW_COMMENT" in once


# ── the probe cannot drift away from what it tests ──────────────────────────

def test_the_probe_still_slices_the_real_implementation():
    """`sanitizer_mxss_probe.swift` lifts the sanitiser out of main.ts rather
    than copying it, and rewrites five TypeScript annotations to run it. If any
    of those literals stops matching, the probe exits instead of testing a
    stale copy — but it would only say so on a Mac, and only when someone
    remembers to run it. This says it in CI, on both platforms."""
    table = PROBE.split("let strips:")[1].split("\n]")[0]
    markers = re.findall(r'\("((?:[^"\\]|\\.)+)", "(?:[^"\\]|\\.)*"\)', table)
    assert markers, "the probe's substitution table could not be read"
    missing = [m for m in markers if m not in MAIN_TS]
    assert not missing, (
        "the probe rewrites text that main.ts no longer contains: "
        + "; ".join(missing))
    for anchor in ("const SANITIZE_DROP =", "\nfunction extractXhtmlBody"):
        assert anchor in MAIN_TS, f"the probe slices on {anchor!r}, which is gone"


# ── the Content-Security-Policy ─────────────────────────────────────────────

def test_a_csp_exists_at_all():
    """It was `null` until session 359 — no policy, so injected script could
    `fetch()` the file it had just read to any host on the internet."""
    assert isinstance(CSP, str) and CSP.strip(), "app.security.csp is unset again"
    assert _directive("default-src") == ["'self'"]


def test_script_src_allows_nothing_inline_or_evaluated():
    """The half of the CSP that would make the rest decorative."""
    sources = _directive("script-src")
    assert sources, "script-src is missing, so it falls back to default-src"
    for forbidden in ("'unsafe-inline'", "'unsafe-eval'", "'wasm-unsafe-eval'", "*"):
        assert forbidden not in sources, f"script-src permits {forbidden}"


def test_the_sinks_an_exfiltration_would_use_are_closed():
    assert _directive("object-src") == ["'none'"]
    assert _directive("frame-src") == ["'none'"]
    assert _directive("base-uri") == ["'self'"]
    assert _directive("form-action") == ["'none'"]


def test_connect_src_covers_the_ipc_transport_and_nothing_else():
    """The frontend makes no network calls of its own — every fetch is Rust's.
    What it does need is the IPC channel, which is a plain http origin on
    Windows, and same-origin XHR for the language catalogues (D-604)."""
    sources = set(_directive("connect-src"))
    assert "'self'" in sources, "the i18n catalogue loader is same-origin XHR"
    assert {"ipc:", "http://ipc.localhost"} <= sources, (
        "Windows' IPC origin is missing — invoke() would be blocked there")
    assert not any(s.startswith("https://") for s in sources), (
        "the webview should not be reaching any remote host directly")


def test_images_may_be_data_urls_because_that_is_how_covers_arrive():
    """`get_book_cover`, `calibre_cover` and `read_chapter_images` all answer
    with `data:` URLs, so a policy without it shows a library of blanks."""
    assert "data:" in _directive("img-src")


def test_style_src_still_permits_the_inline_styles_a_book_carries():
    """Chapter markup carries `style="…"` attributes and they are covered by
    style-src. Losing them is only cosmetic, which is exactly why it would ship
    unnoticed."""
    assert "'unsafe-inline'" in _directive("style-src")


def test_the_csp_modification_escape_hatch_is_not_set():
    assert "dangerousDisableAssetCspModification" not in json.dumps(TAURI_CONF)


def test_no_inline_script_survives_into_a_production_build():
    """`script-src 'self'` blocks an inline `<script>`. index.html has exactly
    one, and it is dead code in a production build — Vite folds
    `import.meta.env.DEV` to false and emits nothing. A new inline script
    without that guard would be a blank window on first launch."""
    inline = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>",
                        INDEX_HTML, re.S)
    for block in inline:
        assert "import.meta.env.DEV" in block, (
            "an inline <script> in index.html is not dev-only; under "
            "script-src 'self' it will not run in the packaged app:\n"
            + block.strip()[:200])
