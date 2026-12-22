"""The batch id, and a door to the provider's own console.

`provider_batch_id` is the one string that finds a run in a list of someone's
batches, and it lived nowhere in the app but Save diagnostics — a screen a
waiting user has no reason to open
(docs/investigations/batch-run-information.md, finding A7).

Both halves are needed and neither is enough on its own: the console lands on
every batch on the account, and the id is what picks this one out of it.

DELIBERATELY THE LIST PAGE, not a deep link. No deep-link shape is documented
for any of the four providers and every console is behind a login, so a guessed
`/batches/{id}` that 404s would be worse than a page that works. That is the
whole reason the id sits beside the link instead of inside it.
"""

from __future__ import annotations

import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
RS = (REPO / "src-tauri" / "src" / "db.rs").read_text(encoding="utf-8")
HTML = (REPO / "index.html").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(
    encoding="utf-8"))


def _fn(src: str, header: str, end: str = "\n}\n") -> str:
    start = src.index(header)
    return src[start: src.index(end, start)]


def _console_map() -> dict[str, str]:
    block = TS[TS.index("const PROVIDER_BATCH_CONSOLE"):]
    block = block[: block.index("\n};")]
    return dict(re.findall(r'(\w+):\s*\{ url: "([^"]+)"', block))


# ── The id reaches the screen at all ────────────────────────────────────────

def test_rust_forwards_the_provider_batch_id():
    fn = _fn(RS, "pub fn read_batch_progress(")
    assert "provider_batch_id" in fn
    struct = RS[RS.index("pub struct BatchProgress {"):]
    assert "pub provider_batch_id:" in struct[: struct.index("}")]


def test_the_box_has_a_line_for_it():
    assert 'id="batch-progress-console"' in HTML
    assert 'id="batch-progress-batch-id"' in HTML
    assert 'id="batch-progress-console-link"' in HTML


def test_the_line_is_painted_in_both_live_states():
    """Running and settling. The settle window is exactly when a user is most
    likely to want to look at the provider's own view of the batch."""
    box = _fn(TS, "async function updateBatchProgressBox(")
    assert box.count("repaintBatchConsoleLine(p)") == 2


def test_the_id_is_copyable_and_says_so():
    fn = _fn(TS, "function repaintBatchConsoleLine(")
    assert 't("batch.console.copyId")' in fn
    assert "batch.console.copyId" in EN and "batch.console.copied" in EN
    assert "navigator.clipboard.writeText" in TS[
        TS.index("batchProgressBatchId.addEventListener"):][:600]


def test_the_copy_handler_is_bound_once_not_per_repaint():
    """The box repaints on a one-second heartbeat; binding inside the renderer
    would stack a listener per beat."""
    assert TS.count("batchProgressBatchId.addEventListener") == 1
    assert TS.count("batchProgressConsoleLink.addEventListener") == 1
    render = _fn(TS, "function repaintBatchConsoleLine(")
    assert "addEventListener" not in render


# ── The console links ───────────────────────────────────────────────────────

def test_every_batch_capable_provider_has_a_console_entry():
    """`supports_batch` admits exactly these four; a provider that can run a
    batch but has no entry would show an id with no door beside it."""
    from app.batch_providers import supports_batch

    got = _console_map()
    for provider in ("anthropic", "openai", "mistral", "google"):
        assert supports_batch(provider), provider
        assert provider in got, provider


def test_no_entry_pretends_to_deep_link_to_a_single_batch():
    """A guessed `/batches/{id}` behind a login is worse than a list page."""
    for provider, url in _console_map().items():
        assert "{" not in url and "${" not in url, provider
        assert not re.search(r"batch_[A-Za-z0-9]", url), provider


def test_every_url_is_https_and_on_the_provider_it_claims():
    hosts = {
        "anthropic": ("platform.claude.com", "console.anthropic.com"),
        "openai": ("platform.openai.com",),
        "mistral": ("console.mistral.ai",),
        "google": ("aistudio.google.com",),
    }
    for provider, url in _console_map().items():
        assert url.startswith("https://"), provider
        assert any(f"https://{h}/" in url for h in hosts[provider]), (provider, url)


def test_google_does_not_promise_a_batch_view_it_does_not_have():
    """AI Studio has logs and no batch list. The label is the only place that
    can keep the link from being a small lie."""
    label = EN["batch.console.open.google"].lower()
    assert "logs" in label
    assert "no batch view" in label


def test_the_other_three_say_batch_list():
    for provider in ("anthropic", "openai", "mistral"):
        assert "batch list" in EN[f"batch.console.open.{provider}"].lower(), provider


def test_the_link_opens_in_the_system_browser():
    """Not in the app's own webview — these are logged-in consoles and the
    user's session lives in their real browser."""
    handler = TS[TS.index("batchProgressConsoleLink.addEventListener"):][:400]
    assert "openUrl(" in handler


def test_the_row_hides_when_there_is_neither_an_id_nor_a_console():
    fn = _fn(TS, "function repaintBatchConsoleLine(")
    assert "if (!entry && !id) { batchProgressConsole.hidden = true; return; }" in fn


def test_the_strings_all_exist():
    for key in ("batch.console.copyId", "batch.console.copied",
                "batch.console.open.anthropic", "batch.console.open.openai",
                "batch.console.open.mistral", "batch.console.open.google"):
        assert key in EN, key
