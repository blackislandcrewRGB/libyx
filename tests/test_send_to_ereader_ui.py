"""Send to e-reader — the frontend's contract, pinned where a screenshot
cannot see it (docs/SEND_TO_KOBO_INVESTIGATION.md §11).

The send lives in its own dialog (`#send-ereader-modal`), not a block wedged
into the 322px Library detail-pane sidebar — that was the first version,
replaced once a user asked for more room. A `showModal()` dialog makes the
rest of the page inert, so there is exactly one way in (the Library action)
and four ways out (the × button, Esc, the footer button, the Settings switch
going off) — and one place, the dialog's own `close` event, that tears the
send down for all four, rather than a `stopSendEreader()` call duplicated
per button.

* the Settings switch ships OFF: a listener on the LAN is opted into, and a
  `checked` attribute on that input would make every user's machine listen
  the first time they pressed Send;
* the Library action exists only behind that switch — the gate is the flag,
  not the book's status;
* the action has a fixed rank in the pane's ORDER (D-673's rule: the same
  action in the same place on every book), right after Reveal, which offers
  the same file;
* closing the dialog — by any of its four exits — stops the send, so no
  listener outlives the window showing its address;
* the served page's three strings come from the catalog, so the reader's
  screen speaks the window's language — and every key used by the send code
  exists in en.json (a missing key renders as its own name).
"""
from __future__ import annotations

import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
HTML = (REPO / "index.html").read_text(encoding="utf-8")
TS = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
EN = json.loads((REPO / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))
RS = (REPO / "src-tauri" / "src" / "ereader_send.rs").read_text(encoding="utf-8")
LIB = (REPO / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")


def _fn_body(sig: str) -> str:
    i = TS.index(sig)
    depth, started = 0, False
    for k in range(i, len(TS)):
        if TS[k] == "{":
            depth += 1
            started = True
        elif TS[k] == "}":
            depth -= 1
            if started and depth == 0:
                return TS[i:k + 1]
    raise AssertionError(f"unterminated function: {sig}")


def test_the_settings_switch_ships_off() -> None:
    m = re.search(r'<input[^>]*id="send-ereader-check"[^>]*>', HTML)
    assert m, "the Settings checkbox is gone"
    assert "checked" not in m.group(0), "Send to e-reader must default OFF"


def test_the_action_is_gated_on_the_flag_not_the_status() -> None:
    body = _fn_body("function _libActions(b: LibraryEntry): LibraryAction[] {")
    i = body.index('id: "send_ereader"')
    gate = body[body.rfind("if (", 0, i):i]
    assert "sendEreaderOn" in gate, "the send action must be behind the Settings flag"
    assert "sendEreaderSource(b)" in gate, "…and behind having a finished file"


def test_the_action_has_a_fixed_rank_after_reveal() -> None:
    body = _fn_body("function renderLibraryDetail(): void {")
    m = re.search(r"const ORDER = \[(.*?)\];", body, re.S)
    assert m
    order = re.findall(r'"([a-z_]+)"', m.group(1))
    assert "send_ereader" in order
    assert order.index("send_ereader") == order.index("reveal") + 1


def test_the_send_offers_the_polished_file_first_like_reveal() -> None:
    body = _fn_body("function sendEreaderSource(b: LibraryEntry): string | null {")
    assert body.index("polish_output_path") < body.index("output_path;") or \
        body.index("polish_output_path") < body.index("b.output_path")


def test_closing_the_dialog_any_way_stops_the_send() -> None:
    """The single teardown path: whatever closes `#send-ereader-modal` — ×,
    Esc, the footer button, or Settings turning the switch off — fires the
    dialog's native `close` event, and that is the only place `stopSendEreader`
    is wired to fire from."""
    close_body = _fn_body('sendEreaderModal.addEventListener("close", () => {')
    assert "stopSendEreader()" in close_body
    # The × button and the footer button don't call stopSendEreader directly —
    # they call .close(), which is what fires the listener above.
    assert 'sendEreaderClose.addEventListener("click", () => sendEreaderModal.close())' in TS
    assert 'sendEreaderStop.addEventListener("click", () => sendEreaderModal.close())' in TS
    assert 'sendEreaderModal.addEventListener("cancel", () => sendEreaderModal.close())' in TS


def test_the_settings_switch_off_closes_an_open_dialog() -> None:
    body = _fn_body("async function initSendEreader(): Promise<void> {")
    assert "sendEreaderModal.close()" in body


def test_every_send_key_the_code_uses_exists_in_the_catalog() -> None:
    used = set(re.findall(r't\("(library\.send\.[a-z_.]+)"', TS))
    used |= set(re.findall(r't\("(library\.action\.send_ereader[a-z_.]*)"', TS))
    used |= set(re.findall(r'data-i18n="(settings\.sendEreader\.[a-z]+)"', HTML))
    assert used, "the send code uses no catalog keys?"
    missing = sorted(k for k in used if k not in EN)
    assert not missing, f"keys used but not in en.json: {missing}"
    # The two interpolated strings must carry the placeholder the code passes,
    # or the number / the error text is silently dropped from the sentence.
    assert "{{count}}" in EN["library.send.sent_times"]
    assert "{{error}}" in EN["library.send.error.generic"]


def test_the_served_page_is_localized_from_the_catalog() -> None:
    body = _fn_body("async function startSendEreader(b: LibraryEntry): Promise<void> {")
    for key in ("library.send.heading", "library.send.page.download", "library.send.page.hint"):
        assert f't("{key}")' in body, f"{key} must reach the Rust page"


# ── the Rust side's promises, read as text where a unit test cannot ────────

def test_the_listener_binds_the_lan_address_not_every_interface() -> None:
    code = "\n".join(l for l in RS.splitlines() if not l.strip().startswith("//"))
    binds = re.findall(r"TcpListener::bind\(([^)]*)\)", code)
    assert binds, "no TcpListener::bind in ereader_send.rs?"
    assert all("SocketAddr::new(ip" in b for b in binds), binds
    assert 'TcpListener::bind("0.0.0.0' not in code, (
        "the TCP listener must bind the LAN ip specifically; only the UDP "
        "route probe may use 0.0.0.0")


def test_the_server_is_ephemeral_and_get_only() -> None:
    assert "IDLE_LIMIT" in RS and "Duration::from_secs(10 * 60)" in RS
    assert '"GET" => resolved' in RS
    assert "Route::MethodNotAllowed" in RS
    assert "no templating" in RS or "static HTML" in RS.lower() or "string concatenation" in RS


def test_the_state_and_commands_are_registered() -> None:
    assert ".manage(ereader_send::EreaderSendState::default())" in LIB
    for cmd in ("ereader_send::start_ereader_send", "ereader_send::stop_ereader_send",
                "ereader_send::ereader_send_status", "kepub_convert"):
        assert cmd in LIB, f"{cmd} not in generate_handler"


def test_no_python_web_framework_was_reintroduced() -> None:
    """CLAUDE.md: the LAN endpoint is the Rust exception; `app/` stays a library."""
    for py in (REPO / "app").glob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+(fastapi|jinja2|flask|aiohttp\.web|http\.server)\b",
                             text, re.M), f"{py.name} imports a web framework"
