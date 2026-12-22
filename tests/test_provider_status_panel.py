"""The status section in the News panel — what it renders, and what it must not.

Level 1 of `docs/PROVIDER_STATUS_INVESTIGATION.md`, and only Level 1: a row per
provider the user holds a key for, inside a surface that already exists. Level 2
(an inline notice in Translate) stayed rejected, for a sharper reason than
D-541's: the signal is not good enough to gate a decision on — Anthropic cannot
separate batch from realtime, Google is permanently unreadable, and the one
incident that prompted the whole investigation never appeared on its vendor's
status page at all.

Three properties this file exists to hold:

  1. **Nothing about the user goes out.** The key list is derived in Rust and
     used to filter AFTER the whole file is downloaded, so the server cannot
     learn which providers the user has.
  2. **No polling timer, ever.** A status check that repeated during a run
     would put run DURATION on the wire.
  3. **Every value renders through `textContent`.** These strings come off the
     network and the webview has no CSP.
"""

from __future__ import annotations

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
TS = (ROOT / "src" / "main.ts").read_text(encoding="utf-8")
RS = (ROOT / "src-tauri" / "src" / "provider_status.rs").read_text(encoding="utf-8")
LIB = (ROOT / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
HTML = (ROOT / "index.html").read_text(encoding="utf-8")
EN = json.loads((ROOT / "src" / "i18n" / "locales" / "en.json").read_text(encoding="utf-8"))
MD = (ROOT / "PRIVACY.md").read_text(encoding="utf-8")
WEB = (ROOT / "website" / "privacy.html").read_text(encoding="utf-8")


def _fn(src: str, header: str, end: str = "\n}\n") -> str:
    start = src.index(header)
    return src[start: src.index(end, start)]


# ── 1. Nothing about the user leaves the machine ────────────────────────────

def test_the_key_list_is_derived_in_rust_and_never_sent():
    """Same design as the news feed, and shared with it: one reader, so the two
    can never disagree about what "the user uses this provider" means."""
    cmd = _fn(LIB, "async fn fetch_provider_status(")
    assert "keyed_providers().await" in cmd
    assert "provider_status::fetch(&version, &providers)" in cmd
    assert _fn(LIB, "async fn fetch_news(").count("keyed_providers().await") == 1


def test_filtering_happens_after_the_download():
    """If the request said which providers to include, the server would learn
    which keys the user holds — the exact thing this shape exists to avoid."""
    fetch = _fn(RS, "pub async fn fetch(")
    assert "fetch_text(STATUS_URL, app_version, TIMEOUT_SECS, MAX_BYTES)" in fetch
    assert "parse_and_filter(&raw, keyed_providers)" in fetch
    # The URL is a constant: nothing about the user can be interpolated into it.
    assert 'const STATUS_URL: &str = "https://libyx.app/status.json";' in RS


def test_the_app_never_contacts_a_vendor_status_page():
    """One file, ours. A direct fetch would leak the user's IP to providers
    they may hold no key for, and the pattern would reveal which keys they do
    hold."""
    # Comments and test fixtures quote the hostnames on purpose — the module
    # docstring names status.openai.com in the sentence explaining what this
    # feature cannot do. Only executable, non-test lines are checked.
    shipped = "\n".join(
        line for line in RS[: RS.index("#[cfg(test)]")].splitlines()
        if not line.lstrip().startswith(("//", "/*", "*")))
    for host in ("status.claude.com", "status.openai.com", "status.mistral.ai",
                 "status.openrouter.ai", "status.deepseek.com"):
        assert host not in shipped, host
        # The frontend only ever opens the `source` the feed carries, on a click.
        assert host not in TS, host


# ── 2. No heartbeat ─────────────────────────────────────────────────────────

def test_the_status_fetch_rides_the_existing_launch_burst():
    load = _fn(TS, "async function loadNews(")
    assert 'invoke<StatusResult>("fetch_provider_status")' in load


def test_there_is_no_polling_timer():
    """A timer that ran during a translation would reveal how long it took."""
    assert "fetch_provider_status" in TS
    for bad in ("setInterval", "setTimeout"):
        # Neither may appear anywhere near the status code.
        idx = TS.index('invoke<StatusResult>("fetch_provider_status")')
        window = TS[idx - 1500: idx + 1500]
        assert bad not in window, f"{bad} near the status fetch"


# ── 3. Rendering ────────────────────────────────────────────────────────────

def test_every_feed_value_goes_in_through_textContent():
    render = _fn(TS, "function renderProviderStatus(")
    assert "innerHTML" not in render
    assert render.count("textContent") >= 3


def test_the_section_hides_when_there_is_nothing_to_say():
    """An empty "Provider status" heading over nothing is worse than none."""
    render = _fn(TS, "function renderProviderStatus(")
    assert "_statusRows.length === 0" in render
    assert "statusSection.hidden = true" in render
    assert 'id="status-section" hidden' in HTML


def test_the_dot_takes_the_worse_of_the_two_modes():
    """A green realtime must not hide a dead batch behind it."""
    worst = _fn(TS, "function _worstState(")
    assert "operational: 1, degraded: 2, outage: 3" in worst


def test_unknown_is_not_ranked_as_bad():
    """Google is unreadable forever. If `unknown` drew the eye like an outage,
    its row would look like a permanent problem."""
    worst = _fn(TS, "function _worstState(")
    assert '!== "unknown"' in worst
    assert 'return "unknown"' in worst


def test_a_one_component_provider_does_not_claim_two_readings():
    sentence = _fn(TS, "function _statusSentence(")
    assert "row.combined" in sentence
    assert "status.both" in EN and "one service" in EN["status.both"]


def test_the_vendors_own_headline_leads_the_row():
    """Our four words are a colour translated; the vendor's sentence is what
    happened. Mistral marked a component red for "Free Tier Temporarily
    Disabled" while the paid API served fine — "down" was a claim they never
    made about the account a paying user has."""
    render = _fn(TS, "function renderProviderStatus(")
    assert "row.incident" in render
    assert "${row.incident} — ${_statusSentence(row)}" in render
    # Still through textContent: this string comes off the network.
    assert "innerHTML" not in render


def test_google_says_it_publishes_nothing_readable():
    sentence = _fn(TS, "function _statusSentence(")
    assert "row.readable === false" in sentence
    s = EN["status.notPublished"].lower()
    assert "no status" in s and "cannot show" in s


def test_the_as_of_line_names_the_aggregator_not_the_download():
    """A fresh download of a stale file is still stale, so the line ages
    `generated_at` — when the vendors were last read — not `fetched_at`."""
    render = _fn(TS, "function renderProviderStatus(")
    assert "_formatStatusAge(_statusGeneratedAt)" in render
    assert "not appear here" in EN["status.asOf"], (
        "the line must also say what a status page cannot tell you")


def test_all_the_strings_exist():
    for key in ("status.heading", "status.openPage", "status.asOf",
                "status.both", "status.bothModes", "status.realtimeOnly",
                "status.notPublished",
                "status.state.operational", "status.state.degraded",
                "status.state.outage", "status.state.unknown"):
        assert key in EN, key


def test_the_four_states_the_rust_allows_are_the_four_the_ui_has_words_for():
    """The frontend builds an i18n key from this string; an unrecognised one
    would render as the key itself in front of the user."""
    sane = _fn(RS, "fn sane_state(")
    allowed = set(re.findall(r'"(\w+)"', sane))
    assert {"operational", "degraded", "outage", "unknown"} <= allowed
    for state in ("operational", "degraded", "outage", "unknown"):
        assert f"status.state.{state}" in EN


def test_the_news_dialog_closes_the_way_every_other_dialog_does():
    """An × in the header, not a Close button in a footer of its own.

    The News dialog was the odd one out: Settings, API help, Pricing and the
    quality log all put a `btn-gear` close in `.modal-header`, and this one had
    a `btn-secondary` labelled "Close" in a footer that held nothing else.
    Measured after the change: 24x24 px, 21 px from the header's right edge —
    the same as all three of the others.
    """
    dlg = HTML[HTML.index('<dialog id="news-dialog"'):]
    dlg = dlg[: dlg.index("</dialog>")]
    header = dlg[dlg.index("<header"): dlg.index("</header>")]
    assert 'id="news-close"' in header, "the close control belongs in the header"
    assert 'class="btn-gear"' in header, "…and wears the same class as the others"
    assert "update-dialog-footer" not in dlg, "the footer held only that button"
    assert 'data-i18n="[aria-label]common.close"' in header, (
        "an icon button labels itself through aria-label, not textContent")


# ── 4. The disclosure ───────────────────────────────────────────────────────

def test_both_privacy_copies_disclose_the_third_launch_request():
    for doc, label in ((MD, "PRIVACY.md"), (WEB, "privacy.html")):
        assert "libyx.app/status.json" in doc, label
        assert "three checks at launch" in doc, label
        assert "provider-status check" in doc, label


def test_the_disclosure_says_the_app_does_not_contact_the_vendors():
    for doc, label in ((MD, "PRIVACY.md"), (WEB, "privacy.html")):
        assert "never contacts a provider" in doc, label


def test_the_disclosure_explains_why_there_is_no_repeating_check():
    """The reason is a privacy reason and belongs in the privacy policy: a
    repeating check would reveal how long a translation took."""
    for doc, label in ((MD, "PRIVACY.md"), (WEB, "privacy.html")):
        assert "how long your translation took" in doc, label
