"""The six matchers, against the vendors' real markup — and against it breaking.

`workers/status/src/index.js` reads six status pages and writes one file. Two of
them offer clean JSON; three have to be scraped, and Google offers nothing at
all (`docs/PROVIDER_STATUS_INVESTIGATION.md`). Scraping a page we do not control
is a thing that stops working without notice, so the tests that matter here are
the ones in the second half: **every way a matcher can break must produce
`unknown`, never `operational`.**

A stale or invented `operational` is the single worst output this feature can
have — it is the app telling someone their provider is fine while it is down.
`unknown` is merely unhelpful.

The fixtures are real excerpts captured 2026-09-04; see their README.
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKER = ROOT / "workers" / "status" / "src" / "index.js"
FIX = ROOT / "tests" / "fixtures" / "provider_status"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="node is needed to run the Worker")

_URLS = {
    "https://status.claude.com/api/v2/summary.json": "anthropic_summary.json",
    "https://status.openai.com/api/v2/summary.json": "openai_summary.json",
    "https://status.mistral.ai/": "mistral_root.html",
    "https://status.openrouter.ai/": "openrouter_root.html",
    "https://status.deepseek.com/": "deepseek_root.html",
}

_HARNESS = """
import {{ readFileSync }} from "node:fs";
const mod = await import({worker});
const bodies = {bodies};
globalThis.fetch = async (url) => {{
  if (!(url in bodies)) throw new Error("host unreachable: " + url);
  const b = bodies[url];
  if (b === null) return {{ ok: false, text: async () => "" }};
  return {{ ok: true, text: async () => b }};
}};
const doc = await mod.build("2026-09-04T13:00:00Z");
process.stdout.write(JSON.stringify({{ doc, invalid: mod.validate(doc) }}));
"""


def _run(bodies: dict[str, str | None]) -> dict:
    # as_uri(), not str(): node's ESM loader reads a bare Windows path as a URL
    # and rejects "D:" as an unsupported scheme. file:/// works on both.
    script = _HARNESS.format(worker=json.dumps(WORKER.as_uri()), bodies=json.dumps(bodies))
    out = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True, text=True, encoding="utf-8", timeout=60, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _today() -> dict[str, str | None]:
    return {url: (FIX / name).read_text(encoding="utf-8") for url, name in _URLS.items()}


def _states(doc: dict) -> dict[str, str]:
    return {
        n: f"{p['realtime']}/{p['batch'] if p['batch'] is not None else '-'}"
        for n, p in doc["providers"].items()
    }


# ── Against the pages as they really are ────────────────────────────────────

def test_todays_pages_all_read_as_operational():
    r = _run(_today())
    assert r["invalid"] is None, r["invalid"]
    assert _states(r["doc"]) == {
        "anthropic": "operational/operational",
        "openai": "operational/operational",
        "mistral": "operational/operational",
        "openrouter": "operational/-",
        "deepseek": "operational/-",
        # Nothing to read, permanently. Not a failure — a fact. Keyed
        # `gemini` because that is the key store's name for Google.
        "gemini": "unknown/unknown",
    }


def test_anthropic_says_so_when_one_component_covers_both_modes():
    """The UI must not imply it read realtime and batch independently."""
    doc = _run(_today())["doc"]
    assert doc["providers"]["anthropic"]["combined"] is True
    assert "combined" not in doc["providers"]["openai"]


def test_google_is_marked_unreadable():
    doc = _run(_today())["doc"]
    assert doc["providers"]["gemini"]["readable"] is False
    assert doc["providers"]["gemini"]["source"].startswith("https://")


def test_providers_without_a_batch_path_carry_no_batch_reading():
    """`null`, not `unknown`. OpenRouter and DeepSeek have no batch path in
    Libyx at all (`supports_batch`), and a row saying we could not read one
    would be inventing a mode."""
    doc = _run(_today())["doc"]
    assert doc["providers"]["openrouter"]["batch"] is None
    assert doc["providers"]["deepseek"]["batch"] is None


#: The one name that differs between the key store and the Python pipeline.
#: keychain.rs documents the split and says not to collapse it.
_ACCOUNT_TO_PYTHON = {"gemini": "google"}


def test_the_worker_and_the_app_agree_on_who_can_batch():
    """A `batch` field where `supports_batch` says no would put a row on screen
    for a mode the app cannot run."""
    from app.batch_providers import supports_batch
    doc = _run(_today())["doc"]
    for name, p in doc["providers"].items():
        if name == "gemini":
            continue  # unreadable, so its batch field says nothing either way
        python_name = _ACCOUNT_TO_PYTHON.get(name, name)
        assert (p["batch"] is not None) == supports_batch(python_name), name


def test_the_worker_keys_providers_by_the_apps_key_store_namespace():
    """The Worker's provider names are matched against the ACCOUNT names in
    `keychain.rs`, and that namespace calls Google `gemini` while the Python
    side calls the same provider `google` — keychain.rs's own comment says not
    to fix either side into agreement. A `google` key in the feed would never
    match a user and the row would silently never appear, which is exactly what
    the first version of this Worker did.
    """
    keychain = (ROOT / "src-tauri" / "src" / "keychain.rs").read_text(encoding="utf-8")
    block = keychain[keychain.index("const PROVIDERS:"):]
    block = block[: block.index("];")]
    accounts = set(re.findall(r'\("([a-z_]+)",', block))

    doc = _run(_today())["doc"]
    assert set(doc["providers"]) <= accounts, (
        f"feed names not in the key store: {sorted(set(doc['providers']) - accounts)}")
    assert "gemini" in doc["providers"]
    assert "google" not in doc["providers"]


def test_the_canary_expects_the_names_the_worker_emits():
    """`scripts/check_status_json.py` runs on a bare runner and cannot import
    anything, so its provider list is a hand-written copy — and a copy that
    said `google` failed a deploy against a perfectly good file."""
    canary = (ROOT / "scripts" / "check_status_json.py").read_text(encoding="utf-8")
    block = canary[canary.index("EXPECTED = {"):]
    expected = set(re.findall(r'"([a-z]+)"', block[: block.index("}")]))
    doc = _run(_today())["doc"]
    assert expected == set(doc["providers"]), (
        f"canary expects {sorted(expected)}, worker emits {sorted(doc['providers'])}")


def test_every_status_provider_has_a_display_name():
    """A provider with no entry in `providerDisplayName` renders as its raw
    lowercase key in the panel — which is how `openrouter` and `google` were
    found."""
    ts = (ROOT / "src" / "main.ts").read_text(encoding="utf-8")
    fn = ts[ts.index("function providerDisplayName("):]
    fn = fn[: fn.index("\n}\n")]
    doc = _run(_today())["doc"]
    for name in doc["providers"]:
        assert f"{name}:" in fn, f"{name} has no display name"


# ── Against the pages breaking. The half that matters. ──────────────────────
#
# Driven by `workers/status/check.mjs` rather than restated here: CI gates the
# deploy on that script (node only, no Python stack to install), and two copies
# of the same expectations is how one of them quietly stops being true.


def test_every_matcher_fails_to_unknown_and_never_to_operational():
    out = subprocess.run(
        ["node", str(ROOT / "workers" / "status" / "check.mjs")],
        capture_output=True, text=True, encoding="utf-8", timeout=60, cwd=ROOT)
    assert out.returncode == 0, out.stdout + out.stderr
    # A script that asserted nothing would also exit 0.
    assert out.stdout.count("ok ") >= 11, out.stdout
    assert "FAIL" not in out.stdout


def test_the_config_declares_no_cron_that_does_not_fire():
    """A `[triggers]` block here would be a lie with consequences.

    Cloudflare never delivered a scheduled event to this Worker — measured at
    both five-minute and one-minute schedules, with the schedule confirmed
    registered and the script exporting `scheduled` throughout. The read path
    is the only writer, and a cron line left in the config is exactly what
    would persuade the next reader that the read-path rebuild is redundant.
    """
    toml = (ROOT / "workers" / "status" / "wrangler.toml").read_text(encoding="utf-8")
    live = [ln for ln in toml.splitlines() if not ln.lstrip().startswith("#")]
    assert not any("[triggers]" in ln or "crons" in ln for ln in live), (
        "a schedule is declared again — if Cloudflare now delivers it, say so "
        "here and in the comment that replaced it")


def test_the_scheduled_handler_is_kept_anyway():
    """Dormant and correct. Removing it would make re-adding a cron a silent
    no-op, which is a worse trap than the one just removed."""
    src = WORKER.read_text(encoding="utf-8")
    assert "async scheduled(" in src


def test_the_worker_refuses_to_publish_a_file_that_fails_its_own_check():
    """`check_news_json.py` works because CI sits between a human and
    production. Here the only author is the Worker, so the gate has to be
    inside it and has to refuse the write."""
    src = WORKER.read_text(encoding="utf-8")
    refresh = src[src.index("async function refresh("):]
    refresh = refresh[: refresh.index("\n}")]
    assert "validate(doc)" in refresh
    assert "not writing" in refresh
    assert refresh.index("validate(doc)") < refresh.index("put(")


def test_the_worker_never_carries_a_previous_value_forward():
    """The one rule. A stale `operational` is worse than no feature."""
    src = WORKER.read_text(encoding="utf-8")
    build = src[src.index("export async function build("):]
    build = build[: build.index("\n}")]
    assert "UNKNOWN" in build
    # There is no read-back of the old KV value anywhere in the assembly path.
    assert "get(KV_KEY)" not in build
