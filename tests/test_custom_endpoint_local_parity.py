"""`looks_local` and its TypeScript mirror must answer the same question.

Two implementations decide whether a user-supplied endpoint is a machine the user
controls: `app/custom_endpoint.looks_local` and `customLooksLocal` in
src/main.ts. Only the TypeScript one runs — it preselects the mode in Settings —
and the mode picks `TUNING`: local means one request under a 1800 s timeout,
cloud means six under 600 s. The module's own docstring puts the stakes plainly:
a local model generates 10-55 tok/s, so an 8000-token reply legitimately takes
150-800 s, and cloud tuning "would time out every single call — this is the
difference between the local path working and not working at all".

They had drifted on `http://[::1]:11434/v1`: `urlsplit().hostname` strips the
brackets an IPv6 literal is written with, `new URL().hostname` keeps them, so the
half that runs read an IPv6 loopback as a cloud host. Both also treated Tailscale
CGNAT, MagicDNS names and a container's `host.docker.internal` as cloud, and both
accepted a *domain* beginning `10.` as LAN.

So this file holds ONE vector list and checks it twice: against the Python
function directly, and against the real TypeScript function transpiled and run in
node. A one-sided edit fails the second layer; a shared regression fails the
first. Adding an address means adding it once, here.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from app.custom_endpoint import is_plaintext_remote, looks_local

REPO = Path(__file__).resolve().parents[1]

# (url, is the endpoint on a machine the user controls?)
#
# Every "True" here is an address a user would plausibly serve a local model on;
# every "False" is a host that is genuinely someone else's, or a string that only
# looks like a private range.
LOCAL_VECTORS: list[tuple[str, bool]] = [
    # ── loopback and plain LAN ─────────────────────────────────────────────
    ("http://localhost:11434/v1", True),
    ("http://127.0.0.1:8080/v1", True),
    ("http://127.1.2.3:8080/v1", True),          # all of 127/8 is loopback
    ("http://192.168.1.50:1234/v1", True),
    ("http://10.0.0.4/v1", True),
    ("http://172.16.0.9/v1", True),
    ("http://172.31.255.1/v1", True),
    ("http://169.254.1.2:11434/v1", True),
    ("http://0.0.0.0:11434/v1", True),           # "bind all", typed as an address
    # ── IPv6 ───────────────────────────────────────────────────────────────
    # The bracket case: this is the one the two mirrors disagreed on.
    ("http://[::1]:11434/v1", True),
    ("http://[::]:11434/v1", True),
    ("http://[fd00::1]:11434/v1", True),         # unique-local
    ("http://[fc00::1]:11434/v1", True),
    ("http://[fdff:ffff::1]:11434/v1", True),
    ("http://[fe80::1]:11434/v1", True),         # link-local
    ("http://[febf::1]:11434/v1", True),
    ("http://[2001:db8::1]:11434/v1", False),    # documentation range, not a box
    ("http://[2606:4700::1111]/v1", False),      # a real public address
    # A hextet may drop leading zeros but not trailing ones, so these are
    # 0x0fd0 and 0x0fe8 — outside fc00::/7 and fe80::/10.
    ("http://[fd0::1]:11434/v1", False),
    ("http://[fe8::1]:11434/v1", False),
    # ── names the user controls ────────────────────────────────────────────
    ("http://mac-studio.local:1234/v1", True),   # mDNS
    ("http://my-box.tail1234.ts.net:11434/v1", True),   # Tailscale MagicDNS
    ("http://host.docker.internal:11434/v1", True),     # Docker Desktop
    ("http://host.containers.internal:11434/v1", True),  # Podman
    # ── Tailscale CGNAT ───────────────────────────────────────────────────
    ("http://100.64.0.1:11434/v1", True),
    ("http://100.101.102.103:11434/v1", True),
    ("http://100.127.255.254:11434/v1", True),
    ("http://100.63.255.255:11434/v1", False),   # just below the range
    ("http://100.128.0.1:11434/v1", False),      # just above it
    ("http://100.5.6.7:11434/v1", False),        # ordinary public address
    # ── ranges that only look private ─────────────────────────────────────
    ("http://172.32.0.1/v1", False),             # outside 172.16.0.0/12
    ("http://172.15.0.1/v1", False),
    ("http://192.169.1.1/v1", False),
    # A *domain* beginning with a private-range prefix is not a private address.
    ("http://10.example.com/v1", False),
    ("http://192.168.example.com/v1", False),
    ("http://127.0.0.1.nip.io/v1", False),
    ("http://localhost.attacker.example/v1", False),
    # ── real providers ────────────────────────────────────────────────────
    ("https://api.together.xyz/v1", False),
    ("https://api.groq.com/openai/v1", False),
    ("http://cheap-gpu.example.com/v1", False),
    ("https://8.8.8.8/v1", False),
    # ── not a usable URL ──────────────────────────────────────────────────
    ("", False),
    ("not a url", False),
]


# ── layer 1: the Python implementation ─────────────────────────────────────


@pytest.mark.parametrize("url,expected", LOCAL_VECTORS)
def test_python_looks_local(url: str, expected: bool) -> None:
    assert looks_local(url) is expected


def test_plaintext_remote_follows_looks_local() -> None:
    """The warning "the book text would cross the network in the clear" must not
    fire for a box the user owns — and did, for a Tailscale address, where the
    traffic is inside WireGuard."""
    assert is_plaintext_remote("http://cheap-gpu.example.com/v1") is True
    assert is_plaintext_remote("http://192.168.1.50:1234/v1") is False
    assert is_plaintext_remote("http://100.101.102.103:11434/v1") is False
    assert is_plaintext_remote("http://my-box.tail1234.ts.net:11434/v1") is False
    assert is_plaintext_remote("http://[::1]:11434/v1") is False
    assert is_plaintext_remote("https://cheap-gpu.example.com/v1") is False


# ── layer 2: the TypeScript implementation that actually runs ──────────────


_DRIVER = r"""
const fs = require("fs");
const path = require("path");
const ts = require(path.join(process.argv[2], "node_modules", "typescript"));

const src = fs.readFileSync(path.join(process.argv[2], "src/main.ts"), "utf8")
  .split(String.fromCharCode(13)).join("");  // CRLF checkout on Windows
const START = "function customLooksLocal(";
const a = src.indexOf(START);
if (a < 0) {
  console.log(JSON.stringify({ error: "customLooksLocal not found in src/main.ts" }));
  process.exit(0);
}
// Take the function up to its closing brace at column 0.
const end = src.indexOf("\n}\n", a);
if (end < 0) {
  console.log(JSON.stringify({ error: "could not find the end of customLooksLocal" }));
  process.exit(0);
}
const slice = src.slice(a, end + 3);

const URLS = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const harness = `
const OUT = {};
for (const u of URLS) OUT[u] = customLooksLocal(u);
console.log(JSON.stringify(OUT));
`;
const js = ts.transpileModule(slice + harness, {
  compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.CommonJS },
}).outputText;
eval(js);
"""


@pytest.fixture(scope="module")
def ts_answers(tmp_path_factory) -> dict[str, bool]:
    """Run the real `customLooksLocal` from src/main.ts over the vector list."""
    if shutil.which("node") is None:
        pytest.skip("node not on PATH")
    if not (REPO / "node_modules" / "typescript").is_dir():
        pytest.skip("node_modules/typescript missing — run npm install")
    work = tmp_path_factory.mktemp("looks_local")
    urls = work / "urls.json"
    urls.write_text(json.dumps([u for u, _ in LOCAL_VECTORS]), encoding="utf-8")
    driver = work / "driver.cjs"
    driver.write_text(_DRIVER, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(driver), str(REPO), str(urls)],
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "error" not in data, data["error"]
    return data


@pytest.mark.parametrize("url,expected", LOCAL_VECTORS)
def test_typescript_looks_local(ts_answers: dict[str, bool], url: str, expected: bool) -> None:
    """src/main.ts must give the same verdict as the vector list.

    This is the half that runs. If it fails while the Python layer passes, the
    mirror has drifted; fix main.ts rather than the vectors.
    """
    assert ts_answers[url] is expected


def test_the_two_implementations_agree_everywhere(ts_answers: dict[str, bool]) -> None:
    """Stated as its own assertion so a drift reads as drift, not as two failures."""
    disagree = {u: (looks_local(u), ts_answers[u])
                for u, _ in LOCAL_VECTORS if looks_local(u) is not ts_answers[u]}
    assert not disagree, (
        "looks_local (python) vs customLooksLocal (src/main.ts) — "
        f"{{url: (python, ts)}}: {disagree}"
    )


def test_the_range_list_is_spelled_out_in_both_files() -> None:
    """A cheap structural check for the ranges a vector list cannot prove absent.

    The vectors prove behaviour for the addresses they name. This asserts the
    *intent* is written down on both sides, so deleting the Tailscale range in one
    file is a red test even if someone also deleted its vector.
    """
    py = (REPO / "app" / "custom_endpoint.py").read_text(encoding="utf-8")
    ts = (REPO / "src" / "main.ts").read_text(encoding="utf-8")
    for needle in ("100.64.0.0/10", "fc00::/7", "fe80::/10", "169.254.0.0/16"):
        assert needle in py, f"app/custom_endpoint.py no longer names {needle}"
    fn = ts[ts.index("function customLooksLocal("):]
    fn = fn[:fn.index("\n}\n") + 3]
    for needle in ("100.64.0.0/10", "fc00::/7", "fe80::/10", "169.254.0.0/16"):
        assert needle in fn, f"customLooksLocal in src/main.ts no longer names {needle}"
    for needle in ("host.docker.internal", "host.containers.internal", ".ts.net"):
        assert needle in py and needle in fn, f"{needle} missing from one of the mirrors"
    # The bracket strip is the fix for the [::1] disagreement and has no vector
    # of its own beyond the IPv6 rows — name it so it cannot be "simplified" away.
    assert re.search(r'host\.startsWith\("\["\)', fn), (
        "customLooksLocal no longer strips the brackets new URL() keeps on an "
        "IPv6 literal — that is what made it disagree with Python on [::1]"
    )
