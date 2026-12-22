"""scripts/diag/cf_measure.py — the classifier and the CSV bookkeeping.

The network half is four GraphQL queries whose shapes were validated live in
session 341 (docs/MEASUREMENT_INVESTIGATION.md §5). What can go wrong
silently is the sorting: an auto-update counted as a new install, a bot as a
person, a range response as a download. Those rules live in pure functions
and are pinned here with rows shaped exactly like Cloudflare's replies.
"""
from __future__ import annotations

import datetime as dt
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diag"))
import cf_measure as m  # type: ignore[import-not-found]  # noqa: E402

DL = "downloads.libyx.app"
SITE = "libyx.app"
CHROME_WIN = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/152.0.0.0 Safari/537.36"
CHROME_MAC = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/151.0.0.0 Safari/537.36"
GPTBOT = "Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; GPTBot/1.4; +https://openai.com/gptbot)"
UPDATER = "tauri-plugin-updater/2.10.1"


def row(host, path, ua, status=200, count=1, si=1):
    return {"count": count, "avg": {"sampleInterval": si},
            "dimensions": {"clientRequestHTTPHost": host, "clientRequestPath": path,
                           "userAgent": ua, "edgeResponseStatus": status}}


def test_browser_downloads_split_by_platform_and_arch():
    out = m.classify_day([
        row(DL, "/Libyx_0.3.9_aarch64.dmg", CHROME_MAC),
        row(DL, "/Libyx_0.3.9_x64.dmg", CHROME_MAC, count=2),
        row(DL, "/Libyx_0.3.9_x64-setup.exe", CHROME_WIN, count=3),
    ])
    assert (out["dl_mac_arm"], out["dl_mac_intel"], out["dl_win"]) == (1, 2, 3)
    assert out["autoupd_mac"] == out["autoupd_win"] == out["dl_bot"] == 0


def test_updater_fetching_a_binary_is_an_auto_update_not_an_install():
    # Windows auto-update pulls the SAME x64-setup.exe a new user downloads —
    # the User-Agent is the only thing that tells them apart.
    out = m.classify_day([
        row(DL, "/Libyx_0.3.9_x64-setup.exe", UPDATER, count=6),
        row(DL, "/Libyx_0.3.9_aarch64.app.tar.gz", UPDATER),
    ])
    assert out["autoupd_win"] == 6 and out["autoupd_mac"] == 1
    assert out["dl_win"] == out["dl_mac_arm"] == 0


def test_bots_and_range_responses_are_kept_apart():
    out = m.classify_day([
        row(DL, "/Libyx_0.3.9_aarch64.dmg", GPTBOT),
        row(DL, "/Libyx_0.3.9_x64-setup.exe", "curl/8.7.1"),        # seen live 2026-09-02
        row(DL, "/Libyx_0.3.8_x64-setup.exe", "", count=2),          # empty UA, seen live too
        row(DL, "/Libyx_0.3.9_x64-setup.exe", CHROME_WIN, status=206, count=4),
        row(DL, "/Libyx_0.3.9_x64-setup.exe", CHROME_WIN, status=200),
    ])
    assert out["dl_bot"] == 4
    assert out["dl_206"] == 4
    assert out["dl_win"] == 1


def test_scanner_noise_on_the_download_host_counts_nowhere():
    out = m.classify_day([
        row(DL, "/.env", CHROME_WIN, status=404, count=21),
        row(DL, "/wp-includes/wlwmanifest.xml", CHROME_WIN, status=404),
        row(DL, "/", CHROME_WIN, status=401),
        row(DL, "/robots.txt", GPTBOT, status=404),
    ])
    assert all(out[k] == 0 for k in out if k != "sample_max")


def test_updater_polls_need_the_updater_ua_and_site_traffic_is_ignored():
    out = m.classify_day([
        row(SITE, "/updates/latest.json", UPDATER, count=29),
        row(SITE, "/updates/latest.json", CHROME_WIN, count=15),   # crawlers, my browser
        row(SITE, "/", CHROME_WIN, count=287),
        row(SITE, "/news.json", "Libyx/0.3.9", count=21),         # counted via IPs, not here
    ])
    assert out["updater_polls"] == 29
    assert out["dl_win"] == out["dl_mac_arm"] == 0


def test_a_browser_fetching_the_updater_tarball_is_not_an_install():
    out = m.classify_day([row(DL, "/Libyx_0.3.9_aarch64.app.tar.gz", CHROME_MAC)])
    assert out["dl_mac_arm"] == 0 and out["autoupd_mac"] == 0


def test_sample_max_is_the_worst_sampling_seen():
    out = m.classify_day([
        row(DL, "/Libyx_0.3.9_x64.dmg", CHROME_MAC, si=1),
        row(DL, "/", CHROME_WIN, status=404, si=10),
    ])
    assert out["sample_max"] == 10


def test_distinct_ips_dedupes_and_never_returns_addresses():
    rows = [
        {"count": 3, "dimensions": {"clientIP": "203.0.113.1", "userAgent": "Libyx/0.3.9"}},
        {"count": 1, "dimensions": {"clientIP": "203.0.113.1", "userAgent": "Libyx/0.3.9"}},
        {"count": 2, "dimensions": {"clientIP": "203.0.113.2", "userAgent": "Libyx/0.3.9"}},
        {"count": 1, "dimensions": {"clientIP": "203.0.113.3", "userAgent": "Libyx/0.3.8"}},
    ]
    n, per_ua = m.distinct_ips(rows)
    assert n == 3
    assert per_ua == Counter({"Libyx/0.3.9": 2, "Libyx/0.3.8": 1})
    assert "203.0.113" not in repr((n, per_ua))


def test_versions_string_strips_prefix_and_sorts_by_count():
    assert m.format_versions(Counter({"Libyx/0.3.8": 1, "Libyx/0.3.9": 12})) == "0.3.9:12;0.3.8:1"
    assert m.format_versions(Counter()) == ""


def test_days_to_fill_backfills_only_missing_days_before_today():
    today = dt.date(2026, 9, 3)
    existing = {"2026-09-01": {}, "2026-08-30": {}}
    got = m.days_to_fill(existing, today, None, backfill=4)
    assert got == [dt.date(2026, 8, 31), dt.date(2026, 9, 2)]
    assert m.days_to_fill(existing, today, dt.date(2026, 9, 1), backfill=4) == [dt.date(2026, 9, 1)]


def test_csv_round_trip_is_sorted_and_idempotent(tmp_path):
    p = tmp_path / "m.csv"
    rows = {"2026-09-02": {"date": "2026-09-02", "dl_win": 2, "versions": "0.3.9:12"},
            "2026-09-01": {"date": "2026-09-01", "dl_win": 8}}
    m.write_csv(p, rows)
    back = m.read_csv(p)
    assert list(back) == ["2026-09-01", "2026-09-02"]
    assert back["2026-09-02"]["dl_win"] == "2"
    assert back["2026-09-01"]["versions"] == ""
    assert p.read_text(encoding="utf-8").splitlines()[0] == ",".join(m.COLUMNS)


def test_main_refuses_to_run_without_a_token(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv("CLOUDFLARE_ANALYTICS_TOKEN", raising=False)
    assert m.main(["--dry-run", "--csv", str(tmp_path / "out.csv")]) == 2
    assert "CLOUDFLARE_ANALYTICS_TOKEN" in capsys.readouterr().err


def test_main_will_not_default_the_csv_into_the_repo(capsys):
    """--csv has no default any more. The rows carry download counts, updater
    polls and distinct-IP totals, and the old default wrote them to a file
    inside the repository, which a public repo would then publish (D-610)."""
    with pytest.raises(SystemExit):
        m.main(["--dry-run"])
    assert "--csv" in capsys.readouterr().err


def test_graphql_error_message_does_not_echo_variables(monkeypatch):
    class FakeResp:
        def __init__(self, body): self._b = body
        def read(self): return self._b
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=0):
        return FakeResp(b'{"errors":[{"message":"zone cannot request data older than 1w1d"}]}')

    monkeypatch.setattr(m.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(m.CloudflareError) as ei:
        m.graphql("tok", "query{}", {"start": "SECRET-MARKER"})
    assert "older than" in str(ei.value)
    assert "SECRET-MARKER" not in str(ei.value)
