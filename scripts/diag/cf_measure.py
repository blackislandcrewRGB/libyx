#!/usr/bin/env python3
"""Daily download / active-install measurement from Cloudflare zone analytics.

Background: docs/MEASUREMENT_INVESTIGATION.md (session 341). Cloudflare already
logs every edge request for libyx.app and downloads.libyx.app (both proxied),
but on the Free plan the log is queryable for at most ONE day per query and is
gone after EIGHT days. This script copies yesterday's page into our own book
before it is torn out: one CSV row per UTC calendar day.

The CSV is NOT kept in this repository and neither is a workflow that appends
to one. Download counts, updater polls and distinct-IP totals are a public
portrait of who is using the app, and a public repo would publish them nightly
(D-610). Pass --csv with a path outside the repo; there is no default.

What a row carries (all counts, nothing identifying):

  dl_mac_arm / dl_mac_intel / dl_win   browser-UA downloads of .dmg / .exe
                                       (status 200) — the "new install" proxy
  autoupd_mac / autoupd_win            the same files fetched by the updater UA
  dl_bot                               binaries fetched by crawlers/scanners
  dl_206                               range responses (resumed/partial)
  updater_polls                        hits on /updates/latest.json, updater UA
  active_ips                           DISTINCT client IPs behind those polls
  news_ips                             distinct IPs behind /news.json, Libyx UA
  versions                             "0.3.9:12;0.3.8:1" — distinct IPs per
                                       app version (news.json UA), ≥ 0.3.9 only
  zone_req / zone_uniq                 whole-zone requests / unique IPs
                                       (httpRequests1dGroups, 365 d retention)
  sample_max                           largest sampleInterval seen — 1 is exact,
                                       10 means Cloudflare estimated ×10

Privacy: client IPs are requested as a GraphQL dimension so that DISTINCT ones
can be counted, then dropped. They never reach the CSV, the log, or an
exception message. The updater request itself carries no version (see the
investigation, §0.3) — the version comes from the news.json User-Agent.

Usage:
    CLOUDFLARE_ZONE_ID=... CLOUDFLARE_ANALYTICS_TOKEN=... \
        python3 scripts/diag/cf_measure.py \
        --csv ~/libyx-metrics.csv [--date YYYY-MM-DD] [--backfill N] [--dry-run]

Default: fill every missing day among the last 7 (the retention window minus
a safety day), so a missed run heals itself on the next one. Stdlib only.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

GRAPHQL_URL = "https://api.cloudflare.com/client/v4/graphql"
ZONE_ID = os.environ.get("CLOUDFLARE_ZONE_ID", "")
DOWNLOAD_HOST = "downloads.libyx.app"
LATEST_PATH = "/updates/latest.json"
NEWS_PATH = "/news.json"
UPDATER_UA_PREFIX = "tauri-plugin-updater"
APP_UA_PREFIX = "Libyx/"
# Free plan: data older than 8 days is refused. Seven keeps a day of slack.
BACKFILL_DAYS = 7

BOT_RE = re.compile(r"bot|crawl|spider|GPTBot|ChatGPT|Xpanse|scan|curl|python-requests|wget", re.I)
BINARY_RE = re.compile(r"^/Libyx_[^/]+_(aarch64|x64)(\.dmg|\.app\.tar\.gz|-setup\.exe)$")

COLUMNS = [
    "date",
    "dl_mac_arm", "dl_mac_intel", "dl_win",
    "autoupd_mac", "autoupd_win",
    "dl_bot", "dl_206",
    "updater_polls", "active_ips",
    "news_ips", "versions",
    "zone_req", "zone_uniq",
    "sample_max",
]

# ── GraphQL ────────────────────────────────────────────────────────────────

Q_DAY = """
query($zid:String!,$start:Time!,$end:Time!){ viewer { zones(filter:{zoneTag:$zid}) {
  httpRequestsAdaptiveGroups(limit: 2000, filter:{datetime_geq:$start, datetime_lt:$end,
    OR:[{clientRequestPath:"%s"},{clientRequestPath:"%s"},{clientRequestHTTPHost:"%s"}]}) {
    count avg { sampleInterval }
    dimensions { clientRequestHTTPHost clientRequestPath userAgent edgeResponseStatus }
} } } }""" % (LATEST_PATH, NEWS_PATH, DOWNLOAD_HOST)

# IPs are a dimension here only so distinct ones can be counted; see module doc.
Q_IPS = """
query($zid:String!,$start:Time!,$end:Time!,$path:String!,$ua:String!){ viewer { zones(filter:{zoneTag:$zid}) {
  httpRequestsAdaptiveGroups(limit: 5000, filter:{datetime_geq:$start, datetime_lt:$end,
    clientRequestPath:$path, userAgent_like:$ua}) {
    count dimensions { clientIP userAgent }
} } } }"""

Q_ZONE_DAY = """
query($zid:String!,$date:Date!){ viewer { zones(filter:{zoneTag:$zid}) {
  httpRequests1dGroups(limit: 1, filter:{date:$date}) {
    sum { requests } uniq { uniques }
} } } }"""


class CloudflareError(RuntimeError):
    pass


def graphql(token: str, query: str, variables: dict) -> dict:
    body = json.dumps({"query": query, "variables": variables}).encode()
    req = urllib.request.Request(
        GRAPHQL_URL, data=body, method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise CloudflareError(f"HTTP {e.code} from GraphQL") from None
    errors = payload.get("errors") or []
    if errors:
        # Never echo variables/results here — an error message must not carry IPs.
        raise CloudflareError("; ".join(str(e.get("message", e)) for e in errors))
    return payload["data"]


# ── Classification (pure — this is what the test covers) ───────────────────

def classify_day(rows: list[dict]) -> dict:
    """Sort one day's httpRequestsAdaptiveGroups rows into the CSV counters.

    `rows` are the raw group objects: {"count", "avg": {"sampleInterval"},
    "dimensions": {clientRequestHTTPHost, clientRequestPath, userAgent,
    edgeResponseStatus}}.
    """
    out = {k: 0 for k in COLUMNS if k not in ("date", "active_ips", "news_ips", "versions",
                                                "zone_req", "zone_uniq")}
    out["sample_max"] = 1
    for row in rows:
        n = int(row.get("count", 0))
        si = int((row.get("avg") or {}).get("sampleInterval") or 1)
        out["sample_max"] = max(out["sample_max"], si)
        d = row.get("dimensions") or {}
        host, path = d.get("clientRequestHTTPHost", ""), d.get("clientRequestPath", "")
        ua, status = d.get("userAgent", "") or "", int(d.get("edgeResponseStatus", 0))
        is_updater = ua.startswith(UPDATER_UA_PREFIX)

        if path == LATEST_PATH and is_updater:
            out["updater_polls"] += n
            continue
        if host != DOWNLOAD_HOST:
            continue
        m = BINARY_RE.match(path)
        if not m:
            continue                      # scanners, /.env probes, robots.txt …
        if status == 206:
            out["dl_206"] += n
            continue
        if status != 200:
            continue
        arch, suffix = m.group(1), m.group(2)
        if is_updater:
            out["autoupd_win" if suffix == "-setup.exe" else "autoupd_mac"] += n
            continue
        if not ua or BOT_RE.search(ua):
            out["dl_bot"] += n           # an empty UA is a script, not a person
            continue
        if suffix == ".app.tar.gz":
            continue                      # updater artefact fetched by a browser: not an install
        if suffix == "-setup.exe":
            out["dl_win"] += n
        elif arch == "aarch64":
            out["dl_mac_arm"] += n
        else:
            out["dl_mac_intel"] += n
    return out


def distinct_ips(rows: list[dict]) -> tuple[int, Counter]:
    """(distinct client IPs, distinct IPs per User-Agent). IPs are not returned."""
    ips: set[str] = set()
    per_ua: dict[str, set[str]] = {}
    for row in rows:
        d = row.get("dimensions") or {}
        ip, ua = d.get("clientIP"), d.get("userAgent") or ""
        if not ip:
            continue
        ips.add(ip)
        per_ua.setdefault(ua, set()).add(ip)
    return len(ips), Counter({ua: len(s) for ua, s in per_ua.items()})


def format_versions(per_ua: Counter) -> str:
    """Counter({"Libyx/0.3.9": 12, "Libyx/0.3.8": 1}) → "0.3.9:12;0.3.8:1" (desc)."""
    items = []
    for ua, n in per_ua.items():
        ver = ua[len(APP_UA_PREFIX):] if ua.startswith(APP_UA_PREFIX) else ua
        items.append((ver, n))
    items.sort(key=lambda t: (-t[1], t[0]))
    return ";".join(f"{v}:{n}" for v, n in items)


# ── One day end to end ─────────────────────────────────────────────────────

def measure_day(token: str, day: dt.date) -> dict:
    start = dt.datetime.combine(day, dt.time.min, tzinfo=dt.timezone.utc)
    end = start + dt.timedelta(days=1)
    var = {"zid": ZONE_ID, "start": start.isoformat().replace("+00:00", "Z"),
           "end": end.isoformat().replace("+00:00", "Z")}

    rows = graphql(token, Q_DAY, var)["viewer"]["zones"][0]["httpRequestsAdaptiveGroups"]
    row = {"date": day.isoformat(), **classify_day(rows)}

    upd = graphql(token, Q_IPS, {**var, "path": LATEST_PATH, "ua": UPDATER_UA_PREFIX + "%"})
    row["active_ips"], _ = distinct_ips(upd["viewer"]["zones"][0]["httpRequestsAdaptiveGroups"])

    news = graphql(token, Q_IPS, {**var, "path": NEWS_PATH, "ua": APP_UA_PREFIX + "%"})
    row["news_ips"], per_ua = distinct_ips(news["viewer"]["zones"][0]["httpRequestsAdaptiveGroups"])
    row["versions"] = format_versions(per_ua)

    z = graphql(token, Q_ZONE_DAY, {"zid": ZONE_ID, "date": day.isoformat()})
    groups = z["viewer"]["zones"][0]["httpRequests1dGroups"]
    row["zone_req"] = int(groups[0]["sum"]["requests"]) if groups else 0
    row["zone_uniq"] = int(groups[0]["uniq"]["uniques"]) if groups else 0
    return row


# ── CSV ────────────────────────────────────────────────────────────────────

def read_csv(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["date"]: r for r in csv.DictReader(f)}


def write_csv(path: Path, rows: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for date in sorted(rows):
            w.writerow({k: rows[date].get(k, "") for k in COLUMNS})
    tmp.replace(path)


def days_to_fill(existing: dict[str, dict], today: dt.date, explicit: dt.date | None,
                 backfill: int) -> list[dt.date]:
    if explicit:
        return [explicit]
    yesterday = today - dt.timedelta(days=1)
    wanted = [yesterday - dt.timedelta(days=i) for i in range(backfill)]
    return sorted(d for d in wanted if d.isoformat() not in existing)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", type=dt.date.fromisoformat, help="one specific UTC day (re-measures it)")
    ap.add_argument("--backfill", type=int, default=BACKFILL_DAYS, help="fill missing days among the last N")
    ap.add_argument("--csv", type=Path, required=True,
                    help="where to append the rows — a path OUTSIDE this repo")
    ap.add_argument("--dry-run", action="store_true", help="print rows, do not write")
    args = ap.parse_args(argv)

    token = os.environ.get("CLOUDFLARE_ANALYTICS_TOKEN")
    if not token:
        print("CLOUDFLARE_ANALYTICS_TOKEN is not set", file=sys.stderr)
        return 2
    if not ZONE_ID:
        print("CLOUDFLARE_ZONE_ID is not set", file=sys.stderr)
        return 2

    existing = read_csv(args.csv)
    todo = days_to_fill(existing, dt.datetime.now(dt.timezone.utc).date(), args.date, args.backfill)
    if not todo:
        print("nothing to do — every day in the window is already measured")
        return 0

    failures = 0
    for day in todo:
        try:
            row = measure_day(token, day)
        except CloudflareError as e:
            # Older than retention, or a transient API error: skip, keep going.
            print(f"{day}: skipped ({e})", file=sys.stderr)
            failures += 1
            continue
        existing[row["date"]] = row
        print(",".join(str(row[k]) for k in COLUMNS))

    if not args.dry_run:
        write_csv(args.csv, existing)
    return 1 if failures == len(todo) else 0


if __name__ == "__main__":
    sys.exit(main())
