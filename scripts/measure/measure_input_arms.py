"""Stage 2: if exact token counting loses, what is actually missing?

Stage 1 said an exact count of the book is a WORSE predictor of billed input
than `chars x 0.33` overall, and the loss is concentrated on Mistral — the
family with effectively no prompt caching, where the system prefix is re-sent
in full on every request. That is the signature of a missing PER-REQUEST term,
not a mis-sized per-character one.

Arms measured against billed prompt_tokens:
  A  chars x 0.33                          today
  B  chars x <recalibrated>                the cheapest possible change
  C  tiktoken(markup)                      item 5 as proposed
  D  tiktoken(markup) + proxy x 2740       item 5 + the per-request term
  E  tiktoken(markup) + real_calls x 2740  ORACLE: the request count known
  F  chars x 0.33 + proxy x 2740           per-request term alone

E cannot ship — `calls` is an outcome, not something the quote can know. It is
here to separate "the token count was wrong" from "the request count was
wrong", which is the whole question.
"""
import json
import math
import statistics
import zipfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tiktoken

from app.paths import work_dir  # noqa: E402
from lxml import html as LH

# WORK_DIR the way the app resolves it (app/paths.py) rather than one
# machine's absolute path — LIBYX_WORK_DIR still overrides (D-610).
W = work_dir()
ENC = tiktoken.get_encoding("o200k_base")
TPC = 0.33
SYSTEM_PROMPT_TOKS = 2740          # src/main.ts:670
CHARS_PER_CHAPTER = 22_000         # src/main.ts:1051
DOC_EXT = (".xhtml", ".html", ".htm", ".xml")
NOT_CONTENT = ("container.xml", "toc.ncx", "content.opf")


def family(model):
    m = (model or "").lower()
    for k, f in (("claude", "anthropic"), ("gemini", "google"),
                 ("mistral", "mistral"), ("deepseek", "deepseek")):
        if k in m:
            return f
    return "openai" if m.startswith(("gpt", "o3")) else "other"


def s_field(u, *names):
    return sum(int(b.get(n, 0) or 0) for b in u.values() for n in names)


def is_skipped(n, skipped):
    return any(n == s or n.endswith("/" + s) for s in skipped)


rows = []
for d in sorted(W.iterdir()):
    ps, src, ch = (d / "production_summary.json", d / "source.epub",
                   d / "chapters")
    if not (ps.exists() and src.exists() and ch.is_dir()):
        continue
    try:
        s = json.loads(ps.read_text())
    except Exception:
        continue
    if s.get("kind") != "translate":
        continue
    u = s.get("usage_by_model") or {}
    if len(u) != 1 or not s.get("cost_usd"):
        continue
    prompt = s_field(u, "prompt_tokens", "prompt_tokens_batch",
                     "prompt_tokens_long", "prompt_tokens_long_batch")
    calls = s_field(u, "calls")
    if prompt <= 0:
        continue
    try:
        z = zipfile.ZipFile(src)
        docs = {n: z.read(n) for n in z.namelist()
                if n.lower().endswith(DOC_EXT)
                and not n.lower().endswith(NOT_CONTENT)}
    except Exception:
        continue
    if not docs:
        continue
    out = {p.read_bytes() for p in ch.glob("*.xhtml")}
    skipped = set(s.get("skipped_chapters") or [])
    sent = {n: b for n, b in docs.items()
            if not is_skipped(n, skipped) and b not in out}
    if not sent:
        continue

    base = sum(len(b) for b in sent.values())
    raw = "".join(b.decode("utf-8", "replace") for b in sent.values())
    rows.append({
        "id": d.name, "fam": family(s.get("model")), "mode": s.get("mode"),
        "base": base, "prompt": prompt, "calls": calls,
        "tok": len(ENC.encode(raw)),
        "proxy": max(1, round(base / CHARS_PER_CHAPTER)),
    })

# Recalibrated constant = the corpus median of prompt_tokens / chars.
RECAL = statistics.median(r["prompt"] / r["base"] for r in rows)

ARMS = {
    "A chars x 0.33 (today)":      lambda r: r["base"] * TPC,
    f"B chars x {RECAL:.3f} (recal)": lambda r: r["base"] * RECAL,
    "C tiktoken (item 5)":         lambda r: r["tok"],
    "D tiktoken + proxy x 2740":   lambda r: r["tok"] + r["proxy"] * SYSTEM_PROMPT_TOKS,
    "E tiktoken + REAL calls":     lambda r: r["tok"] + r["calls"] * SYSTEM_PROMPT_TOKS,
    "F chars x 0.33 + proxy":      lambda r: r["base"] * TPC + r["proxy"] * SYSTEM_PROMPT_TOKS,
}


def score(fn, subset):
    errs, ratios = [], []
    for r in subset:
        p, a = fn(r), r["prompt"]
        if p > 0 and a > 0:
            errs.append(abs(math.log(p / a)))
            ratios.append(p / a)
    return (statistics.median(errs), statistics.median(ratios),
            sum(1 for x in ratios if x < 1.0), len(subset))


def table(subset, title):
    print(f"\n{title} (n={len(subset)})")
    print(f"  {'arm':30} {'median|log|':>11} {'ratio':>7} {'under':>8}")
    best = min(ARMS, key=lambda k: score(ARMS[k], subset)[0])
    for name, fn in ARMS.items():
        e, ratio, under, n = score(fn, subset)
        mark = "  <-- best" if name == best else ""
        print(f"  {name:30} {e:>11.3f} {ratio:>7.3f} {under:>4}/{n}{mark}")


table(rows, "ALL RUNS — predicting billed prompt_tokens")
for fam in sorted({r["fam"] for r in rows}):
    sub = [r for r in rows if r["fam"] == fam]
    if len(sub) >= 3:
        table(sub, fam)

print("\n\n=== how far off is the request-count proxy itself? ===")
pr = [r["proxy"] / r["calls"] for r in rows if r["calls"]]
print(f"  proxy/real-calls  median {statistics.median(pr):.3f}   "
      f"n={len(pr)}   (1.0 = perfect)")
for fam in sorted({r["fam"] for r in rows}):
    sub = [r["proxy"] / r["calls"] for r in rows
           if r["fam"] == fam and r["calls"]]
    if len(sub) >= 3:
        print(f"    {fam:10} median {statistics.median(sub):.3f}  n={len(sub)}")
