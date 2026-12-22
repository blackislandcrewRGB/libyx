"""Stage 3: the arms that survived, scored the only way that decides shipping —
estimated DOLLARS against the bill.

Why this stage exists rather than stopping at token accuracy: main.ts derives
output from input (`outputToks = inputToks * OUTPUT_EXPANSION * ...`), so any
change to the input term propagates into the output term and into the price.
An arm that predicts input better can still quote worse. That coupling is the
"compensator" the code comments describe, and it is why item 5 was gated on a
dollar measurement.

Priced with app/pricing.py — the app's own rate table — rather than a
re-implementation of the frontend's RATES, so the comparison cannot drift on a
transcription error.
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

from app.pricing import compute_cost_usd, has_unpriced_usage, normalize_model_name

# WORK_DIR the way the app resolves it (app/paths.py) rather than one
# machine's absolute path — LIBYX_WORK_DIR still overrides (D-610).
W = work_dir()
ENC = tiktoken.get_encoding("o200k_base")
TPC, OUT_EXP, SYS_TOKS, CPC = 0.33, 1.284, 2740, 22_000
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


def is_skipped(n, sk):
    return any(n == s or n.endswith("/" + s) for s in sk)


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
    cost = s.get("cost_usd")
    if len(u) != 1 or not cost:
        continue
    prompt = s_field(u, "prompt_tokens", "prompt_tokens_batch",
                     "prompt_tokens_long", "prompt_tokens_long_batch")
    completion = s_field(u, "completion_tokens", "completion_tokens_batch",
                         "completion_tokens_long", "completion_tokens_long_batch")
    if prompt <= 0 or completion <= 0:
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
    sk = set(s.get("skipped_chapters") or [])
    sent = {n: b for n, b in docs.items() if not is_skipped(n, sk) and b not in out}
    if not sent:
        continue
    base = sum(len(b) for b in sent.values())
    raw = "".join(b.decode("utf-8", "replace") for b in sent.values())
    model = s.get("model")
    if has_unpriced_usage(u):
        continue
    rows.append({
        "id": d.name, "fam": family(model), "model": model,
        "batch": s.get("mode") == "batch",
        "base": base, "tok": len(ENC.encode(raw)),
        "proxy": max(1, round(base / CPC)),
        "prompt": prompt, "completion": completion, "cost": float(cost),
    })

print(f"priced, single-bucket translate runs: {len(rows)}")

# Measured output density on this corpus, for the decoupled arms.
OUT_TPC = statistics.median(r["completion"] / r["base"] for r in rows)
print(f"measured output tok/char: {OUT_TPC:.3f}  "
      f"(today's effective constant: {TPC * OUT_EXP:.3f})\n")


def price(row, in_toks, out_toks):
    """Dollars for a synthetic usage block, via the app's own price table."""
    key = normalize_model_name(row["model"]) or row["model"]
    ch = row["proxy"]
    usage = {key: {
        "prompt_tokens": 0 if row["batch"] else int(in_toks),
        "completion_tokens": 0 if row["batch"] else int(out_toks),
        "prompt_tokens_batch": int(in_toks) if row["batch"] else 0,
        "completion_tokens_batch": int(out_toks) if row["batch"] else 0,
        "cache_creation_input_tokens": int(ch * SYS_TOKS * 0.46),
        "cache_read_input_tokens": int(ch * SYS_TOKS),
    }}
    try:
        return compute_cost_usd(usage)
    except Exception:
        return None


def arm_coupled(r, in_fn):
    i = in_fn(r)
    return price(r, i, i * OUT_EXP)


def arm_decoupled(r, in_fn):
    return price(r, in_fn(r), r["base"] * OUT_TPC)


IN_A = lambda r: r["base"] * TPC
IN_D = lambda r: r["tok"] + r["proxy"] * SYS_TOKS
IN_F = lambda r: r["base"] * TPC + r["proxy"] * SYS_TOKS

ARMS = {
    "A today (const, coupled out)":   lambda r: arm_coupled(r, IN_A),
    "C item5 raw (exact, coupled)":   lambda r: arm_coupled(r, lambda x: x["tok"]),
    "D exact+proxy, coupled out":     lambda r: arm_coupled(r, IN_D),
    "D2 exact+proxy, decoupled out":  lambda r: arm_decoupled(r, IN_D),
    "F const+proxy, coupled out":     lambda r: arm_coupled(r, IN_F),
    "F2 const+proxy, decoupled out":  lambda r: arm_decoupled(r, IN_F),
    "A2 today input, decoupled out":  lambda r: arm_decoupled(r, IN_A),
}


def score(fn, subset):
    errs, ratios = [], []
    for r in subset:
        p = fn(r)
        if p and p > 0 and r["cost"] > 0:
            errs.append(abs(math.log(p / r["cost"])))
            ratios.append(p / r["cost"])
    if not errs:
        return None
    return (statistics.median(errs), statistics.median(ratios),
            sum(1 for x in ratios if x < 1.0), len(ratios))


def table(subset, title):
    print(f"\n{title} (n={len(subset)})")
    print(f"  {'arm':32} {'median|log|':>11} {'est/bill':>9} {'under':>9}")
    scored = {k: score(v, subset) for k, v in ARMS.items()}
    best = min((k for k, v in scored.items() if v), key=lambda k: scored[k][0])
    for name, sc in scored.items():
        if not sc:
            continue
        e, ratio, under, n = sc
        print(f"  {name:32} {e:>11.3f} {ratio:>9.3f} {under:>5}/{n}"
              f"{'  <-- best' if name == best else ''}")


table(rows, "ESTIMATED DOLLARS vs BILLED — ALL RUNS")
for fam in sorted({r["fam"] for r in rows}):
    sub = [r for r in rows if r["fam"] == fam]
    if len(sub) >= 4:
        table(sub, fam)


# ── The result the per-family tables imply ─────────────────────────────────
# Today's global constants score best on Mistral, which is 26 of 53 runs. On
# every other family some other arm is 2-3x better. What does per-family
# selection buy, and what does it cost in under-quoting?
print("\n\n=== per-family arm selection vs one global setting ===")
BEST = {}
for fam in sorted({r["fam"] for r in rows}):
    sub = [r for r in rows if r["fam"] == fam]
    if len(sub) < 4:
        continue
    scored = {k: score(v, sub) for k, v in ARMS.items()}
    BEST[fam] = min((k for k, v in scored.items() if v),
                    key=lambda k: scored[k][0])
print("  chosen arm per family:")
for f, a in BEST.items():
    print(f"    {f:10} -> {a}")

errs, ratios = [], []
for r in rows:
    arm = BEST.get(r["fam"])
    if not arm:
        continue
    p = ARMS[arm](r)
    if p and p > 0:
        errs.append(abs(math.log(p / r["cost"])))
        ratios.append(p / r["cost"])
today = score(ARMS["A today (const, coupled out)"], rows)
print(f"\n  today, one global setting : median|log| {today[0]:.3f}   "
      f"est/bill {today[1]:.3f}   under {today[2]}/{today[3]}")
print(f"  per-family selection      : median|log| "
      f"{statistics.median(errs):.3f}   est/bill "
      f"{statistics.median(ratios):.3f}   under "
      f"{sum(1 for x in ratios if x < 1.0)}/{len(ratios)}")
print("\n  NOTE: the per-family arms are chosen on the SAME runs that score")
print("  them, on n=6-8 for four of five families. That is an upper bound,")
print("  not a shippable number — it needs a hold-out before anyone believes")
print("  it. Reported because the SPREAD it exposes is the real finding.")
