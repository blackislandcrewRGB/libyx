"""Stage 1, corrected. Two fixes over the first pass:

  * `skipped_chapters` stores OPF-relative paths ("xhtml/cover.xhtml") while
    zip entries carry the container prefix ("EPUB/xhtml/cover.xhtml"). Matching
    on equality silently marked nothing as skipped and dropped 19 runs.
  * some EPUBs use .xml for content documents.

And it settles the disagreement with E3's recorded 0.574 tok/char by measuring
BOTH candidate meanings of "actual input":
  * prompt_tokens alone — what the estimator's `inputToks` term actually feeds,
    since cache reads are priced separately from the chapter proxy;
  * prompt_tokens + cache_read — total input volume the provider saw.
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
TOKENS_PER_CHAR = 0.33
DOC_EXT = (".xhtml", ".html", ".htm", ".xml")
# .xml is ambiguous — container.xml and the NCX are not content. Excluded by name.
NOT_CONTENT = ("container.xml", "toc.ncx", "content.opf")


def family(model: str) -> str:
    m = (model or "").lower()
    for key, fam in (("claude", "anthropic"), ("gemini", "google"),
                     ("mistral", "mistral"), ("deepseek", "deepseek")):
        if key in m:
            return fam
    return "openai" if m.startswith(("gpt", "o3")) else "other"


def s_field(u, *names):
    return sum(int(b.get(n, 0) or 0) for b in u.values() for n in names)


def is_skipped(zip_name: str, skipped: set[str]) -> bool:
    """`skipped_chapters` is OPF-relative; zip names carry a container prefix."""
    return any(zip_name == s or zip_name.endswith("/" + s) for s in skipped)


rows, dropped = [], {"base_mismatch": 0, "no_docs": 0, "no_usage": 0}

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
    cache_rd = s_field(u, "cache_read_input_tokens",
                       "cache_read_input_tokens_batch", "cached_tokens")
    if prompt <= 0:
        dropped["no_usage"] += 1
        continue

    try:
        z = zipfile.ZipFile(src)
        docs = {n: z.read(n) for n in z.namelist()
                if n.lower().endswith(DOC_EXT)
                and not n.lower().endswith(NOT_CONTENT)}
    except Exception:
        dropped["no_docs"] += 1
        continue
    if not docs:
        dropped["no_docs"] += 1
        continue

    out = {p.read_bytes() for p in ch.glob("*.xhtml")}
    skipped = set(s.get("skipped_chapters") or [])
    sent = {n: b for n, b in docs.items()
            if not is_skipped(n, skipped) and b not in out}
    expected = len(docs) - sum(1 for n in docs if is_skipped(n, skipped))

    if not sent or abs(len(sent) - expected) > max(1, 0.15 * expected):
        dropped["base_mismatch"] += 1
        continue

    base = sum(len(b) for b in sent.values())
    raw = "".join(b.decode("utf-8", "replace") for b in sent.values())
    try:
        text = "".join(LH.fromstring(b).text_content() for b in sent.values())
    except Exception:
        text = ""

    rows.append({
        "id": d.name, "model": s.get("model"), "fam": family(s.get("model")),
        "base": base, "prompt": prompt, "total_in": prompt + cache_rd,
        "p_const": base * TOKENS_PER_CHAR,
        "p_markup": len(ENC.encode(raw)),
        "p_text": len(ENC.encode(text)),
    })

print(f"usable runs: {len(rows)}   dropped: {dropped}\n")

# ── the E3 disagreement, settled ────────────────────────────────────────────
print("=== tok/char, by which 'actual' is meant ===")
for label, key in (("prompt_tokens only", "prompt"),
                   ("prompt + cache_read", "total_in")):
    v = [r[key] / r["base"] for r in rows]
    print(f"  {label:22} median {statistics.median(v):.3f}   "
          f"(constant is {TOKENS_PER_CHAR})")
print("\n  E3 recorded 0.574. The estimator's inputToks feeds the FIRST of")
print("  these: estimateUsd(model, inputToks, outputToks, cacheWrite,")
print("  cacheRead, batch) prices cache reads from a separate term.\n")


def logerr(p, a):
    return abs(math.log(p / a)) if p > 0 and a > 0 else None


def report(label, key, target, subset):
    errs = [e for e in (logerr(r[key], r[target]) for r in subset) if e]
    ratios = [r[key] / r[target] for r in subset]
    under = sum(1 for x in ratios if x < 1.0)
    print(f"  {label:24} median|log| {statistics.median(errs):.3f}   "
          f"median ratio {statistics.median(ratios):.3f}   "
          f"under {under}/{len(subset)}")


PREDS = (("chars x 0.33 (today)", "p_const"),
         ("tiktoken(markup)", "p_markup"),
         ("tiktoken(text)", "p_text"))

print("=== predicting prompt_tokens (what inputToks feeds) — ALL RUNS ===")
for lbl, k in PREDS:
    report(lbl, k, "prompt", rows)

for fam in sorted({r["fam"] for r in rows}):
    sub = [r for r in rows if r["fam"] == fam]
    if len(sub) < 3:
        continue
    print(f"\n{fam} (n={len(sub)})")
    for lbl, k in PREDS:
        report(lbl, k, "prompt", sub)

print(f"\n{len(rows)} runs measured. Read-only: nothing written.")
