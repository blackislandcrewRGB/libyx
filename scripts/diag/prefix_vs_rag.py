"""STEP 3 — Prefix-vs-RAG arithmetic. Decides Cluster 1 (#28 vs #10-13).

Question: per provider, is a cached stable prefix cheaper than a minimal
per-block RAG prompt sent uncached at full input rate?

Per-call cost, cached prefix : P * cache_read_rate      (plus one write of P)
Per-call cost, RAG           : R * input_rate

Break-even R = P * cache_read_rate / input_rate. A RAG prompt LARGER than the
break-even loses; smaller wins. On a provider with no cache the prefix is
re-billed at full input rate every call, so break-even R = P and RAG wins for
any R < P.

P is not one number. src/main.ts:349 models 2740 cache-read tokens per chapter
call, but _pad_system_prompt_for_cache (app/llm_cache.py:362) inflates the
prefix to the model's minimum cacheable length (app/llm_cache.py:168-227) at a
documented ~4 chars/token (:192). Both are reported.

Read-only. Rates come from app.pricing. No network.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.pricing import PRICING, normalize_model_name  # noqa: E402
from scripts.diag._common import load_records, rule  # noqa: E402

# src/main.ts:349 — "cache-read tokens per chapter call", the estimate's model.
MODELLED_PREFIX_TOKS = 2740

# app/llm_cache.py:168-227 minimum cacheable prefix, chars -> tokens at the
# module's own 4 chars/token (app/llm_cache.py:192). None = no caching (Mistral).
PAD_FLOOR_CHARS = {
    "claude-haiku-4-5-20251001": 16400,
    "claude-opus-4-8": 16400,
    "claude-sonnet-4-6": 8200,
    "claude-sonnet-5": 8200,
    "gemini/gemini-3.1-pro-preview": 8200,
    "gemini/gemini-2.5-flash": 8200,
    "gpt-5.4": 4200,
    "gpt-4.1": 4200,
    "mistral/mistral-large-latest": None,
}

# Realistic RAG prompt sizes to test: a per-block instruction header plus the
# glossary entries that actually match that block.
RAG_SIZES = (200, 400, 600, 800, 1200)


def main() -> int:
    rule("A. Observed prefix size per call (from the corpus, where measurable)")
    print("  cache_read_tokens / calls, for records where the prefix demonstrably cached.\n")
    print(f"  {'model':32s} {'calls':>6s} {'cache_read':>11s} {'tok/call':>9s}")
    observed: dict[str, list[float]] = {}
    for r in load_records():
        pu = r.pass_usage("translate") or {}
        m, calls = str(pu.get("model") or ""), int(pu.get("calls") or 0)
        cr = int(pu.get("cache_read_tokens") or 0)
        if calls > 4 and cr > 0:
            per = cr / calls
            observed.setdefault(m, []).append(per)
            print(f"  {m[:32]:32s} {calls:6d} {cr:11,d} {per:9.0f}")
    if observed:
        print("\n  median tok/call by model:")
        for m, vals in sorted(observed.items()):
            v = sorted(vals)[len(vals) // 2]
            print(f"    {m[:32]:32s} {v:8.0f}   (n={len(vals)})")

    rule("B. Break-even RAG size per provider")
    print("  R_breakeven = P * cache_read_rate / input_rate.")
    print("  A RAG prompt bigger than this LOSES to the cached prefix.\n")
    print(f"  {'model':32s} {'in $/Mtok':>10s} {'cr $/Mtok':>10s} "
          f"{'P(pad)':>7s} {'R_be(2740)':>11s} {'R_be(pad)':>10s}")
    rows = []
    for model, floor_chars in PAD_FLOOR_CHARS.items():
        p = PRICING.get(normalize_model_name(model))
        if p is None:
            print(f"  {model[:32]:32s}  -- not in PRICING --")
            continue
        pad_toks = (floor_chars // 4) if floor_chars else 0
        cr_rate = p.cache_read_per_mtok
        if cr_rate <= 0 or floor_chars is None:
            be_modelled = MODELLED_PREFIX_TOKS
            be_pad = pad_toks or MODELLED_PREFIX_TOKS
            note = "NO CACHE"
        else:
            be_modelled = MODELLED_PREFIX_TOKS * cr_rate / p.input_per_mtok
            be_pad = pad_toks * cr_rate / p.input_per_mtok
            note = ""
        rows.append((model, p, pad_toks, be_modelled, be_pad, note))
        print(f"  {model[:32]:32s} {p.input_per_mtok:10.3f} {cr_rate:10.4f} "
              f"{pad_toks:7d} {be_modelled:11.0f} {be_pad:10.0f}  {note}")

    rule("C. Per-call delta: RAG minus cached prefix (negative = RAG wins)")
    print("  USD per 1000 calls, so the numbers are readable.\n")
    hdr = "  " + f"{'model':32s}" + "".join(f"{f'R={r}':>10s}" for r in RAG_SIZES)
    print(hdr)
    for model, p, pad_toks, _bm, _bp, note in rows:
        prefix_toks = pad_toks or MODELLED_PREFIX_TOKS
        if note == "NO CACHE":
            prefix_per_call = prefix_toks * p.input_per_mtok / 1e6
        else:
            prefix_per_call = prefix_toks * p.cache_read_per_mtok / 1e6
        cells = []
        for R in RAG_SIZES:
            rag_per_call = R * p.input_per_mtok / 1e6
            cells.append(f"{(rag_per_call - prefix_per_call) * 1000:+10.3f}")
        print(f"  {model[:32]:32s}" + "".join(cells) + (f"   {note}" if note else ""))

    rule("D. Same table, but for the paths where the cache measurably does NOT fire")
    print("  app/jobs.py:4873-4879 measured: Anthropic ~90%, OpenAI ~35%,")
    print("  Mistral 0-30%, Gemini 0% (batch). On a 0%-hit path the prefix is")
    print("  re-billed at FULL input rate every call.\n")
    print(f"  {'model / path':40s}" + "".join(f"{f'R={r}':>10s}" for r in RAG_SIZES))
    for model, p, pad_toks, _bm, _bp, _note in rows:
        prefix_toks = pad_toks or MODELLED_PREFIX_TOKS
        prefix_per_call = prefix_toks * p.input_per_mtok / 1e6  # 0% hit
        cells = []
        for R in RAG_SIZES:
            rag_per_call = R * p.input_per_mtok / 1e6
            cells.append(f"{(rag_per_call - prefix_per_call) * 1000:+10.3f}")
        print(f"  {(model + ' @0% hit')[:40]:40s}" + "".join(cells))

    rule("VERDICT")
    print("  Read column R=600 (a plausible retrieved-glossary prompt):")
    print("   * negative => RAG is cheaper on that path  => #28 ALIVE there")
    print("   * positive => the cached prefix wins       => #10-13 ALIVE there")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
