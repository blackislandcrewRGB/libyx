"""Can GPT-6 Sol and Luna ship on Libyx's OpenAI levers — and at which levels?

The measurement behind docs/GPT6_MODELS_INVESTIGATION.md §4. Same shape as
openai_effort_decisive.py (the GPT-5.6 probe, D-538): Libyx's real system
prompt, one real prose chapter, only the arm's own variable moves.

LIVE CALLS — spends money on the OpenAI key in WORK_DIR/api_keys.json. Worst
case (every call burning its whole cap) is printed by the dry run; the
expected spend is a fraction of it. Dry-run by default; `--run` spends.

WHY THE KWARGS DIFFER FROM THE OLD PROBE. litellm 1.91.3 routes `gpt-6-*`
through its GENERIC OpenAI config (its GPT-5 handling is picked by the
substring "gpt-5"), which raises UnsupportedParamsError on `reasoning_effort`
and forwards `max_tokens` verbatim. So GPT-6 cells send `max_completion_tokens`
and `allowed_openai_params=["reasoning_effort"]` — the shape the fix in the
investigation's route A would send. Arm X proves the gate is real (it must
come out red); arm M proves `max_tokens` is rejected upstream.

Arms:
  A  translate, 40 blocks, none/low/medium ×3 — does `off` run; is `low`
     still near-zero reasoning (the estimator assumes ~50 tokens, D-538);
     is `medium` distinguishable from `low` (it was not on 5.6).
  B  translate, 64 blocks, `high` ×3, cap 16 000 — does `high` survive the
     real batch size inside the cap 5.6 passed 12/12 under; its hidden share
     is the per-model OPENAI_REASONING_OUTPUT_MULT (src/main.ts:1241).
  P  polish, 64 blocks, `low` ×2 — polish is pinned to `low`
     (app/translator.py:2605); a pass that works on translate may not here.
  T  translate, 40 blocks, `none` + temperature 0.3 ×1 — is temperature
     honoured when reasoning is off (OpenAI says yes for Sol/Luna).
  U  translate, 40 blocks, `low` + temperature 0.3 ×1 — MUST be rejected:
     the control that shows T's green means something.
  M  translate, 40 blocks, `max_tokens` (not max_completion_tokens) ×1 —
     does OpenAI reject it on GPT-6 as it does on GPT-5 (D-086).
  X  the unpatched litellm call (`reasoning_effort` without
     allowed_openai_params) ×1 — MUST fail locally, zero spend.
  C  control: gpt-5.6-sol through the path that ships today, low ×2 and
     high ×2 — the same chapter, so a drift in prompt or book is visible.

Every cell is written to JSONL BEFORE it is printed.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.paths import work_dir  # noqa: E402
from openai_effort_decisive import DEFAULT_BOOK, load_blocks  # noqa: E402

# (arm, model, level, n_blocks, cap, repeats)
CELLS: list[tuple[str, str, str, int, int, int]] = []
for _m in ("gpt-6-sol", "gpt-6-luna"):
    CELLS += [
        ("A", _m, "none",   40, 16_000, 3),
        ("A", _m, "low",    40, 16_000, 3),
        ("A", _m, "medium", 40, 16_000, 3),
        ("B", _m, "high",   64, 16_000, 3),
        ("P", _m, "low",    64, 16_000, 2),
        ("T", _m, "none",   40, 16_000, 1),
        ("U", _m, "low",    40, 16_000, 1),
        ("M", _m, "low",    40, 16_000, 1),
        ("X", _m, "low",    40, 16_000, 1),
    ]
CELLS += [
    ("C", "gpt-5.6-sol", "low",  40, 16_000, 2),
    ("C", "gpt-5.6-sol", "high", 64, 16_000, 2),
]

POLISH_ARMS = {"P"}
CELL_TIMEOUT_SEC = 1200

# Not in app/pricing.py yet — OpenAI's pricing page, fetched 2026-09-26.
OUTPUT_PER_MTOK = {"gpt-6-sol": 10.00, "gpt-6-luna": 0.50, "gpt-5.6-sol": 20.00}
INPUT_PER_MTOK = {"gpt-6-sol": 2.00, "gpt-6-luna": 0.10, "gpt-5.6-sol": 4.00}


def build_kwargs(arm: str, model: str, level: str, cap: int) -> dict:
    if model.startswith("gpt-5"):
        # Today's shipped path: litellm's GPT-5 config renames max_tokens and
        # accepts reasoning_effort on its own.
        return {"model": model, "max_tokens": cap, "reasoning_effort": level}
    kw: dict = {"model": f"openai/{model}", "reasoning_effort": level,
                "allowed_openai_params": ["reasoning_effort"],
                "max_completion_tokens": cap}
    if arm in ("T", "U"):
        kw["temperature"] = 0.3
    if arm == "M":
        del kw["max_completion_tokens"]
        kw["max_tokens"] = cap
    if arm == "X":
        del kw["allowed_openai_params"]
    return kw


async def one_call(litellm, system_text: str, user_payload: str, kw: dict) -> dict:
    kw = {**kw,
          "messages": [{"role": "system", "content": system_text},
                       {"role": "user", "content": user_payload}],
          "response_format": {"type": "json_object"}}
    t0 = time.time()
    try:
        resp = await asyncio.wait_for(litellm.acompletion(**kw), timeout=CELL_TIMEOUT_SEC)
    except asyncio.TimeoutError:
        return {"ok": False, "error": "Timeout", "detail": f"no response in {CELL_TIMEOUT_SEC}s",
                "secs": round(time.time() - t0, 1)}
    except Exception as exc:                       # noqa: BLE001 — a rejection is data
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)[:300],
                "secs": round(time.time() - t0, 1)}

    usage = getattr(resp, "usage", None)
    det = getattr(usage, "completion_tokens_details", None)
    pdet = getattr(usage, "prompt_tokens_details", None)
    choice = resp.choices[0]
    text = choice.message.content or ""
    try:
        n_out = len(json.loads(text).get("translations", []))
    except Exception:                              # noqa: BLE001
        n_out = -1
    return {
        "ok": True,
        "model_echo": getattr(resp, "model", None),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "cached_tokens": getattr(pdet, "cached_tokens", None) if pdet else None,
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(det, "reasoning_tokens", None) if det else None,
        "finish_reason": getattr(choice, "finish_reason", None),
        "translations_returned": n_out,
        "visible_chars": len(text),
        "secs": round(time.time() - t0, 1),
    }


def cost(model: str, row: dict) -> float:
    return ((row.get("prompt_tokens") or 0) * INPUT_PER_MTOK[model]
            + (row.get("completion_tokens") or 0) * OUTPUT_PER_MTOK[model]) / 1e6


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", default=DEFAULT_BOOK)
    ap.add_argument("--arms", default="ABPTUMXC")
    ap.add_argument("--out", required=True, help="JSONL path, outside WORK_DIR")
    ap.add_argument("--run", action="store_true", help="actually spend money")
    args = ap.parse_args()

    cells = [c for c in CELLS if c[0] in args.arms.upper()]
    calls = sum(c[5] for c in cells)
    worst = sum(c[4] * c[5] * OUTPUT_PER_MTOK[c[1]] / 1e6 for c in cells if c[0] != "X")
    print(f"cells={len(cells)} calls={calls}  worst case ${worst:.2f}")
    if not args.run:
        for arm, model, level, nb, cap, reps in cells:
            print(f"  {arm}  {model:12s} {level:7s} blocks={nb:3d} cap={cap:6d} ×{reps}")
        print("\ndry run — pass --run to spend")
        return

    out = Path(args.out)
    if str(work_dir()) in str(out.resolve()):
        sys.exit("refusing to write results inside WORK_DIR")
    keys = json.loads((work_dir() / "api_keys.json").read_text(encoding="utf-8"))
    if not keys.get("openai"):
        sys.exit("no openai key in api_keys.json")
    os.environ["OPENAI_API_KEY"] = keys["openai"]

    from app.translator import (_build_system, _ensure_litellm,
                                build_polish_system_prompt,
                                ensure_model_costs_registered)
    litellm = _ensure_litellm()
    ensure_model_costs_registered()

    def flatten(s):
        return s[0] + s[1] if isinstance(s, tuple) else s

    system_translate = flatten(_build_system("Swedish", None, "", False, custom_instructions=""))
    system_polish = flatten(build_polish_system_prompt("Swedish", "standard", None, ""))
    print(f"system: translate={len(system_translate)} polish={len(system_polish)} chars")

    payloads: dict[int, tuple[str, str]] = {}
    for nb in sorted({c[3] for c in cells}):
        blocks, chapter = load_blocks(args.book, nb)
        payloads[nb] = (json.dumps({"blocks": blocks}, ensure_ascii=False), chapter)
        print(f"blocks={nb}: {chapter} ({len(payloads[nb][0])} chars)")

    spent = 0.0
    with out.open("w", encoding="utf-8") as fh:
        for arm, model, level, nb, cap, reps in cells:
            user_payload, chapter = payloads[nb]
            system_text = system_polish if arm in POLISH_ARMS else system_translate
            kw = build_kwargs(arm, model, level, cap)
            for rep in range(1, reps + 1):
                row = await one_call(litellm, system_text, user_payload, kw)
                row.update({"arm": arm, "model": model, "level": level, "blocks": nb,
                            "cap": cap, "rep": rep, "chapter": chapter,
                            "sent": sorted(k for k in kw if k != "model"),
                            "pass": "polish" if arm in POLISH_ARMS else "translate"})
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                if row["ok"]:
                    spent += cost(model, row)
                    tag = "BURN" if row["finish_reason"] == "length" else "ok  "
                    print(f"{tag} {arm} {model:12s} {level:7s} blk={nb:3d} #{rep} "
                          f"{row['secs']:6.1f}s reason={row['reasoning_tokens']!s:>6} "
                          f"compl={row['completion_tokens']!s:>6} "
                          f"back={row['translations_returned']:3d} [~${spent:.2f}]",
                          flush=True)
                else:
                    print(f"REJ  {arm} {model:12s} {level:7s} #{rep} "
                          f"{row['error']}: {row['detail'][:140]}", flush=True)
    print(f"\n{calls} calls → {out}   (spend ~${spent:.2f})")


if __name__ == "__main__":
    asyncio.run(main())
