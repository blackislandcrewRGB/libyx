"""Which litellm class does each provider's 5xx become, and is it retried?

Read-only probe. Answers the question R1 raises but does not settle: is
`BadGatewayError` the ONLY 5xx that escapes `_PROVIDER_ERRORS`, or one of
several? The tuple is matched with isinstance, so a class that is a SIBLING of
a listed type (both under `APIStatusError`) or an ANCESTOR of them (bare
`APIError`) escapes just as completely as an unrelated one.

Run: .venv/bin/python scripts/diag/probe_5xx_exception_mapping.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

import httpx  # noqa: E402
import litellm  # noqa: E402
import openai  # noqa: E402

litellm.suppress_debug_info = True

# The six providers app/models.py ships, plus the custom-endpoint id.
PROVIDERS = ["openai", "anthropic", "gemini", "deepseek", "mistral",
             "openrouter", "custom_openai"]
CODES = [500, 502, 503, 504, 529]

# The REAL tuple, imported rather than mirrored — a copy here would keep
# reporting yesterday's answer after someone edits the tuple.
import app.translator as _translator  # noqa: E402
from app.jobs import _is_transient_provider_error  # noqa: E402

# Read through the MODULE, not `from ... import`: _ensure_litellm rebinds the
# module global, so a name imported before that call keeps pointing at the
# one-element sentinel and the probe would report every 5xx as unretried.
_translator._ensure_litellm()


def _retried(exc: BaseException) -> bool:
    """The real decision, not a mirror of it.

    Two things have to agree for a fault to be survivable, and they are reached
    differently: the class tuple is what the ten `except _PROVIDER_ERRORS` sites
    and the retry ladder match on, and the predicate is what the rescue paths
    call. A class litellm did not classify is covered only by the second, so a
    probe that asked isinstance alone would report it as a gap forever.
    """
    return (isinstance(exc, _translator._PROVIDER_ERRORS)
            or _is_transient_provider_error(exc))


def _raw(code: int) -> Exception:
    request = httpx.Request("POST", "https://example.invalid/v1/chat")
    response = httpx.Response(code, request=request, content=b"upstream error")
    return openai.APIStatusError("upstream error", response=response, body=None)


def main() -> int:
    import importlib.metadata as md

    print(f"litellm {md.version('litellm')}")
    header = f"{'provider':<14}" + "".join(f"{c:>10}" for c in CODES)
    print(header)
    print("-" * len(header))
    gaps: list[tuple[str, int, str]] = []
    for provider in PROVIDERS:
        cells = []
        for code in CODES:
            try:
                litellm.exception_type(
                    model="m", original_exception=_raw(code),
                    custom_llm_provider=provider)
                cells.append("(none)")
                continue
            except Exception as exc:  # noqa: BLE001 — the mapped class IS the answer
                name = type(exc).__name__
                ok = _retried(exc)
                cells.append(name if ok else f"!{name}")
                if not ok:
                    gaps.append((provider, code, name))
        print(f"{provider:<14}" + "".join(f"{c:>10}" for c in
                                          [x[:10] for x in cells]))
    print()
    print("NOT retried (! above) — each is a class the tuple's isinstance misses:")
    for provider, code, name in gaps:
        print(f"  {provider:<14} {code}  ->  {name}")
    if not gaps:
        print("  none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
