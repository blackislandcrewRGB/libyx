"""Read-only probe: does claude-opus-5 tokenize prose like claude-opus-4-8?

The cost question for Opus 5 is not the rate card — opus-5 and opus-4-8 are
priced identically per token ($5/$25 per Mtok, verified in app/pricing.py and
litellm's bundled map). It is whether the same book yields the same NUMBER of
tokens. Sonnet 5 shipped a tokenizer that reads ~30% more tokens per text than
Sonnet 4.6, and Libyx carries that in the UI as a standing warning; if Opus 5
did the same, an "identical price" would still be a real increase per book.

Uses Anthropic's /v1/messages/count_tokens, which is free and does no
generation. Nothing is translated, nothing is billed.

Run:  .venv/bin/python scripts/diag/opus5_tokenizer_probe.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402

MODELS = ("claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "claude-sonnet-4-6")


def _key() -> str:
    p = Path.home() / "Library/Application Support/Libyx/api_keys.json"
    return json.loads(p.read_text())["anthropic"]


def _sample_text() -> tuple[str, str]:
    """Real chapter prose from the local corpus, not synthetic filler."""
    from app.epub import extract_book_chapters  # noqa: PLC0415

    src = (Path(os.environ["PROBE_EPUB"]).expanduser()
           if os.environ.get("PROBE_EPUB") else corpus.sample_book())
    for text in extract_book_chapters(src):
        if len(text) > 6000:
            return src.name, text[:20000]
    raise SystemExit("no chapter over 6000 chars found")


def main() -> None:
    import anthropic

    client = anthropic.Anthropic(api_key=_key())
    try:
        name, text = _sample_text()
    except Exception as exc:  # corpus unavailable → fall back to stdin
        print(f"(corpus read failed: {exc}); paste text on stdin", file=sys.stderr)
        name, text = "<stdin>", sys.stdin.read()

    print(f"source: {name}  ({len(text)} chars)\n")
    counts: dict[str, int] = {}
    for model in MODELS:
        r = client.messages.count_tokens(
            model=model, messages=[{"role": "user", "content": text}],
        )
        counts[model] = r.input_tokens

    base = counts["claude-opus-4-8"]
    print(f"{'model':<20} {'tokens':>8}  {'vs opus-4-8':>12}")
    for model, n in counts.items():
        print(f"{model:<20} {n:>8}  {n / base:>11.3f}x")


if __name__ == "__main__":
    main()
