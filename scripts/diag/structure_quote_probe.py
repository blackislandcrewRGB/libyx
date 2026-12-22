"""Would a `quote` role in the structure pass find quotations — and cost prose?

docs/PDF_TYPOGRAPHY_INVESTIGATION.md §7, last part. The import finds a
quotation by its indent (D-713); what it cannot see, only the words can. This
asks whether the model can, before the role is added to the pass.

THE TRUTH IS THE PUBLISHER'S. For books that exist both as a PDF and as the
publisher's EPUB (`measure_pdf_paragraphs.py --discover`), each block the pass
would read is looked up in the publisher's book by its opening words and given
the publisher's answer: quote (a `blockquote`, or an extract/quote/epigraph
class), verse (poem/verse class), list (`li` or a list class), or prose. Books
whose publisher marks nothing recognisable are useless here — pick ones where
`inset_precision_probe.py` confirmed many.

Two labellers over the SAME blocks, same model: the pass as shipped, and the
pass with a `quote` role added to its prompt and schema (patched here, not in
the app). Blocks the import already set as `<blockquote>` are not in the pass's
partition at all, so what is scored is exactly what the role would add.

    ONLY=13,17 python scripts/diag/structure_quote_probe.py PDF_DIR EPUB_DIR…

Keys come from the app's api_keys.json, as `scripts/check_models_live.py` does.
Prints counts only — no book text.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import re
import sys
import tempfile
import warnings
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lxml import etree  # noqa: E402

from app import structure_pass as SP  # noqa: E402

MODEL = os.environ.get("MODEL", "gemini/gemini-3.8-flash")
#: Blocks per book, taken as RANGES spread over the body so the sample has the
#: book's own mix rather than a run chosen for its quotations.
RANGES = int(os.environ.get("RANGES", "4"))
RANGE_LEN = int(os.environ.get("RANGE_LEN", "120"))

_QUOTE = re.compile(r"quot|extract|epigr|excerpt|\bbq|blockq|cite|letter|\bext\d*\b|disp", re.I)
_VERSE = re.compile(r"poem|poetry|verse|stanza", re.I)
_LIST = re.compile(r"\blist|bullet", re.I)

QUOTE_LINE = (
    "- quote: someone else's PROSE set off from the author's text as its own "
    "block — an extract cited at length, usually introduced by the author's own "
    "sentence before it (\"Consider his account:\"). An item of a list is "
    "listitem even when it is indented or quoted. A quoted poem is verse. A short "
    "quotation inside the author's own sentence is para.\n")
#: Added after the role list in the quote variant. The first run of this probe
#: saw the variant call a dozen prose blocks verse in one book.
VERSE_NOTE = (
    "\nverse is only for lines the poet or playwright broke; prose is never "
    "verse, however short its lines are.\n")


def _keys() -> None:
    import json

    from check_models_live import _load_keys
    from app.paths import work_dir

    keys = _load_keys()
    for prov, env in (("google", "GEMINI_API_KEY"), ("openai", "OPENAI_API_KEY"),
                      ("anthropic", "ANTHROPIC_API_KEY")):
        if keys.get(prov) and not os.environ.get(env):
            os.environ[env] = keys[prov]
    if not os.environ.get("DEEPSEEK_API_KEY"):
        try:
            stored = json.loads((work_dir() / "api_keys.json").read_text(encoding="utf-8"))
            if isinstance(stored, dict) and stored.get("deepseek"):
                os.environ["DEEPSEEK_API_KEY"] = stored["deepseek"]
        except (OSError, ValueError):
            pass


def _norm(text: str) -> str:
    return re.sub(r"[^a-z]+", "", text.lower())


def publisher_truth(epub: Path) -> list[tuple[str, str]]:
    out = []
    with zipfile.ZipFile(epub) as z:
        for name in z.namelist():
            if not name.lower().endswith((".xhtml", ".html", ".htm")):
                continue
            try:
                root = etree.fromstring(z.read(name), etree.HTMLParser())
            except Exception:  # noqa: BLE001
                continue
            if root is None:
                continue
            for el in root.iter("p", "li", "blockquote", "div"):
                if el.tag in ("div", "blockquote") and el.find(".//p") is not None:
                    continue
                text = _norm("".join(el.itertext()))
                if len(text) < 20:
                    continue
                kind = "para"
                node = el
                while node is not None and node.tag not in ("body", "html"):
                    cls = node.get("class") or ""
                    if _VERSE.search(cls):
                        kind = "verse"
                        break
                    if node.tag == "li" or _LIST.search(cls):
                        kind = "list"
                        break
                    if node.tag == "blockquote" or _QUOTE.search(cls):
                        kind = "quote"
                        break
                    node = node.getparent()
                out.append((text, kind))
    return out


def truth_of(text: str, index) -> str | None:
    key = _norm(text)[:40]
    if len(key) < 20:
        return None
    hits = {kind for body, kind in index if key in body}
    return hits.pop() if len(hits) == 1 else None


class _Patched:
    """The pass with a `quote` role, for the duration of a `with`."""

    def __enter__(self):
        self.saved = (SP.ROLES, SP._SYSTEM, SP._SCHEMA)
        roles = (*SP.ROLES, "quote")
        system = SP._SYSTEM.replace("- listitem:", QUOTE_LINE + "- listitem:")
        system = system.replace("\n\njoins_prev is true", VERSE_NOTE + "\njoins_prev is true", 1)
        schema = __import__("copy").deepcopy(SP._SCHEMA)
        schema["properties"]["labels"]["items"]["properties"]["role"]["enum"] = list(roles)
        SP.ROLES, SP._SYSTEM, SP._SCHEMA = roles, system, schema
        return self

    def __exit__(self, *exc):
        SP.ROLES, SP._SYSTEM, SP._SCHEMA = self.saved


def sample(texts: list[str], truth: list[str | None] | None = None) -> list[range]:
    """Ranges to send. `SAMPLE=quotes` centres them on the publisher's
    quotations instead of spreading them — once the import finds most
    quotations by their indent, a spread sample holds one or two, too few to
    score. Each range still carries a hundred-odd blocks of prose around it."""
    n = len(texts)
    if os.environ.get("SAMPLE") == "quotes" and truth is not None:
        spots = [i for i, t in enumerate(truth) if t == "quote"]
        ranges: list[range] = []
        for i in spots:
            if any(i in r for r in ranges):
                continue
            lo = max(0, i - RANGE_LEN // 2)
            ranges.append(range(lo, min(n, lo + RANGE_LEN)))
            if len(ranges) == RANGES:
                break
        return ranges
    if n <= RANGES * RANGE_LEN:
        return [range(0, n)]
    step = n // RANGES
    return [range(k * step + step // 4, min(n, k * step + step // 4 + RANGE_LEN))
            for k in range(RANGES)]


async def label(texts: list[str], quote: bool) -> dict[int, str]:
    # As the app's sidecar does: no job binds DeepSeek's level here, and its
    # default is `high`.
    from app.translator import set_deepseek_effort

    set_deepseek_effort(os.environ.get("EFFORT", "off"))
    if quote:
        with _Patched():
            got = await SP.label_blocks(texts, model=MODEL)
    else:
        got = await SP.label_blocks(texts, model=MODEL)
    return {i: lab.role for i, lab in got.items()}


def main() -> int:
    from measure_pdf_paragraphs import discover

    from app.pdf_epub import convert

    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    _keys()
    only = {int(x) for x in os.environ.get("ONLY", "").split(",") if x}
    pairs = discover(Path(sys.argv[1]).expanduser(), [Path(p).expanduser() for p in sys.argv[2:]])
    runs = int(os.environ.get("RUNS", "1"))
    variants = ([] if os.environ.get("SKIP_SHIPPED") else ["shipped"]) + [
        f"quote{k}" if runs > 1 else "quote" for k in range(1, runs + 1)]
    total = {v: Counter() for v in variants}
    blocks_sent = 0
    for n, (_s, pdf, epub) in enumerate(pairs, 1):
        if only and n not in only:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "b.epub"
            convert(Path(pdf), out, repair_hyphens=False)
            data = out.read_bytes()
        index = publisher_truth(Path(epub))
        texts: list[str] = []
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for _id, name in SP.spine_documents(data):
                texts.extend(SP._block_texts(z.read(name)) or [])
        per = {v: Counter() for v in variants}
        all_truth = [truth_of(t, index) for t in texts]
        for r in sample(texts, all_truth):
            chunk = [texts[i] for i in r]
            truth = {k: truth_of(t, index) for k, t in enumerate(chunk)}
            blocks_sent += 2 * len(chunk)
            for variant in per:
                roles = asyncio.run(label(chunk, variant.startswith("quote")))
                for k, t in truth.items():
                    if t is None:
                        continue
                    per[variant][(t, roles.get(k, "-"))] += 1
        for variant, c in per.items():
            total[variant].update(c)
            print(f"book {n:2} {variant:7}: " + ", ".join(
                f"{t}→{r} {v}" for (t, r), v in sorted(c.items())), flush=True)
    print()
    for variant, c in total.items():
        q_true = sum(v for (t, _r), v in c.items() if t == "quote")
        q_hit = c[("quote", "quote")]
        said_q = sum(v for (_t, r), v in c.items() if r == "quote")
        verse_as = {r: v for (t, r), v in c.items() if t == "quote"}
        prose_moved = sum(v for (t, r), v in c.items() if t == "para" and r not in ("para",))
        prose = sum(v for (t, _r), v in c.items() if t == "para")
        print(f"{variant:7}: truth quotes {q_true}, labelled quote {q_hit} "
              f"(recall {q_hit / q_true if q_true else 0:.0%}), said quote {said_q} "
              f"(precision {q_hit / said_q if said_q else 0:.0%}); publisher quotes were "
              f"labelled {verse_as}; prose labelled non-prose {prose_moved}/{prose}")
        print(f"         full: {dict(sorted(c.items()))}")
    blocks_sent = blocks_sent // 2 * len(variants)
    rates = {"gemini/gemini-3.8-flash": (0.75, 3.75),
             "deepseek/deepseek-v4-pro": (0.435, 0.87),
             "deepseek/deepseek-v4-flash": (0.14, 0.28)}.get(MODEL, (0.75, 3.75))
    est = blocks_sent * (177 * rates[0] + 35 * rates[1]) / 1e6
    print(f"\nblocks sent {blocks_sent}, estimated cost ${est:.2f} on {MODEL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
