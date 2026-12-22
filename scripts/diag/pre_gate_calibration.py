"""Where does the `<pre>` prose gate actually sit, and what falls on the wrong side?

`app/stranded_runs.py` reconstructs paragraphs from a `<pre>` only when the
element IS the chapter (>= 80 % of the document's text) and reads as prose
(<= 20 symbol characters per 1 000). That second threshold was calibrated on
the only two `<pre>` prose books in a 1 003-book library (0.2 and 0.5) against
this repository's own code (68-132) — two points on one side, three on the
other, and nothing in between. D-563 recorded the untested risk: a technical
chapter that is ONE prose-shaped listing would be split and sent.

This probe answers that without needing such a book, by running the REAL
`wrap_stranded_runs` over text that already exists on this machine and asking
what it decides:

  pre-prose      the two Calder books' <pre> text            must reconstruct
  prose-wrapped  novels' body text, hard-wrapped at 72 cols  must reconstruct
                 (what a novel looks like typeset in <pre>)
  verse          one <p> per line from poetry EPUBs, rejoined  ADVERSARIAL
  code           this repo + another Python project           must reject
  data           Markdown, CSV, JSON, YAML, plain text        ADVERSARIAL

The decision is never re-implemented here — each sample is wrapped in a real
`<pre>` document and handed to the shipped function, so what this measures is
what a run would do. Alongside it, four line-shape numbers that need no
calibration, to see whether any of them separates verse from wrapped prose
where symbol density cannot:

  median / p90 line length, the share of lines under 45 characters, and
  `tight` = median/p90 (near 1.0 when lines are machine-wrapped to a margin).

`merged` is the lineation damage: the most source lines swallowed into one
run. For hard-wrapped prose that is correct — the lines are an artefact of
the typesetting and should reflow. For verse every one of them is a loss.

READ-ONLY. Opens files, writes nothing but stdout.

    python3 scripts/diag/pre_gate_calibration.py
"""

from __future__ import annotations

import os
import statistics
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus  # noqa: E402

from app.epub import _read_spine_documents  # noqa: E402
from app.stranded_runs import (  # noqa: E402
    _PRE_SYMBOLS_PER_KCHAR_MAX,
    _SYMBOL_RE,
    RUN_ATTR,
    wrap_stranded_runs,
)
from app.translator import _find_paragraphs, _parse_xhtml  # noqa: E402

LIB = corpus.roots()[0]
REPO = Path(__file__).resolve().parents[2]
# A second, unrelated codebase supplies the "obviously not a book" samples.
# Optional, and named by the environment rather than by a path into someone's
# home directory (D-610); without it the reject set is this repo's own files.
OTHER_CODE = Path(os.environ["LIBYX_OTHER_CODE"]).expanduser() \
    if os.environ.get("LIBYX_OTHER_CODE") else None

MAX_SAMPLE = 20_000        # characters, so every sample weighs the same


def escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def decide(text: str) -> tuple[int, int]:
    """(runs made, most source lines merged into one run) from the real code."""
    doc = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title></head>'
        f"<body><pre>{escape(text)}</pre></body></html>"
    ).encode("utf-8")
    root = _parse_xhtml(doc)
    if root is None:
        return -1, 0
    made = wrap_stranded_runs(root)
    merged = 0
    for el in root.iter():
        if isinstance(el.tag, str) and el.get(RUN_ATTR):
            merged = max(merged, "".join(el.itertext()).count("\n") + 1)
    return made, merged


def shape(text: str) -> dict:
    lines = [ln.rstrip() for ln in text.split("\n")]
    full = [ln for ln in lines if ln.strip()]
    if not full:
        return {}
    lengths = sorted(len(ln) for ln in full)
    median = statistics.median(lengths)
    p90 = lengths[int(0.9 * (len(lengths) - 1))]
    compact = len("".join(text.split())) or 1
    return {
        "sym": 1000.0 * len(_SYMBOL_RE.findall(text)) / compact,
        "median": median,
        "p90": p90,
        "short": 100.0 * sum(1 for n in lengths if n < 45) / len(lengths),
        "tight": median / p90 if p90 else 0.0,
        "lines": len(full),
    }


def epub_text(path: Path, *, mode: str) -> str:
    """`mode="verse"`: one block per line, joined — the lineation as printed.
    `mode="prose"`: paragraphs hard-wrapped at 72, as a <pre> book is typeset."""
    docs, *_ = _read_spine_documents(path)
    out: list[str] = []
    for _cid, _name, content in docs:
        root = _parse_xhtml(content)
        if root is None:
            continue
        blocks = [
            "".join(el.itertext()).strip()
            for el in _find_paragraphs(root)
            if el.tag.split("}")[-1] != "title"
        ]
        blocks = [b for b in blocks if b]
        if mode == "verse":
            out.extend(blocks)
        else:
            for b in blocks:
                out.append("\n".join(textwrap.wrap(b, 72)) or b)
                out.append("")
        if sum(len(x) for x in out) > MAX_SAMPLE:
            break
    return "\n".join(out)[:MAX_SAMPLE]


def pre_text(path: Path) -> str:
    docs, *_ = _read_spine_documents(path)
    out: list[str] = []
    for _cid, _name, content in docs:
        root = _parse_xhtml(content)
        if root is None:
            continue
        for el in root.iter():
            if isinstance(el.tag, str) and el.tag.split("}")[-1] == "pre":
                out.append("".join(el.itertext()))
        if sum(len(x) for x in out) > MAX_SAMPLE:
            break
    return "\n".join(out)[:MAX_SAMPLE]


def find(pattern: str) -> Path | None:
    return next(iter(sorted(LIB.rglob(pattern))), None)


def samples() -> list[tuple[str, str, str, str]]:
    """(group, expectation, label, text)."""
    out: list[tuple[str, str, str, str]] = []

    for pat in ("Evensong - M. Calder.epub", "The Long Grey City - M. Calder.epub"):
        p = find(pat)
        if p:
            out.append(("pre-prose", "reconstruct", p.name[:34], pre_text(p)))

    for pat in ("A Fine Marriage*.epub", "Needful Wares*.epub", "Umbra - Peter*.epub"):
        p = find(pat)
        if p:
            out.append(("prose-wrapped", "reconstruct", p.name[:34],
                        epub_text(p, mode="prose")))

    for pat in ("Serenin*Selected Poems*.epub", "The Heart Awake*.epub"):
        p = find(pat)
        if p:
            out.append(("verse", "ADVERSARIAL", p.name[:34], epub_text(p, mode="verse")))

    code = [
        REPO / "app/translator.py", REPO / "src/main.ts",
        REPO / "src-tauri/src/lib.rs", REPO / "scripts/verify.mjs",
    ]
    if OTHER_CODE:
        code += [OTHER_CODE / "app.py", OTHER_CODE / "Dockerfile",
                 OTHER_CODE / "batched.sh"]
    for p in code:
        if p.exists():
            out.append(("code", "reject", p.name[:34], p.read_text(errors="replace")[:MAX_SAMPLE]))

    data = [
        REPO / "docs/STRANDED_TEXT_INVESTIGATION.md",
        REPO / "CLAUDE.md",
        REPO / "src/i18n/locales/en.json",
        REPO / "tests/fixtures/polish_drift/shape.json",
        REPO / "docs/state/current.md",
    ]
    if OTHER_CODE:
        data.append(OTHER_CODE / "README.md")
    for p in data:
        if p.exists():
            out.append(("data", "ADVERSARIAL", p.name[:34], p.read_text(errors="replace")[:MAX_SAMPLE]))
    return out


def main() -> int:
    print(f"gate: <= {_PRE_SYMBOLS_PER_KCHAR_MAX} symbols per 1 000 chars "
          f"(and the <pre> must be >= 80 % of the document)\n")
    head = (f"{'group':<14}{'label':<36}{'sym/k':>7}{'med':>5}{'p90':>5}"
            f"{'short%':>8}{'tight':>7}{'runs':>7}{'merged':>8}  verdict")
    print(head)
    print("-" * len(head))
    surprises: list[str] = []
    for group, expect, label, text in samples():
        if not text.strip():
            continue
        s = shape(text)
        made, merged = decide(text)
        verdict = "RECONSTRUCT" if made > 0 else "left alone"
        flag = ""
        if expect == "reconstruct" and made == 0:
            flag = "  <-- MISS"
            surprises.append(f"{label}: prose the gate refused")
        if expect == "reject" and made > 0:
            flag = "  <-- FALSE POSITIVE"
            surprises.append(f"{label}: code the gate would translate")
        if expect == "ADVERSARIAL" and made > 0:
            flag = "  <-- FALSE POSITIVE"
            surprises.append(f"{label}: {group} the gate would translate")
        print(f"{group:<14}{label:<36}{s['sym']:>7.1f}{s['median']:>5.0f}{s['p90']:>5.0f}"
              f"{s['short']:>8.1f}{s['tight']:>7.2f}{made:>7}{merged:>8}  {verdict}{flag}")

    print()
    if surprises:
        print("SURPRISES")
        for line in surprises:
            print(f"  - {line}")
    else:
        print("No sample fell on the wrong side of the gate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
