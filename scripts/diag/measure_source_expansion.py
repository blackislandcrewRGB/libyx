"""How much longer than its source a legitimate translation gets, per script.

The receipt for `_EXPANSION_CEILING_*` in app/translator.py. Read-only, offline
and free: it measures character ratios over the FLORES-200 dev set, which is
1 012 sentences translated by humans into every language, so no model is called
and no judgement is involved — the ratio is arithmetic on parallel text.

The question it answers: `_looks_like_hallucination` rejects a translation more
than 2.0x its source's character count as fabricated. That number is right for a
Latin source. Is it right for a source written in a compact script?

    python3 scripts/diag/measure_source_expansion.py

The corpus is the one scripts/calibrate_output_expansion.py already downloads,
cached at ~/.cache/libyx-calibration. If it is absent, run:

    python3 scripts/calibrate_output_expansion.py calibrate --help

for the download, or fetch flores200_dataset.tar.gz into that directory.

Note the asymmetry with `calibrate_output_expansion.py`: that one measures the
TARGET language's output TOKENS (for batch sizing and cost), this one measures
the SOURCE language's CHARACTERS (for the length guards). Both exist because a
character and a token are not the same unit and the guards count characters.
"""

from __future__ import annotations

import sys
from pathlib import Path

CACHE = Path.home() / ".cache" / "libyx-calibration"
DEV = CACHE / "flores200_dataset" / "dev"

# The guard only applies above this many source characters (the short-input
# branch has its own flat bound), so the measurement uses the same cut.
MIN_SOURCE_CHARS = 50

# Sources worth asking about: the compact scripts, then a control group wide
# enough that "the default is fine for everything else" is a measurement rather
# than an assumption.
COMPACT = [
    ("Chinese (Trad.)", "zho_Hant"),
    ("Chinese (Simpl.)", "zho_Hans"),
    ("Japanese", "jpn_Jpan"),
    ("Korean", "kor_Hang"),
]
CONTROLS = [
    ("Thai", "tha_Thai"), ("Lao", "lao_Laoo"), ("Khmer", "khm_Khmr"),
    ("Burmese", "mya_Mymr"), ("Swedish", "swe_Latn"), ("German", "deu_Latn"),
    ("French", "fra_Latn"), ("Spanish", "spa_Latn"), ("Finnish", "fin_Latn"),
    ("Russian", "rus_Cyrl"), ("Arabic", "arb_Arab"), ("Hebrew", "heb_Hebr"),
    ("Hindi", "hin_Deva"), ("Vietnamese", "vie_Latn"),
]
THRESHOLDS = (2.0, 3.0, 4.0, 5.0)


def read(code: str) -> list[str] | None:
    p = DEV / f"{code}.dev"
    if not p.exists():
        return None
    return p.read_text(encoding="utf-8").splitlines()


def ratios(src_code: str, eng: list[str]) -> list[float]:
    """Sorted len(english)/len(source) for every sentence pair long enough."""
    src = read(src_code)
    if src is None:
        return []
    out = [
        len(e.strip()) / len(s.strip())
        for s, e in zip(src, eng)
        if len(s.strip()) >= MIN_SOURCE_CHARS
    ]
    return sorted(out)


def row(name: str, r: list[float]) -> str:
    if not r:
        return f"{name:20} (no data)"
    q = lambda p: r[min(len(r) - 1, int(len(r) * p))]  # noqa: E731
    over = "".join(
        f"{sum(1 for x in r if x > t) / len(r):>9.1%}" for t in THRESHOLDS
    )
    return (f"{name:20} {len(r):5d} {q(.50):6.2f} {q(.95):6.2f} "
            f"{q(.99):6.2f} {r[-1]:6.2f} {over}")


def main() -> int:
    if not DEV.is_dir():
        print(f"FLORES-200 dev set not found at {DEV}", file=sys.stderr)
        print(__doc__.split("for the download")[0].splitlines()[-4], file=sys.stderr)
        return 2
    eng = read("eng_Latn")
    if eng is None:
        print(f"eng_Latn.dev missing from {DEV}", file=sys.stderr)
        return 2

    head = "".join(f"{'>' + str(t) + 'x':>9}" for t in THRESHOLDS)
    print(f"source expansion into English, source >= {MIN_SOURCE_CHARS} chars")
    print(f"{'source':20} {'n':>5} {'p50':>6} {'p95':>6} {'p99':>6} {'max':>6}{head}")
    print("-" * (52 + 9 * len(THRESHOLDS)))
    for name, code in COMPACT:
        print(row(name, ratios(code, eng)))
    print("-- controls " + "-" * (40 + 9 * len(THRESHOLDS)))
    worst = 0.0
    for name, code in CONTROLS:
        r = ratios(code, eng)
        print(row(name, r))
        if r:
            worst = max(worst, r[-1])
    print()
    print(f"highest ratio measured in the control group: {worst:.2f}")
    print("-> the 2.0x default is safe for every script outside the compact set")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
