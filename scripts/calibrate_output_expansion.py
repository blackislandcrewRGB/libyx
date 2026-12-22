#!/usr/bin/env python3
"""Calibrate per-target-language OUTPUT_EXPANSION for the cost estimate (A1 part 2).

The pre-run cost estimate does (src/main.ts:353-356):

    inputToks  = source_chars * TOKENS_PER_CHAR      # 0.33 — English source
    outputToks = inputToks * OUTPUT_EXPANSION * ...   # 1.284 — target output

`OUTPUT_EXPANSION` is literally output_tokens / input_tokens, calibrated once on
English->Swedish. But target-language OUTPUT tokenizes very differently by script
and tokenizer (Hindi on Claude ~4.5x English; on GPT/o200k ~1.6x). A single
constant therefore mis-estimates non-Latin targets badly. This tool measures the
correct per-(language x tokenizer-family) value with **no translation calls**.

Two modes:

  calibrate  — OFFLINE, ~free. Downloads the FLORES-200 dev set (a fixed parallel
               corpus: the same ~1000 sentences in every language) and, per
               shipped tokenizer family, measures out_tokens(target) /
               in_tokens(English) via litellm.token_counter. No API key, no LLM
               call. Anchors to Swedish (the value the live estimate already
               uses), so the language-independent model-verbosity bias cancels
               and only the per-language SHAPE remains. Emits a table + JSON.

  harvest    — reads real production_summary.json + meta.json from a Libyx data
               dir and reports the effective output-expansion actually observed
               per (language x model) on books already translated — free ground
               truth on the real models/content, to validate the offline table.

Neither mode translates anything. See the A1-part-2 discussion.

Usage:
    python3 scripts/calibrate_output_expansion.py calibrate
    python3 scripts/calibrate_output_expansion.py harvest
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

# Mirror of the live estimate constant (src/main.ts:290). Source is English, so
# this stays language-independent; only OUTPUT_EXPANSION needs per-language work.
TOKENS_PER_CHAR = 0.33
# The Swedish-calibrated anchor the live estimate currently uses (main.ts:291).
CURRENT_OUTPUT_EXPANSION = 1.284
ANCHOR_LANGUAGE = "Swedish"

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
DEFAULT_FLORES_CACHE = Path.home() / ".cache" / "libyx-calibration"

# One representative model per shipped tokenizer family. token_counter picks the
# right tokenizer per family; tiers within a family (Haiku/Opus) share it.
FAMILIES: dict[str, str] = {
    "openai": "gpt-4.1",
    "anthropic": "claude-sonnet-4-6",
    "google": "gemini/gemini-2.5-flash",
    "mistral": "mistral/mistral-small-latest",
}

# The shipped target languages (English name -> FLORES-200 code). Mirrors
# app.epub._ENGLISH_TO_BCP47. English is the source (denominator). Three targets
# are deliberately absent — see the note at the end of the map.
LANG_TO_FLORES: dict[str, str] = {
    "English": "eng_Latn",
    "Swedish": "swe_Latn",
    "Norwegian": "nob_Latn",
    "Danish": "dan_Latn",
    "German": "deu_Latn",
    "French": "fra_Latn",
    "Spanish": "spa_Latn",
    "Italian": "ita_Latn",
    "Dutch": "nld_Latn",
    "Portuguese": "por_Latn",
    "Russian": "rus_Cyrl",
    "Polish": "pol_Latn",
    "Turkish": "tur_Latn",
    "Ukrainian": "ukr_Cyrl",
    "Czech": "ces_Latn",
    "Hungarian": "hun_Latn",
    "Hindi": "hin_Deva",
    "Arabic": "arb_Arab",
    "Japanese": "jpn_Jpan",
    "Korean": "kor_Hang",
    "Mandarin (Simplified)": "zho_Hans",
    "Finnish": "fin_Latn",
    "Romanian": "ron_Latn",
    "Greek": "ell_Grek",
    "Bulgarian": "bul_Cyrl",
    "Slovak": "slk_Latn",
    "Slovenian": "slv_Latn",
    "Croatian": "hrv_Latn",
    "Lithuanian": "lit_Latn",
    "Latvian": "lvs_Latn",
    "Estonian": "est_Latn",
    "Catalan": "cat_Latn",
    "Malay": "zsm_Latn",
    "Indonesian": "ind_Latn",
    "Vietnamese": "vie_Latn",
    "Hebrew": "heb_Hebr",
    "Persian": "pes_Arab",
    "Bengali": "ben_Beng",
    "Thai": "tha_Thai",
    "Marathi": "mar_Deva",
    "Galician": "glg_Latn",
    "Filipino": "tgl_Latn",  # FLORES ships Tagalog; Filipino is standardised Tagalog
    "Swahili": "swh_Latn",
    # Added session 356. The picker offers 57 targets and this map covered 43 of
    # them, so fourteen were never measured at all and silently took the 1.0
    # default — including six that are not Latin-script, where 1.0 is the one
    # value they are least likely to have (docs/I18N_INVESTIGATION.md F4.2).
    # A missing row costs twice: the sub-batch char budget is not shrunk for a
    # dense target (D-146) and the pre-run estimate under-quotes it.
    "Tamil": "tam_Taml",
    "Telugu": "tel_Telu",
    "Malayalam": "mal_Mlym",
    "Urdu": "urd_Arab",
    "Serbian (Cyrillic)": "srp_Cyrl",
    "Mandarin (Traditional)": "zho_Hant",
    "Albanian": "als_Latn",          # FLORES ships Tosk, the standard written form
    "Belarusian": "bel_Cyrl",
    "Bosnian": "bos_Latn",
    "Icelandic": "isl_Latn",
    "Macedonian": "mkd_Cyrl",
    "Norwegian (Bokmål)": "nob_Latn",
    "Norwegian (Nynorsk)": "nno_Latn",
    # Serbian (Latin) has no FLORES code of its own — it is the same language in
    # the other alphabet, and the alphabet is the whole question here, so it is
    # left unmeasured rather than borrowed from srp_Cyrl. Latin script, 1.0 is
    # the right default. "Portuguese (Brazil)"/"(Portugal)" likewise share
    # por_Latn; the bare "Portuguese" row above already measures that shape.
}


# ── FLORES corpus ────────────────────────────────────────────────────────────


def _download(url: str, dest: Path) -> None:
    """Download `url` to `dest`. Uses certifi's CA bundle (python.org Python
    ships without the system trust store), falling back to the system `curl`."""
    try:
        import ssl

        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, context=ctx) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
        return
    except Exception as exc:  # noqa: BLE001 — any TLS/URL error → curl fallback
        print(f"[info] urllib download failed ({exc}); trying curl", file=sys.stderr)
    subprocess.run(["curl", "-fSL", "-o", str(dest), url], check=True)


def ensure_flores(cache_dir: Path) -> Path:
    """Return the FLORES-200 dev directory, downloading + extracting once."""
    dev = cache_dir / "flores200_dataset" / "dev"
    if dev.is_dir():
        return dev
    cache_dir.mkdir(parents=True, exist_ok=True)
    tarball = cache_dir / "flores200_dataset.tar.gz"
    if not tarball.exists():
        print(f"Downloading FLORES-200 (~25 MB) -> {tarball} ...", file=sys.stderr)
        _download(FLORES_URL, tarball)
    print("Extracting FLORES-200 ...", file=sys.stderr)
    with tarfile.open(tarball, "r:gz") as tf:
        tf.extractall(cache_dir, filter="data")
    if not dev.is_dir():
        raise SystemExit(f"FLORES dev dir not found after extract: {dev}")
    return dev


def read_flores_text(dev: Path, flores_code: str) -> str | None:
    """Concatenated dev-split text for one language (one token-count per lang)."""
    f = dev / f"{flores_code}.dev"
    if not f.exists():
        return None
    return f.read_text(encoding="utf-8")


# ── exact per-provider token counters (--exact) ──────────────────────────────
#
# litellm approximates every non-OpenAI tokenizer. In --exact mode we replace
# those columns with the providers' authoritative counts:
#   * Gemini: the free `countTokens` REST endpoint (no billing).
#   * Anthropic: the free `messages/count_tokens` endpoint (no billing).
#   * Mistral: a max_tokens=1 completion, reading server-side prompt_tokens
#     (~cents total for the whole FLORES dev set; there is no free tokenize API).
# OpenAI stays exact via tiktoken (litellm.token_counter).


def _load_api_keys() -> dict:
    try:
        import platformdirs
        base = Path(platformdirs.user_data_dir("Libyx"))
    except Exception:
        base = Path.home() / "Library" / "Application Support" / "Libyx"
    try:
        return json.loads((base / "api_keys.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _gemini_count_tokens(text: str, api_key: str, model: str = "gemini-2.5-flash") -> int:
    import ssl

    import certifi
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:countTokens?key={api_key}")
    body = json.dumps({"contents": [{"parts": [{"text": text}]}]}).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(req, context=ctx, timeout=60) as r:
        return int(json.loads(r.read())["totalTokens"])


def _anthropic_count_tokens(text: str, api_key: str,
                            model: str = "claude-sonnet-4-6") -> int:
    import ssl

    import certifi
    ctx = ssl.create_default_context(cafile=certifi.where())
    body = json.dumps({"model": model,
                       "messages": [{"role": "user", "content": text}]}).encode()
    for attempt in range(5):
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages/count_tokens", data=body,
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01",
                     "content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=60) as r:
                return int(json.loads(r.read())["input_tokens"])
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 4:
                time.sleep(3 * (attempt + 1))
                continue
            raise
    raise RuntimeError("Anthropic count_tokens rate-limited")


# Mistral has no free tokenize API; we read server-side prompt_tokens from a
# max_tokens=1 completion. A ~250-sentence sample keeps the ratio stable while
# cutting payload/cost, and we self-throttle to respect free-tier rate limits.
_MISTRAL_SAMPLE_LINES = 250
_MISTRAL_MIN_INTERVAL = 1.5  # seconds between calls
_last_mistral_call = [0.0]


def _mistral_count_tokens(text: str, api_key: str,
                          model: str = "mistral/mistral-small-latest") -> int:
    import litellm
    sample = "\n".join(text.split("\n")[:_MISTRAL_SAMPLE_LINES])
    for attempt in range(5):
        wait = _MISTRAL_MIN_INTERVAL - (time.time() - _last_mistral_call[0])
        if wait > 0:
            time.sleep(wait)
        try:
            r = litellm.completion(
                model=model, messages=[{"role": "user", "content": sample}],
                max_tokens=1, api_key=api_key)
            _last_mistral_call[0] = time.time()
            return int(r.usage.prompt_tokens)
        except Exception as exc:  # noqa: BLE001
            _last_mistral_call[0] = time.time()
            if "429" in str(exc) or "rate" in str(exc).lower():
                time.sleep(5 * (attempt + 1))
                continue
            raise
    raise RuntimeError("Mistral rate-limited after retries")


def _make_family_counter(family: str, model: str, exact: bool, keys: dict):
    """count(text)->int for a family. In --exact mode Google/Mistral use their
    real tokenizers; everything else uses litellm.token_counter."""
    if exact and family == "google" and keys.get("gemini"):
        key = keys["gemini"]
        return lambda text: _gemini_count_tokens(text, key)
    if exact and family == "anthropic" and keys.get("anthropic"):
        key = keys["anthropic"]
        return lambda text: _anthropic_count_tokens(text, key)
    if exact and family == "mistral" and keys.get("mistral"):
        key = keys["mistral"]
        return lambda text: _mistral_count_tokens(text, key)
    import litellm
    return lambda text: litellm.token_counter(model=model, text=text)


# ── calibrate ────────────────────────────────────────────────────────────────


def calibrate(cache_dir: Path, out_path: Path | None, exact: bool = False) -> None:
    dev = ensure_flores(cache_dir)
    keys = _load_api_keys() if exact else {}
    if exact:
        have = [f for f in ("anthropic", "gemini", "mistral") if keys.get(f)]
        print(f"[exact] real tokenizers for: {', '.join(have) or 'none (keys missing)'}"
              f"  (Anthropic/Gemini free; Mistral ~1 completion/language, a few "
              "cents total)", file=sys.stderr)
    counters = {fam: _make_family_counter(fam, model, exact, keys)
                for fam, model in FAMILIES.items()}

    raw: dict[str, dict[str, float]] = {lang: {} for lang in LANG_TO_FLORES}
    fallback_cells: list[str] = []

    def _count(fam: str, text: str, label: str) -> int:
        try:
            return counters[fam](text)
        except Exception as exc:  # noqa: BLE001 — degrade, don't lose the run
            import litellm
            fallback_cells.append(f"{label}/{fam}")
            print(f"[warn] {fam} exact count failed for {label} ({exc}); "
                  "litellm fallback", file=sys.stderr)
            return litellm.token_counter(model=FAMILIES[fam], text=text)

    eng_tokens: dict[str, int] = {}
    eng_text = read_flores_text(dev, "eng_Latn")
    for fam in FAMILIES:
        eng_tokens[fam] = _count(fam, eng_text, "English")

    missing: list[str] = []
    for lang, code in LANG_TO_FLORES.items():
        if lang == "English":
            continue
        text = read_flores_text(dev, code)
        if text is None:
            missing.append(f"{lang} ({code})")
            continue
        for fam in FAMILIES:
            out_tok = _count(fam, text, lang)
            raw[lang][fam] = out_tok / eng_tokens[fam]

    if missing:
        print(f"\n[warn] FLORES code missing, skipped: {', '.join(missing)}",
              file=sys.stderr)
    if fallback_cells:
        print(f"\n[warn] {len(fallback_cells)} cell(s) fell back to litellm "
              f"(not exact) — re-run to refresh: {', '.join(fallback_cells[:8])}"
              f"{' …' if len(fallback_cells) > 8 else ''}", file=sys.stderr)

    # Anchor: relative-to-Swedish per family cancels model-verbosity-vs-reference
    # bias, leaving the pure per-language shape. suggested = anchor x max-family
    # relative factor (err high, matching A1's conservative direction).
    anchor = raw[ANCHOR_LANGUAGE]
    rows: list[tuple[str, dict[str, float], float, float]] = []
    for lang in LANG_TO_FLORES:
        if lang == "English" or lang not in raw or not raw[lang]:
            continue
        rel = {fam: raw[lang][fam] / anchor[fam] for fam in raw[lang] if anchor.get(fam)}
        rel_max = max(rel.values())
        suggested = CURRENT_OUTPUT_EXPANSION * rel_max
        rows.append((lang, rel, rel_max, suggested))

    # Sort by worst-case (most under-estimated today) first.
    rows.sort(key=lambda r: r[2], reverse=True)

    fams = list(FAMILIES)
    mode = "exact google/mistral" if exact else "offline litellm fallback"
    print(f"\nPer-target OUTPUT_EXPANSION calibration (FLORES-200 dev, {mode})")
    print(f"Anchor: {ANCHOR_LANGUAGE} = current {CURRENT_OUTPUT_EXPANSION}. "
          "rel = out_tokens(target)/out_tokens(Swedish), per tokenizer family.\n")
    header = f"{'language':22s} " + " ".join(f"{f[:6]:>7s}" for f in fams) + \
             f" {'rel_max':>7s} {'suggest':>8s}"
    print(header)
    print("-" * len(header))
    for lang, rel, rel_max, suggested in rows:
        cells = " ".join(f"{rel.get(f, float('nan')):7.2f}" for f in fams)
        flag = "  <-- Latin baseline" if 0.97 <= rel_max <= 1.03 else ""
        print(f"{lang:22s} {cells} {rel_max:7.2f} {suggested:8.3f}{flag}")

    if out_path:
        payload = {
            "method": ("flores200-dev, anchored to Swedish; "
                       + ("openai=tiktoken, anthropic=count_tokens, "
                          "google=countTokens, mistral=server prompt_tokens"
                          if exact else "all families via litellm.token_counter")),
            "tokens_per_char": TOKENS_PER_CHAR,
            "current_output_expansion": CURRENT_OUTPUT_EXPANSION,
            "families": FAMILIES,
            "languages": {
                lang: {
                    "rel_by_family": rel,
                    "rel_max": rel_max,
                    "suggested_output_expansion": suggested,
                }
                for lang, rel, rel_max, suggested in rows
            },
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        print(f"\nWrote {out_path}", file=sys.stderr)


# ── harvest (real data, validation) ──────────────────────────────────────────


_TAG_RE = re.compile(rb"<[^>]+>")


def _epub_text_chars(epub_path: Path) -> int:
    """Rough character count of an EPUB's textual content (tags stripped).
    Best-effort validation aid, not exact translatable-char accounting."""
    total = 0
    try:
        with zipfile.ZipFile(epub_path) as zf:
            for name in zf.namelist():
                if not name.lower().endswith((".xhtml", ".html", ".htm")):
                    continue
                raw = zf.read(name)
                text = _TAG_RE.sub(b" ", raw).decode("utf-8", "ignore")
                total += len(re.sub(r"\s+", " ", text).strip())
    except (zipfile.BadZipFile, OSError):
        return 0
    return total


def harvest(data_dir: Path) -> None:
    if not data_dir.is_dir():
        raise SystemExit(f"Data dir not found: {data_dir}")

    # Plausibility band: a full translate run lands ~0.9-2.5 effective expansion.
    # Values outside it are resumed/partial runs (tiny completion_tokens vs a
    # whole-book source) or skip-dominated books — noise, not signal.
    BAND_LO, BAND_HI = 0.6, 3.5

    observed: dict[tuple[str, str], list[float]] = {}
    dropped = 0
    print(f"\nHarvesting real runs from {data_dir}\n")
    print(f"{'language':16s} {'model':22s} {'out_tok':>9s} {'src_chars':>10s} "
          f"{'eff_exp':>8s}")
    print("-" * 70)

    for book in sorted(data_dir.iterdir()):
        summary_p = book / "production_summary.json"
        meta_p = book / "meta.json"
        if not summary_p.exists() or not meta_p.exists():
            continue
        try:
            summary = json.loads(summary_p.read_text(encoding="utf-8"))
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if summary.get("kind") != "translate":
            continue  # polish/glossary/preview runs aren't source->target translate
        lang = meta.get("target_language") or "?"
        model = summary.get("model") or "?"
        ubm = summary.get("usage_by_model") or {}
        bucket = ubm.get(model) or next(iter(ubm.values()), {})
        out_tok = int(bucket.get("completion_tokens") or 0)
        src = book / "source.epub"
        src_chars = _epub_text_chars(src) if src.exists() else 0
        if out_tok <= 0 or src_chars <= 0:
            continue
        eff = out_tok / (src_chars * TOKENS_PER_CHAR)
        if not (BAND_LO <= eff <= BAND_HI):
            dropped += 1  # partial/resumed/skip-dominated run — unreliable ratio
            continue
        observed.setdefault((lang, model), []).append(eff)
        print(f"{lang:16s} {model:22s} {out_tok:9d} {src_chars:10d} {eff:8.3f}")

    if not observed:
        print(f"(no reliable translate runs found; {dropped} dropped as partial)")
        return
    if dropped:
        print(f"\n[{dropped} run(s) dropped as partial/skip-dominated — "
              f"outside {BAND_LO}-{BAND_HI} band]")
    print("\nObserved effective OUTPUT_EXPANSION per (language x model), mean:")
    print("(compare against the offline 'suggest' column; src_chars is all EPUB")
    print(" text incl. front/back matter, so eff runs a touch LOW vs pure content)\n")
    for (lang, model), vals in sorted(observed.items()):
        mean = sum(vals) / len(vals)
        print(f"  {lang:16s} {model:22s} n={len(vals)} mean_eff_exp={mean:.3f}")


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="FLORES-200 token-ratio table")
    c.add_argument("--flores-dir", type=Path, default=DEFAULT_FLORES_CACHE,
                   help=f"cache dir for FLORES-200 (default {DEFAULT_FLORES_CACHE})")
    c.add_argument("--out", type=Path, default=None,
                   help="write the calibration table as JSON to this path")
    c.add_argument("--exact", action="store_true",
                   help="use real Gemini (free countTokens) + Mistral (server "
                        "prompt_tokens, ~cents) tokenizers instead of the litellm "
                        "fallback for the google/mistral columns")

    h = sub.add_parser("harvest", help="validate against real production_summary.json")
    default_data = Path.home() / "Library" / "Application Support" / "Libyx"
    h.add_argument("--data-dir", type=Path, default=default_data,
                   help=f"Libyx user data dir (default {default_data})")

    args = ap.parse_args()
    if args.cmd == "calibrate":
        calibrate(args.flores_dir, args.out, exact=args.exact)
    elif args.cmd == "harvest":
        harvest(args.data_dir)


if __name__ == "__main__":
    main()
