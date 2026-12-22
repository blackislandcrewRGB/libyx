"""Per-(tokenizer-family x target-language) output-token density.

Single source of truth for how much more OUTPUT a target language tokenizes to
than the Swedish baseline, per provider tokenizer family. Two consumers:

  * batch sizing (`sub_batch_char_budget` in app.batch_providers) — shrink the
    sub-batch char budget for dense targets so their output stays under the
    per-request cap (D-146; prevents aborted PAID batches).
  * the pre-run cost estimate (app.translatability + src/main.ts) — scale
    OUTPUT_EXPANSION per language so non-Latin targets aren't under-quoted.

`_REL[language][family]` = output_tokens(target) / output_tokens(Swedish) for
identical English source content, measured over the FLORES-200 dev set — no
translation calls. Swedish = 1.0 anchor, so every consumer keeps its own
Latin-calibrated baseline and only the per-language SHAPE is applied here.
Regenerate (all columns exact) with:

    python3 scripts/calibrate_output_expansion.py calibrate --exact --out <json>

Only languages that deviate (max family >= 1.10) are listed; everything else
(the lightest Latin-script targets) defaults to 1.0 = unchanged behaviour.

**A language absent because nobody measured it is indistinguishable from one
absent because it is light.** The generating map in the calibration script
covered 43 of the 57 shipped targets, so fourteen took the 1.0 default without
anyone deciding they should — six of them non-Latin, where 1.0 is the value they
are least likely to have. Measuring them (session 356) added eleven rows and
moved no existing cell, and the top of the table is now one of the new ones:
**Malayalam at 3.98 on Anthropic**, which is denser than anything previously
listed and dense enough that the batch path's 40 000-char request ceiling would
have generated ~65 000 output tokens against a 64 000 cap. Keep the script's
`LANG_TO_FLORES` and the picker in step; a row that is missing is silent.

Provenance — every column is now the provider's authoritative tokenizer:
  * openai   — tiktoken o200k_base.
  * anthropic— Anthropic's free `messages/count_tokens` endpoint. NOTE: this
    replaced litellm's bundled Claude tokenizer, which over-stated dense-script
    density badly (e.g. Bengali 4.94 -> real 2.70).
  * google   — Gemini's free `countTokens` API (gemini-2.5-flash). Real Gemini
    handles Indic/CJK far better than a generic BPE (Bengali 0.88x, Japanese
    0.88x — below Swedish).
  * mistral  — server-side prompt_tokens from a max_tokens=1 completion
    (~250-sentence sample; Mistral has no free tokenize API).
  * openrouter / unknown models fall back to the densest family (max), i.e. the
    most conservative correction.
"""

from __future__ import annotations

# out_tokens(target) / out_tokens(Swedish), per tokenizer family. See module doc.
_REL: dict[str, dict[str, float]] = {
    "Malayalam": {"openai": 1.44, "anthropic": 3.98, "google": 1.32, "mistral": 1.82},
    "Tamil": {"openai": 1.46, "anthropic": 3.01, "google": 1.07, "mistral": 1.56},
    "Telugu": {"openai": 1.44, "anthropic": 2.82, "google": 1.29, "mistral": 1.62},
    "Bengali": {"openai": 1.26, "anthropic": 2.70, "google": 0.88, "mistral": 1.48},
    "Thai": {"openai": 1.46, "anthropic": 2.65, "google": 1.15, "mistral": 1.73},
    "Greek": {"openai": 1.58, "anthropic": 2.45, "google": 1.57, "mistral": 1.52},
    "Marathi": {"openai": 1.35, "anthropic": 2.39, "google": 1.02, "mistral": 1.56},
    "Urdu": {"openai": 1.23, "anthropic": 2.39, "google": 1.11, "mistral": 1.28},
    "Hindi": {"openai": 1.17, "anthropic": 2.19, "google": 0.96, "mistral": 1.30},
    "Persian": {"openai": 1.14, "anthropic": 1.92, "google": 1.06, "mistral": 1.03},
    "Belarusian": {"openai": 1.49, "anthropic": 1.91, "google": 1.58, "mistral": 1.57},
    "Arabic": {"openai": 1.02, "anthropic": 1.82, "google": 1.07, "mistral": 0.92},
    "Hebrew": {"openai": 1.10, "anthropic": 1.67, "google": 1.25, "mistral": 1.18},
    "Vietnamese": {"openai": 1.09, "anthropic": 1.67, "google": 0.99, "mistral": 1.01},
    "Korean": {"openai": 1.09, "anthropic": 1.61, "google": 1.00, "mistral": 0.95},
    "Latvian": {"openai": 1.35, "anthropic": 1.43, "google": 1.37, "mistral": 1.40},
    "Albanian": {"openai": 1.35, "anthropic": 1.41, "google": 1.41, "mistral": 1.32},
    "Filipino": {"openai": 1.25, "anthropic": 1.41, "google": 1.31, "mistral": 1.34},
    "Ukrainian": {"openai": 1.30, "anthropic": 1.37, "google": 1.17, "mistral": 1.26},
    "Icelandic": {"openai": 1.19, "anthropic": 1.33, "google": 1.34, "mistral": 1.36},
    "Russian": {"openai": 1.06, "anthropic": 1.35, "google": 1.01, "mistral": 1.11},
    "Turkish": {"openai": 1.05, "anthropic": 1.35, "google": 0.99, "mistral": 1.04},
    "Finnish": {"openai": 1.15, "anthropic": 1.34, "google": 1.20, "mistral": 1.17},
    "Macedonian": {"openai": 1.31, "anthropic": 1.34, "google": 1.28, "mistral": 1.20},
    "Lithuanian": {"openai": 1.26, "anthropic": 1.33, "google": 1.23, "mistral": 1.26},
    "Hungarian": {"openai": 1.32, "anthropic": 1.22, "google": 1.21, "mistral": 1.15},
    "Serbian (Cyrillic)": {"openai": 1.32, "anthropic": 1.26, "google": 1.25, "mistral": 1.21},
    "Swahili": {"openai": 1.10, "anthropic": 1.31, "google": 1.18, "mistral": 1.29},
    "Bulgarian": {"openai": 1.27, "anthropic": 1.28, "google": 1.17, "mistral": 1.19},
    "Japanese": {"openai": 1.23, "anthropic": 1.28, "google": 0.88, "mistral": 1.12},
    "Slovak": {"openai": 1.25, "anthropic": 1.25, "google": 1.17, "mistral": 1.19},
    "Estonian": {"openai": 1.10, "anthropic": 1.24, "google": 1.13, "mistral": 1.13},
    "German": {"openai": 0.96, "anthropic": 1.21, "google": 0.96, "mistral": 0.93},
    "Polish": {"openai": 1.21, "anthropic": 1.19, "google": 1.09, "mistral": 1.12},
    "Malay": {"openai": 0.96, "anthropic": 1.20, "google": 0.89, "mistral": 0.97},
    "Romanian": {"openai": 1.20, "anthropic": 1.15, "google": 1.14, "mistral": 1.14},
    "Czech": {"openai": 1.18, "anthropic": 1.14, "google": 1.10, "mistral": 1.09},
    "Indonesian": {"openai": 0.91, "anthropic": 1.18, "google": 0.84, "mistral": 0.95},
    "Mandarin (Simplified)": {"openai": 0.94, "anthropic": 1.15, "google": 0.80, "mistral": 1.08},
    "Mandarin (Traditional)": {"openai": 1.05, "anthropic": 1.14, "google": 0.82, "mistral": 1.07},
    "Slovenian": {"openai": 1.12, "anthropic": 1.08, "google": 1.14, "mistral": 1.13},
    "Catalan": {"openai": 1.09, "anthropic": 1.08, "google": 1.12, "mistral": 1.03},
    "French": {"openai": 1.00, "anthropic": 1.12, "google": 1.01, "mistral": 0.95},
    "Bosnian": {"openai": 1.11, "anthropic": 1.08, "google": 1.08, "mistral": 1.11},
    "Croatian": {"openai": 1.10, "anthropic": 1.06, "google": 1.08, "mistral": 1.11},
}


def family_of(model: str) -> str:
    """Tokenizer family for a (possibly litellm-prefixed) model id. Unknown and
    OpenRouter ids return "other" → the densest-family fallback in `_rel`."""
    m = (model or "").lower()
    if m.startswith("claude-") or m.startswith("anthropic/"):
        return "anthropic"
    if m.startswith("gpt-") or m.startswith("openai/") or m in ("o1", "o3", "o4-mini"):
        return "openai"
    if m.startswith("gemini/") or "gemini" in m:
        return "google"
    if m.startswith("mistral/") or "mistral" in m:
        return "mistral"
    # DeepSeek has no column and deliberately falls through to "other", i.e. the
    # DENSEST family — the conservative direction, which over-quotes rather than
    # under-quotes a dense-script target. Measuring a real column costs one API
    # call per language and only moves non-Latin targets; do it if DeepSeek
    # becomes a common choice for CJK/Indic, not before.
    return "other"  # openrouter + deepseek + unknown → conservative fallback


def _rel(model: str, target_language: str | None) -> float:
    """Output-token density of `target_language` relative to Swedish for
    `model`'s tokenizer family. 1.0 for Latin/unknown targets (unchanged)."""
    if not target_language:
        return 1.0
    row = _REL.get(target_language)
    if not row:
        return 1.0
    return row.get(family_of(model), max(row.values()))


def relative_output_factor(model: str, target_language: str | None) -> float:
    """Multiplier on a Swedish-calibrated OUTPUT_EXPANSION for this
    (model-family, target-language). 1.0 leaves Latin-script targets unchanged;
    e.g. Bengali on an Anthropic model ~2.70 but on Gemini ~0.88. Used by the
    cost estimate."""
    return _rel(model, target_language)


def sub_batch_budget_factor(model: str, target_language: str | None) -> float:
    """Multiplier (<=1.0) on the Latin-calibrated sub-batch char budget so a
    denser target's output still clears the per-request cap (D-146). It exactly
    preserves the Swedish safety margin: a target whose output is R x denser gets
    a 1/R budget. Never enlarges the budget (targets lighter than Swedish stay at
    1.0). Latin/unknown targets → 1.0 = unchanged behaviour."""
    return min(1.0, 1.0 / _rel(model, target_language))
