"""Model registry for the UI dropdowns and recommendation logic.

Add a new model by appending a Model entry to MODELS. The `id` is the
LiteLLM-accepted identifier and is what flows through to litellm.acompletion;
everything else is presentation metadata. Cost is a rough $/$$/$$$ band so
the UI can sort and the user can see what they are paying for at a glance.

`recommended_for` lists the passes a model is suitable for:
  - "pass1"  glossary generation (cheap & fast wins)
  - "pass2"  chapter translation  (quality matters more)
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    id: str
    display_name: str
    provider: str
    cost: str
    recommended_for: tuple[str, ...]
    description: str = ""


_COST_RANK: dict[str, int] = {"$": 0, "$$": 1, "$$$": 2}

_FAMILY_DISPLAY: dict[str, str] = {
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "google": "Google",
    "mistral": "Mistral",
    "deepseek": "DeepSeek",
}

_FAMILY_ORDER = ["anthropic", "openai", "google", "mistral", "deepseek"]


@dataclass
class FamilyGroup:
    key: str
    display: str
    models: list[Model]
    price_range: str
    recommended: bool  # True if the global default model is in this family
    selected: bool     # True if this is the initially active tab


MODELS: tuple[Model, ...] = (
    Model(
        id="claude-haiku-4-5-20251001",
        display_name="Claude Haiku 4.5",
        provider="anthropic",
        cost="$",
        recommended_for=("pass1", "pass2"),
        description="Fast and cheap; default for glossary and budget translations.",
    ),
    Model(
        id="claude-sonnet-4-6",
        display_name="Claude Sonnet 4.6",
        provider="anthropic",
        cost="$$",
        recommended_for=("pass2",),
        description="Balanced quality vs. cost — recommended for full-book translation.",
    ),
    Model(
        id="claude-sonnet-5",
        display_name="Claude Sonnet 5",
        provider="anthropic",
        cost="$$",
        recommended_for=("pass2",),
        description="Next-gen Sonnet — near-Opus quality at Sonnet cost. Uses ~30% more "
                    "tokens per text than 4.6 (new tokenizer); intro price through 2026-08-31.",
    ),
    Model(
        id="claude-opus-4-8",
        display_name="Claude Opus 4.8",
        provider="anthropic",
        cost="$$$",
        recommended_for=("pass2",),
        description="Highest quality, slowest, most expensive. Reserve for tricky books.",
    ),
    Model(
        id="claude-opus-5",
        display_name="Claude Opus 5",
        provider="anthropic",
        cost="$$$",
        recommended_for=("pass2",),
        description="Same price and same tokenizer as 4.8 — the same "
                    "book costs the same. Reserve for tricky books.",
    ),
    # Claude 5.5 (D-726). Haiku and Sonnet only; Opus 5.5 was passed over
    # and then superseded by 5.6 (below). Both reject temperature/top_p and
    # think by default — measured 2026-10-15, see
    # docs/MODEL_SCOUT_2026-10-15_INVESTIGATION.md §6.
    Model(
        id="claude-haiku-5-5",
        display_name="Claude Haiku 5.5",
        provider="anthropic",
        cost="$",
        recommended_for=("pass1", "pass2"),
        description="Budget Claude — $0.10/$0.50 per Mtok, a tenth of Haiku 4.5. Uses ~33% "
                    "more tokens per text (new tokenizer), and every rate is 5x above "
                    "100K input tokens.",
    ),
    Model(
        id="claude-sonnet-5-5",
        display_name="Claude Sonnet 5.5",
        provider="anthropic",
        cost="$$",
        recommended_for=("pass2",),
        description="Same $2/$10 per Mtok as Sonnet 5. Uses ~33% more "
                    "tokens per text than 4.6 (new tokenizer).",
    ),
    # Claude 5.6 (D-732). Thinking cannot be switched off on either; Off runs at
    # effort low (`_ANTHROPIC_NO_OFF`). Opus 5.6 requires 30-day data retention
    # at Anthropic, which its card says. docs/MODEL_SCOUT_2026-12-22_INVESTIGATION.md
    Model(
        id="claude-opus-5-6",
        display_name="Claude Opus 5.6",
        provider="anthropic",
        cost="$$$",
        recommended_for=("pass2",),
        description="Newest Opus — $4/$20 per Mtok, a fifth below Opus 5. Anthropic "
                    "keeps the data for 30 days.",
    ),
    Model(
        id="claude-sonnet-5-6",
        display_name="Claude Sonnet 5.6",
        provider="anthropic",
        cost="$$",
        recommended_for=("pass2",),
        description="Newest Sonnet — same $2/$10 per Mtok as 5.5, but thinks a little "
                    "even when thinking is off.",
    ),
    Model(
        id="mistral/mistral-small-latest",
        display_name="Mistral Small",
        provider="mistral",
        cost="$",
        recommended_for=("pass1", "pass2"),
        description="Cheap European model; decent quality for routine translation.",
    ),
    Model(
        id="mistral/mistral-medium-latest",
        display_name="Mistral Medium",
        provider="mistral",
        cost="$$",
        recommended_for=("pass2",),
        description="Strong on European languages.",
    ),
    Model(
        id="mistral/mistral-large-latest",
        display_name="Mistral Large 3",
        provider="mistral",
        cost="$$",
        recommended_for=("pass2",),
        description="Strong on European languages.",
    ),
    Model(
        id="gpt-4.1",
        display_name="GPT-4.1",
        provider="openai",
        cost="$$",
        recommended_for=("pass2",),
        description="OpenAI's flagship — strong general translator.",
    ),
    Model(
        id="gpt-5.4",
        display_name="GPT-5.4",
        provider="openai",
        cost="$$",
        recommended_for=("pass2",),
        description="OpenAI's flagship — strong general translator.",
    ),
    Model(
        id="gemini/gemini-3.1-flash-lite",
        display_name="Gemini 3.1 Flash-Lite",
        provider="google",
        cost="$",
        recommended_for=("pass1", "pass2"),
        description="Google's lightest and cheapest model — fast for glossary extraction and volume passes.",
    ),
    Model(
        id="gemini/gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash-Lite",
        provider="google",
        cost="$",
        recommended_for=("pass1", "pass2"),
        description="Google's budget model — fast and cheap for glossary extraction and volume passes.",
    ),
    Model(
        id="gemini/gemini-3.8-flash",
        display_name="Gemini 3.8 Flash",
        provider="google",
        cost="$$",
        recommended_for=("pass2",),
        description="Google's current flagship Flash — stronger than Flash-Lite for translation, at a higher price.",
    ),
    # Gemini 4 Carbon (D-732) replaced Argon, which Google closed to new projects
    # and routes here since 2026-12-15. Same caps adapter in translator.py.
    Model(
        id="gemini/gemini-4-carbon",
        display_name="Gemini 4 Carbon",
        provider="google",
        cost="$$",
        recommended_for=("pass2",),
        description="Google's flagship — $4/$20 per Mtok. Paid tier only.",
    ),
    Model(
        id="gemini/gemini-helium",
        display_name="Gemini Helium",
        provider="google",
        cost="$$",
        recommended_for=("pass2",),
        description="Google's newest mid-size model — $1.50/$7.50 per Mtok.",
    ),
    Model(
        id="gpt-4.1-mini",
        display_name="GPT-4.1 Mini",
        provider="openai",
        cost="$",
        recommended_for=("pass1", "pass2"),
        description="OpenAI mini model — cost-efficient, strong on routine tasks.",
    ),
    Model(
        id="gpt-5.4-mini",
        display_name="GPT-5.4 Mini",
        provider="openai",
        cost="$",
        recommended_for=("pass1", "pass2"),
        description="Next-gen OpenAI mini model — fast and cost-efficient for most translation tasks.",
    ),
    Model(
        id="gpt-5.4-nano",
        display_name="GPT-5.4 Nano",
        provider="openai",
        cost="$",
        recommended_for=("pass1", "pass2"),
        description="Cheapest OpenAI option — best for glossary extraction and high-volume passes.",
    ),
    # o3 — RETIRED from the picker (session 261), same pattern as Gemini 2.5
    # (D-236): out of MODELS, kept in pricing.py + colophon so books already
    # translated with it still cost-account and still name their model.
    #
    # It was the odd one out in every dimension the reasoning work touched: the
    # only model here that cannot run without reasoning at all (it 400s on
    # `reasoning_effort="none"`, measured), the only one whose default is already
    # its top level (576 reasoning tokens both with the parameter omitted and at
    # `high`), and a generation behind everything else in the OpenAI panel. With
    # it gone the reasoning level's rules are uniform across the picker.
    Model(
        id="gpt-5.5",
        display_name="GPT-5.5",
        provider="openai",
        cost="$$$",
        recommended_for=("pass2",),
        description="OpenAI's most capable model — premium quality for complex or literary texts.",
    ),
    Model(
        id="gpt-5.6-luna",
        display_name="GPT-5.6 Luna",
        provider="openai",
        cost="$",
        recommended_for=("pass1", "pass2"),
        description="Newest OpenAI generation, built for high-volume work — cheapest of the "
                    "GPT-5.6 tier ($0.20/$1.20 per Mtok since 2026-07-30) and a good "
                    "glossary/draft pick.",
    ),
    Model(
        id="gpt-5.6-terra",
        display_name="GPT-5.6 Terra",
        provider="openai",
        cost="$$",
        recommended_for=("pass2",),
        description="Newest OpenAI generation, balanced tier — $2/$12 per Mtok since "
                    "2026-07-30, which now undercuts GPT-5.4 with a newer model behind it.",
    ),
    Model(
        id="gpt-5.6-sol",
        display_name="GPT-5.6 Sol",
        provider="openai",
        cost="$$$",
        recommended_for=("pass2",),
        description="OpenAI's most capable model — same price as GPT-5.5 ($5/$30 per Mtok). "
                    "Its premium is deeper reasoning, which translation benefits little from.",
    ),
    # GPT-6 (D-725). Sol and Luna only — Astra ($10/$50) was left out on
    # purpose, and GPT-5.6 stays as the fallback generation. litellm 1.91.3
    # does not know these ids as reasoning models; see
    # `_adapt_openai_kwargs_for_litellm` in translator.py.
    Model(
        id="gpt-6-luna",
        display_name="GPT-6 Luna",
        provider="openai",
        cost="$",
        recommended_for=("pass1", "pass2"),
        description="Newest OpenAI generation, budget tier — $0.10/$0.50 per Mtok, half "
                    "of GPT-5.6 Luna, and the fastest OpenAI model measured on Libyx's "
                    "translate prompt.",
    ),
    Model(
        id="gpt-6-sol",
        display_name="GPT-6 Sol",
        provider="openai",
        cost="$$",
        recommended_for=("pass2",),
        description="Newest OpenAI generation, mid tier — $2/$10 per Mtok, half of "
                    "GPT-5.6 Sol and below GPT-5.6 Terra on output.",
    ),
    # GPT-6.1 Sol (D-728). Same price as GPT-6 Sol, half its cached-input rate,
    # and no `none` reasoning level — Off runs at Low on it (_OPENAI_NO_NONE).
    Model(
        id="gpt-6.1-sol",
        display_name="GPT-6.1 Sol",
        provider="openai",
        cost="$$",
        recommended_for=("pass2",),
        description="Newest OpenAI generation, mid tier — $2/$10 per Mtok like GPT-6 "
                    "Sol, half its cached-input rate. Cannot switch reasoning off; "
                    "Low is its floor.",
    ),
    # GPT-6.2 Sol (D-731). GPT-6.1 Sol's price and behaviour, probed 2026-11-24:
    # no `none` level either, so Off runs at Low on it (_OPENAI_NO_NONE).
    Model(
        id="gpt-6.2-sol",
        display_name="GPT-6.2 Sol",
        provider="openai",
        cost="$$",
        recommended_for=("pass2",),
        description="Newest OpenAI generation, mid tier — $2/$10 per Mtok like GPT-6.1 "
                    "Sol. Cannot switch reasoning off; Low is its floor.",
    ),
    # GPT-6.1 Terra (D-732): takes `none`, unlike the 6.1 and 6.2 Sols.
    Model(
        id="gpt-6.1-terra",
        display_name="GPT-6.1 Terra",
        provider="openai",
        cost="$",
        recommended_for=("pass1", "pass2"),
        description="Half the price of GPT-6.2 Sol — $1/$5 per Mtok.",
    ),
    Model(
        id="gemini/gemini-3.1-pro-preview",
        display_name="Gemini 3.1 Pro",
        provider="google",
        cost="$$",
        recommended_for=("pass2",),
        description="Google Gemini 3.1 Pro — >200K input tokens billed at 2× rate.",
    ),
    # DeepSeek — the LiteLLM-prefixed form is mandatory, not stylistic: the bare
    # `deepseek-v4-flash` is in litellm 1.91.3's cost map but does NOT route
    # (`get_llm_provider` → "LLM Provider NOT provided"), while the prefixed id
    # resolves from the prefix alone. See docs/DEEPSEEK_PROVIDER_INVESTIGATION.md §1.2.
    #
    # Both are cost="$": V4 Pro's $0.435/$0.87 is cheaper per book than every
    # "$$" model in the picker (Mistral Medium included). Equal cost ranks sort
    # stably, so listing Flash first here is what puts it first in the panel.
    Model(
        id="deepseek/deepseek-v4-flash",
        display_name="DeepSeek V4.1 Flash",
        provider="deepseek",
        cost="$",
        recommended_for=("pass1", "pass2"),
        description="Cheapest model here — $0.30/$1.20 per Mtok at peak, half "
                    "that off-peak, 1M context. Strong on non-English targets. "
                    "Hosted in China.",
    ),
    Model(
        id="deepseek/deepseek-v4-pro",
        display_name="DeepSeek V4 Pro",
        provider="deepseek",
        cost="$",
        recommended_for=("pass2",),
        description="DeepSeek's frontier model at a budget price — $1.32/$3.96 "
                    "per Mtok at peak, half that off-peak, 1M context. "
                    "Hosted in China.",
    ),
)


# Per-provider concurrency caps for the LLM semaphore in translator.py.
# Override at runtime via env var PROVIDER_PARALLEL_OVERRIDE_{PROVIDER}
# (e.g. PROVIDER_PARALLEL_OVERRIDE_OPENAI=12). Values are tuned for
# OTPM-bound workloads on default tier levels; adjust up when upgraded.
PROVIDER_PARALLEL_DEFAULTS: dict[str, int] = {
    # 4 was chosen believing OUTPUT tokens per minute were the binding axis
    # ("Sonnet 4.6 Tier 2: ~22/min OTPM-bound"). Measured over 297 real
    # rate-limit observations from the library, that is not what happens: the
    # output axis never dropped below 97.8 % headroom while INPUT bottomed at
    # 40.2 %, on a 450 000-token input ceiling — a book sends the system prompt
    # plus 64 blocks of source on every call, and gets back less than it sent.
    # The NUMBER is left alone: nothing measured says 4 is wrong, only that the
    # reason recorded for it was. Raising it is a separate question and the
    # trough above is the argument against doing so casually. See
    # docs/ANTHROPIC_REASONING_AND_PARALLELISM_INVESTIGATION.md §3.
    "anthropic":   4,
    "openai":      8,   # GPT-4.1 Tier 1+: TPM-rich, RPM-rare bottleneck
    "google":      6,   # Gemini Flash: very high TPM; Pro is lower (see below)
    "mistral":     4,   # baseline ~5 RPS
    "openrouter":  4,   # estimate — OR rate limits vary per model/tier
    # DeepSeek publishes CONCURRENCY caps, not RPM/TPM: 2500 (Flash) / 500 (Pro).
    # Both are far above anything Libyx does, so this number is not a provider
    # bound — it is our own pacing choice, set level with OpenAI. DeepSeek also
    # sends no x-ratelimit-* headers, so _compute_adaptive_delay has nothing to
    # read and stays at _DELAY_FAST; that is correct here rather than a gap,
    # because there is no limit to back off from.
    "deepseek":    8,
}

# Model-specific concurrency override — takes precedence over the per-provider
# default. Gemini *Pro* tiers cap RPM far lower than Flash (e.g. 25 RPM on lower
# tiers vs thousands), so a burst at the google default (6) overshoots the RPM
# ceiling and churns 429s — most visibly during a realtime rescue, where Libyx
# re-does a garbled chapter's blocks with many quick direct calls. Cap Pro
# lower; Flash keeps the provider default. Env override:
# MODEL_PARALLEL_OVERRIDE_GEMINI_PRO=N.
GEMINI_PRO_PARALLEL_DEFAULT = 2


def model_parallel_override(model_id: str) -> int | None:
    """Concurrency cap for a model whose tier RPM is low enough that the
    per-provider default overshoots. Returns None when the provider default
    applies. Currently only Gemini Pro (Flash keeps the google default)."""
    m = (model_id or "").lower()
    if m.startswith("gemini/") and ("pro" in m or "argon" in m or "carbon" in m):
        return int(os.environ.get(
            "MODEL_PARALLEL_OVERRIDE_GEMINI_PRO", GEMINI_PRO_PARALLEL_DEFAULT))
    return None

# UI-friendly target-language list. Values are English language names — they
# flow through to the prompt as {target_language} and to the colophon strings
# dict lookup, so English names work best for both purposes.
# Mirrors #target-language-select in index.html (Swedish first, then
# alphabetical) — keep the two in sync.
TARGET_LANGUAGES: tuple[tuple[str, str], ...] = (
    ("Swedish", "Swedish"),
    ("Albanian", "Albanian"),
    ("Arabic", "Arabic"),
    ("Belarusian", "Belarusian"),
    ("Bengali", "Bengali"),
    ("Bosnian", "Bosnian"),
    ("Bulgarian", "Bulgarian"),
    ("Catalan", "Catalan"),
    ("Croatian", "Croatian"),
    ("Czech", "Czech"),
    ("Danish", "Danish"),
    ("Dutch", "Dutch"),
    ("English", "English"),
    ("Estonian", "Estonian"),
    ("Filipino", "Filipino"),
    ("Finnish", "Finnish"),
    ("French", "French"),
    ("Galician", "Galician"),
    ("German", "German"),
    ("Greek", "Greek"),
    ("Hebrew", "Hebrew"),
    ("Hindi", "Hindi"),
    ("Hungarian", "Hungarian"),
    ("Icelandic", "Icelandic"),
    ("Indonesian", "Indonesian"),
    ("Italian", "Italian"),
    ("Japanese", "Japanese"),
    ("Korean", "Korean"),
    ("Latvian", "Latvian"),
    ("Lithuanian", "Lithuanian"),
    ("Macedonian", "Macedonian"),
    ("Malay", "Malay"),
    ("Malayalam", "Malayalam"),
    ("Mandarin (Simplified)", "Mandarin (Simplified)"),
    ("Mandarin (Traditional)", "Mandarin (Traditional)"),
    ("Marathi", "Marathi"),
    ("Norwegian (Bokmål)", "Norwegian (Bokmål)"),
    ("Norwegian (Nynorsk)", "Norwegian (Nynorsk)"),
    ("Persian", "Persian"),
    ("Polish", "Polish"),
    ("Portuguese (Brazil)", "Portuguese (Brazil)"),
    ("Portuguese (Portugal)", "Portuguese (Portugal)"),
    ("Romanian", "Romanian"),
    ("Russian", "Russian"),
    ("Serbian (Cyrillic)", "Serbian (Cyrillic)"),
    ("Serbian (Latin)", "Serbian (Latin)"),
    ("Slovak", "Slovak"),
    ("Slovenian", "Slovenian"),
    ("Spanish", "Spanish"),
    ("Swahili", "Swahili"),
    ("Tamil", "Tamil"),
    ("Telugu", "Telugu"),
    ("Thai", "Thai"),
    ("Turkish", "Turkish"),
    ("Ukrainian", "Ukrainian"),
    ("Urdu", "Urdu"),
    ("Vietnamese", "Vietnamese"),
)

# Default model id per pass — single source of truth for template defaults.
_PASS_DEFAULTS: dict[str, str] = {
    "pass1": "claude-haiku-4-5-20251001",
    "pass2": "claude-sonnet-4-6",
}


def default_model_for(pass_name: str) -> str:
    """Return the default model id for a given pass."""
    return _PASS_DEFAULTS.get(pass_name, "claude-sonnet-4-6")


# Cheapest glossary-suitable (Pass 1a) model per provider that actually emits the
# glossary's decision fields. Used when the user leaves the glossary Extraction
# model at "(same as translation model)": the glossary phase then runs on a cheap
# model from the SAME provider as the primary translate model, so the user's
# primary API key covers it. This previously defaulted to a hardcoded Anthropic
# model, which aborted the whole run for a user who only had an
# OpenAI/Google/Mistral key (the H8 Start gate treats an empty glossary model as
# "inherits the primary provider", so nothing warned them up front).
#
# Mirrors GLOSSARY_FALLBACK_MODEL in src/main.ts — gated by
# tests/test_glossary_default_parity.py, because the estimate prices whichever
# model the TS map names and the sidecar bills whichever this one names.
#
# MEASURED, 12 production Pass-1a calls over 2 books, EN→SV
# (docs/GLOSSARY_EXTRACTION_INVESTIGATION.md §9.9): `name_renderings` coverage —
# the D-249 mechanism that lets an entry carry an answer — is unstable on almost
# every model, swinging 15-97 percentage points between two books. Two are
# stable, and they are the two OpenAI tiers: gpt-5.4-nano at 0.0 %/1.5 % (it
# never produces the field) and gpt-5.4-mini at 100 %/96.0 %.
#
# So OpenAI moved nano → mini: a consistently-dead feature for +$0.04/book.
# The other three are deliberately UNCHANGED — their instability is a defect in
# the extraction instruction, not something a different default fixes, and
# picking between two unstable models on n=2 would be a coin toss.
_GLOSSARY_DEFAULT_BY_PROVIDER: dict[str, str] = {
    "anthropic": "claude-haiku-4-5-20251001",
    "openai":    "gpt-5.4-mini",
    "google":    "gemini/gemini-3.1-flash-lite",
    "mistral":   "mistral/mistral-small-latest",
    # DeepSeek has exactly two models, so "cheap one on the same provider" has
    # only one answer. Reachable only because the json_schema→json_object
    # downgrade was widened to cover DeepSeek: its API refuses json_schema
    # outright (400 "This response_format type is unavailable now"), which used
    # to be unrecoverable here — see translator._refuses_json_schema.
    "deepseek":  "deepseek/deepseek-v4-flash",
}


def _provider_of_model(model_id: str) -> str:
    """Best-effort provider family from a LiteLLM model id (mirrors
    modelToProvider in src/main.ts)."""
    m = model_id or ""
    if m.startswith("claude-"):
        return "anthropic"
    if m.startswith("gpt-") or m == "o3":
        return "openai"
    if m.startswith("gemini/"):
        return "google"
    if m.startswith("mistral/"):
        return "mistral"
    if m.startswith("deepseek/"):
        return "deepseek"
    if m.startswith("openrouter/"):
        return "openrouter"
    return "unknown"


def default_glossary_model_for(primary_model_id: str) -> str:
    """The glossary Pass 1a model to use when the user picked no explicit one.

    Resolves to a cheap model on the SAME provider as the primary translate
    model so the primary API key covers the glossary phase. Falls back to the
    primary model itself when the provider has no dedicated cheap model
    (e.g. OpenRouter, or an unrecognised id) — still same-provider, still
    key-covered. Anthropic resolves to Claude Haiku, unchanged from the old
    hardcoded default, so existing Anthropic runs keep the same (cheap) cost."""
    return _GLOSSARY_DEFAULT_BY_PROVIDER.get(
        _provider_of_model(primary_model_id)
    ) or primary_model_id


def models_for(pass_name: str) -> list[Model]:
    """Return all models recommended for a given pass."""
    return [m for m in MODELS if pass_name in m.recommended_for]


def find_model(model_id: str) -> Model | None:
    """Look up a model by its LiteLLM id."""
    for m in MODELS:
        if m.id == model_id:
            return m
    return None


def family_groups(pass_name: str = "pass2") -> list[FamilyGroup]:
    """Return pass models grouped by provider family, ordered for UI display."""
    default_id = default_model_for(pass_name)
    pass_models = models_for(pass_name)

    by_provider: dict[str, list[Model]] = {}
    for m in pass_models:
        by_provider.setdefault(m.provider, []).append(m)

    for models in by_provider.values():
        models.sort(key=lambda m: _COST_RANK.get(m.cost, 99))

    groups: list[FamilyGroup] = []
    for key in _FAMILY_ORDER:
        if key not in by_provider:
            continue
        models = by_provider[key]
        costs = sorted(_COST_RANK.get(m.cost, 99) for m in models)
        symbols = ["$", "$$", "$$$"]
        price_range = (
            symbols[costs[0]] if costs[0] == costs[-1]
            else f"{symbols[costs[0]]} – {symbols[costs[-1]]}"
        )
        is_recommended = any(m.id == default_id for m in models)
        groups.append(FamilyGroup(
            key=key,
            display=_FAMILY_DISPLAY[key],
            models=models,
            price_range=price_range,
            recommended=is_recommended,
            selected=is_recommended,
        ))

    return groups
