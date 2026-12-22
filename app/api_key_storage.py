"""Read / write / validate the API keys stored in api_keys.json (mode 0600).

In production, Tauri reads keys from api_keys.json (via keychain.rs) and passes
them to the sidecar via Command::env() — the sidecar reads them as plain
`os.environ` lookups. This module's .env read/write path is retained
for tests and CLI scripts.

Why a custom .env reader/writer instead of e.g. `dotenv.set_key`:
  - We need round-trip preservation: comments, blank lines, ordering, and
    unrelated variables must survive intact. `set_key` is okay-ish but
    has historically rewritten formatting in subtle ways.
  - We need atomic writes (`tmp + os.replace`) so a crash mid-write
    leaves the old file intact. dotenv writes in place.
  - We need redaction for display (last 4 chars shown).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path


# ── Provider registry ────────────────────────────────────────────────


@dataclass(frozen=True)
class ProviderKeySpec:
    """How a provider's key is named, validated, and described in the UI."""

    provider: str             # batch_providers.get_api_key(...) lookup key
    env_var: str              # the actual env variable name in .env
    label: str                # human-readable, shown in the settings UI
    prefix_hint: str          # leading characters real keys start with;
                              # empty string for providers without a stable prefix
    docs_url: str             # where the user goes to find/generate a new key


PROVIDERS: tuple[ProviderKeySpec, ...] = (
    ProviderKeySpec(
        provider="anthropic",
        env_var="ANTHROPIC_API_KEY",
        label="Anthropic (Claude)",
        prefix_hint="sk-ant-",
        docs_url="https://console.anthropic.com/settings/keys",
    ),
    ProviderKeySpec(
        provider="openai",
        env_var="OPENAI_API_KEY",
        label="OpenAI (GPT)",
        prefix_hint="sk-",
        docs_url="https://platform.openai.com/api-keys",
    ),
    ProviderKeySpec(
        provider="google",
        env_var="GEMINI_API_KEY",
        label="Google (Gemini)",
        prefix_hint="AIza",
        docs_url="https://aistudio.google.com/app/apikey",
    ),
    ProviderKeySpec(
        provider="mistral",
        env_var="MISTRAL_API_KEY",
        label="Mistral",
        prefix_hint="",  # Mistral keys are arbitrary alphanumerics
        docs_url="https://console.mistral.ai/api-keys/",
    ),
    ProviderKeySpec(
        provider="deepseek",
        env_var="DEEPSEEK_API_KEY",
        label="DeepSeek",
        # Deliberately empty even though the key we tested begins with "sk-".
        # DeepSeek documents no stable prefix, n=1 is not a format, and the two
        # failure directions are not symmetric: validate_key_format REJECTS a
        # key that does not match the hint, so a guessed prefix can lock out a
        # valid key, while an empty hint can only be too permissive. Fill it in
        # when a real format is documented or seen across several accounts.
        prefix_hint="",
        docs_url="https://platform.deepseek.com/api_keys",
    ),
    ProviderKeySpec(
        provider="openrouter",
        env_var="OPENROUTER_API_KEY",
        label="OpenRouter",
        prefix_hint="sk-or-",
        docs_url="https://openrouter.ai/keys",
    ),
)


def _spec_by_provider(provider: str) -> ProviderKeySpec | None:
    for spec in PROVIDERS:
        if spec.provider == provider:
            return spec
    return None


# ── Default .env path ────────────────────────────────────────────────


def default_env_path() -> Path:
    """Project-root `.env`. `app/api_key_storage.py` → `<project>/.env`."""
    return Path(__file__).resolve().parent.parent / ".env"


# ── Redaction ────────────────────────────────────────────────────────


def redact(key: str | None) -> str:
    """Render a key for display: `sk-ant-•••EvR1` (last 4 chars).

    Empty / None → empty string. Short keys (< 8 chars) → all bullets;
    we never echo more than the last 4 characters even if the key is
    short, since "short" usually means a typo we don't want to confirm.
    """
    if not key:
        return ""
    if len(key) <= 4:
        return "•" * len(key)
    return f"{'•' * 3}{key[-4:]}"


# ── Validation ───────────────────────────────────────────────────────


# Whitespace and '=' would corrupt the .env line; '\n' would split the
# value across lines and silently drop the rest.
_FORBIDDEN_CHARS_RE = re.compile(r"[\s=\x00]")


@dataclass(frozen=True)
class KeyValidation:
    ok: bool
    reason: str = ""


def validate_key_format(provider: str, key: str) -> KeyValidation:
    """Cheap structural checks. Doesn't talk to any provider.

    Catches: empty, whitespace/=/null in value, suspect length, missing
    prefix when the provider has a stable one. The provider-specific
    docstring URL in PROVIDERS lets the UI deep-link to the right
    console page when validation fails.
    """
    if not key:
        return KeyValidation(False, "Nyckeln är tom.")
    if _FORBIDDEN_CHARS_RE.search(key):
        return KeyValidation(False, "Nyckeln får inte innehålla blanksteg, '=' eller kontrolltecken.")
    if len(key) < 8:
        return KeyValidation(False, "Nyckeln är för kort — kontrollera att hela strängen kopierats.")
    if len(key) > 500:
        return KeyValidation(False, "Nyckeln är längre än 500 tecken — sannolikt felklistrad.")

    spec = _spec_by_provider(provider)
    if spec is None:
        return KeyValidation(False, f"Okänd provider: {provider!r}")
    if spec.prefix_hint and not key.startswith(spec.prefix_hint):
        return KeyValidation(
            False,
            f"{spec.label}-nycklar börjar typiskt med '{spec.prefix_hint}'. "
            f"Kontrollera att du kopierat rätt nyckel från {spec.docs_url}.",
        )
    return KeyValidation(True)


# ── Read / write .env ────────────────────────────────────────────────


_ENV_LINE_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")


def read_env_keys(env_path: Path | None = None) -> dict[str, str]:
    """Return `{env_var: value}` for the four provider keys we care about.

    Reads `.env` directly (not `os.environ`) so what's shown in the UI
    is what's actually persisted. Strips matching surrounding quotes
    around the value (some users hand-edit with quotes; both forms are
    valid in the dotenv spec). Missing file → empty dict; absent keys
    → not in the dict.
    """
    path = env_path or default_env_path()
    out: dict[str, str] = {}
    if not path.exists():
        return out
    wanted = {spec.env_var for spec in PROVIDERS}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        m = _ENV_LINE_RE.match(raw_line)
        if not m:
            continue
        name, value = m.group(1), m.group(2)
        if name not in wanted:
            continue
        # Strip a single matching pair of surrounding quotes.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        out[name] = value
    return out


def update_environ(
    updates: dict[str, str | None],
    environ: dict[str, str] | None = None,
) -> None:
    """Apply the same updates to the running process's environment.

    Test/legacy path only. The sidecar receives API keys pre-set by Tauri
    (via Command::env()), so mutations here do not affect production.
    `environ` argument is for unit tests; production passes `os.environ`.
    """
    target = environ if environ is not None else os.environ
    for name, value in updates.items():
        if not any(spec.env_var == name for spec in PROVIDERS):
            continue
        if value is None:
            target.pop(name, None)
        else:
            target[name] = value
