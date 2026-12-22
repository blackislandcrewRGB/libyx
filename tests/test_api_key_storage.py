"""Tests for app.api_key_storage — read, redact and validate provider keys.

Writing is NOT covered here and no longer lives here: keys are stored by
`src-tauri/src/keychain.rs` in `api_keys.json` (mode 0600) and injected into
the sidecar's environment at spawn (D-062). What remains on the Python side
is reading an `.env` a script or a developer set up (`read_env_keys`,
`update_environ`, both used from scripts/), plus the two pure helpers
`redact` and `validate_key_format`.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.api_key_storage import (
    PROVIDERS,
    KeyValidation,
    read_env_keys,
    redact,
    update_environ,
    validate_key_format,
)


# ── PROVIDERS registry ────────────────────────────────────────────────


def test_providers_registry_covers_all_known_providers():
    """get_api_key in batch_providers handles these providers — the settings
    page must surface all of them."""
    assert {spec.provider for spec in PROVIDERS} == {
        "anthropic", "openai", "google", "mistral", "deepseek", "openrouter",
    }


def test_providers_env_var_matches_get_api_key_lookup():
    """Spec env vars must match what batch_providers.get_api_key reads
    from os.environ. A drift here means the UI saves to the wrong var."""
    from app import batch_providers
    src = Path(batch_providers.__file__).read_text(encoding="utf-8")
    for spec in PROVIDERS:
        assert spec.env_var in src, (
            f"PROVIDERS lists {spec.env_var} but batch_providers.py "
            f"never references it — UI would save to a no-op."
        )


# ── redact ────────────────────────────────────────────────────────────


def test_redact_short_key_all_bullets():
    assert redact("abc") == "•••"
    assert redact("ab") == "••"
    assert redact("abcd") == "••••"


def test_redact_long_key_shows_last_four():
    assert redact("sk-ant-api03-EXAMPLE-EvR1") == "•••EvR1"


def test_redact_empty_or_none_returns_empty_string():
    assert redact("") == ""
    assert redact(None) == ""


# ── validate_key_format ──────────────────────────────────────────────


def test_validate_rejects_empty_key():
    res = validate_key_format("anthropic", "")
    assert not res.ok and "tom" in res.reason.lower()


def test_validate_rejects_whitespace_in_value():
    res = validate_key_format("anthropic", "sk-ant-with space")
    assert not res.ok


def test_validate_rejects_equals_in_value():
    """`=` in value would create a malformed `.env` line."""
    res = validate_key_format("anthropic", "sk-ant-foo=bar")
    assert not res.ok


def test_validate_rejects_too_short():
    res = validate_key_format("mistral", "abc")
    assert not res.ok and "kort" in res.reason.lower()


def test_validate_rejects_anthropic_without_prefix():
    res = validate_key_format("anthropic", "abcdefghij1234567890")
    assert not res.ok and "sk-ant-" in res.reason


def test_validate_accepts_well_formed_anthropic_key():
    res = validate_key_format("anthropic", "sk-ant-api03-foo-bar-baz-1234")
    assert res.ok


def test_validate_accepts_openai_key():
    res = validate_key_format("openai", "sk-proj-1234567890abcdef")
    assert res.ok


def test_validate_accepts_gemini_key():
    res = validate_key_format("google", "AIzaSyExampleKey1234567890")
    assert res.ok


def test_validate_accepts_mistral_key_without_prefix():
    """Mistral keys have no fixed prefix — accept any non-trivial alphanum."""
    res = validate_key_format("mistral", "abcdef1234567890XYZW")
    assert res.ok


def test_validate_unknown_provider():
    res = validate_key_format("nonsense", "sk-ant-api03-foo-bar-baz-1234")
    assert not res.ok


# ── read_env_keys ────────────────────────────────────────────────────


def test_read_env_keys_extracts_only_provider_keys(tmp_path: Path):
    env = tmp_path / ".env"
    env.write_text(
        "# Header comment\n"
        "ANTHROPIC_API_KEY=sk-ant-api03-aaa\n"
        "UNRELATED_VAR=keep-me\n"
        "OPENAI_API_KEY=sk-proj-bbb\n"
        "MISTRAL_API_KEY=mistral-ccc\n"
        "GEMINI_API_KEY=AIzaddd\n",
        encoding="utf-8",
    )
    keys = read_env_keys(env)
    assert keys == {
        "ANTHROPIC_API_KEY": "sk-ant-api03-aaa",
        "OPENAI_API_KEY": "sk-proj-bbb",
        "MISTRAL_API_KEY": "mistral-ccc",
        "GEMINI_API_KEY": "AIzaddd",
    }


def test_read_env_keys_strips_quotes(tmp_path: Path):
    """Some users hand-edit with quotes; dotenv accepts both forms."""
    env = tmp_path / ".env"
    env.write_text(
        "ANTHROPIC_API_KEY=\"sk-ant-quoted\"\n"
        "OPENAI_API_KEY='sk-singled'\n",
        encoding="utf-8",
    )
    keys = read_env_keys(env)
    assert keys["ANTHROPIC_API_KEY"] == "sk-ant-quoted"
    assert keys["OPENAI_API_KEY"] == "sk-singled"


def test_read_env_keys_missing_file(tmp_path: Path):
    keys = read_env_keys(tmp_path / "does-not-exist.env")
    assert keys == {}


def test_read_env_keys_partial_set(tmp_path: Path):
    """Absent keys are simply missing from the dict — not None."""
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=sk-ant-only\n", encoding="utf-8")
    keys = read_env_keys(env)
    assert keys == {"ANTHROPIC_API_KEY": "sk-ant-only"}


# ── update_environ ───────────────────────────────────────────────────


def test_update_environ_sets_value():
    fake = {}
    update_environ({"ANTHROPIC_API_KEY": "sk-ant-fresh"}, environ=fake)
    assert fake["ANTHROPIC_API_KEY"] == "sk-ant-fresh"


def test_update_environ_removes_when_value_is_none():
    fake = {"ANTHROPIC_API_KEY": "sk-ant-old"}
    update_environ({"ANTHROPIC_API_KEY": None}, environ=fake)
    assert "ANTHROPIC_API_KEY" not in fake


def test_update_environ_ignores_unknown_vars():
    fake = {}
    update_environ({"RANDOM_VAR": "leak-me"}, environ=fake)
    assert fake == {}


def test_update_environ_default_target_is_os_environ(monkeypatch):
    """Production code calls update_environ() with no `environ` kwarg
    and expects os.environ to mutate."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    update_environ({"OPENAI_API_KEY": "sk-test-default-target"})
    try:
        assert os.environ.get("OPENAI_API_KEY") == "sk-test-default-target"
    finally:
        os.environ.pop("OPENAI_API_KEY", None)
