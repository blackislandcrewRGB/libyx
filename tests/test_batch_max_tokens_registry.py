"""Every selectable model must have an explicit batch output-token cap.

D-117 root cause: models absent from _BATCH_MAX_TOKENS_BY_MODEL silently
fell back to the conservative 16 384 default. Large chapters then truncated
at the cap; post-Fix-B the truncation is detected and the D-084 guard
aborts the whole finalize — a paid batch discarded because of a missing
dict entry. This test makes the gap impossible to reintroduce: adding a
model to app.models.MODELS without a cap entry fails CI.
"""

from __future__ import annotations

import logging

from app.batch_providers import (
    _BATCH_MAX_TOKENS_BY_MODEL,
    _BATCH_MAX_TOKENS_DEFAULT,
    _batch_max_tokens,
    _strip_litellm_prefix,
)
from app.models import MODELS


def test_every_registry_model_has_explicit_batch_cap():
    missing = [
        m.id for m in MODELS
        if _strip_litellm_prefix(m.id) not in _BATCH_MAX_TOKENS_BY_MODEL
    ]
    assert not missing, (
        f"Models without an explicit _BATCH_MAX_TOKENS_BY_MODEL entry: "
        f"{missing}. They would fall back to the "
        f"{_BATCH_MAX_TOKENS_DEFAULT}-token default — the D-117 root cause. "
        f"Add entries in app/batch_providers.py."
    )


def test_unmapped_model_falls_back_with_loud_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="app.batch_providers"):
        cap = _batch_max_tokens("some-future-model")
    assert cap == _BATCH_MAX_TOKENS_DEFAULT
    assert any(
        "some-future-model" in r.message and "D-117" in r.message
        for r in caplog.records
    )


def test_gpt41_family_capped_at_hard_model_max():
    """32 768 is the GPT-4.1 family's hard output cap — a higher value is
    rejected with a 400 on every request in the batch, so the entry must
    never be 'bumped to the 64k baseline'."""
    assert _batch_max_tokens("gpt-4.1") == 32768
    assert _batch_max_tokens("gpt-4.1-mini") == 32768


def test_mistral_latest_aliases_above_d117_default():
    """The exact models that triggered D-117 — must stay above the old
    16 384 fallback."""
    for model in ("mistral-small-latest",
                  "mistral-medium-latest",
                  "mistral-large-latest"):
        assert _batch_max_tokens(model) > _BATCH_MAX_TOKENS_DEFAULT, model


def test_batch_max_tokens_strips_litellm_prefix(caplog):
    """The lookup must normalize the litellm prefix before hitting the table.

    jobs.py's _sub_batch_char_budget calls _batch_max_tokens with the full
    litellm id ('gemini/gemini-2.5-pro'), not the bare table key. Without the
    strip, every gemini/* and mistral/* id missed its 64000 entry, fell back to
    the 16384 default, and over-split the batch (no truncation — the submit
    path sends the correct max_tokens — but ~4x too many sub-batches). The bare
    Anthropic/OpenAI ids carry no prefix, so they were unaffected; this guards
    the prefixed providers. Observed on a real gemini-2.5-pro run (2026-06-29).
    """
    for prefixed, bare in (
        ("gemini/gemini-2.5-pro",         "gemini-2.5-pro"),
        ("gemini/gemini-3.1-pro-preview", "gemini-3.1-pro-preview"),
        ("mistral/mistral-large-latest",  "mistral-large-latest"),
    ):
        assert (
            _batch_max_tokens(prefixed)
            == _batch_max_tokens(bare)
            > _BATCH_MAX_TOKENS_DEFAULT
        ), prefixed

    # A mapped prefixed id must NOT trip the D-117 fallback warning.
    with caplog.at_level(logging.WARNING, logger="app.batch_providers"):
        _batch_max_tokens("gemini/gemini-2.5-pro")
    assert not any("D-117" in r.message for r in caplog.records)
