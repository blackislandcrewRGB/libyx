"""Record the exact translation system prompt for the in-app transparency panel.

The "Show the prompt" button in the running-job view reads a JSON artifact
written here at batch submit. It lets the user see exactly what instructions
the model is steered by — the base rules plus everything contributed by the
glossary, the voice & style profile, and any custom instructions.

This is a read-only debug/transparency artifact. The pipeline never reads it
back, and every write is best-effort: a failure here must never block or fail
a batch that was already submitted to the provider.

The prompt is reconstructed by calling the *same* builders the submit path
uses (``_build_system_prompt`` / ``_build_user_prompt`` in
``app.batch_providers``). Because those builders are pure functions of
``(target_language, glossary, custom_instructions)`` — all of which are passed
through verbatim — the recorded prompt is byte-identical to the one sent, minus
the cache-padding suffix (``_pad_system_prompt_for_cache``), which is
meaningless filler and is deliberately not shown.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from app.storage import BookPaths, write_text_atomic

logger = logging.getLogger(__name__)

# Bump when the artifact shape changes so the frontend can guard on it.
PROMPT_RECORD_VERSION = 1

# Illustrative stand-in for the per-chapter marked text in the user-message
# template. The real payload is the whole chapter's marked HTML (one batch
# request per chapter); showing it verbatim would be huge and unhelpful.
_CHAPTER_PLACEHOLDER = (
    "⟦P1⟧<this chapter's marked HTML — one batch request per chapter>⟦/P1⟧"
)

# Realtime sends each chapter as a JSON object of text blocks (see the example
# baked into _SYSTEM_TEMPLATE in translator.py); the model returns translations
# keyed by block id. This template mirrors that shape. Polish uses the same
# {"blocks":[{id,html}…]} contract (see app.polish_prompts), so both kinds reuse
# this template for the per-chapter user-message preview.
_REALTIME_USER_TEMPLATE = (
    '{"blocks": [{"id": 0, "html": "<this chapter\'s paragraph blocks, '
    'one entry per element>"}, ...]}'
)


def _assemble_record(
    *,
    job_id: str,
    mode: str,
    provider: str | None,
    model: str,
    target_language: str,
    glossary: dict | None,
    custom: str,
    system_prompt: str,
    user_prompt_template: str,
    voice_stripped_by_custom: bool = True,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the artifact dict + the honest voice/custom flags.

    Shared by the translate and polish writers. ``job_id`` stamps which run
    produced this record. The panel compares it to the active job and shows
    "preparing…" on a mismatch, so a previous run's record (same book, still on
    disk) is never shown as the current run's.

    ``voice_stripped_by_custom`` captures the one behavioural difference between
    translate and polish: translate's builder *replaces* the AI-generated voice
    profile with custom instructions, so the two are mutually exclusive; polish
    keeps the voice block AND layers custom instructions on top (they take
    priority but don't strip it). The flags must reflect what actually reached
    the model, so the rule is parameterised rather than duplicated.

    ``extra`` merges kind-specific fields (e.g. polish ``intensity``) into the
    record without bloating the shared signature.
    """
    has_voice = bool(glossary and glossary.get("voice_profile"))
    has_custom = bool(custom)
    if voice_stripped_by_custom:
        voice_included = has_voice and not has_custom
        voice_overridden = has_voice and has_custom
    else:
        voice_included = has_voice
        voice_overridden = False
    record = {
        "version": PROMPT_RECORD_VERSION,
        "job_id": job_id,
        "mode": mode,
        "provider": provider,
        "model": model,
        "target_language": target_language,
        "voice_profile_included": voice_included,
        "custom_instructions_included": has_custom,
        "voice_overridden_by_custom": voice_overridden,
        "created_at_unix": int(time.time()),
        "system_prompt": system_prompt,
        "user_prompt_template": user_prompt_template,
    }
    if extra:
        record.update(extra)
    return record


def clear_translate_prompt_record(paths: BookPaths) -> None:
    """Remove any stale prompt record from a previous run of this book.

    Called at the start of a fresh batch translate job so the "Show the prompt"
    panel shows the "preparing…" state during the glossary/voice prep phase —
    rather than surfacing the *previous* run's prompt, which may differ from the
    one this run will actually submit. A fresh record is written once this run's
    submit succeeds. Best-effort: never raises.
    """
    try:
        paths.translate_prompt.unlink(missing_ok=True)
    except OSError:
        logger.debug(
            "Could not clear stale translate prompt for %s",
            getattr(paths, "epub_id", "?"),
        )


def write_batch_translate_prompt_record(
    paths: BookPaths,
    *,
    job_id: str,
    provider: str,
    model: str,
    target_language: str,
    glossary: dict | None,
    custom_instructions: str = "",
) -> None:
    """Build and persist the exact batch translate system prompt.

    Best-effort: all errors are swallowed and logged so a write failure never
    affects a submitted batch. The recorded ``voice_*`` / ``custom_*`` flags
    mirror ``_build_system_prompt``'s override rule (custom instructions strip
    the AI-generated voice profile) so the panel can explain, honestly, which
    style signal actually reached the model.
    """
    try:
        from app.batch_providers import _build_system_prompt, _build_user_prompt

        custom = (custom_instructions or "").strip()
        system_prompt = _build_system_prompt(target_language, glossary, custom)
        user_prompt_template = _build_user_prompt(_CHAPTER_PLACEHOLDER, target_language)

        record = _assemble_record(
            job_id=job_id, mode="batch", provider=provider, model=model,
            target_language=target_language, glossary=glossary, custom=custom,
            system_prompt=system_prompt, user_prompt_template=user_prompt_template,
        )
        write_text_atomic(
            paths.translate_prompt,
            json.dumps(record, ensure_ascii=False, indent=2),
        )
        logger.info(
            "Recorded batch translate prompt for %s (%d chars, provider=%s)",
            paths.epub_id, len(system_prompt), provider,
        )
    except Exception:  # never block a submitted batch on a transparency artifact
        logger.exception(
            "Failed to record translate prompt for %s", getattr(paths, "epub_id", "?")
        )


def write_realtime_translate_prompt_record(
    paths: BookPaths,
    *,
    job_id: str,
    model: str,
    target_language: str,
    glossary: dict | None,
    custom_instructions: str = "",
) -> None:
    """Build and persist the exact realtime (sync) translate system prompt.

    Mirrors the batch writer but uses translator._build_system — realtime has
    a different prompt base and delivers each chapter as JSON blocks. We record
    the stable steering prefix (prev_summary="" / is_retry=False); the
    per-chapter continuity suffix is intentionally excluded — it's context, not
    steering. Best-effort: never raises into the translate loop.
    """
    try:
        from app.translator import _build_system

        custom = (custom_instructions or "").strip()
        system = _build_system(target_language, glossary, "", False, custom)
        # _build_system returns a (stable, dynamic) tuple only when prev_summary
        # or the retry suffix is present; with neither it's a plain str. Guard
        # anyway and keep the stable steering prefix.
        if isinstance(system, tuple):
            system = system[0]

        record = _assemble_record(
            job_id=job_id, mode="realtime", provider=None, model=model,
            target_language=target_language, glossary=glossary, custom=custom,
            system_prompt=system, user_prompt_template=_REALTIME_USER_TEMPLATE,
        )
        write_text_atomic(
            paths.translate_prompt,
            json.dumps(record, ensure_ascii=False, indent=2),
        )
        logger.info(
            "Recorded realtime translate prompt for %s (%d chars)",
            paths.epub_id, len(system),
        )
    except Exception:  # never block the translate loop on a transparency artifact
        logger.exception(
            "Failed to record realtime translate prompt for %s",
            getattr(paths, "epub_id", "?"),
        )


def clear_polish_prompt_record(paths: BookPaths) -> None:
    """Remove any stale polish prompt record from a previous run of this book.

    Mirror of ``clear_translate_prompt_record`` for the polish path: called at
    the start of a fresh polish job so the panel shows "preparing…" during the
    critic/prep phase rather than the previous run's prompt. A fresh record is
    written once this run reaches the model. Best-effort: never raises.
    """
    try:
        paths.polish_prompt.unlink(missing_ok=True)
    except OSError:
        logger.debug(
            "Could not clear stale polish prompt for %s",
            getattr(paths, "epub_id", "?"),
        )


def write_polish_prompt_record(
    paths: BookPaths,
    *,
    job_id: str,
    mode: str,
    provider: str | None,
    model: str,
    target_language: str,
    intensity: str,
    glossary: dict | None,
    custom_instructions: str = "",
) -> None:
    """Build and persist the exact polish system prompt for the panel.

    One writer serves both polish paths: realtime and batch build the prompt
    with the *same* function (``build_polish_system_prompt``), so only ``mode``
    and ``provider`` differ. Realtime passes ``mode="realtime"`` / no provider;
    batch passes ``mode="batch"`` / the resolved provider.

    We record the stable steering prefix — the prompt called with neither
    ``source_context`` nor ``critic_feedback`` returns a single string that is
    identical across every chapter. The per-chapter source text and reviewer
    feedback are the dynamic suffix and are intentionally excluded (they're
    context, not steering), exactly as the realtime translate writer excludes
    the continuity summary.

    Unlike translate, polish layers custom instructions on top of the voice
    profile instead of replacing it, so ``voice_stripped_by_custom=False``.

    Best-effort: all errors are swallowed and logged so a write failure never
    affects a running polish job.
    """
    try:
        from app.polish_prompts import build_polish_system_prompt

        custom = (custom_instructions or "").strip()
        system = build_polish_system_prompt(
            target_language, intensity, glossary, custom,
            source_context=None, critic_feedback=None,
        )
        # Stable-only call returns a plain str; guard for the tuple form anyway
        # and keep the stable prefix.
        if isinstance(system, tuple):
            system = system[0]

        record = _assemble_record(
            job_id=job_id, mode=mode, provider=provider, model=model,
            target_language=target_language, glossary=glossary, custom=custom,
            system_prompt=system, user_prompt_template=_REALTIME_USER_TEMPLATE,
            voice_stripped_by_custom=False,
            extra={"intensity": intensity},
        )
        write_text_atomic(
            paths.polish_prompt,
            json.dumps(record, ensure_ascii=False, indent=2),
        )
        logger.info(
            "Recorded %s polish prompt for %s (%d chars, intensity=%s)",
            mode, paths.epub_id, len(system), intensity,
        )
    except Exception:  # never block a polish job on a transparency artifact
        logger.exception(
            "Failed to record polish prompt for %s", getattr(paths, "epub_id", "?")
        )
