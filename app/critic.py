"""Critic-pass: pure helpers (dataclasses, decision logic, payload validation).

The critic-pass sits between translate_chapter and polish_chapter_blocks
in the polish-job pipeline. It reviews a target-language translation of
the original-language chapter and decides whether polish should run
(decision="polish") or whether the translation is clean enough to ship
as-is (decision="skip").

This module contains only pure helpers — dataclasses, the routing
function, and the payload-validation function. The actual LLM call lives
in app.translator (critic_chapter); the orchestration that wires critic
into the polish-job lives in app.jobs (_run_polish_chapter_loop_and_build).

Authoritative prompt + routing spec
-----------------------------------

Promptdesign, JSON-schema, routing-tröskelvärden, och issue-type-
definitioner är specificerade i docs/CRITIC_PROMPT_DESIGN.md. Den filen
är auktoritativ källa — koden här ska följa den, inte tvärtom. Vid
divergens: läs design-dokumentet och uppdatera koden, inte tvärtom.

CRITIC_PROMPT_VERSION-bump-kriterium
------------------------------------

CRITIC_PROMPT_VERSION versionerar persisterade critic-outputs så att en
promptändring kan invalidera tidigare resultat. Bumpa CRITIC_PROMPT_VERSION
vid:

  - Nya eller borttagna issue-types
  - Ändrad routing-logik (severity-trösklar, gating-regler)
  - Strukturella output-format-ändringar (nya/borttagna JSON-fält)
  - Ny voice/character-fallback-logik

Bumpa INTE vid wording-tweaks, bättre exempel, eller stilistiska
omskrivningar av samma regler. Krav: en pre-bump-kapitel-fil ska
fortfarande vara meningsfull tolkad mot det nya schemat när bumpen
är kosmetisk; en bump tvingar omkörning av critic mot alla affected
kapitel.

Detta kriterium står i modul-docstringen (inte bara inline) så framtida
läsare hittar det när de undrar om en prompt-ändring kräver en bump.

Två versioneringskoncept — håll isär
------------------------------------

Två separata versioner lever i den här modulen:

  - **CRITIC_PROMPT_VERSION** (konstant nedan) — invalidering vid
    prompt-ändringar. Bumpas enligt kriterierna ovan; load_persisted_critic
    returnerar None när en kapitel-fil har en gammal version, vilket
    tvingar omkörning av critic.

  - **CRITIC_FILE_SCHEMA_VERSION** (konstant nedan) — fil-format-evolution.
    Bumpas vid struktur-ändringar i {sid}.critic.json (nya fält,
    omdöpta fält, ändrade serialisering). Skild från prompt-versionen
    eftersom man kan ändra prompten utan att ändra fil-formatet och
    tvärtom.

CALIBRATION_SCHEMA_VERSION i app/calibration.py är en TREDJE separat
sak — versionerar calibration-record-formatet, inte critic-data. Rör
inte härifrån.

Multi-modell-jämförelse är medvetet utanför scope
-------------------------------------------------

Per design lagras critic-resultat per kapitel som
paths.polish_chapters/{sid}.critic.json — en fil per kapitel oavsett
modell, med modellnamn inuti JSON-strukturen. Bok-körningens primära
syfte är att producera en bok, inte ett modell-jämförelse-dataset.

TODO: när behovet uppstår, lägg en separat tools/compare_critic_models.py
som kör critic mot redan-färdiga drafts och sparar resultat i en parallell
experiment-mapp utan att blandas in i bok-pipelinen.
"""

from __future__ import annotations

import difflib
import json
import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from app.env import read_env
from app.storage import write_text_atomic

if TYPE_CHECKING:
    from app.storage import BookPaths

logger = logging.getLogger(__name__)


# ── Type aliases ──────────────────────────────────────────────────────

IssueType = Literal[
    "mistranslation",
    "omission",
    "addition",
    "literalism",
    "voice_drift",
    "awkward_prose",
    "lost_subtext",
    "cultural_miss",
    "register_mismatch",
    "dialogue_flat",
]

Severity = Literal["minor", "moderate", "critical"]

CriticDecision = Literal["skip", "polish"]


# ── Constants for runtime validation ──────────────────────────────────
#
# The Literal aliases above support type-checkers; these tuples are what
# validate_critic_payload checks at runtime. Keep them in sync — any
# change to the issue-type set is a CRITIC_PROMPT_VERSION-bump trigger
# (see module docstring).

CRITIC_ISSUE_TYPES: tuple[str, ...] = (
    "mistranslation",
    "omission",
    "addition",
    "literalism",
    "voice_drift",
    "awkward_prose",
    "lost_subtext",
    "cultural_miss",
    "register_mismatch",
    "dialogue_flat",
)

CRITIC_SEVERITIES: tuple[str, ...] = ("minor", "moderate", "critical")

CRITIC_PROMPT_VERSION = 7
# Bumpas vid semantiska ändringar — se modul-docstringen för kriterium.
# v3: replaced free-text `location` with verbatim `span` (GEMBA-MQM).
# v4: added MQM Accuracy types: mistranslation, omission, addition.
# v5: 25/5/1 weighted scoring (routing logic change — invalidates cached decisions).
# v6: glossary_violation severity capped at moderate (superseded by v7).
# v7: glossary_violation REMOVED entirely (D-139). The glossary "names" list
#     conflates preserve-exactly proper nouns with localizable titles /
#     transliterated names, so the critic flagged every valid localization
#     ("Nikolaj Gogol", "Ögat") as a violation — pure noise (the deterministic
#     glossary check was gated off for the same reason). Terminology is enforced
#     proactively via the translate/polish prompts, not reactively by the critic.

CRITIC_FILE_SCHEMA_VERSION = 2
# File-format version for paths.polish_chapters/{sid}.critic.json.
# Independent of CRITIC_PROMPT_VERSION — see module docstring.
# Bumpa vid struktur-ändringar i den persisterade JSON-formen
# (nya fält, omdöpta fält, ändrad serialisering av befintliga fält).
# v2: `location` replaced by `span` (str | None) in each issue.
# (no bump for v4 prompt — issue schema unchanged, only new enum values)


# ── Dataclasses ───────────────────────────────────────────────────────


@dataclass
class CriticIssue:
    """One issue flagged by the critic. Maps to a single entry in the
    JSON `issues`-array per CRITIC_PROMPT_DESIGN.md §2.3.

    `issue_type` and `severity` are str rather than the Literal aliases
    so dataclass construction stays runtime-validation-free; the Literal
    constraints are enforced by `validate_critic_payload` before
    construction. `suggestion` and `span` are normalised to None at
    parse time when absent or empty.

    `span` is a verbatim fragment copied from the translation that
    anchors the issue to an exact passage. Set to None when the critic
    failed to provide one or when `_scrub_spans` determined the emitted
    span does not appear in the draft (hallucinated). Polish renders a
    non-None span as a quoted anchor so it can locate the passage.
    """

    issue_type: str        # one of CRITIC_ISSUE_TYPES
    severity: str          # one of CRITIC_SEVERITIES
    explanation: str
    span: str | None = None
    suggestion: str | None = None


@dataclass
class CriticResult:
    """One critic-call's worth of output. Either populated from a
    successful LLM call (issues + severity_summary + decision via
    routing) or constructed as a fallback when the call fails / is
    skipped.

    `raw_response_truncated` carries the first chunk of the raw response
    (or a synthetic explanation string for skip / fail paths) so post-hoc
    analysis can reconstruct what the model saw.

    `decision_reason` identifies which routing rule fired, as a short
    machine-readable label. Feeds Step 6 observability counters so we
    can later calibrate routing thresholds. Defined values (one of):

      - "clean"          — issues=[], decision=skip
      - "only_minors"       — <5 minors, score<5, decision=skip
      - "minor_accumulation" — ≥5 minors, score≥5 via 25/5/1 weighting, decision=polish
      - "moderate_<N>"      — N moderate issues, decision=polish
      - "critical_<N>"      — N critical issues, decision=polish
      - "too_short"         — chapter under skip thresholds, no LLM call
      - "critic_failed"     — transient or parse failure, fallback=polish
      - "critic_partial"    — some issues were malformed and dropped;
                              surviving issues kept, decision forced=polish
      - "disabled"          — LIBYX_CRITIC_DISABLE=1 (set by Step 5/6 caller)
    """

    issues: list[CriticIssue]
    severity_summary: dict[str, int]   # keys: critical, moderate, minor
    decision: str                      # one of CriticDecision
    decision_reason: str               # one of the labels above
    critic_model: str
    timestamp: str                     # ISO 8601 UTC
    raw_response_truncated: str | None = None


@dataclass
class PolishBlockChange:
    """One block-level change recorded during the polish pass.
    Collected per chapter in polish_chapter_blocks; written to
    {sid}.polish_diff.json and aggregated into polish_diff.md.
    """

    block_id: int
    before_html: str
    after_html: str


# ── Configuration ────────────────────────────────────────────────────


@dataclass
class CriticConfig:
    """Resolved snapshot of LIBYX_CRITIC_* env-vars at one point in time.
    Read fresh on every critic_config() call — not cached — so a worker
    can pick up changes without restart.
    """

    model: str
    min_blocks: int
    min_chars: int
    disabled: bool


def critic_config() -> CriticConfig:
    """Read the current LIBYX_CRITIC_* env-vars and return a snapshot.
    Cheap; safe to call once per chapter.

    Defaults reflect the design choices in CRITIC_PASS_IMPLEMENTATION_PLAN.md
    Steg 1 — model=Haiku 4.5, thresholds 3 blocks AND 1500 chars, disabled off. The disabled flag is the emergency rollback (per
    beslut Q3) — when true, callers must skip the critic call entirely AND
    tally critic_disabled_count via observability so the rollback is visible.
    Legacy EPYX_CRITIC_* names accepted with deprecation warnings.
    """
    return CriticConfig(
        model=read_env("LIBYX_CRITIC_MODEL", "EPYX_CRITIC_MODEL") or "claude-haiku-4-5-20251001",
        min_blocks=_int_env("LIBYX_CRITIC_MIN_BLOCKS", "EPYX_CRITIC_MIN_BLOCKS", 3),
        min_chars=_int_env("LIBYX_CRITIC_MIN_CHARS", "EPYX_CRITIC_MIN_CHARS", 1500),
        disabled=_bool_env("LIBYX_CRITIC_DISABLE", "EPYX_CRITIC_DISABLE", False),
    )


def _int_env(primary: str, legacy: str, default: int) -> int:
    raw = read_env(primary, legacy)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "%s=%r is not a valid int — using default %d", primary, raw, default,
        )
        return default


def _bool_env(primary: str, legacy: str, default: bool) -> bool:
    raw = read_env(primary, legacy)
    if raw is None or raw == "":
        return default
    return raw.strip() == "1"


# ── Routing ──────────────────────────────────────────────────────────


def critic_decision(
    severity_summary: dict[str, int],
) -> str:
    """Map a severity_summary to "skip" or "polish" using 25/5/1 MQM
    severity weights with threshold=5.

    Score = 25×critical + 5×moderate + 1×minor.
    Any score ≥ 5 routes to polish:
      - 1 critical  → 25 pts → polish
      - 1 moderate  →  5 pts → polish
      - 5+ minors   → ≥5 pts → polish
      - ≤4 minors   → ≤4 pts → skip
    """
    crit = int(severity_summary.get("critical", 0))
    mod = int(severity_summary.get("moderate", 0))
    minr = int(severity_summary.get("minor", 0))
    score = 25 * crit + 5 * mod + minr
    return "polish" if score >= 5 else "skip"


def critic_decision_reason(
    severity_summary: dict[str, int],
) -> str:
    """Return the decision_reason label for routing rules driven by an
    LLM-output severity_summary. Mirrors critic_decision's branch
    structure but emits a stable machine-readable label instead of the
    decision verdict.

    Three reasons NOT covered here are set by callers, not derivable
    from severity_summary alone:

      - "too_short"     — set when the skip-threshold check fires before
                          any LLM call (chapter below min-blocks AND
                          min-chars). See app.translator:critic_chapter.
      - "critic_failed" — set on transient failure or parse/validation
                          failure. See app.translator:critic_chapter.
      - "disabled"      — set when LIBYX_CRITIC_DISABLE=1. See Step 5/6
                          chapter loop in app.jobs.
    """
    crit = int(severity_summary.get("critical", 0))
    mod = int(severity_summary.get("moderate", 0))
    minr = int(severity_summary.get("minor", 0))

    if crit > 0:
        return f"critical_{crit}"
    if mod >= 1:
        return f"moderate_{mod}"
    if minr >= 5:
        return "minor_accumulation"
    if minr > 0:
        return "only_minors"
    return "clean"


# ── Validation ───────────────────────────────────────────────────────


def validate_critic_payload(
    data: dict | None,
    *,
    critic_model: str,
    timestamp: str,
    raw_response_truncated: str | None = None,
) -> CriticResult | None:
    """Validate a parsed JSON payload against CRITIC_PROMPT_DESIGN.md §2.3
    and return a CriticResult.

    Returns None only when the payload is structurally unrecoverable:
    `data` is not a dict, `issues` is not a list, or every entry in a
    non-empty `issues` array is malformed. The caller then falls back to
    decision="polish" per the safe-default policy.

    Individual malformed issues (invalid enum values, missing required
    fields, wrong types) are dropped rather than invalidating the whole
    payload — a single bad issue from a weaker critic model must not
    discard the issues the model got right. When at least one issue is
    dropped but others survive, decision is forced to "polish" and
    decision_reason is "critic_partial" (a shrunken severity_summary
    must not be allowed to route the chapter to skip). Each dropped
    issue is logged at WARNING level with the specific reason.

    severity_summary mismatch is non-fatal: issues-array is ground
    truth; the recomputed numbers are used and a warning is logged.

    Suggestion-field is tolerant per the design spec — missing key,
    null, "" all normalise to None. Non-empty strings are kept verbatim.
    Other types (False, 0, lists, dicts) drop that single issue.

    The `critic_model`, `timestamp`, and `raw_response_truncated` params
    are caller-supplied context — they cannot be derived from `data`
    alone and are needed to construct a complete CriticResult.
    """
    if not isinstance(data, dict):
        return None

    raw_issues = data.get("issues")
    if not isinstance(raw_issues, list):
        return None

    issues: list[CriticIssue] = []
    dropped = 0
    for idx, raw in enumerate(raw_issues):
        if not isinstance(raw, dict):
            logger.warning(
                "[critic] dropping issue %d — not a dict (got %s)",
                idx, type(raw).__name__,
            )
            dropped += 1
            continue
        issue_type = raw.get("issue_type")
        severity = raw.get("severity")
        explanation = raw.get("explanation")
        if not isinstance(explanation, str):
            logger.warning(
                "[critic] dropping issue %d — explanation missing or not a string",
                idx,
            )
            dropped += 1
            continue
        if issue_type not in CRITIC_ISSUE_TYPES:
            logger.warning(
                "[critic] dropping issue %d — invalid issue_type %r", idx, issue_type,
            )
            dropped += 1
            continue
        if severity not in CRITIC_SEVERITIES:
            logger.warning(
                "[critic] dropping issue %d — invalid severity %r", idx, severity,
            )
            dropped += 1
            continue
        suggestion_raw = raw.get("suggestion", None)
        if suggestion_raw is None or suggestion_raw == "":
            suggestion: str | None = None
        elif isinstance(suggestion_raw, str):
            suggestion = suggestion_raw
        else:
            logger.warning(
                "[critic] dropping issue %d — suggestion has invalid type %s",
                idx, type(suggestion_raw).__name__,
            )
            dropped += 1
            continue
        span_raw = raw.get("span")
        span: str | None = (
            span_raw.strip() if isinstance(span_raw, str) and span_raw.strip() else None
        )
        issues.append(CriticIssue(
            issue_type=issue_type,
            severity=severity,
            explanation=explanation,
            span=span,
            suggestion=suggestion,
        ))

    # Partial-salvage policy: a single malformed issue (typically an
    # invented enum value from a weaker critic model) used to invalidate
    # the entire payload, discarding every other issue the model got
    # right. Instead, drop only the bad issues and keep the valid ones.
    # When *every* issue in a non-empty array was malformed there is no
    # usable signal — return None so the caller falls back to
    # polish-without-feedback.
    if dropped > 0 and not issues:
        logger.warning(
            "[critic] all %d issues malformed — no salvageable signal", dropped,
        )
        return None

    # Recompute severity_summary from issues — issues are ground truth.
    recomputed = {"critical": 0, "moderate": 0, "minor": 0}
    for iss in issues:
        recomputed[iss.severity] += 1

    # Compare against what the model asserted; warn on mismatch but
    # trust the recomputed numbers regardless.
    raw_summary = data.get("severity_summary")
    if isinstance(raw_summary, dict):
        try:
            asserted = {
                k: int(raw_summary.get(k, 0))
                for k in ("critical", "moderate", "minor")
            }
            if asserted != recomputed:
                logger.warning(
                    "Critic severity_summary mismatch — model asserted %s, "
                    "issues array shows %s. Using recomputed values.",
                    asserted, recomputed,
                )
        except (TypeError, ValueError):
            logger.warning(
                "Critic severity_summary contains non-int values; using "
                "recomputed from issues.",
            )
    else:
        # Missing or wrong-typed severity_summary — silent recompute is
        # OK here because the spec allows the field to be present-but-
        # off. A complete absence is unusual but recoverable.
        logger.warning(
            "Critic payload missing or non-dict severity_summary; "
            "using values recomputed from issues.",
        )

    if dropped > 0:
        # Partial salvage — at least one issue survived, at least one was
        # dropped. Force polish: the critic clearly found problems, and a
        # severity_summary recomputed from only the surviving issues must
        # not be allowed to route the chapter to skip.
        decision = "polish"
        decision_reason = "critic_partial"
        logger.warning(
            "[critic] partial salvage — kept %d issue(s), dropped %d; "
            "forcing decision=polish", len(issues), dropped,
        )
    else:
        decision = critic_decision(recomputed)
        decision_reason = critic_decision_reason(recomputed)
    return CriticResult(
        issues=issues,
        severity_summary=recomputed,
        decision=decision,
        decision_reason=decision_reason,
        critic_model=critic_model,
        timestamp=timestamp,
        raw_response_truncated=raw_response_truncated,
    )


def scrub_spans(issues: list[CriticIssue], draft_plaintext: str) -> None:
    """Validate span fields in-place against the actual draft text.

    Sets issue.span = None for any span that cannot be anchored to the
    draft — either because the critic fabricated it or because the match
    confidence is too low. Keeps near-misses (ratio >= 0.50) so TEaR's
    refinement step retains useful anchors even when the model slightly
    misquoted the passage.

    Matching strategy:
      1. Exact substring → keep.
      2. `difflib.SequenceMatcher.find_longest_match` across the full
         draft: coverage = longest_contiguous_match / len(span).
         coverage >= 0.50 → keep; < 0.50 → drop (hallucinated).

    Mutates the list in-place; returns None. Called by critic_chapter in
    app.translator immediately after validate_critic_payload succeeds.
    """
    for iss in issues:
        if iss.span is None:
            continue
        span = iss.span
        if len(span) < 8:
            iss.span = None
            continue
        if span in draft_plaintext:
            continue
        sm = difflib.SequenceMatcher(None, draft_plaintext, span, autojunk=False)
        match = sm.find_longest_match(0, len(draft_plaintext), 0, len(span))
        coverage = match.size / len(span)
        if coverage < 0.50:
            logger.warning(
                "[critic] span not anchored in draft (coverage=%.2f) — dropping: %r",
                coverage, span[:80],
            )
            iss.span = None


# ── Persistence ──────────────────────────────────────────────────────
#
# Per-chapter critic output is written to
# `paths.polish_chapters/{sid}.critic.json` so the polish-job can
# resume across restarts without re-running critic. File format spec:
#
#   {
#     "schema_version": 2,
#     "critic_model": "claude-haiku-4-5-20251001",
#     "critic_prompt_version": 3,
#     "timestamp": "2026-05-06T12:34:56Z",
#     "chapter_id": "<EPUB document id>",
#     "decision": "polish | skip",
#     "decision_reason": "<one of CriticResult.decision_reason values>",
#     "issues": [
#       {"span": ...,          # str | omitted (None)
#        "issue_type": ..., "severity": ...,
#        "explanation": ..., "suggestion": ...}    # suggestion omitted if None
#     ],
#     "severity_summary": {"critical": 0, "moderate": 0, "minor": 0},
#     "raw_response_truncated": "<first 2000 chars or null>"
#   }
#
# Persistence ORDERING between this file and the chapter's polished
# xhtml is the caller's concern (see CRITIC_PASS_IMPLEMENTATION_PLAN.md
# Steg 5 "Skip-grenens persistens-ordning"). These helpers are
# orderless: persist_critic writes one file; load_persisted_critic
# reads one file.


def _critic_path(paths: BookPaths, sid: str, variant: str = "") -> "Path":
    """Resolve the critic.json path for a chapter sid.

    `variant` namespaces the file so distinct critic passes for the same
    chapter never collide. The default ("") is the canonical pre-polish
    pass → `{sid}.critic.json`. variant="after" is the post-polish
    re-assessment → `{sid}.critic.after.json` (D-139). The pre-polish file
    must keep its bare name so a later polish reuses it as the "before"
    baseline; the "after" file is never read by Phase A.
    """
    suffix = f".critic.{variant}.json" if variant else ".critic.json"
    return paths.polish_chapters / f"{sid}{suffix}"


def persist_critic(
    paths: BookPaths,
    sid: str,
    result: CriticResult,
    chapter_id: str,
    variant: str = "",
) -> None:
    """Write `result` to paths.polish_chapters/{sid}.critic[.{variant}].json.

    Atomic write via .tmp + os.replace — mirrors the pattern in
    app.calibration.emit_calibration_record so a partial write
    halfway through a worker crash doesn't leave a truncated JSON
    file for the next resume to choke on.

    Best-effort: a failed write logs a warning but does NOT raise.
    The caller has already decided to use `result` for the current
    chapter; persistence failure only affects future resume.
    """
    try:
        paths.polish_chapters.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning(
            "persist_critic[%s]: could not ensure polish_chapters dir: %s",
            sid, exc,
        )
        return

    try:
        payload = {
            "schema_version": CRITIC_FILE_SCHEMA_VERSION,
            "critic_model": result.critic_model,
            "critic_prompt_version": CRITIC_PROMPT_VERSION,
            "timestamp": result.timestamp,
            "chapter_id": chapter_id,
            "decision": result.decision,
            "decision_reason": result.decision_reason,
            "issues": [_serialise_issue(iss) for iss in result.issues],
            "severity_summary": dict(result.severity_summary),
            "raw_response_truncated": result.raw_response_truncated,
        }
        out_path = _critic_path(paths, sid, variant)
        write_text_atomic(
            out_path,
            json.dumps(payload, ensure_ascii=False, indent=2),
        )
    except Exception as exc:
        logger.warning(
            "persist_critic[%s]: failed to write critic.json: %s",
            sid, exc,
        )


def _serialise_issue(iss: CriticIssue) -> dict:
    """Render a CriticIssue as a JSON-ready dict. Drops `span` and
    `suggestion` when None so persisted files stay compact."""
    out: dict = {
        "issue_type": iss.issue_type,
        "severity": iss.severity,
        "explanation": iss.explanation,
    }
    if iss.span is not None:
        out["span"] = iss.span
    if iss.suggestion is not None:
        out["suggestion"] = iss.suggestion
    return out


def load_persisted_critic(
    paths: BookPaths,
    sid: str,
    variant: str = "",
) -> CriticResult | None:
    """Reconstruct a CriticResult from
    paths.polish_chapters/{sid}.critic[.{variant}].json. Returns None when
    the persisted result cannot be reused (file missing, schema mismatch,
    prompt-version mismatch, or unreadable). On non-trivial returns of
    None (i.e. anything beyond a missing file), logs a warning so the
    decision to re-run critic is auditable.

    The caller is expected to treat None as "no usable persisted
    result — run critic fresh, then persist".
    """
    path = _critic_path(paths, sid, variant)
    if not path.exists():
        return None

    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "load_persisted_critic[%s]: %s.critic.json unreadable (%s) "
            "— treating as missing",
            sid, sid, exc,
        )
        return None

    if not isinstance(data, dict):
        logger.warning(
            "load_persisted_critic[%s]: payload is not a dict — "
            "treating as missing",
            sid,
        )
        return None

    file_schema = data.get("schema_version")
    if file_schema != CRITIC_FILE_SCHEMA_VERSION:
        logger.warning(
            "load_persisted_critic[%s]: schema_version=%r (expected %d) "
            "— treating as missing",
            sid, file_schema, CRITIC_FILE_SCHEMA_VERSION,
        )
        return None

    file_prompt_v = data.get("critic_prompt_version")
    if file_prompt_v != CRITIC_PROMPT_VERSION:
        logger.warning(
            "load_persisted_critic[%s]: critic_prompt_version=%r "
            "(current %d) — prompt has evolved, re-running critic",
            sid, file_prompt_v, CRITIC_PROMPT_VERSION,
        )
        return None

    try:
        raw_issues = data.get("issues") or []
        if not isinstance(raw_issues, list):
            raise TypeError(f"issues must be list, got {type(raw_issues).__name__}")
        issues: list[CriticIssue] = []
        for raw_iss in raw_issues:
            span_raw = raw_iss.get("span")
            issues.append(CriticIssue(
                issue_type=raw_iss["issue_type"],
                severity=raw_iss["severity"],
                explanation=raw_iss["explanation"],
                span=span_raw if isinstance(span_raw, str) and span_raw.strip() else None,
                suggestion=raw_iss.get("suggestion"),
            ))
        return CriticResult(
            issues=issues,
            severity_summary=dict(data["severity_summary"]),
            decision=data["decision"],
            decision_reason=data.get("decision_reason", ""),
            critic_model=data["critic_model"],
            timestamp=data["timestamp"],
            raw_response_truncated=data.get("raw_response_truncated"),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        # AttributeError: a non-dict entry in `issues` (raw_iss.get on a str);
        # ValueError: dict() on a non-mapping severity_summary. Both are
        # corrupt-file shapes this loader exists to tolerate — without them a
        # hand-edited or damaged critic.json crashes the polish resume path
        # instead of re-running critic.
        logger.warning(
            "load_persisted_critic[%s]: missing/invalid field (%s: %s) "
            "— treating as missing",
            sid, type(exc).__name__, exc,
        )
        return None


# ── Block targeting helpers ──────────────────────────────────────────


def find_block_for_span(span: str, blocks: list[dict]) -> int | None:
    """Find which block (by id) best contains the given critic span.

    Strategy:
      1. Exact substring in block["html"] → return block["id"].
      2. Fuzzy: SequenceMatcher coverage ≥ 0.50 across all blocks,
         return the block id with the highest coverage.

    Returns None when no block meets the threshold. Mirrors the span-
    scrubbing strategy in scrub_spans so a span that survived scrubbing
    has a high chance of matching here.
    """
    if not span or len(span) < 8:
        return None
    for block in blocks:
        if span in block["html"]:
            return int(block["id"])
    best_id: int | None = None
    best_coverage = 0.0
    for block in blocks:
        sm = difflib.SequenceMatcher(None, block["html"], span, autojunk=False)
        match = sm.find_longest_match(0, len(block["html"]), 0, len(span))
        coverage = match.size / len(span)
        if coverage >= 0.50 and coverage > best_coverage:
            best_coverage = coverage
            best_id = int(block["id"])
    return best_id


def issues_to_block_ids(
    issues: list[CriticIssue],
    blocks: list[dict],
) -> set[int]:
    """Map critic issues with non-None spans to block ids.

    Issues without a span or whose span cannot be anchored to any block
    (span precision is inherently low — GEMBA-MQM WMT 2023 ~9%) are
    silently skipped. Returns an empty set when no spans could be matched.
    """
    block_ids: set[int] = set()
    for iss in issues:
        if iss.span is None:
            continue
        bid = find_block_for_span(iss.span, blocks)
        if bid is not None:
            block_ids.add(bid)
    return block_ids


# ── Polish-feedback rendering ────────────────────────────────────────


def render_critic_feedback(result: CriticResult | None) -> str | None:
    """Render a CriticResult as a human-readable polish-steering hint,
    suitable for embedding in build_polish_system_prompt's
    `critic_feedback` parameter (Step 3).

    Returns None when polish should run without feedback:
      - result is None (critic disabled / standalone polish)
      - decision == "skip" (polish should not run at all — caller
        should not invoke polish in the skip path)
      - decision == "polish" but no concrete issues (typical of the
        critic_failed fallback path: we want polish to run, but we
        have no actionable feedback to provide)

    When non-None, the format is a simple plain-text bullet list per
    CRITIC_PASS_IMPLEMENTATION_PLAN.md Step 5. The text lives in the
    polish prompt's dynamic suffix (cache stays warm on stable prefix).
    """
    if result is None or result.decision == "skip":
        return None
    if not result.issues:
        return None

    lines = [
        "The following issues were identified by automated review.",
        "Focus polish on these areas; leave other passages alone if they",
        "are already natural.",
    ]
    for i, iss in enumerate(result.issues, 1):
        lines.append("")
        lines.append(f"[Issue {i}] {iss.severity}: {iss.issue_type}")
        if iss.span:
            lines.append(f"Span: «{iss.span}»")
        lines.append(f"Problem: {iss.explanation}")
        if iss.suggestion:
            lines.append(f"Suggestion: {iss.suggestion}")
    return "\n".join(lines)
