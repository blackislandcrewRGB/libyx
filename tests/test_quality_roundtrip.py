"""Round-trip BLEU-1 sanity check: translate EN→X then X→EN, measure overlap.

For each target language the test runs two real translation passes:
  1. Forward:  fixture EPUB  →  language X  (via translate_book_job)
  2. Back:     language-X EPUB  →  English   (via translate_book_job, _BACK_MODEL)

The back-translated English is then compared to the original fixture text
using clipped unigram precision (BLEU-1), implemented with stdlib
collections.Counter — no extra dependencies.

⚠️  The model sometimes answers in the wrong language, and it looks identical
to a broken target language. Observed 2026-08-29 (D-525): a run of 6 failed
Malayalam and Urdu at BLEU-1 = 0.029 because the BACK pass came back in
**Swedish**. Neither language was at fault — the forward pass produced correct
Malayalam, and both passed on re-run at 0.705 and 0.842.

Two mechanisms were ruled out, so do not re-investigate them:

  * *A stored default leaking in.* There are 15 hardcoded ``"Swedish"`` defaults
    in the codebase (``app/jobs.py`` glossary jobs, ``app/glossary_batch.py``,
    ``cli/sidecar.py``) — but none is on this path: ``translate_book_job``
    takes ``target_language`` as a REQUIRED argument, and the built prompt was
    read back and says "into English".
  * *Prompt-cache bleed between parametrized runs.* ``{target_language}`` is on
    the FIRST LINE of ``_SYSTEM_TEMPLATE`` (app/translator.py), inside the
    stable cached prefix. A different target is a different prefix and so a
    different cache key; one language's cache cannot reach another's call.

What is left is the model. Hence the wrong-language retry below.

⚠️  Inherent limitation of round-trip evaluation:
A stiff-but-accurate translation (formal register, calques, unusual word order)
can produce a low BLEU-1 score even though it is semantically correct.  This
test is designed to catch *catastrophic* failures — total semantic loss,
systematic block omission, or a pipeline that returns untranslated source text —
not register or naturalness errors.  The hard-fail floor (0.20) is deliberately
low to avoid false positives on languages with very different word order or
morphology (Japanese, Arabic, Finnish, Turkish).

This test is gated OFF by default:
  - skipped unless LIBYX_ROUNDTRIP=1
  - marked @pytest.mark.roundtrip

Run the full sweep with:

    LIBYX_ROUNDTRIP=1 python3 -m pytest tests/test_quality_roundtrip.py -v -s

Needs a Mistral API key (api_keys.json or MISTRAL_API_KEY env var).
Estimated cost: ~€0.012 for all 43 languages (~2× the crash-smoke cost
because each language runs two LLM translation passes).
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from collections import Counter
from pathlib import Path

import pytest
from app.epub_backend import read_book, documents

from lxml import etree

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from smoke_epub import (  # noqa: E402
    CHAPTER_TEXT,
    build_fixture_epub,
    inject_api_keys,
    is_transient,
    slug,
)

from app import language_check
from app.models import TARGET_LANGUAGES

# ── Gating ────────────────────────────────────────────────────────────────
_ROUNDTRIP_ENABLED = os.environ.get("LIBYX_ROUNDTRIP") == "1"

pytestmark = [
    pytest.mark.roundtrip,
    pytest.mark.skipif(
        not _ROUNDTRIP_ENABLED,
        reason="round-trip sanity check — set LIBYX_ROUNDTRIP=1 to run",
    ),
]

# ── Config ────────────────────────────────────────────────────────────────
_FWD_MODEL = "mistral/mistral-small-latest"
_BACK_MODEL = "mistral/mistral-small-latest"
_MAX_ATTEMPTS = 3
_LANGUAGES = [name for name, _ in TARGET_LANGUAGES]

# Hard-fail floor: BLEU-1 below this indicates catastrophic failure.
# Chosen low (0.20) to avoid false positives on morphologically rich or
# reordering-heavy languages (Japanese, Arabic, Finnish, Turkish, …).
_BLEU1_HARD_FLOOR = 0.20

# Soft-signal threshold: BLEU-1 below this is logged as a warning.
_BLEU1_SOFT_THRESHOLD = 0.65

# Below this the open-set detector's answer is not worth retrying on — its
# confusions (no/nb/da, hr/bs/sr) are real and would make this test flakier than
# the flake it exists to absorb. The case it is built for is not marginal:
# English and Swedish both classify at 1.000 on a chapter of this length.
_DETECTOR_CONFIDENCE = 0.90


@pytest.fixture(autouse=True)
def _load_api_keys(monkeypatch):
    inject_api_keys(monkeypatch)


# ── Helpers ───────────────────────────────────────────────────────────────

def _bleu1(reference: str, hypothesis: str) -> float:
    """Clipped unigram precision (BLEU-1). Lowercased, whitespace-tokenized.

    Standard MT metric: fraction of hypothesis words that appear in the
    reference, clipped so repeated words don't inflate the score beyond
    their reference frequency.
    """
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()
    if not hyp_words:
        return 0.0
    ref_cnt = Counter(ref_words)
    hyp_cnt = Counter(hyp_words)
    clipped = sum(min(cnt, ref_cnt[word]) for word, cnt in hyp_cnt.items())
    return clipped / len(hyp_words)


def _epub_plain_text(epub_path: Path) -> str:
    """Extract concatenated plain text from all document items in an EPUB."""
    book = read_book(epub_path, ignore_ncx=True)
    parts: list[str] = []
    for item in documents(book):
        raw = item.get_content().decode("utf-8", errors="replace")
        try:
            root = etree.fromstring(raw.encode("utf-8"), etree.XMLParser(recover=True))
            parts.append(" ".join(root.itertext()))
        except Exception:
            pass
    return " ".join(parts).strip()


def _detected_language(text: str) -> "tuple[str, float] | None":
    """Open-set: what language is this ACTUALLY in? ``None`` when unavailable.

    Deliberately not ``app.language_check.check_text``. That guard is binary
    between source and target by design (D-237), so on an en/ml pair it can only
    answer "English" or "Malayalam" — and the failure this exists to catch was
    Swedish, which is neither. Naming the third language is the whole point.

    The cost of the open set is confusability: it reads Bokmål as ``no``, not
    ``nb``, and the Slavic and Scandinavian neighbours blur into each other the
    same way (88.4% open-set against 100% on the binary pair — see the
    ``app.language_check`` docstring). That is why only the BACK pass gates on
    this — see ``_wrong_language``.
    """
    stripped = " ".join((text or "").split())
    if len(stripped) < language_check.MIN_CHARS:
        return None
    try:
        from py3langid.langid import LanguageIdentifier, MODEL_FILE
        ident = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
        code, confidence = ident.classify(stripped)
    except Exception:  # noqa: BLE001 — a diagnostic must never fail the run
        return None
    return code, float(confidence)


def _wrong_language(result: dict, expected_code: str) -> "str | None":
    """Reason string when the output is confidently in some OTHER language.

    Gates the back pass only, and only on a CONFIDENT verdict, because the
    detector's open-set confusions are real. English against Swedish is the easy
    end of that scale — both classify at 1.000 on a chapter of this length — so
    the check fires on the case it was built for and stays quiet on the blur.
    """
    raw = result.get("output_path") or ""
    # Not `Path(raw).exists()` alone: Path("") is Path("."), and a directory
    # exists — the read then blows up inside a diagnostic, which is the one
    # place an exception must never come from.
    if not raw or not Path(raw).is_file():
        return None
    try:
        text = _epub_plain_text(Path(raw))
    except Exception:  # noqa: BLE001 — an unreadable output is the caller's assertion
        return None
    verdict = _detected_language(text)
    if verdict is None:
        return None
    code, confidence = verdict
    if code == expected_code or confidence < _DETECTOR_CONFIDENCE:
        return None
    return (f"answered in {code!r} (confidence {confidence:.3f}), "
            f"expected {expected_code!r}")


async def _translate(runner_factory, epub_id: str, target_language: str,
                     model: str) -> dict:
    """Run one translate_book_job pass and return its result dict."""
    from app.jobs import translate_book_job
    runner = runner_factory(":memory:")
    await runner.start()
    try:
        return await translate_book_job(
            runner,
            job_id=f"rt-{epub_id}",
            epub_id=epub_id,
            target_language=target_language,
            model=model,
            include_colophon=False,
        )
    finally:
        await runner.stop()


def _run_with_retry(
    coro_factory, language: str, *,
    expect_code: "str | None" = None, pass_name: str = "",
) -> dict:
    """Run coro_factory(), retrying transient errors AND wrong-language answers.

    A wrong-language answer is not an exception — the job succeeds, writes a
    well-formed EPUB, and only the words are wrong — so before this it fell
    through to the BLEU floor and read exactly like a broken target language.
    Retrying it costs one extra call and tells the two apart: a language that is
    genuinely unsupported fails every attempt, a model that slipped does not.

    Pass ``expect_code`` only where the detector is trustworthy (the back pass
    into English). Exhausting the retries still FAILS — the point is to name the
    cause, not to mask it.
    """
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            result = asyncio.run(coro_factory())
        except Exception as exc:  # noqa: BLE001
            if is_transient(exc):
                if attempt < _MAX_ATTEMPTS:
                    time.sleep(2 * attempt)
                    continue
                pytest.skip(
                    f"{language}: transient provider failure after "
                    f"{_MAX_ATTEMPTS} attempts — {exc}"
                )
            raise

        if expect_code is None:
            return result
        wrong = _wrong_language(result, expect_code)
        if wrong is None:
            return result
        print(f"[roundtrip] {language:22} {pass_name} attempt {attempt}: {wrong}")
        if attempt < _MAX_ATTEMPTS:
            time.sleep(2 * attempt)
            continue
        pytest.fail(
            f"{language} ({pass_name}): {wrong} on all {_MAX_ATTEMPTS} attempts. "
            f"This is the MODEL answering in the wrong language, not a verdict "
            f"on {language} — the forward pass and the BLEU floor judge that."
        )
    raise AssertionError("unreachable")  # pragma: no cover


# ── Test ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("language", _LANGUAGES)
def test_roundtrip_bleu1(language, make_runner):
    """EN→X→EN round-trip: assert BLEU-1 ≥ 0.20 against the original fixture."""
    from app.storage import book_paths, write_bytes_atomic

    # ── Forward pass: EN → language ───────────────────────────────────────
    fwd_id = f"rt-fwd-{slug(language)}"
    fwd_paths = book_paths(fwd_id)
    fwd_paths.root.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(fwd_paths.source, build_fixture_epub())

    # NOT gated on the detector: it reads Bokmål as "no" rather than "nb", and
    # blurs the Slavic and Scandinavian neighbours the same way, so gating here
    # would add flake instead of removing it. The forward pass is judged by the
    # BLEU floor below, and diagnosed — not gated — if that floor is missed.
    fwd_result = _run_with_retry(
        lambda: _translate(make_runner, fwd_id, language, _FWD_MODEL),
        language,
    )

    # ── Hard assertion: forward pass succeeded ────────────────────────────
    assert fwd_result["errors"] == [], (
        f"{language} (forward): chapter errors: {fwd_result['errors']}"
    )
    fwd_out = Path(fwd_result["output_path"])
    assert fwd_out.exists(), f"{language}: forward output EPUB not written"

    # ── Back pass: language → English ─────────────────────────────────────
    back_id = f"rt-back-{slug(language)}"
    back_paths = book_paths(back_id)
    back_paths.root.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(back_paths.source, fwd_out.read_bytes())

    # Gated: the back pass always targets English, the one verdict the open-set
    # detector is unambiguous about. This is the failure that started this —
    # a back pass that came home in Swedish.
    back_result = _run_with_retry(
        lambda: _translate(make_runner, back_id, "English", _BACK_MODEL),
        language, expect_code="en", pass_name="back",
    )

    # ── Hard assertions: back pass + BLEU-1 floor ────────────────────────
    assert back_result["errors"] == [], (
        f"{language} (back): chapter errors: {back_result['errors']}"
    )
    back_out = Path(back_result["output_path"])
    assert back_out.exists(), f"{language}: back-translation EPUB not written"

    out_book = read_book(back_out, ignore_ncx=True)
    assert len(out_book.spine) >= 1, f"{language}: back-translation spine is empty"

    back_text = _epub_plain_text(back_out)
    score = _bleu1(CHAPTER_TEXT, back_text)

    # Diagnosis, not a gate: name what each pass actually produced so a failure
    # here says whether the forward pass missed its target language or the
    # translation was merely poor. Reaching for the detector only on the failure
    # path keeps its confusions out of the passing case entirely.
    if score < _BLEU1_HARD_FLOOR:
        fwd_seen = _detected_language(_epub_plain_text(fwd_out))
        back_seen = _detected_language(back_text)
        pytest.fail(
            f"{language}: BLEU-1={score:.3f} < {_BLEU1_HARD_FLOOR} — "
            f"catastrophic round-trip failure. "
            f"forward pass reads as {fwd_seen}, back pass reads as {back_seen} "
            f"(expected the target language, then 'en'). "
            f"back_text[:200]={back_text[:200]!r}"
        )

    # ── Soft signal ───────────────────────────────────────────────────────
    quality_flag = "LOW" if score < _BLEU1_SOFT_THRESHOLD else "ok"
    print(
        f"[roundtrip] {language:<22} "
        f"bleu1={score:.3f} "
        f"quality={quality_flag}"
    )
