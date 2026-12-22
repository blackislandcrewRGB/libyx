"""One fact about four providers, written by hand in three languages.

Whether a batch provider's per-request counts move BEFORE the batch ends is not
a UI detail: it decides whether a Cancel keeps watching for work the user has
already paid for, or writes the terminal state and walks away. Anthropic
freezes every count but `processing` at zero until the batch has ended and
Google reports none at all, so on those two a `completed == 0` means "not
readable" — and the code that read it as "nothing finished" forfeited paid
partial results on every Anthropic cancel.

The fact therefore lives in three files, because three runtimes need it:

  * `app/batch_providers.py` — `_LIVE_PROGRESS_PROVIDERS`, the source of truth,
    used by the sidecar's cancel handler and by `poll_batch_jobs`.
  * `src-tauri/src/db.rs` — `LIVE_PROGRESS_PROVIDERS`, which decides whether the
    Library offers Recover on a cancelled batch. A drift here re-creates the
    original bug at the other end: the poll would collect the results and the
    card would not offer them.
  * `src/main.ts` — `FROZEN_COUNT_PROVIDERS`, the COMPLEMENT within the
    providers that report counts at all, which picks the progress box's copy.

The two lists are complements, not copies, so this file asserts the relation
rather than string equality — a new counting provider has to be classified in
both directions or the seam fails.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.batch_providers import (
    _LIVE_PROGRESS_PROVIDERS,
    reports_live_progress,
    supports_batch,
)

_ROOT = Path(__file__).resolve().parents[1]
_DB_RS = _ROOT / "src-tauri" / "src" / "db.rs"
_MAIN_TS = _ROOT / "src" / "main.ts"


def _string_list(text: str, pattern: str) -> set[str]:
    """The quoted strings in the first match of `pattern`'s capture group."""
    m = re.search(pattern, text)
    assert m, f"declaration not found — pattern {pattern!r}"
    return set(re.findall(r'"([^"]+)"', m.group(1)))


def _rust_live_providers() -> set[str]:
    return _string_list(
        _DB_RS.read_text(encoding="utf-8"),
        r"pub const LIVE_PROGRESS_PROVIDERS:[^=]+=\s*\[([^\]]*)\]",
    )


def _ts_frozen_providers() -> set[str]:
    return _string_list(
        _MAIN_TS.read_text(encoding="utf-8"),
        r"const FROZEN_COUNT_PROVIDERS = new Set\(\[([^\]]*)\]\)",
    )


def _ts_counting_providers() -> set[str]:
    return _string_list(
        _MAIN_TS.read_text(encoding="utf-8"),
        r"const COUNTING_PROVIDERS = new Set\(\[([^\]]*)\]\)",
    )


def test_rust_mirror_matches_python():
    assert _rust_live_providers() == set(_LIVE_PROGRESS_PROVIDERS)


def test_every_live_progress_provider_actually_has_a_batch_path():
    """A provider that cannot batch cannot report batch progress."""
    for provider in _LIVE_PROGRESS_PROVIDERS:
        assert supports_batch(provider), provider


def test_frontend_frozen_set_is_the_complement_within_counting_providers():
    """`FROZEN_COUNT_PROVIDERS` must be exactly the counting providers that are
    not live. Adding a provider to one list and forgetting the other would make
    the box promise a percentage that never arrives, or withhold one that does."""
    counting = _ts_counting_providers()
    assert _ts_frozen_providers() == counting - set(_LIVE_PROGRESS_PROVIDERS)


def test_counting_providers_are_a_subset_of_batch_providers():
    for provider in _ts_counting_providers():
        assert supports_batch(provider), provider


def test_anthropic_and_google_are_not_live():
    """The two the whole distinction exists for. Anthropic reports counts and
    freezes them; Google reports none. Both must answer False."""
    assert not reports_live_progress("anthropic")
    assert not reports_live_progress("google")


def test_unknown_and_missing_providers_answer_false():
    """False is the conservative answer: it keeps watching rather than
    discarding. A provider added to the app but not to this list must not
    silently inherit "its zero is trustworthy"."""
    assert not reports_live_progress(None)
    assert not reports_live_progress("")
    assert not reports_live_progress("deepseek")
    assert not reports_live_progress("openrouter")


def test_the_live_ones_answer_true():
    assert reports_live_progress("openai")
    assert reports_live_progress("mistral")
