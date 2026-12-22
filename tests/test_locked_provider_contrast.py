"""A control whose text has to be read is not dimmed to signal "unavailable".

The provider tabs and model cards for a provider with no API key were drawn at
`opacity: 0.55` / `0.6`. Opacity composites the label toward the background, so
`--muted` (#574E42, chosen for ~7.5:1) reached the eye as #a09a8f on #faf6ec —
**2.58:1**, against the 4.5:1 that size of text needs. Dark failed the same way
at 3.19:1, and the locked model card's description was 2.89:1.

That is the text telling a first-run user which providers they have no key for,
which is the one thing this app asks them to supply.

The dimming was measured out rather than tuned down. 0.8 fixes the plain tab but
leaves the ACTIVE locked tab at 3.45:1, and the first value that clears every
composite is 0.95 — by which point the opacity is doing no visual work. So it
does none. Measured with axe-core 4.10.2 against the running app,
`translate-blocked` (no key anywhere): light went 11 flagged nodes → 3, dark
5 → 0. The three left are `--accent` on `--accent-soft-2` at 4.48:1, a
token-level 0.02 shortfall that predates this and is not about the lock state.

The state was never carried by the dimming: `.tab-key-missing::after` adds 🔒 to
every locked tab, `.card-key-missing .model-card-name::after` repeats it, and
the panel underneath says "No <provider> API key set. Add in Settings →" in
words. This file stops the dimming coming back.
"""
from __future__ import annotations

import pathlib
import re

CSS = (pathlib.Path(__file__).resolve().parents[1] / "src/styles.css").read_text(
    encoding="utf-8")

LOCKED_RULES = [".family-tab.tab-key-missing", ".model-card.card-key-missing"]


def _body(selector: str) -> str:
    """The declaration block of the rule whose selector is exactly `selector`."""
    m = re.search(re.escape(selector) + r"\s*\{(.*?)\}", CSS, re.S)
    assert m, f"the {selector} rule is gone — has the locked state moved?"
    return m.group(1)


def test_the_locked_state_does_not_dim_its_own_label() -> None:
    for selector in LOCKED_RULES:
        body = _body(selector)
        assert "opacity" not in body, (
            f"{selector} dims text again. Opacity composites the label toward "
            f"the background: at 0.55 this reached 2.58:1 against a 4.5:1 "
            f"requirement, and no value below 0.95 clears every composite. "
            f"The lock affix carries the state.\n  {body.strip()}")


def test_the_lock_affix_is_what_carries_the_state() -> None:
    """If this goes, the rule above stops being safe: with neither the dimming
    nor the lock, a provider with no key looks exactly like one with a key."""
    assert re.search(r"\.family-tab\.tab-key-missing::after\s*\{[^}]*content:", CSS), \
        "the provider tab's lock marker is gone"
    assert re.search(
        r"\.model-card\.card-key-missing \.model-card-name::after\s*\{[^}]*content:", CSS), \
        "the model card's lock marker is gone"


def test_the_muted_token_is_still_the_one_the_measurement_assumed() -> None:
    """The numbers above are for `--muted` at #574E42. A lighter token would put
    the plain (undimmed) label back under 4.5:1 on its own, and nothing here
    would notice."""
    m = re.search(r"--muted:\s*(#[0-9A-Fa-f]{6})", CSS)
    assert m, "--muted is no longer a literal hex in the light theme"
    assert m.group(1).upper() == "#574E42", (
        f"--muted moved to {m.group(1)} — re-measure the locked provider tabs "
        f"before trusting this file (they read this token)")
