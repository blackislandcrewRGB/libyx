"""The two cost surfaces on the Translate screen must never quote different figures.

There are two: the headline `ESTIMATED COST ≈ $X` in the Book panel, and the
`This run will cost about $X.` box at the left of the Start row. Both read the
SAME `estimateTotalUsd()`, so they can only disagree by being refreshed at
different times — which is exactly what happened: changing the target language
repriced the Start-row box to $1.02 while the headline sat at $0.90 until some
unrelated control happened to refresh it.

The wiring is a ONE-DIRECTIONAL cascade. `updateTimeEstimate()` writes the
headline and then calls `updateStartBtnState()`, which writes the box. So any
handler that changes a *price input* must call the leader; calling the follower
alone repaints the cheaper surface and leaves the headline stale. It cannot be
made bidirectional — that is an infinite loop — so the direction has to be held
by a test instead.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_TS = (REPO / "src/main.ts").read_text(encoding="utf-8")

LEADER = "updateTimeEstimate"
FOLLOWER = "updateStartBtnState"


def _fn_body(src: str, header: str) -> str:
    """Body of a `function name(` declaration, by brace matching.

    The body's opening brace is the first one that ENDS a line. Matching the
    first brace outright returns a return-type annotation instead of the body
    (`function estimateTotalUsd(): { total: number; ... } | null {`) — which
    reads as "the function does not mention X" for every X — and taking the
    last on the header line breaks the moment that signature wraps, which it
    since has.
    """
    start = src.index(header)
    i = re.search(r"\{[ \t]*\r?\n", src[start:]).start() + start
    depth, j = 0, i
    while j < len(src):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return src[i:j]


def _listener_bodies() -> list[tuple[int, str, str]]:
    """(line, target, body) for every addEventListener on a user interaction."""
    out = []
    for m in re.finditer(r'([\w.\[\]"\'-]+)\.addEventListener\(\s*"(?:change|input|click)"', MAIN_TS):
        i = MAIN_TS.find("{", m.end())
        if i < 0:
            continue
        depth, j = 0, i
        while j < len(MAIN_TS):
            if MAIN_TS[j] == "{":
                depth += 1
            elif MAIN_TS[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out.append((MAIN_TS[:m.start()].count("\n") + 1, m.group(1), MAIN_TS[i:j]))
    return out


def test_the_cascade_runs_leader_to_follower_and_not_back():
    """The direction is the whole mechanism. Reversed or duplicated, it loops."""
    leader = _fn_body(MAIN_TS, f"function {LEADER}(")
    assert f"{FOLLOWER}()" in leader, (
        f"{LEADER} no longer refreshes {FOLLOWER} — the Start-row cost box will "
        "go stale against the headline estimate"
    )
    follower = _fn_body(MAIN_TS, f"function {FOLLOWER}(")
    assert f"{LEADER}()" not in follower, (
        f"{FOLLOWER} calls {LEADER} back — that is an infinite loop, not a fix"
    )


# Handlers that legitimately refresh only the Start button. Each is here because
# it changes what BLOCKS a run, not what a run COSTS — `estimateJobCostUsd` does
# not read any of them. A new entry needs that same justification: if the
# control moves the price, it belongs on the leader instead.
FOLLOWER_ONLY_ALLOWED = {
    # Settings > custom endpoint "Clear" — key status, so a blocker, not a price.
    "clearBtn",
    # Inline translate+polish. Not an argument to estimateJobCostUsd at all.
    "polishToggle",
    # Source language is not a price input; only the TARGET expands the text.
    # It can still block a run (source == target), which is the button's job.
    "sourceLangSelect",
}


def test_no_price_control_refreshes_only_the_follower():
    """A sweep, not a single case — the target-language handler was the one that
    was found, but nothing stopped the next one from repeating it."""
    offenders = {
        target
        for _line, target, body in _listener_bodies()
        if f"{FOLLOWER}(" in body and f"{LEADER}(" not in body
    }
    unexpected = offenders - FOLLOWER_ONLY_ALLOWED
    assert not unexpected, (
        f"{sorted(unexpected)} refresh the Start-row cost box without refreshing "
        f"the headline estimate. If the control changes the price, call {LEADER} "
        f"(it cascades to {FOLLOWER}); if it only changes what blocks a run, add "
        "it to FOLLOWER_ONLY_ALLOWED with the reason."
    )


def test_the_target_language_handler_uses_the_leader():
    """The reported case, pinned by name: languages expand the text by different
    amounts, so the target IS an argument to the cost estimate."""
    body = next(b for _l, t, b in _listener_bodies() if t == "targetLanguageSelect")
    assert f"{LEADER}()" in body, \
        "changing the target language no longer refreshes the headline estimate"


def test_the_target_language_is_actually_a_price_input():
    """Guards the premise. If the estimate stops taking the target language, the
    test above is pinning a call that buys nothing and should be revisited."""
    body = _fn_body(MAIN_TS, "function estimateTotalUsd(")
    assert "targetLanguageSelect.value" in body, \
        "estimateTotalUsd no longer reads the target language — revisit this file"
