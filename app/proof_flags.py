"""Which import hints the reader has already judged, kept with the book.

Proof & Fix flags paragraph pairs that look like the two halves of one the
import cut in two (the two-rule heuristic in the frontend — see
`docs/IMPORT_PROOFING_VIEW_INVESTIGATION.md` §6). Some of them are not tears:
the reader looks, decides the book really does read that way, and says so. That
decision has to survive closing the view, or the queue asks the same question
every time it is opened and stops being a queue.

**Detection stays in the frontend.** Nothing here re-implements the rule; this
module only records the answers. A second copy of the heuristic in Python would
be a second thing to keep true.

## The address

A dismissal has to name a paragraph pair in a book that goes on being edited
around it. It is keyed by CONTENT rather than by position:

    chapter_id ␟ last 120 chars of the upper ␟ first 120 chars of the lower

- **Content, not index.** Correcting a paragraph in chapter 1 renumbers nothing
  the key depends on, so a judgement made in chapter 9 survives it. An index
  would not.
- **Bounded.** A paragraph runs to 3,766 characters in the reference library;
  storing whole pairs would grow `meta.json` by the book. 120 characters either
  side of the seam is what the rule itself looks at.
- **`chapter_id` is stable across a rename.** `_rename_chapter` rewrites the TOC
  entry and the heading, never the manifest id.

Editing the flagged text ITSELF changes the key, and the flag comes back. That
is correct: the pair the reader judged is not the pair on screen any more.

Mirrored in `src/main.ts` (`proofFlagKey`), which needs the same key to filter
the queue. `tests/test_proof_flag_key_mirror.py` pins the two together.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Iterable

logger = logging.getLogger(__name__)

#: How much of each half of the pair the address carries.
FLAG_EXCERPT = 120
#: ASCII unit separator — cannot occur in prose the way a comma or a pipe can.
FLAG_SEP = "\x1f"
#: Where the answers live in `meta.json`.
META_KEY = "proof_dismissed"


def collapse(text: str) -> str:
    """The text as the rule sees it: one space between words, nothing at the ends.

    A correction that only re-wraps a paragraph — which the editor does whenever
    markup moves — must not read as a different paragraph.
    """
    return re.sub(r"\s+", " ", text or "").strip()


def flag_key(chapter_id: str, upper: str, lower: str) -> str:
    """The address of one flagged pair. See the module docstring."""
    return FLAG_SEP.join((
        (chapter_id or "").strip(),
        collapse(upper)[-FLAG_EXCERPT:],
        collapse(lower)[:FLAG_EXCERPT],
    ))


def _key_of(item: Any) -> str | None:
    """One entry from the frontend, as a key. Accepts the parts or a ready key."""
    if isinstance(item, str):
        return item.strip() or None
    if not isinstance(item, dict):
        return None
    key = item.get("key")
    if isinstance(key, str) and key.strip():
        return key.strip()
    upper, lower = item.get("upper"), item.get("lower")
    if not isinstance(upper, str) or not isinstance(lower, str):
        return None
    if not collapse(upper) or not collapse(lower):
        return None
    return flag_key(str(item.get("chapter_id") or ""), upper, lower)


def load_dismissed(meta: dict) -> list[str]:
    """The keys already judged. Anything unreadable reads as "none judged"."""
    stored = meta.get(META_KEY)
    if not isinstance(stored, list):
        return []
    return [k for k in stored if isinstance(k, str) and k]


def apply_dismissals(meta: dict, dismiss: Iterable[Any] = (),
                     restore: Iterable[Any] = ()) -> list[str]:
    """Fold one round of answers into `meta` and hand back the new list.

    `restore` is what makes "Looks fine" undoable: the toolbar's Undo sends the
    same call back the other way, so a mis-aimed dismissal costs one press
    rather than the whole-book revert.

    Order is preserved (a list, not a set) so the file stays diffable and the
    order the reader worked in is still legible in it.
    """
    keys = load_dismissed(meta)
    seen = set(keys)
    for item in dismiss or ():
        key = _key_of(item)
        if key and key not in seen:
            keys.append(key)
            seen.add(key)
    drop = {k for k in (_key_of(i) for i in (restore or ())) if k}
    if drop:
        keys = [k for k in keys if k not in drop]
    meta[META_KEY] = keys
    return keys


__all__ = ["FLAG_EXCERPT", "FLAG_SEP", "META_KEY", "apply_dismissals",
           "collapse", "flag_key", "load_dismissed"]
