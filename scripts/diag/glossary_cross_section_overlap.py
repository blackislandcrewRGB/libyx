"""How often does a glossary entry's key also appear in ANOTHER section?

The question behind a user's proposal: when someone edits a term's rendering in
the glossary editor, should Libyx warn that the same term is also referenced in
Cultural Notes, Idiomatic Phrases, Character Voices or Style Examples, possibly
with a different instruction?

A warning is only worth building if the overlap is (a) common enough to matter
and (b) rare enough not to fire on every edit. This measures both, over the
glossaries in the local WORK_DIR — read-only, no network, no model call.

Two counts per glossary:

  MENTIONS    the entry's key occurs verbatim (case-insensitive, word-boundary)
              somewhere in another section's TEXT. This is what a naive warning
              would fire on.

  DISAGREES   the entry carries a target form AND the other section's own
              target-language text does not contain that form. That is the
              subset a warning could claim is a conflict; it is a proxy, since
              only a reader can say whether the two really disagree.

    python3 scripts/diag/glossary_cross_section_overlap.py [--sample N]
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

WORK_DIR = Path(
    os.environ.get("LIBYX_WORK_DIR")
    or (Path.home() / "Library/Application Support/Libyx"))

# section -> (key field, the fields whose text a mention can land in)
OTHER_SECTIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "cultural_notes": ("reference", ("reference", "note", "guidance", "explanation")),
    "idiomatic_phrases": ("phrase", ("phrase", "context", "notes")),
    "character_voices": ("name", ("name", "speech_traits", "register", "notes")),
    "style_examples": ("source_passage", ("source_passage", "note", "why")),
}
# The target-language side of each section, where one exists. A mention only
# counts as DISAGREES when this text is present and does not carry the form.
TARGET_FIELDS: dict[str, tuple[str, ...]] = {
    "cultural_notes": ("note", "guidance", "explanation"),
    "idiomatic_phrases": ("suggested_translation",),
    "character_voices": (),
    "style_examples": ("target_rendering", "suggested_translation"),
}


def _text(entry: dict, fields: tuple[str, ...]) -> str:
    out = []
    for f in fields:
        v = entry.get(f)
        if isinstance(v, str):
            out.append(v)
    return "\n".join(out)


def _probe(key: str) -> "re.Pattern | None":
    key = (key or "").strip()
    if len(key) < 4:          # "sir", "the" — a probe that short is noise
        return None
    return re.compile(rf"\b{re.escape(key)}\b", re.IGNORECASE)


def main() -> int:
    sample = 0
    if "--sample" in sys.argv:
        sample = int(sys.argv[sys.argv.index("--sample") + 1])

    books = sorted(WORK_DIR.glob("*/glossary.json"))
    if not books:
        print(f"no glossaries under {WORK_DIR}")
        return 1

    tot_entries = tot_mentions = tot_disagrees = 0
    books_with = 0
    per_section: dict[str, int] = {s: 0 for s in OTHER_SECTIONS}
    examples: list[str] = []

    for path in books:
        try:
            g = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        entries = [(t.get("term"), (t.get("suggested_translation") or "").strip())
                   for t in (g.get("terms") or []) if isinstance(t, dict)]
        entries += [(n, "") for n in (g.get("names") or []) if isinstance(n, str)]
        book_mentions = 0
        for key, form in entries:
            probe = _probe(key or "")
            if probe is None:
                continue
            tot_entries += 1
            for section, (key_field, text_fields) in OTHER_SECTIONS.items():
                for other in (g.get(section) or []):
                    if not isinstance(other, dict):
                        continue
                    if (other.get(key_field) or "").strip().lower() == (key or "").strip().lower():
                        continue          # the same entry, not another one
                    if not probe.search(_text(other, text_fields)):
                        continue
                    tot_mentions += 1
                    book_mentions += 1
                    per_section[section] += 1
                    if form:
                        target = _text(other, TARGET_FIELDS.get(section, ()))
                        if target.strip() and form.lower() not in target.lower():
                            tot_disagrees += 1
                            if len(examples) < (sample or 0):
                                examples.append(
                                    f"{path.parent.name} · {section}: "
                                    f"{key!r} → {form!r} vs "
                                    f"{other.get(key_field)!r}")
                    break                 # one mention per (entry, section)
        if book_mentions:
            books_with += 1

    print(f"glossaries            {len(books)}")
    print(f"books with a mention  {books_with} ({100*books_with/len(books):.0f} %)")
    print(f"entries probed        {tot_entries}")
    print(f"mentions              {tot_mentions} "
          f"({100*tot_mentions/max(1,tot_entries):.2f} % of entries)")
    print(f"  of which disagree   {tot_disagrees}")
    for section, n in per_section.items():
        print(f"    {section:<20} {n}")
    for line in examples:
        print("  ·", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
