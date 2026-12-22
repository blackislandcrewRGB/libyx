"""Build the `polish_drift` fixtures from synthetic prose.

Why this exists: the guard in `realign_polished_blocks` is only worth testing
against responses that have the *shape* real ones have — a healthy response, a
response renumbered by +1, one that drifts by +1 in one region and +2 in
another, and one whose offset (+10) sits outside the local window. Until this
builder, those four shapes were carried by five files of real batch output:
Libyx's own polish of chapters from books in the developer's library. That is
copyrighted prose, ~12 000 words of it, and it could not go into a public
repository. See D-598.

What is kept and what is thrown away:

  KEPT (in `polish_drift/shape.json`, pure numbers) — per block: its id, its
  text length, which inline wrapper it carried, and, for every response block,
  WHICH payload block it answers and HOW SIMILAR it was to it. That similarity
  is the only thing the guard actually reads: it scores character 3-grams and
  compares against thresholds, so a fixture that reproduces the similarity
  matrix reproduces the guard's decisions.

  THROWN AWAY — every word of the book.

The prose here is generated from a word list and ten sentence frames. It is
deliberately not "obviously synthetic" filler: `f"paragraph {i}"` scores ~1.0
against every other block on character 3-grams, so the margin would never fire
and the tests would pass against a broken guard. The generator was tuned until
its background cross-block similarity matched the real fixtures' — measured on
the originals before they were deleted:

    real       median 0.09   p99 0.19   max 0.29
    synthetic  median 0.15   p99 0.23   max 0.29

The tail is what governs false positives and it matches; the higher median only
makes the guard's job harder than the real chapters did.

Regenerate with:  python tests/fixtures/build_polish_drift.py
"""

from __future__ import annotations

import json
import random
import zlib
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_OUT = _HERE / "polish_drift"
_SHAPE = _OUT / "shape.json"

# The similarity at or above which the guard treats a block as matching its
# source. Mirrors the threshold `_score` and `realign_polished_blocks` use.
_MATCH = 0.45

# ── the vocabulary ─────────────────────────────────────────────────────────
# Concrete nouns, no proper names. Diacritics are spelled out (a for å/ä,
# o for ö) so the fixture files stay pure ASCII and a diff of them is readable.

_NOUNS = (
    "fyren stormen brevet taget spegeln gatan hunden vintern kajen ropet skuggan trappan "
    "nyckeln fonstret akern gryningen bruset klippan lyktan vagen bordet handen isen molnet "
    "dorren staden regnet elden natten skogen floden berget askan traden faglarna baten kusten "
    "sanden viken bryggan masten repet seglet ankaret kompassen kartan hamnen slussen bron "
    "tornet kyrkan klockan orgeln banken torget marknaden vagnen hasten stallet ladan hoet "
    "plogen kvarnen mjolet brodet ugnen skorstenen roken gnistan lagan veden yxan sagen "
    "spiken hammaren stegen taket rannan brunnen hinken kallaren valvet grunden muren grinden "
    "staketet tradgarden rosen tisteln bikupan honungen vaxet ljuset lampan glaset flaskan "
    "korken vinet saltet krukan skeden kniven gaffeln tallriken duken stolen kudden filten "
    "sangen drommen minnet loftet svaret fragan tystnaden ekot visan strofen raden boken "
    "pennan blacket arket kuvertet frimarket adressen resan spraket ordet namnet siffran "
    "arret handleden pulsen andetaget steget spanet fjadern ullen garnet nalen tyget sommen "
    "knappen fickan rocken skorna hallen mattan hyllan lasten vinden luckan gangjarnet "
    "tomten hagen dammen vassen naten ryssjan kroken betet fangsten skalen benen "
    "hornet klovern angen diket stenen mossan laven barren kotten stubben roten "
    "saven grenen knoppen bladet frukten karnan skalet froet jorden leran gruset"
).split()

_ADJS = (
    "tunn ljus mork tyst vass mjuk kall varm torr fuktig grov slat blek djup grund bred "
    "smal hog lag tung latt stel frusen sprucken skarp matt rostig blank sliten gammal "
    "tom full trang vid krokig rak lugn orolig sen tidig fjarran vaken trott hungrig "
    "mattad envis mild sur brant flack ojamn jamn hal fast los stum dov gall bister karg "
    "yvig gles tat sprod seg smidig kantig rundad flackig randig prickig knottrig"
).split()

_VERBS = (
    "foll steg sjonk vred stannade brast klingade slocknade tandes vaxte krympte "
    "sprack knakade rasslade droppade forsvann syntes horde ropade viskade skrattade grat "
    "sprang gick vandrade dvaldes vantade fann tappade lyfte bar drog skot slog band loste "
    "vande foljde motte lamnade oppnade stangde vilade sov vaknade mindes glomde raknade "
    "matte vagde delade samlade spred brande tinade kokade svalnade torkade blottades "
    "gnisslade skavde slank klamde tryckte snodde flatade knot spande lossade"
).split()

_ADVS = (
    "plotsligt langsamt aldrig alltid ibland nastan knappt redan annu snart sedan "
    "darfor likval dock forst sist ofta sallan garna kanske verkligen tvart stilla ivrigt "
    "tveksamt bestamt onodigt formodligen"
).split()

# Ten frames rather than one: a single frame would put the same connectives in
# every block and push the background 3-gram similarity up into the range the
# guard treats as a match.
_FRAMES = (
    "{adv} {verb} {n1} {adj}.",
    "{n1} {verb} {n2}.",
    "{adj} {n1} {verb} {n2} {adv}.",
    "{n1}, {adj} och {adj2}, {verb} {n2}.",
    "{verb} {n1}; {n2} {verb2} {adj}.",
    "{adv} var {n1} {adj}, {n2} {verb}.",
    "{n1} {verb} {adv2} — {n2} {verb2}.",
    "{adj} {n1}: {n2} {verb}, {n3} {verb2}.",
    "{n1} {verb} {n2}, {n3} {verb2} {n4}.",
    "{adv} {verb} {adj} {n1} bortom {n2}.",
)

# The inline decoration a block carried in the original. The guard strips tags
# before scoring, so these are cosmetic — they exist so the fixtures still
# exercise `_strip_tags_regex` on something other than bare text.
_WRAPPERS = {
    "plain": "{t}",
    "em": "<em>{t}</em>",
    "strong": "<strong>{t}</strong>",
    "span": '<span class="c1">{t}</span>',
    "br": "{t}<br/>",
    "img": '<img alt="" src="fig.jpg"/>{t}',
    "pagebreak": '<span epub:type="pagebreak" id="p{i}"></span>{t}',
    "empty": '<span epub:type="pagebreak" id="p{i}"></span>',
}


def paragraph(seed: int, length: int) -> str:
    """A distinct paragraph of `length` characters, stable for a given seed."""
    rnd = random.Random(seed * 7919 + 13)
    parts: list[str] = []
    while len(" ".join(parts)) < length:
        parts.append(rnd.choice(_FRAMES).format(
            adv=rnd.choice(_ADVS), adv2=rnd.choice(_ADVS),
            verb=rnd.choice(_VERBS), verb2=rnd.choice(_VERBS),
            adj=rnd.choice(_ADJS), adj2=rnd.choice(_ADJS),
            n1=rnd.choice(_NOUNS), n2=rnd.choice(_NOUNS),
            n3=rnd.choice(_NOUNS), n4=rnd.choice(_NOUNS)))
    # Hard truncation, not truncation to a word boundary. Two reasons: the real
    # fixtures were cut to 200 characters mid-word, and a block whose length is
    # near `_DRIFT_MIN_CHARS` has to come out at EXACTLY the recorded length —
    # rounding a 15-character block down to the previous space drops it out of
    # the scoreable set and shortens the segment the guard reports.
    return _exact(" ".join(parts), length)


def _exact(text: str, length: int) -> str:
    """`text` cut to exactly `length` characters as the guard will count them.

    The guard measures `_strip_tags_regex(html).strip()`, so a cut that lands on
    a space yields a block one character shorter than intended — which is how a
    15-character block silently became a 14-character one and dropped out of the
    scoreable set entirely.
    """
    cut = text[:length]
    if cut.endswith(" "):
        cut = cut[:-1] + "."
    return cut


def polish(text: str, target: float, seed: int) -> str:
    """`text` rewritten until it scores `target` against its own original.

    This is what makes the fixture a fixture: the response block the model sent
    back is its source paragraph seen through an edit, and how much of the
    source survives that edit is the number the guard thresholds on. Words are
    replaced in a shuffled order and every state along the way is a candidate;
    the one nearest the target wins.

    The one hard constraint is the side of `_MATCH` the block ends up on. A
    single word can move a short block several points, so "nearest the target"
    alone will sometimes cross 0.45 — and a block that crosses it changes from
    one the guard counts as correctly placed to one it counts as drifted. The
    recorded target already knows which side the real block sat on, so that
    side is preserved even when the nearer value is on the other one.
    """
    from app.translator import _block_similarity, _char_ngrams

    if target >= 0.999:
        return text
    rnd = random.Random(seed * 104729 + 7)
    words = text.split()
    original = _char_ngrams(text)
    pool = _NOUNS + _ADJS + _VERBS + _ADVS
    order = list(range(len(words)))
    rnd.shuffle(order)

    def _keeps_the_side(value: float) -> bool:
        return (value >= _MATCH) == (target >= _MATCH)

    best, best_gap, best_ok = list(words), None, False
    for k in [None, *order]:
        if k is not None:
            tail = "," if words[k].endswith(",") else ("." if words[k].endswith(".") else "")
            words[k] = rnd.choice(pool) + tail
        value = _block_similarity(original, _char_ngrams(" ".join(words)))
        gap, ok = abs(value - target), _keeps_the_side(value)
        if (ok, best_ok) == (True, False) or (ok == best_ok and (best_gap is None or gap < best_gap)):
            best, best_gap, best_ok = list(words), gap, ok
        if value <= target and best_ok:
            break
    words = best
    return " ".join(words)


def _html(kind: str, text: str, block_id: int) -> str:
    return _WRAPPERS.get(kind, "{t}").format(t=text, i=block_id)


def build(shape: dict) -> dict[str, dict]:
    """One fixture per entry in `shape`, in the format the tests load."""
    fixtures = {}
    for name, spec in shape.items():
        # A payload paragraph's seed has to be unique across fixtures too, or
        # two fixtures would share prose and a cross-fixture bug could hide.
        base = zlib.crc32(name.encode()) % 100_000
        payload_text = {
            bid: paragraph(base + bid, length) if length else ""
            for bid, length, _kind in spec["payload"]
        }
        payload = [
            {"id": bid, "html": _html(kind, payload_text[bid], bid)}
            for bid, _length, kind in spec["payload"]
        ]

        response = []
        for rid, src_id, sim, length, kind in spec["response"]:
            if src_id is None:
                # No payload block answers to it: a heading, a page marker, or
                # a block the model rewrote past recognition. Independent prose,
                # seeded away from the payload's range.
                text = paragraph(base + 500_000 + rid, length) if length else ""
            else:
                # Cut — or padded — to the length the real response block had,
                # for the same reason `paragraph` truncates hard: 15 characters
                # is the floor for being scored at all, and a block that lands
                # on the wrong side of it changes what the guard sees. A polish
                # can come out LONGER than its source (one block here answered
                # 14 characters with 16), and the padding has to be more source
                # material rather than new words, or it would pull the block's
                # similarity away from the value the shape recorded.
                text = polish(payload_text[src_id], sim, base + rid)
                while len(text) < length:
                    text = f"{text} {payload_text[src_id]}"
                text = _exact(text, length)
            response.append({"id": rid, "html": _html(kind, text, rid)})

        fixtures[name] = {
            "generator": "tests/fixtures/build_polish_drift.py",
            "chapter": spec.get("chapter"),
            "note": (
                "Synthetic. Block ids, lengths and the payload-to-response "
                "similarity matrix are taken from a real batch response; the "
                "prose is generated (D-598)."
            ),
            **({"expected_segments": spec["expected_segments"]}
               if spec.get("expected_segments") else {}),
            "payload": payload,
            "response": response,
        }
    return fixtures


def main() -> int:
    shape = json.loads(_SHAPE.read_text(encoding="utf-8"))
    for name, fixture in build(shape).items():
        path = _OUT / f"{name}.json"
        path.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        print(f"{path.relative_to(_HERE.parent.parent)}: "
              f"{len(fixture['payload'])} payload / {len(fixture['response'])} response")
    return 0


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(_HERE.parent.parent))
    raise SystemExit(main())
