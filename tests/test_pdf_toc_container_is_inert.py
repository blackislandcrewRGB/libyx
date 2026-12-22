"""The container of `book.toc` must stay unobservable at the three PDF sites.

`app/pdf_epub.py` assigned a tuple of TOC entries at all three of its build
sites until session 365 and now assigns a list (§7 step 5). The corpus
fingerprint cannot see that: its `_pdf` block records the written bytes and
the re-read projection, never the in-memory container. So the zero-diff that
step measured says nothing about the container, and what stood in its place
was an argument — "nothing reads `book.toc` between the assignment and the
write".

The argument was never quite the claim, either. `epub_safe_write` genuinely
reads `book.toc`: the D-619 empty-navigation guard reads it, then
`ensure_toc_uids` walks it. The claim is that no read DEPENDS on the
container — every one of them either goes through `_entry_list`, which takes
a list and a tuple identically, or simply iterates.

So this varies the container instead of counting reads, and compares the
bytes. It fails the moment someone introduces a read that can tell the two
apart — a `list.append` on `book.toc`, an `isinstance(book.toc, list)`, a
slice assignment — which is the only way the distinction could come back.

`scripts/diag/pdf_toc_container.py` is the same measurement with a report
attached; the implementation lives there so the probe and the pin cannot
drift apart.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "diag"))
import pdf_toc_container as probe  # type: ignore[import-not-found]  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pdf-toc-container")
    return (probe.build_all(tmp, coerce_to_tuple=False),
            probe.build_all(tmp, coerce_to_tuple=True))


@pytest.mark.parametrize("mode", ["book", "article", "magazine"])
def test_a_tuple_toc_writes_the_same_bytes(built, mode: str) -> None:
    as_is, as_tuple = built
    assert as_is["zips"][mode] == as_tuple["zips"][mode], (
        f"the {mode} builder's output depends on whether `book.toc` is a list "
        f"or a tuple — something between the assignment and the write now "
        f"reads the container, and §7 step 5's zero-diff no longer covers it"
    )


def test_the_builders_hand_the_writer_a_list(built) -> None:
    """The other half: the probe is only meaningful if the unpatched builders
    really do assign a list, so a silent revert to a tuple fails here rather
    than making the comparison vacuous."""
    as_is, _ = built
    assert set(as_is["containers_at_write"]) == {"book", "article", "magazine"}
    assert set(as_is["containers_at_write"].values()) == {"list"}
    # And the fixture's shape, because the comparison above is only as sharp
    # as the tree it compares. Measured: the 8-page fixture gives the two
    # `convert` modes a ONE-entry table of contents and the magazine builder a
    # three-entry one, so magazine is the only mode in which a mutation that
    # drops or reorders entries can show up at all. Pinned so that a fixture
    # change which quietly makes every mode single-entry — and the whole
    # comparison vacuous — fails here instead of passing silently.
    assert as_is["toc_sizes"] == {"book": 1, "article": 1, "magazine": 3}
