"""A glossary scoped to the chosen chapters, and the top-up that keeps it whole.

A reader translated one story of an anthology and got a glossary built from
all 29: 4.6 % of the book's text was translated, and the glossary read about
22 times that. The reader can now ask for a glossary of only the chapters they
chose (docs/GLOSSARY_CHAPTER_SCOPE_INVESTIGATION.md).

Scoping alone would be a trap. A glossary is built once per book and reused, so
the next story would inherit the first one's glossary and none of its own
names — worse than today, where the glossary is too big but never short. So a
scoped glossary records which chapters it read (`glossary_scope.json`), and a
later run that translates any chapter outside that record reads just those
chapters and folds their names in, the existing glossary winning every
conflict.

The extraction is faked with a function that records the text it was given and
returns one name per story it saw. What is asserted is which chapters were
read, and what the glossary holds afterwards.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

import app.glossary
from app.glossary import FastGlossary
from app.storage import book_paths, new_book, read_glossary_scope

sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
from build_epub import build_epub_with_landmarks  # noqa: E402

# One invented name per story. Long enough that no chapter reads as front
# matter to `chapter_is_non_translatable`.
_STORIES = {"chap1": "Zorvath", "chap2": "Quellin", "chap3": "Murrabel"}


def _story(name: str) -> bytes:
    para = f"<p>{name} walked along the river and thought about the long winter ahead.</p>"
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>s</title></head>'
        f"<body><h1>{name}</h1>{para * 30}</body></html>"
    ).encode("utf-8")


def _register() -> str:
    epub = build_epub_with_landmarks(
        [("bodymatter", f"{cid}.xhtml", cid) for cid in _STORIES],
        extra_files={f"{cid}.xhtml": _story(n) for cid, n in _STORIES.items()},
    )
    return new_book("anthology.epub", epub).epub_id


class _Runner:
    def __init__(self):
        self.state: dict = {}

    async def set_state(self, _job_id, **kw):
        self.state.update(kw)

    def is_cancelled(self, _job_id) -> bool:
        return False


@pytest.fixture
def reads(monkeypatch):
    """Every extraction call's chapter text, and a fake Pass 1a that finds the
    story names in it."""
    seen: list[list[str]] = []

    async def fake_fast(_input, _model, _lang, **kw):
        chapters = kw.get("chapters") or []
        seen.append(chapters)
        text = "\n".join(chapters)
        return FastGlossary(names=[n for n in _STORIES.values() if n in text], terms=[])

    monkeypatch.setattr(app.glossary, "build_glossary_fast", fake_fast)
    return seen


def _phase(epub_id: str, *, overrides=None, scope=False) -> None:
    import cli.sidecar as S
    asyncio.run(S._run_glossary_as_phase(
        _Runner(), job_id="j", epub_id=epub_id, target_language="Swedish",
        fast_model="m-fast", style_model="m-style",
        run_fast_pass=True, run_style_pass=False,
        chapter_overrides=overrides, scope_to_selection=scope,
    ))


def _names(epub_id: str) -> set[str]:
    return set(json.loads(book_paths(epub_id).glossary.read_text("utf-8"))["names"])


def _stories_read(chapters: list[str]) -> set[str]:
    text = "\n".join(chapters)
    return {n for n in _STORIES.values() if n in text}


ONLY_2 = {"chap1": False, "chap3": False}
ONLY_3 = {"chap1": False, "chap2": False}


def test_a_scoped_glossary_reads_only_the_chosen_chapter(reads):
    eid = _register()
    _phase(eid, overrides=ONLY_2, scope=True)
    assert len(reads) == 1
    assert _stories_read(reads[0]) == {"Quellin"}
    assert _names(eid) == {"Quellin"}
    assert read_glossary_scope(book_paths(eid)) == {"chap2"}


def test_without_the_choice_the_glossary_reads_the_whole_book(reads):
    """The default is unchanged: a selection alone does not narrow the glossary."""
    eid = _register()
    _phase(eid, overrides=ONLY_2, scope=False)
    assert _stories_read(reads[0]) == set(_STORIES.values())
    assert read_glossary_scope(book_paths(eid)) is None


def test_the_next_story_is_topped_up_and_reads_only_itself(reads):
    eid = _register()
    _phase(eid, overrides=ONLY_2, scope=True)
    # The reader comes back for another story with the box unticked. The top-up
    # happens anyway, because the glossary says it has not read that story.
    _phase(eid, overrides=ONLY_3, scope=False)
    assert len(reads) == 2
    assert _stories_read(reads[1]) == {"Murrabel"}, \
        "the top-up re-read a story the glossary already covers"
    assert _names(eid) == {"Quellin", "Murrabel"}
    assert read_glossary_scope(book_paths(eid)) == {"chap2", "chap3"}


def test_a_story_already_covered_is_not_read_again(reads):
    eid = _register()
    _phase(eid, overrides=ONLY_2, scope=True)
    _phase(eid, overrides=ONLY_2, scope=True)
    assert len(reads) == 1


def test_the_top_up_keeps_what_the_reader_wrote(reads):
    """The existing glossary is the seed of the merge, so an entry the reader
    changed after the first story survives the second one's extraction."""
    eid = _register()
    _phase(eid, overrides=ONLY_2, scope=True)
    p = book_paths(eid).glossary
    g = json.loads(p.read_text("utf-8"))
    g["terms"] = [{"term": "winter", "description": "the season",
                   "suggested_translation": "vintern"}]
    p.write_text(json.dumps(g), encoding="utf-8")
    _phase(eid, overrides=ONLY_3, scope=False)
    after = json.loads(p.read_text("utf-8"))
    assert [t["suggested_translation"] for t in after["terms"]] == ["vintern"]
    assert _names(eid) == {"Quellin", "Murrabel"}


def test_a_whole_book_glossary_is_never_topped_up(reads):
    """Every glossary built before this existed has no record. It read the whole
    book, so it owes nothing."""
    eid = _register()
    _phase(eid, overrides=None, scope=False)
    _phase(eid, overrides=ONLY_3, scope=False)
    assert len(reads) == 1


def test_a_failed_top_up_stops_the_run_and_records_nothing(monkeypatch, reads):
    """Like a failed fresh Pass 1a (D-209): the alternative is a story translated
    without its names under a glossary that claims to cover it."""
    from app.jobs import GlossaryPhaseError
    eid = _register()
    _phase(eid, overrides=ONLY_2, scope=True)

    async def boom(*_a, **_k):
        raise RuntimeError("provider down")

    monkeypatch.setattr(app.glossary, "build_glossary_fast", boom)
    with pytest.raises(GlossaryPhaseError):
        _phase(eid, overrides=ONLY_3, scope=False)
    assert read_glossary_scope(book_paths(eid)) == {"chap2"}
    assert _names(eid) == {"Quellin"}


# ── the wiring: the choice reaches the phase from all three starts ───────────


def _dispatch(monkeypatch, tmp_path, cmd: str, extra: dict) -> dict:
    from app.job_runner import JobRunner
    from cli import sidecar

    captured: dict = {}

    async def capture(runner, *, job_id, epub_id, **kwargs):
        captured.update(kwargs)

    async def stub_job(r, **kwargs):
        await r.set_state(kwargs["job_id"], status="running", phase="stub")
        return {"status": "stub"}

    monkeypatch.setattr(sidecar, "_run_glossary_as_phase", capture)
    monkeypatch.setattr("app.jobs.translate_book_job", stub_job)
    monkeypatch.setattr("app.jobs.translate_book_batch_job", stub_job)
    eid = _register()
    payload = {
        "cmd": cmd, "job_id": f"{cmd}-scope", "target": "Swedish",
        "model": "mistral/mistral-small-latest", "glossary_mode": "auto",
        "output_path": str(tmp_path / "out.epub"), **extra,
    }
    if cmd == "start_glossary":
        payload["epub_path"] = str(book_paths(eid).source)
    else:
        payload["epub_id"] = eid

    async def inner():
        runner = JobRunner(":memory:")
        await runner.start()
        try:
            jobs: dict = {}
            await sidecar._dispatch(runner, jobs, json.dumps(payload))
            await asyncio.gather(*jobs.values(), return_exceptions=True)
        finally:
            await runner.stop()

    asyncio.run(inner())
    return captured


@pytest.mark.parametrize("cmd", ["start", "start_batch", "start_glossary"])
def test_every_start_forwards_the_choice_and_the_selection(monkeypatch, tmp_path, cmd):
    got = _dispatch(monkeypatch, tmp_path, cmd,
                    {"glossary_scope": True, "chapter_overrides": ONLY_2})
    assert got.get("scope_to_selection") is True, got
    assert got.get("chapter_overrides") == ONLY_2, got


@pytest.mark.parametrize("cmd", ["start", "start_batch", "start_glossary"])
def test_an_omitted_choice_means_the_whole_book(monkeypatch, tmp_path, cmd):
    got = _dispatch(monkeypatch, tmp_path, cmd, {})
    assert got.get("scope_to_selection") is False, got


# ── the frontend: the choice and the selection reach the job, and the price ──

REPO = Path(__file__).resolve().parent.parent


def _ts() -> str:
    return (REPO / "src/main.ts").read_text(encoding="utf-8")


def _fn_body(src: str, signature: str) -> str:
    assert signature in src, f"{signature} is gone"
    return src.split(signature, 1)[1].split("\n}", 1)[0]


def test_the_review_pause_reads_the_selection_before_it_leaves_the_form():
    """Measured in the harness: read after the render, the payload builder
    answers null (it is bound to the file-picked state), and a scoped glossary
    then scopes to the default selection — nearly the whole book."""
    body = _fn_body(_ts(), "async function runGlossaryForReview(")
    read = body.index("const chapterOverrides = buildChapterOverridesPayload();")
    render = body.index('render({ kind: "glossary-generating"')
    assert read < render, body
    assert "const glossaryScope = glossaryScopeWire();" in body[:render]


def test_both_run_starts_send_the_choice():
    src = _ts()
    for sig in ("async function startRealtimeTranslation(", "async function startBatchTranslation("):
        assert "glossaryScope: glossaryScopeWire()," in _fn_body(src, sig), sig


def test_a_reuse_run_prices_the_top_up_it_will_pay_for():
    """A reuse run used to price the glossary at zero unconditionally. With a
    scoped glossary it reads the chapters it has not seen, so the quote must
    include them."""
    body = _fn_body(_ts(), "function estimateTotalUsd(")
    assert "const topUp       = reusing && glossaryTopUpRows().length > 0;" in body
    assert "(!reusing && glossaryToggle.checked) || topUp" in body


def test_the_assessment_reports_the_scope_for_the_price(tmp_path):
    """`glossaryTopUpRows` has nothing to read without it."""
    from app.storage import write_glossary_scope
    from cli import sidecar
    eid = _register()
    paths = book_paths(eid)
    assert sidecar._glossary_scope_for_assess(str(paths.source)) is None
    paths.glossary.write_text("{}", encoding="utf-8")
    write_glossary_scope(paths, {"chap2"})
    assert sidecar._glossary_scope_for_assess(str(paths.source)) == ["chap2"]
    assert sidecar._glossary_scope_for_assess(str(tmp_path / "drop.epub")) is None
