"""Tests for `app.article_fetch` — an address becoming a readable article.

**Nothing here touches the network.** `fetch_article` imports `httpx` inside the
function body, so the tests replace `httpx.Client` with a stub that answers from
a fixture. The shapes of those fixtures are measured, not invented — see
`docs/ARTICLE_ANTHOLOGY_INVESTIGATION.md` §2 and
`docs/PASTE_TO_CLIPPING_INVESTIGATION.md`.
"""
from __future__ import annotations

import pytest

from app.article_fetch import FetchError, fetch_article


class _Response:
    def __init__(self, body: str, status: int = 200,
                 content_type: str = "text/html; charset=utf-8",
                 url: str = "https://x.test/a"):
        self.status_code = status
        self.text = body
        self.content = body.encode("utf-8")
        self.headers = {"content-type": content_type}
        self.url = url


class _Client:
    """Stands in for `httpx.Client`. `answer` is set per test."""

    answer: _Response | Exception = _Response("")

    def __init__(self, *_a, **_kw):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def get(self, _url):
        if isinstance(_Client.answer, Exception):
            raise _Client.answer
        return _Client.answer


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import httpx

    monkeypatch.setattr(httpx, "Client", _Client)
    yield
    _Client.answer = _Response("")


def _page(body: str, head: str = "") -> str:
    """A page big enough to clear BOTH floors.

    `MIN_PAGE_BYTES` (2 000) rejects a bot challenge before anything is parsed
    and `MIN_ARTICLE_WORDS` (50) rejects a page that parsed to nothing, so a
    fixture has to be a plausible page rather than a snippet — the first draft
    of these tests was 1 400 bytes and every one of them died as a robot check.
    """
    filler = " ".join(f"word{i}" for i in range(400))
    return (f'<html lang="en"><head><meta charset="utf-8">{head}</head><body>'
            f'<article><p>{filler}</p>{body}</article></body></html>')


# ── the failures, which are the point of fetching at all ─────────────────────

def test_a_bot_challenge_is_named_rather_than_becoming_an_eight_word_chapter():
    """Measured: `nytimes.com` answers 200 with 771 bytes of "please enable JS".

    A major publisher does not serve a teaser to a plain client, it serves
    nothing — and the failure arrives BEFORE extraction, so it is cheap to
    recognise. Saying so is the whole job; silently producing a stub chapter is
    the thing this must never do.
    """
    _Client.answer = _Response(
        "<html><body>Please enable JS and disable any ad blocker</body></html>")
    with pytest.raises(FetchError) as exc:
        fetch_article("https://x.test/a")
    message = str(exc.value).lower()
    assert "robot" in message or "would not hand" in message
    assert "paste" in message, "the refusal has to say what the user can do instead"


def test_a_page_that_parses_but_holds_no_article_is_refused_too():
    """The second half of the same question, asked of what came OUT."""
    # Over the byte floor — a real page — but the article itself is a sentence.
    _Client.answer = _Response(
        "<html><head>" + '<meta name="x" content="pad">' * 90 + "</head><body>"
        "<article><p>Four words only here.</p></article></body></html>")
    with pytest.raises(FetchError) as exc:
        fetch_article("https://x.test/a")
    assert "paste" in str(exc.value).lower()


def test_a_non_200_says_what_it_answered():
    _Client.answer = _Response(_page(""), status=404)
    with pytest.raises(FetchError) as exc:
        fetch_article("https://x.test/a")
    assert "404" in str(exc.value)


@pytest.mark.parametrize("status", [401, 403, 429, 451])
def test_a_refusal_aimed_at_programs_says_what_to_do_instead(status):
    """"That page answered 403" is true and useless.

    The publisher the earlier probe caught serving 771 bytes of bot challenge
    now answers 403 outright — found by running the built app against it. Both
    mean the same thing to the user and both must end in the same sentence.
    """
    _Client.answer = _Response(_page(""), status=status)
    with pytest.raises(FetchError) as exc:
        fetch_article("https://x.test/a")
    message = str(exc.value)
    assert str(status) in message
    assert "paste it instead" in message


@pytest.mark.parametrize("status", [404, 500])
def test_a_status_about_the_PAGE_is_not_dressed_up_as_a_robot_check(status):
    """A missing page is missing for a browser too; the advice would be a lie."""
    _Client.answer = _Response(_page(""), status=status)
    with pytest.raises(FetchError) as exc:
        fetch_article("https://x.test/a")
    assert "paste it instead" not in str(exc.value)


def test_something_that_is_not_a_web_page_is_refused_before_it_is_parsed():
    _Client.answer = _Response(_page(""), content_type="application/pdf")
    with pytest.raises(FetchError):
        fetch_article("https://x.test/a.pdf")


def test_a_network_fault_reads_like_a_sentence():
    _Client.answer = OSError("connection reset")
    with pytest.raises(FetchError) as exc:
        fetch_article("https://x.test/a")
    assert "could not be opened" in str(exc.value)


def test_an_address_that_is_not_one_is_refused_without_a_request():
    with pytest.raises(FetchError):
        fetch_article("   ")
    with pytest.raises(FetchError):
        fetch_article("not a url")


def test_a_bare_host_is_given_a_scheme_rather_than_refused():
    _Client.answer = _Response(_page("<p>More words.</p>"))
    got = fetch_article("x.test/a")
    assert got.words > 50


# ── what it brings back ──────────────────────────────────────────────────────

def test_the_metadata_comes_off_the_page_itself():
    """`trafilatura` costs 44 MB for this, 32 of them to guess a date that is
    written in the page. Open Graph answers completely on both measured sources."""
    head = ('<meta property="og:title" content="The Espressofication of Everything">'
            '<meta name="author" content="nora lindell">'
            '<meta property="article:published_time" content="2026-03-26T15:31:10+00:00">'
            '<meta property="og:site_name" content="Nora\'s Newsletter">'
            '<meta property="og:locale" content="en_US">')
    _Client.answer = _Response(_page("<p>More words.</p>", head=head))
    got = fetch_article("https://x.test/a")
    assert got.title == "The Espressofication of Everything"
    assert got.author == "nora lindell"
    assert got.published.startswith("2026-03-26")
    assert got.site == "Nora's Newsletter"
    assert got.language == "en", "a locale is narrowed to the language"


def test_json_ld_answers_where_open_graph_is_silent():
    head = ('<script type="application/ld+json">'
            '{"@type":"Article","headline":"From JSON-LD",'
            '"author":{"name":"A Writer"},"datePublished":"2026-01-02"}</script>')
    _Client.answer = _Response(_page("<p>More words.</p>", head=head))
    got = fetch_article("https://x.test/a")
    assert got.title == "From JSON-LD"
    assert got.author == "A Writer"
    assert got.published == "2026-01-02"


def test_an_author_that_is_a_profile_url_is_dropped():
    """`article:author` is routinely a link, and a URL on a title page helps
    nobody."""
    head = '<meta property="article:author" content="https://x.test/@writer">'
    _Client.answer = _Response(_page("<p>More words.</p>", head=head))
    assert fetch_article("https://x.test/a").author == ""


def test_pictures_survive_the_extractor():
    """`keep_all_images=True` is load-bearing.

    Measured on the article this was built against: without it readability
    returns 3 825 words and NONE of the piece's 5 pictures; with it, 3 827 words
    and all 5. Two words per picture.
    """
    _Client.answer = _Response(_page(
        '<figure><img src="https://cdn.x.test/one.png"></figure>'
        '<p>Words after the picture, so the figure is inside the article.</p>'))
    got = fetch_article("https://x.test/a")
    assert got.pictures >= 1
    assert "cdn.x.test/one.png" in got.html


def test_a_relative_picture_is_made_absolute():
    """The markup is about to leave the page it was written on: `/a.png` resolves
    against the site and against nothing at all once it is inside an EPUB."""
    _Client.answer = _Response(
        _page('<figure><img src="/pictures/one.png"></figure>'
              '<p>Words after it so the figure stays in the article.</p>'),
        url="https://host.test/posts/the-piece")
    got = fetch_article("https://host.test/posts/the-piece")
    assert "https://host.test/pictures/one.png" in got.html


def test_a_lazy_loaded_picture_gives_up_its_real_address():
    _Client.answer = _Response(_page(
        '<figure><img src="data:image/gif;base64,R0lGOD" '
        'data-src="https://cdn.x.test/real.jpg"></figure>'
        '<p>Words after the picture so it stays in the article.</p>'))
    got = fetch_article("https://x.test/a")
    assert "cdn.x.test/real.jpg" in got.html
