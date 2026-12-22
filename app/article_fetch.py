"""Fetch one article from its address and hand back the readable part of it.

The second door into the pile, beside a paste. It stops at the *article* — the
markup, the title, the byline — and does not build anything; `app.paste_compose`
turns that into an EPUB, so a fetched article and a pasted one go down exactly
one path from there. See `docs/PASTE_TO_CLIPPING_INVESTIGATION.md`.

**Everything here was measured before it was written**
(`docs/ARTICLE_ANTHOLOGY_INVESTIGATION.md` §2, re-run this session):

*The fetch works where it works, and fails to NOTHING where it does not.* Two of
the three sources measured answered 200 with the whole article in the HTML;
`nytimes.com` answered 200 with **771 bytes** of "please enable JS". A major
publisher does not serve a teaser to a plain client, it serves a bot challenge —
which arrives *before* extraction, is therefore cheap to recognise, and must be
said out loud rather than quietly becoming an eight-word chapter.

*A hand-rolled extractor is not viable.* Measured against two real ones on the
same articles, a scorer built on `lxml` returned **3.8× the article** — it locked
onto `<main>` and swallowed the page, opening with "Share this post" and closing
with the author's bio. `readability-lxml` returns the right size.

*`trafilatura` costs 44 MB to buy something that is free.* 32 of those megabytes
are `babel`, dragged in to work out a publication date that is already written in
the page. So: `readability-lxml` for the body, the page's own Open Graph and
JSON-LD for everything else.

**`keep_all_images=True` is load-bearing.** Without it readability returns the
article with every picture removed — measured on the article this was built
against: 3 825 words and **0** of its 5 pictures, against 3 827 words and 5 with
it. Two words of difference for every picture in the piece.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse

from lxml import html as lxml_html

logger = logging.getLogger(__name__)

# A browser's identity, because that is what the request IS: the user asked for
# a page they can already read. A default httpx User-Agent is refused by more
# sites than it needs to be, and lying about nothing else.
USER_AGENT = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
              "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36")
FETCH_TIMEOUT_S = 25.0
MAX_PAGE_BYTES = 8 * 1024 * 1024

# Below this, the response is not an article. The measured bot challenge was 771
# bytes; a real page was 136 014 and 277 331. The gap is three orders of
# magnitude, so the number is not a tuned threshold — it is a floor under an
# empty room.
MIN_PAGE_BYTES = 2_000
# …and the same question asked of what came OUT: a page that parses but yields a
# paragraph did not give us the article, whatever it answered.
MIN_ARTICLE_WORDS = 50

# Statuses that mean "not to a program", as opposed to "not here". They get the
# byte floor's message rather than their number, because the user's next move is
# the same one: open it in a browser and paste. 404 and 500 are deliberately NOT
# here — those are about the page, not about who is asking.
_NOT_FOR_ROBOTS = frozenset({401, 403, 429, 451})


class FetchError(Exception):
    """The page cannot become an article — a refusal written for a reader."""


@dataclass(frozen=True)
class FetchedArticle:
    """One article, as the page gave it up."""

    url: str
    title: str = ""
    author: str = ""
    published: str = ""
    language: str = ""
    site: str = ""
    html: str = ""
    words: int = 0
    pictures: int = 0
    warnings: list[str] = field(default_factory=list)


def _meta(tree, *queries: str) -> str:
    """First non-empty `content=` among the given XPath queries."""
    for query in queries:
        try:
            for node in tree.xpath(query):
                value = (node if isinstance(node, str) else node.get("content") or "").strip()
                if value:
                    return value
        except Exception:  # noqa: BLE001 — a malformed page must not sink the fetch
            continue
    return ""


def _from_json_ld(tree) -> dict:
    """Whatever an `application/ld+json` block is willing to say.

    Consulted only where Open Graph is silent. A page may carry several blocks
    and any of them may be a list, so this is written to survive anything rather
    than to be thorough.
    """
    out: dict = {}
    for node in tree.xpath('//script[@type="application/ld+json"]'):
        try:
            data = json.loads(node.text_content())
        except (ValueError, TypeError):
            continue
        for entry in (data if isinstance(data, list) else [data]):
            if not isinstance(entry, dict):
                continue
            for key in ("headline", "name", "datePublished", "inLanguage"):
                if key in entry and isinstance(entry[key], str):
                    out.setdefault(key, entry[key])
            author = entry.get("author")
            if isinstance(author, dict):
                author = author.get("name")
            elif isinstance(author, list) and author:
                first = author[0]
                author = first.get("name") if isinstance(first, dict) else first
            if isinstance(author, str) and author.strip():
                out.setdefault("author", author.strip())
    return out


def _absolutise(fragment, base_url: str) -> int:
    """Make every `src`/`href` absolute, and report how many pictures survived.

    The article is about to leave the page it was written on: a `src="/a.png"`
    that resolved against the site resolves against nothing once the markup is
    in an EPUB. Done here rather than in the composer because this is the only
    layer that still knows where the markup came from.
    """
    pictures = 0
    for img in fragment.iter("img"):
        src = (img.get("src") or "").strip()
        # A lazy-loaded picture keeps its real address in a data attribute and
        # its `src` is a placeholder — take the real one when it is offered.
        for attr in ("data-src", "data-original", "data-lazy-src"):
            candidate = (img.get(attr) or "").strip()
            if candidate and (not src or src.startswith("data:image/gif")):
                src = candidate
        if not src:
            continue
        img.set("src", urljoin(base_url, src))
        pictures += 1
    for link in fragment.iter("a"):
        href = (link.get("href") or "").strip()
        if href and not href.startswith(("#", "mailto:", "javascript:")):
            link.set("href", urljoin(base_url, href))
    return pictures


def fetch_article(url: str, *, timeout: float = FETCH_TIMEOUT_S) -> FetchedArticle:
    """Request `url` and return its readable part. Raises `FetchError` otherwise."""
    import httpx
    from readability import Document

    address = (url or "").strip()
    if not address:
        raise FetchError("There was no address to open.")
    if not address.lower().startswith(("http://", "https://")):
        address = "https://" + address
    parsed = urlparse(address)
    if not parsed.netloc:
        raise FetchError("That does not look like a web address.")

    try:
        with httpx.Client(timeout=timeout, follow_redirects=True,
                          headers={"User-Agent": USER_AGENT}) as client:
            response = client.get(address)
    except Exception as exc:  # noqa: BLE001 — every network fault reads the same
        raise FetchError(f"That page could not be opened: {exc}") from exc

    if response.status_code in _NOT_FOR_ROBOTS:
        # The same refusal as the byte floor below, arriving as a status instead.
        # Measured: the publisher the earlier probe caught serving 771 bytes of
        # bot challenge now answers 403 outright. Both mean "not to a program",
        # so both have to end in the sentence the user can act on — a bare
        # "answered 403" is true and useless.
        raise FetchError(
            f"That site would not hand the page over to Libyx (it answered "
            f"{response.status_code}). Open it in your browser, copy the "
            f"article, and paste it instead.")
    if response.status_code != 200:
        raise FetchError(f"That page answered {response.status_code}.")
    media = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
    if media and not media.endswith(("html", "xhtml+xml")):
        raise FetchError(f"That address is not a web page ({media}).")
    if len(response.content) > MAX_PAGE_BYTES:
        raise FetchError("That page is too large to read.")
    if len(response.content) < MIN_PAGE_BYTES:
        # The measured shape of a bot challenge. Named plainly, because the user
        # can act on it — they can open the page and paste it instead.
        raise FetchError(
            "That site would not hand the page over — it answered with a check "
            "for robots rather than the article. Open it in your browser, copy "
            "the article, and paste it instead.")

    page = response.text
    try:
        document = Document(page)
        # See the module docstring: without this the article arrives with every
        # picture stripped, which on the measured article was 5 of 5.
        body = document.summary(keep_all_images=True)
    except Exception as exc:  # noqa: BLE001
        raise FetchError(f"That page could not be read: {exc}") from exc

    try:
        fragment = lxml_html.fragment_fromstring(body, create_parent="div")
    except Exception as exc:  # noqa: BLE001
        raise FetchError("That page could not be read.") from exc
    pictures = _absolutise(fragment, str(response.url))
    words = len(" ".join(t for t in fragment.itertext() if t).split())
    if words < MIN_ARTICLE_WORDS:
        raise FetchError(
            "There was no article on that page — only a few words came back. "
            "Open it in your browser, copy the article, and paste it instead.")

    tree = lxml_html.fromstring(page)
    linked = _from_json_ld(tree)
    title = (_meta(tree, '//meta[@property="og:title"]',
                   '//meta[@name="twitter:title"]')
             or linked.get("headline", "")
             or (document.short_title() or "").strip())
    author = (_meta(tree, '//meta[@name="author"]',
                    '//meta[@property="article:author"]')
              or linked.get("author", ""))
    # An `article:author` is routinely a profile URL rather than a name, and a
    # URL on a book's title page helps nobody.
    if author.lower().startswith(("http://", "https://")):
        author = ""
    published = (_meta(tree, '//meta[@property="article:published_time"]',
                       '//meta[@property="og:article:published_time"]')
                 or linked.get("datePublished", ""))
    language = (_meta(tree, '//meta[@property="og:locale"]')
                or linked.get("inLanguage", "")
                or (tree.get("lang") or ""))
    language = re.split(r"[-_]", language.strip())[0].lower()[:8]
    site = _meta(tree, '//meta[@property="og:site_name"]')

    warnings: list[str] = []
    if not title:
        warnings.append("the page did not name the article")

    logger.info("fetch: %s — %d words, %d picture(s), title %r",
                parsed.netloc, words, pictures, title)
    return FetchedArticle(
        url=str(response.url), title=title.strip(), author=author.strip(),
        published=published.strip(), language=language, site=site.strip(),
        html=lxml_html.tostring(fragment, encoding="unicode"),
        words=words, pictures=pictures, warnings=warnings)


__all__ = ["FetchError", "FetchedArticle", "fetch_article"]
