"""The privacy policy exists twice, and only one copy is the one people read.

`PRIVACY.md` ships in the repo; `website/privacy.html` is what libyx.app serves.
Nothing has ever synchronised them, and by 2026-08-21 they had drifted in BOTH
directions: DeepSeek and the custom endpoint were disclosed only on the site,
the pasted-article picture fetch only in the markdown — and the published page
still promised that the update check "will be the only outbound network call",
which two shipped features had already made untrue.

A privacy policy that is wrong about what leaves the machine is the one kind of
documentation bug that is not cosmetic, so the two copies are compared here as
text rather than trusted to a habit. Same shape as the balance-endpoint mirror.
"""

import difflib
import html
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_MD = (_ROOT / "PRIVACY.md").read_text(encoding="utf-8")
_HTML = (_ROOT / "website" / "privacy.html").read_text(encoding="utf-8")


def _norm(text: str) -> str:
    """One paragraph, stripped of everything that is presentation only."""
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("“", '"').replace("”", '"').replace("’", "'")
    text = text.replace("*", "").replace("`", "")
    return text.replace("mailto:", "").strip()


def _markdown_blocks() -> list[str]:
    """Headings, paragraphs, list items and table rows, in document order."""
    out: list[str] = []
    for block in _MD.split("\n\n"):
        block = block.strip()
        if not block or block == "---":
            continue
        block = re.sub(r"^#+\s*", "", block)
        if block.lstrip().startswith(("|", "-")):
            for line in block.splitlines():
                line = line.strip().strip("|").strip()
                if line and set(line) <= set("-| "):
                    continue          # a table's separator row
                if line:
                    out.append(_norm(re.sub(r"\s*\|\s*", " | ", line).lstrip("- ")))
            continue
        out.append(_norm(block))
    return [b for b in out if b]


def _html_blocks() -> list[str]:
    """The same, read out of the served page. Links collapse to their href."""
    body = _HTML.split("<article>", 1)[1].split("</article>", 1)[0]
    out: list[str] = []
    for match in re.finditer(r"<(h1|h2|p|li|tr)\b[^>]*>(.*?)</\1>", body, re.S):
        inner = re.sub(r"<t[dh]\b[^>]*>", " | ", match.group(2))
        inner = re.sub(r'<a\b[^>]*href="([^"]*)"[^>]*>.*?</a>', r"\1", inner, flags=re.S)
        inner = re.sub(r"<[^>]+>", "", inner)
        inner = html.unescape(inner).strip().strip("|").strip()
        if inner:
            out.append(_norm(inner))
    return out


def _both() -> tuple[list[str], list[str]]:
    """Both documents from their effective date onward — the h1 differs by design
    ("Privacy Policy — Libyx" in the file, "Privacy Policy" under the site's own
    wordmark), and that is the only difference allowed to exist."""
    md, web = _markdown_blocks(), _html_blocks()
    start = lambda blocks: next(                              # noqa: E731
        i for i, b in enumerate(blocks) if b.startswith("Effective date:"))
    return md[start(md):], web[start(web):]


def test_both_copies_were_actually_parsed() -> None:
    md, web = _both()
    assert len(md) > 40, "the markdown extraction found almost nothing"
    assert len(web) > 40, "the HTML extraction found almost nothing"
    assert any("api_keys.json" in b for b in md)
    assert any("api_keys.json" in b for b in web)


def test_the_published_page_says_what_the_repo_copy_says() -> None:
    md, web = _both()
    assert md == web, "the two privacy policies have drifted:\n" + "\n".join(
        difflib.unified_diff(md, web, "PRIVACY.md", "website/privacy.html",
                             lineterm="", n=0))


def test_every_outbound_call_collect_makes_is_still_disclosed() -> None:
    """Deleting a disclosure from both copies at once would keep parity green."""
    for document, name in ((_MD, "PRIVACY.md"), (_HTML, "website/privacy.html")):
        text = document.lower()
        assert "pictures in pasted articles" in text, f"{name}: picture fetch (D-481)"
        assert "fetching an article from its address" in text, f"{name}: page fetch (D-482)"
        assert "updates/latest.json" in text, f"{name}: the update check"
