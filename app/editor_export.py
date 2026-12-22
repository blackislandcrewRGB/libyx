"""Two-column bilingual export for human review.

Renders a book's source and translated (or polished) text as a single
self-contained HTML file — original in the left column, target in the right,
paired row by row — so a human editor can work through the translation outside
the app, in a browser, in print, or pasted into a word processor.

Three properties this module exists to guarantee:

  1. **Self-contained.** One file, no external CSS, no fonts, no images fetched
     from anywhere. An export that needs a sibling file breaks the first time it
     is mailed to someone.

  2. **Nothing disappears quietly.** A chapter whose two sides cannot be paired
     block-for-block is still rendered — as two stacked single-column sections
     under a banner saying why — and is named in the file's own header. Measured
     over the reference library this is 4 chapters in 2515 (99.8% pair), so the
     unpairable case is an exception; an exception that vanished silently would
     read as a shorter book (the defect D-232 was about).

  3. **Stable row ids.** Every row carries `id="{sid}-{index}"`, the block's
     position in the pipeline's OWN partition (`_find_paragraphs`). Nothing
     consumes these yet — they cost nothing now and are the precondition for
     ever reading an edited file back in without changing the file format.

Deliberately ONE partition end to end (D-404): block ids are not portable
between the three partitions the app uses, so this module picks the pipeline's
own and never hands an index to anything that uses a different one.

Offline and free by construction: no network, no LLM, no API key. The compare
viewer this hangs off is spawned without keys (lib.rs) and the export inherits
that guarantee.
"""

from __future__ import annotations

import html
import logging
from dataclasses import dataclass, field
from datetime import datetime

from app.translator import _find_paragraphs, _parse_xhtml

logger = logging.getLogger(__name__)

# Inline elements reproduced as themselves. Everything else contributes its text
# but not its markup — the export is for reading and editing prose, not for
# round-tripping a publisher's stylesheet.
_INLINE_KEEP = frozenset({
    "em", "i", "strong", "b", "sup", "sub", "small", "u", "s", "strike",
    "code", "cite", "q", "abbr", "span", "mark",
})
# Subtrees dropped whole. Their text is not prose and must not be rendered as
# prose — a <script> body shown as a paragraph is both ugly and a hint that the
# sanitiser leaks.
_DROP_SUBTREE = frozenset({"script", "style", "head", "title", "noscript"})
# Elements with no text of their own that still have to be represented.
_ATOMIC = frozenset({"img", "image", "svg", "video", "audio"})


def _safe_format(template: str, fallback: str, **values: object) -> str:
    """`template.format(**values)`, falling back to the English original when the
    template's placeholders don't survive.

    Load-bearing, not defensive: these strings are localised into 42 languages by
    a machine sweep, and a run that renames `{chapter}` or drops a brace would
    otherwise raise KeyError/IndexError/ValueError in the middle of writing the
    user's file. A slightly-English notice beats a failed export.
    """
    for candidate in (template, fallback):
        try:
            return candidate.format(**values)
        except (KeyError, IndexError, ValueError):
            logger.warning("editor_export: unusable string template %r", candidate)
    return fallback


def _local(tag: object) -> str:
    """lxml gives `{ns}tag` for namespaced elements and a callable for comments."""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1].lower()


def _inline_html(elem) -> str:
    """A block's inner content as safe, self-contained HTML.

    Inline emphasis survives; every attribute is dropped, which is what makes
    this safe — no `href`, no `src`, no `on*` handler can reach the output file.

    Anchors keep their TEXT and lose their target: 17.6% of blocks in the
    reference library contain one, and every one of those targets is a file that
    does not exist beside a standalone export. A live link to nowhere is worse
    than visible text, so the anchor becomes a marked span instead.

    Images become a visible placeholder rather than nothing. 0.8% of blocks
    carry one, and an editor who cannot see that a figure sat here will write a
    caption that contradicts it.
    """
    out: list[str] = []
    if elem.text:
        out.append(html.escape(elem.text))
    for child in elem:
        name = _local(child.tag)
        if name in _DROP_SUBTREE:
            # Tail still belongs to the parent's flow even when the child goes.
            if child.tail:
                out.append(html.escape(child.tail))
            continue
        if name == "br":
            out.append("<br/>")
        elif name in _ATOMIC:
            out.append('<span class="x-img">[image]</span>')
        elif name == "a":
            out.append(f'<span class="x-a">{_inline_html(child)}</span>')
        elif name in _INLINE_KEEP:
            out.append(f"<{name}>{_inline_html(child)}</{name}>")
        else:
            # An unexpected element (a nested block, a custom tag): keep its
            # prose, drop its shell.
            out.append(_inline_html(child))
        if child.tail:
            out.append(html.escape(child.tail))
    return "".join(out)


def _body_blocks(root) -> list:
    """The pipeline's own partition, body only.

    Mirrors `bilingual.py::_body_blocks` exactly — `_find_paragraphs` matches
    `<title>` inside `<head>` on purpose (the chapter title is translated too),
    which is not a body row and must not become one.
    """
    return [b for b in _find_paragraphs(root)
            if not b.xpath("ancestor::*[local-name()='head']")]


def _block_text(elem) -> str:
    return "".join(elem.itertext()).strip()


def _has_content(elem) -> bool:
    """Is this block worth a row? Text, or an image that stands in for text."""
    if _block_text(elem):
        return True
    return any(_local(d.tag) in _ATOMIC for d in elem.iterdescendants())


@dataclass
class ExportChapter:
    """One chapter's two sides. Either may be absent — a chapter that was never
    translated is a fact about the book, not a reason to omit it."""
    chapter_id: str
    label: str
    left_html: str | None
    right_html: str | None


@dataclass
class ExportStats:
    chapters_paired: int = 0
    chapters_unpaired: int = 0
    chapters_one_sided: int = 0
    rows: int = 0
    identical_rows: int = 0
    notices: list[str] = field(default_factory=list)


_CSS = """\
:root{
  --bg:#ffffff; --fg:#1c1c1e; --muted:#6b6b70; --line:#e5e5e7;
  --head:#f6f6f7; --echo:#fff8e1; --echo-line:#e8d9a0; --warn:#fdf0ed;
  --warn-line:#e6bbb0;
}
:root:not([data-theme="light"]){}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --bg:#16181a; --fg:#e7e8ea; --muted:#9a9ba1; --line:#2b2f33;
    --head:#1d2023; --echo:#2b2617; --echo-line:#4d4325; --warn:#2d1f1c;
    --warn-line:#5a3a33;
  }
}
:root[data-theme="dark"]{
  --bg:#16181a; --fg:#e7e8ea; --muted:#9a9ba1; --line:#2b2f33;
  --head:#1d2023; --echo:#2b2617; --echo-line:#4d4325; --warn:#2d1f1c;
  --warn-line:#5a3a33;
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{
  margin:0; background:var(--bg); color:var(--fg);
  font:16px/1.62 Georgia,"Iowan Old Style","Times New Roman",serif;
}
.top{
  position:sticky; top:0; z-index:6; background:var(--head);
  border-bottom:1px solid var(--line); padding:16px 22px;
}
.top h1{margin:0; font-size:19px; line-height:1.3}
.top .by{color:var(--muted); font-size:13px; margin-top:3px}
.top .dir{
  margin-top:8px; font-size:12px; letter-spacing:.05em; text-transform:uppercase;
  color:var(--muted);
}
.notice{
  margin:18px 22px 0; padding:12px 14px; border:1px solid var(--warn-line);
  background:var(--warn); border-radius:8px; font-size:13.5px; line-height:1.55;
}
.notice b{font-weight:600}
.notice ul{margin:6px 0 0; padding-left:20px}
main{padding:0 22px 90px}
h2.ch{
  margin:38px 0 10px; padding-top:14px; border-top:1px solid var(--line);
  font-size:14px; letter-spacing:.07em; text-transform:uppercase;
  color:var(--muted); font-family:system-ui,-apple-system,sans-serif;
}
table{width:100%; border-collapse:collapse; table-layout:fixed}
thead th{
  position:sticky; top:74px; z-index:4; background:var(--head); text-align:left;
  font:600 11.5px/1.4 system-ui,-apple-system,sans-serif; letter-spacing:.07em;
  text-transform:uppercase; color:var(--muted); padding:7px 12px;
  border-bottom:1px solid var(--line);
}
td{
  width:50%; vertical-align:top; padding:10px 12px;
  border-bottom:1px solid var(--line);
}
td.l{color:var(--muted)}
tr.echo{background:var(--echo)}
tr.echo td.r{border-left:3px solid var(--echo-line)}
tr.echo td.r::after{
  content:"same as the original"; display:block; margin-top:5px;
  font:600 10.5px/1.3 system-ui,-apple-system,sans-serif; letter-spacing:.07em;
  text-transform:uppercase; color:var(--muted);
}
.stack{border:1px solid var(--warn-line); border-radius:8px; overflow:hidden}
.stack .band{
  background:var(--warn); padding:9px 12px; font-size:13px; line-height:1.5;
  border-bottom:1px solid var(--warn-line);
}
.stack .half{padding:10px 14px}
.stack .half + .half{border-top:1px solid var(--line)}
.stack h3{
  margin:0 0 6px; font:600 11.5px/1.4 system-ui,-apple-system,sans-serif;
  letter-spacing:.07em; text-transform:uppercase; color:var(--muted);
}
.stack p{margin:0 0 .7em}
.x-img{color:var(--muted); font-style:italic}
.x-a{border-bottom:1px dotted var(--muted)}
.foot{
  margin:40px 22px 0; padding-top:14px; border-top:1px solid var(--line);
  color:var(--muted); font-size:12px;
  font-family:system-ui,-apple-system,sans-serif;
}
@media (max-width:720px){
  table,thead,tbody,tr,td{display:block; width:auto}
  thead{display:none}
  td{border-bottom:none; padding:8px 0}
  td.l{padding-bottom:2px}
  tr{
    display:block; border-bottom:1px solid var(--line); padding:8px 0;
  }
  tr.echo td.r{border-left:none}
}
@media print{
  .top,thead th{position:static}
  body{background:#fff; color:#000; font-size:11pt}
  tr{break-inside:avoid}
  h2.ch{break-after:avoid}
  .notice{break-inside:avoid}
}
"""


def _render_paired(sid: str, left: list, right: list, stats: ExportStats) -> list[str]:
    """A chapter whose two sides pair block-for-block: one table, one row each."""
    out = ["<tbody>"]
    for i, (l_el, r_el) in enumerate(zip(left, right)):
        if not _has_content(l_el) and not _has_content(r_el):
            continue  # a spacer on both sides carries nothing to review
        l_txt, r_txt = _block_text(l_el), _block_text(r_el)
        # "Identical" only means something for a block that has letters — an
        # ornament that matches itself is not an untranslated paragraph. Same
        # test compareRowHasLetters makes in the viewer.
        same = bool(l_txt) and any(c.isalpha() for c in l_txt) and l_txt == r_txt
        if same:
            stats.identical_rows += 1
        stats.rows += 1
        cls = ' class="echo"' if same else ""
        out.append(
            f'<tr{cls} id="{html.escape(sid, quote=True)}-{i}">'
            f'<td class="l">{_inline_html(l_el)}</td>'
            f'<td class="r">{_inline_html(r_el)}</td></tr>'
        )
    out.append("</tbody>")
    return out


def _render_stacked(
    left: list | None, right: list | None,
    left_label: str, right_label: str, band: str,
) -> list[str]:
    """A chapter that could not be paired: both sides in full, one above the
    other, under a banner that says so. Nothing is dropped — the reader is told
    the columns do not line up here and can still read both."""
    out = [f'<div class="stack"><div class="band">{html.escape(band)}</div>']
    for label, blocks in ((left_label, left), (right_label, right)):
        if blocks is None:
            continue
        out.append(f'<div class="half"><h3>{html.escape(label)}</h3>')
        for el in blocks:
            if _has_content(el):
                out.append(f"<p>{_inline_html(el)}</p>")
        out.append("</div>")
    out.append("</div>")
    return out


def render_bilingual_html(
    *,
    title: str,
    author: str,
    left_label: str,
    right_label: str,
    chapters: list[ExportChapter],
    generated_at: datetime | None = None,
    strings: dict[str, str] | None = None,
) -> tuple[str, ExportStats]:
    """Render the whole book as one self-contained two-column HTML document.

    `left_label` / `right_label` are the column headings the caller has already
    localised and language-stamped ("Original · English"). `strings` overrides
    the handful of English phrases in the chrome; absent keys fall back to
    English so a missing translation degrades to a readable file, never a
    KeyError. Returns the document and what went into it.
    """
    s = dict(_DEFAULT_STRINGS)
    if strings:
        s.update({k: v for k, v in strings.items() if v})
    stats = ExportStats()
    body: list[str] = []

    for ch in chapters:
        sid = ch.chapter_id
        heading = f'<h2 class="ch">{html.escape(ch.label)}</h2>'

        left_root = _parse_xhtml(ch.left_html.encode("utf-8")) if ch.left_html else None
        right_root = _parse_xhtml(ch.right_html.encode("utf-8")) if ch.right_html else None
        left = _body_blocks(left_root) if left_root is not None else None
        right = _body_blocks(right_root) if right_root is not None else None

        if left is None or right is None:
            # One side does not exist (never translated, or never polished) — or
            # failed to parse. Show whatever there is and say which is missing.
            stats.chapters_one_sided += 1
            stats.notices.append(_safe_format(
                s["notice.oneSided"], _DEFAULT_STRINGS["notice.oneSided"],
                chapter=ch.label))
            if left is None and right is None:
                continue
            body.append(heading)
            body.extend(_render_stacked(
                left, right, left_label, right_label, s["band.oneSided"]))
            continue

        if len(left) != len(right):
            stats.chapters_unpaired += 1
            stats.notices.append(_safe_format(
                s["notice.unpaired"], _DEFAULT_STRINGS["notice.unpaired"],
                chapter=ch.label, left=len(left), right=len(right)))
            body.append(heading)
            body.extend(_render_stacked(
                left, right, left_label, right_label, s["band.unpaired"]))
            continue

        stats.chapters_paired += 1
        body.append(heading)
        body.append(
            "<table><thead><tr>"
            f"<th>{html.escape(left_label)}</th>"
            f"<th>{html.escape(right_label)}</th>"
            "</tr></thead>"
        )
        body.extend(_render_paired(sid, left, right, stats))
        body.append("</table>")

    stamp = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M")
    notice_html = ""
    if stats.notices:
        items = "".join(f"<li>{html.escape(n)}</li>" for n in stats.notices)
        notice_html = (
            f'<div class="notice"><b>{html.escape(s["notice.heading"])}</b>'
            f"<ul>{items}</ul></div>"
        )

    summary = _safe_format(
        s["foot.summary"], _DEFAULT_STRINGS["foot.summary"],
        rows=stats.rows, identical=stats.identical_rows,
        chapters=stats.chapters_paired + stats.chapters_unpaired
        + stats.chapters_one_sided,
    )
    made = _safe_format(s["foot.made"], _DEFAULT_STRINGS["foot.made"], stamp=stamp)

    doc = (
        "<!DOCTYPE html>\n"
        '<html lang="">\n<head>\n<meta charset="utf-8"/>\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1"/>\n'
        f"<title>{html.escape(title or s['fallback.untitled'])}</title>\n"
        f"<style>\n{_CSS}</style>\n</head>\n<body>\n"
        '<div class="top">\n'
        f"<h1>{html.escape(title or s['fallback.untitled'])}</h1>\n"
        + (f'<div class="by">{html.escape(author)}</div>\n' if author else "")
        + f'<div class="dir">{html.escape(left_label)} &nbsp;→&nbsp; '
          f"{html.escape(right_label)}</div>\n"
        "</div>\n"
        + notice_html
        + "<main>\n" + "\n".join(body) + "\n</main>\n"
        f'<div class="foot">{html.escape(summary)}<br/>'
        f"{html.escape(made)}</div>\n"
        "</body>\n</html>\n"
    )
    return doc, stats


# English chrome. The caller passes localised replacements; these are the
# fallback so a missing key degrades to a readable file rather than an error.
_DEFAULT_STRINGS: dict[str, str] = {
    "notice.heading": "Some chapters could not be shown side by side:",
    "notice.unpaired": (
        "{chapter} — the two versions have a different number of paragraphs "
        "({left} vs {right}), so they are shown one above the other instead."
    ),
    "notice.oneSided": "{chapter} — only one of the two versions exists.",
    "band.unpaired": (
        "The paragraphs in these two versions do not line up, so they are not "
        "paired here. Both are shown in full."
    ),
    "band.oneSided": "Only one of the two versions exists for this chapter.",
    "foot.summary": (
        "{chapters} chapters · {rows} paragraphs · "
        "{identical} identical to the original"
    ),
    "foot.made": "Exported from Libyx on {stamp}",
    "fallback.untitled": "Untitled",
}
