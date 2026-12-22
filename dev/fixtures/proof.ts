// Proof & Fix, for a book that has never been run: what `get_polish_comparison`
// answers for a `draft` book, and what the structure pass answers after it.
//
// Invented text in the shapes the pass exists for — a sentence a page break cut
// in two, a verse line set as a heading, back matter a reader may not want to
// pay for. No real book's prose (CLAUDE.md, D-610).

const doc = (body: string): string =>
  `<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title></head><body>${body}</body></html>`;

const para = (n: number, seed: string): string =>
  Array.from({ length: n }, (_, i) =>
    `<p>${seed} ${i + 1} goes on for a while, as paragraphs in a long book do, and then it stops.</p>`,
  ).join("");

function chapter(id: string, name: string, html: string) {
  const blocks = (html.match(/<(?:p|h[1-6])[\s>]/gi) || []).length;
  return {
    chapter_id: id, safe_id: `${id}-a1b2`, name, href: `${id}.xhtml`,
    source_html: html, source_blocks: blocks,
    translated_html: null, polished_html: null,
  };
}

const opening = doc(
  "<h2>One</h2><p>The rain had not stopped for a week, and the road out of the valley was</p>"
  + "<p>under water by the Thursday.</p><h2>and the river rose</h2>" + para(40, "Paragraph"));

/** Paragraph types the reader has set in this session, by the paragraph's text —
 *  the harness's stand-in for `source_edit.set_kind`. */
export const kindOverrides = new Map<string, string>();

const KIND_CLASS: Record<string, string> = {
  verse: "libyx-verse", listitem: "libyx-listitem", caption: "libyx-caption",
};

function applyKinds(html: string): string {
  return html.replace(/<(p|blockquote)([^>]*)>([^<]*)<\/\1>/g, (whole, _tag, _attrs, text) => {
    const kind = kindOverrides.get(text.trim());
    if (!kind) return whole;
    if (kind === "quote") return `<blockquote>${text}</blockquote>`;
    const cls = KIND_CLASS[kind];
    return cls ? `<p class="${cls}">${text}</p>` : `<p>${text}</p>`;
  });
}

export function proofBook(tidied = false) {
  const first = tidied
    ? doc("<h2>One</h2><p>The rain had not stopped for a week, and the road out of the valley was under water by the Thursday.</p>"
          + '<p class="libyx-verse">and the river rose</p>'
          + '<p class="libyx-verse">and the fields went under</p>'
          + "<p>She wrote about it afterwards, and put it plainly:</p>"
          + "<blockquote>We had lived beside that water for thirty years and never once thought of it as something that could come indoors.</blockquote>"
          + '<p class="libyx-listitem">1. the bridge, gone by Friday;</p>'
          + '<p class="libyx-listitem">2. the lower road, gone by Saturday, and not reopened until the spring of the following year;</p>'
          + '<p class="libyx-caption">Figure 3. The valley road in the second week.</p>'
          + para(40, "Paragraph"))
    : opening;
  return {
    ok: true,
    chapters: [
      chapter("ch001", "One", applyKinds(first)),
      chapter("ch002", "The Long Summer", doc("<h2>The Long Summer</h2>" + para(120, "Summer"))),
      chapter("ch003", "A chapter whose title runs on well past the width of the list it sits in", doc(para(80, "Title"))),
      chapter("ch004", "Notes", doc("<h2>Notes</h2>" + para(300, "Note"))),
      chapter("ch005", "Bibliography", doc("<h2>Bibliography</h2>" + para(150, "Entry"))),
      chapter("ch006", "Index", doc("<h2>Index</h2>" + para(220, "Term"))),
    ],
    dismissed: [],
  };
}

export const tidyReceipt = {
  documents: 3, changed: 1, blocks: 245, judged: 245, failed_windows: 0,
  joined: 1, verse: 1, listitem: 0, caption: 0, demoted: 1, promoted: 0,
  too_long_to_promote: 0, refused: 0,
};
