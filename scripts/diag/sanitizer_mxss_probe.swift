// Does `sanitizeHtmlFragment` actually stop a chapter from running code?
//
// The sanitiser returns a STRING and every caller assigns it to `.innerHTML` —
// a second parse. Markup that parses one way inside the sanitiser and another
// way at the caller walks straight past a tree walk, because during the walk it
// is not an element with an attribute: it is text inside a raw-text element,
// which `querySelectorAll("*")` cannot see. Thirty-three characters of MathML
// in front of an ordinary `<img onerror>` were enough (session 359).
//
// This runs the REAL implementation — sliced out of `src/main.ts` at run time,
// not copied — inside a real WKWebView, the engine that ships on macOS. It
// reports which handlers FIRED.
//
// Checking the serialised markup for `on\w+=` is the wrong test: three of the
// payloads below leave that string in the DOM without ever executing, so a
// grep-based check reports failures that are not real and would be tuned away.
//
// Read-only. No network, no files written, nothing installed.
//
//   swift scripts/diag/sanitizer_mxss_probe.swift
//
// Measured 2026-09-07 (session 359):
//   before the fix   fired: ["mathml", "form_ns"]   -> SANITISER BYPASSED
//   after  the fix   fired: []                      -> SANITISER HELD
// The same two fired in Chromium, so this covers WebView2 as well as WKWebView.
// See docs/PUBLIC_REPO_PHASE1_INVESTIGATION.md §2.

import Cocoa
import WebKit

// ── the implementation under test, taken from the source it ships from ──────
// Sliced rather than copied so the probe cannot drift away from the function it
// claims to test. Every substitution below is asserted: if one stops applying,
// the code moved and this exits rather than testing a stale copy.

let repoRoot = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
let mainTS = repoRoot.appendingPathComponent("src/main.ts")

guard let source = try? String(contentsOf: mainTS, encoding: .utf8) else {
    print("cannot read \(mainTS.path)"); exit(1)
}
guard let start = source.range(of: "const SANITIZE_DROP ="),
      let endMarker = source.range(of: "\nfunction extractXhtmlBody", range: start.upperBound..<source.endIndex)
else {
    print("could not find the sanitiser in src/main.ts — did it move?"); exit(1)
}

var impl = String(source[start.lowerBound..<endMarker.lowerBound])

// TypeScript annotations, removed literally so a change to any of them is loud.
let strips: [(String, String)] = [
    ("function sanitizeHtmlOnce(html: string): string {", "function sanitizeHtmlOnce(html) {"),
    ("function sanitizeHtmlFragment(html: string): string {", "function sanitizeHtmlFragment(html) {"),
    ("let doc: Document;", "let doc;"),
    ("const stale: Comment[] = [];", "const stale = [];"),
    ("comments.currentNode as Comment", "comments.currentNode"),
]
for (from, to) in strips {
    guard impl.contains(from) else {
        print("substitution no longer applies: \(from)\nthe sanitiser changed shape — update this probe"); exit(1)
    }
    impl = impl.replacingOccurrences(of: from, with: to)
}

let js = """
(() => {
  window.__fired = [];
  window.mark = (w) => { window.__fired.push(w); };
  \(impl)

  const P = {
    // The case the original was written for.
    plain:        '<img src=x onerror="mark(\\'plain\\')">',
    // Foreign content: the <img> is TEXT inside <style> on the first parse and
    // an element on the second. These two FIRED before the fix.
    mathml:       '<math><mtext><table><mglyph><style><img src=x onerror=mark(\\'mathml\\')></style>',
    form_ns:      '<form><math><mtext></form><form><mglyph><style></math><img src=x onerror=mark(\\'form_ns\\')>',
    // Never fired, but leave `on...=` in the markup — the reason this probe
    // asserts on execution instead of on the serialised string.
    svg_style_ns: '<svg><style><a id="</style><img src=1 onerror=mark(\\'svg_style_ns\\')>"></style></svg>',
    noscript:     '<noscript><p title="</noscript><img src=x onerror=mark(\\'noscript\\')>"></noscript>',
    textarea:     '<textarea><img src=x onerror=mark(\\'textarea\\')></textarea>',
    // Neighbours of the two that worked, in case a fix closes one shape only.
    svg_mglyph:   '<svg><mtext><table><mglyph><style><img src=x onerror=mark(\\'svg_mglyph\\')></style>',
    math_ms:      '<math><ms><table><mglyph><style><img src=x onerror=mark(\\'math_ms\\')></style>',
    math_annot:   '<math><annotation-xml encoding="text/html"><table><mglyph><style><img src=x onerror=mark(\\'math_annot\\')></style>',
    select_style: '<select><table><mglyph><style><img src=x onerror=mark(\\'select_style\\')></style>',
    comment_out:  '<!--><img src=x onerror=mark(\\'comment_out\\')>-->',
    style_break:  '<style><!--</style><img src=x onerror=mark(\\'style_break\\')>-->',
    // Plain shapes that must keep working the way they always did.
    onload_svg:   '<svg onload="mark(\\'onload_svg\\')"></svg>',
    a_js:         '<a href="javascript:mark(\\'a_js\\')">x</a>',
  };

  const rows = [];
  const host = document.createElement("div");
  document.body.appendChild(host);
  for (const [name, payload] of Object.entries(P)) {
    host.innerHTML = "";
    host.innerHTML = sanitizeHtmlFragment(payload);   // the caller's second parse
    rows.push(name.padEnd(13)
      + " live_handler_element=" + !!host.querySelector("*[onerror],*[onload]")
      + " markup_has_handler=" + /\\son[a-z]+\\s*=/i.test(host.innerHTML));
  }

  // The fragment a real book is made of must survive intact — a sanitiser that
  // empties the page is not a fix.
  const keep = '<p class="c1">Text <em>emphasis</em> and <a href="ch2.xhtml">a link</a>.</p>'
             + '<img src="fig.jpg" alt="figure"/><svg viewBox="0 0 2 2"><image href="c.jpg"/></svg>';
  const kept = sanitizeHtmlFragment(keep);
  const probe = document.createElement("div"); probe.innerHTML = kept;
  rows.push("KEEP p=" + probe.querySelectorAll("p").length
    + " em=" + probe.querySelectorAll("em").length
    + " a=" + probe.querySelectorAll("a[href]").length
    + " img=" + probe.querySelectorAll("img[src]").length
    + " svg=" + probe.querySelectorAll("svg").length);

  window.__rows = rows;
  return "ok";
})();
"""

final class Probe: NSObject, WKNavigationDelegate {
    func webView(_ view: WKWebView, didFinish navigation: WKNavigation!) {
        view.evaluateJavaScript(js) { _, error in
            if let error { print("staging failed: \(error)"); exit(1) }
            // The handlers fire on image-load failure, which is asynchronous:
            // reading __fired in the same turn always reports an empty list.
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                view.evaluateJavaScript(
                    "JSON.stringify({rows: window.__rows, fired: window.__fired}, null, 1)"
                ) { result, error in
                    if let error { print("read-back failed: \(error)"); exit(1) }
                    let text = result as? String ?? "{}"
                    print(text)
                    let fired = ((try? JSONSerialization.jsonObject(
                        with: Data(text.utf8))) as? [String: Any])?["fired"] as? [String] ?? ["?"]
                    print(fired.isEmpty ? "\nSANITISER HELD" : "\nSANITISER BYPASSED")
                    exit(fired.isEmpty ? 0 : 1)
                }
            }
        }
    }
}

let app = NSApplication.shared
let view = WKWebView(frame: .init(x: 0, y: 0, width: 320, height: 240),
                     configuration: WKWebViewConfiguration())
let probe = Probe()
view.navigationDelegate = probe
view.loadHTMLString("<html><body></body></html>", baseURL: URL(string: "http://localhost/"))
DispatchQueue.main.asyncAfter(deadline: .now() + 20) { print("timed out"); exit(2) }
app.run()
