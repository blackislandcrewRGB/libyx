//! Send to e-reader: an ephemeral LAN handoff server.
//!
//! An e-reader takes a book in three ways — USB, its own web browser, or its
//! maker's cloud (docs/SEND_TO_KOBO_INVESTIGATION.md §3). This module is the
//! browser way: while a send is active, Libyx listens on the machine's LAN
//! address, and the reader's browser (Kobo's "beta" browser, Tolino's,
//! PocketBook's, Boox's) is pointed at `http://<ip>:<port>`, shown a page with
//! the cover and one large download link, and pulls the file itself. Nothing is
//! installed on the device and nothing leaves the local network.
//!
//! It is deliberately NOT a web framework and NOT a general server (CLAUDE.md,
//! "Don'ts": the Rust-host LAN endpoint is the one sanctioned exception to the
//! no-web-surface rule, and it stays inside three conditions — Rust not Python,
//! device handoff not the app's UI, ephemeral not resident). Concretely:
//!
//! * `GET` and `HEAD` only; two page routes (`/` and `/cover`) and exactly one
//!   file route, the book that was chosen. Anything else is `404`/`405` and
//!   never touches the disk.
//! * bound to the LAN address specifically, not `0.0.0.0` — the listener is on
//!   the network the reader is on and no other;
//! * closed by the user (Cancel, another book, leaving the pane), by the app
//!   quitting, or by a ten-minute clock, whichever comes first. A download does
//!   not close it — some readers fetch twice (a `HEAD`, or a retry after their
//!   own timeout) and a second copy is harmless where a broken first one is not.
//!
//! Hand-written HTTP/1.1 over `tokio::net::TcpListener` rather than hyper as a
//! server: hyper is in the tree, but only as reqwest's client half, and a
//! server pulls in `hyper-util`'s server features and `http-body` for two
//! routes that need none of it. The request parser here reads one head, splits
//! one line and percent-decodes one path.

use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

/// The port tried first. A short, stable address is the whole UX when it has to
/// be typed on an e-reader's keyboard; a random port only when this one is taken.
pub const PREFERRED_PORT: u16 = 8123;

/// How long a send stays open with nobody fetching. Long enough to find the
/// reader, wake it, open its browser and type an address; short enough that a
/// forgotten send does not leave a listener up for the evening.
pub const IDLE_LIMIT: Duration = Duration::from_secs(10 * 60);

/// Cap on a request head. A reader's `GET` is a few hundred bytes; anything
/// larger is not a reader.
const MAX_HEAD: usize = 8 * 1024;

/// Per-connection budget for the head to arrive and the response to be written.
const CONN_TIMEOUT: Duration = Duration::from_secs(30);

/// Text on the served page, supplied already localized by the frontend — the
/// 56-language catalog lives there, and the reader's page should speak the same
/// language as the window that told the user to open it.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct PageStrings {
    /// "Send to e-reader" — the page's heading.
    pub heading: String,
    /// "Download" — the one link's label.
    pub download: String,
    /// "When it has downloaded, close the browser — the book is in your library."
    pub hint: String,
}

/// What the frontend shows: the address to type, and what the reader will get.
#[derive(Clone, Debug, Serialize)]
pub struct SendInfo {
    pub url: String,
    pub port: u16,
    pub filename: String,
    pub size_bytes: u64,
}

/// The live send's state, polled by the pane once a second.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SendStatus {
    pub active: bool,
    /// The book's bytes were written in full to a client at least once.
    pub fetched: bool,
    /// How many times, for the pane's "sent" line — a reader that retried shows 2.
    pub fetch_count: u32,
    pub url: Option<String>,
    pub filename: Option<String>,
}

/// Everything a served book is: the file, its name on the wire, the page.
#[derive(Clone, Debug)]
pub struct Served {
    pub path: PathBuf,
    /// The name the reader saves under; also the file route's path segment.
    pub filename: String,
    pub size_bytes: u64,
    pub title: String,
    pub author: String,
    pub cover_path: Option<PathBuf>,
    pub page: PageStrings,
}

struct Live {
    info: SendInfo,
    fetched: Arc<AtomicBool>,
    fetch_count: Arc<AtomicU32>,
    /// `Option` so a restart can take the handle out and AWAIT it — a value
    /// with a `Drop` impl cannot be moved out of. `Drop` stays for every other
    /// way a send ends (Stop, quitting, the state being replaced), where
    /// nothing is waiting on the port and aborting is enough.
    task: Option<tauri::async_runtime::JoinHandle<()>>,
}

impl Live {
    fn task(&self) -> Option<&tauri::async_runtime::JoinHandle<()>> {
        self.task.as_ref()
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        if let Some(t) = &self.task {
            t.abort();
        }
    }
}

/// Tauri-managed state: at most one send at a time. Starting another replaces
/// (and stops) the first — two open listeners for two books is a UI the pane
/// cannot show, and a reader user types one address.
#[derive(Default)]
pub struct EreaderSendState {
    live: Mutex<Option<Live>>,
}

// ── LAN address ──────────────────────────────────────────────────────────────

/// The address a device on the same network reaches this machine at.
///
/// The classic trick, no crate and no packet: connect a UDP socket to an
/// arbitrary routable address and read back which local interface the kernel
/// chose. UDP `connect` sends nothing. `None` on a machine with no route —
/// the pane then says so rather than showing `127.0.0.1`, which the reader
/// would type and reach itself with.
pub fn lan_ip() -> Option<Ipv4Addr> {
    let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect((Ipv4Addr::new(10, 255, 255, 255), 1)).ok()?;
    match sock.local_addr().ok()?.ip() {
        IpAddr::V4(ip) if !ip.is_loopback() && !ip.is_unspecified() => Some(ip),
        _ => None,
    }
}

// ── request parsing ──────────────────────────────────────────────────────────

/// Which of the server's few answers a request head earns.
#[derive(Debug, PartialEq, Eq)]
pub enum Route {
    /// `GET /` — the page with the cover and the download link.
    Page,
    /// `GET /cover` — the jacket, when the book has one.
    Cover,
    /// `GET /<filename>` — the book's bytes.
    Book,
    /// `HEAD` of any route that exists — headers, no body, not a fetch.
    Head(Box<Route>),
    NotFound,
    MethodNotAllowed,
    BadRequest,
}

/// Decide the route from the request line alone. Headers are read (to find the
/// end of the head) and otherwise ignored — nothing here varies on them.
pub fn route(head: &str, filename: &str) -> Route {
    let line = match head.lines().next() {
        Some(l) => l,
        None => return Route::BadRequest,
    };
    let mut parts = line.split(' ');
    let (method, target) = match (parts.next(), parts.next(), parts.next()) {
        (Some(m), Some(t), Some(v)) if v.starts_with("HTTP/1.") => (m, t),
        _ => return Route::BadRequest,
    };
    // A query string never changes the answer; a reader may append a cache-buster.
    let path = target.split('?').next().unwrap_or("");
    let decoded = match percent_decode(path) {
        Some(p) => p,
        None => return Route::BadRequest,
    };
    let resolved = match decoded.as_str() {
        "/" | "/index.html" => Route::Page,
        "/cover" => Route::Cover,
        p if p.len() > 1 && &p[1..] == filename => Route::Book,
        _ => Route::NotFound,
    };
    match method {
        "GET" => resolved,
        "HEAD" => match resolved {
            Route::NotFound => Route::NotFound,
            r => Route::Head(Box::new(r)),
        },
        _ => Route::MethodNotAllowed,
    }
}

/// Percent-encode a path segment: RFC 3986 unreserved bytes pass, everything
/// else — spaces, parentheses, Swedish vowels — becomes `%XX` of its UTF-8.
pub fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Decode `%XX` sequences; `None` on a malformed escape or invalid UTF-8.
/// `+` is left alone — this is a path, not a form.
pub fn percent_decode(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = bytes.get(i + 1..i + 3)?;
            let hex = std::str::from_utf8(hex).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

// ── responses ────────────────────────────────────────────────────────────────

/// A response ready to write: status line + headers, and the body (empty for
/// `HEAD` and for errors, which carry a one-line text body only when useful).
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    fn new(status: u16, content_type: &str, body: Vec<u8>) -> Self {
        Response {
            status,
            headers: vec![
                ("Content-Type".into(), content_type.into()),
                ("Content-Length".into(), body.len().to_string()),
                ("Connection".into(), "close".into()),
                ("Cache-Control".into(), "no-store".into()),
            ],
            body,
        }
    }

    fn text(status: u16, msg: &str) -> Self {
        Response::new(status, "text/plain; charset=utf-8", msg.as_bytes().to_vec())
    }

    /// Serialize the head. Reason phrases are the standard ones for the few
    /// statuses this server emits.
    pub fn head_bytes(&self) -> Vec<u8> {
        let reason = match self.status {
            200 => "OK",
            400 => "Bad Request",
            404 => "Not Found",
            405 => "Method Not Allowed",
            500 => "Internal Server Error",
            _ => "",
        };
        let mut s = format!("HTTP/1.1 {} {}\r\n", self.status, reason);
        for (k, v) in &self.headers {
            s.push_str(k);
            s.push_str(": ");
            s.push_str(v);
            s.push_str("\r\n");
        }
        s.push_str("\r\n");
        s.into_bytes()
    }
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

fn fmt_size(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{} kB", (bytes + 1023) / 1024)
    }
}

/// The one page. Static HTML built by string concatenation — no templating
/// engine, no script, no external resource: an e-reader's browser is old,
/// slow, and shows one thing at a time, so the page is a heading, a jacket, a
/// title and one link large enough to hit with a thumb on e-ink.
pub fn page_html(served: &Served) -> String {
    let title = html_escape(&served.title);
    let author = html_escape(&served.author);
    let heading = html_escape(&served.page.heading);
    let download = html_escape(&served.page.download);
    let hint = html_escape(&served.page.hint);
    let href = percent_encode(&served.filename);
    let size = fmt_size(served.size_bytes);
    let cover = if served.cover_path.is_some() {
        r#"<img class="cover" src="/cover" alt="">"#.to_string()
    } else {
        String::new()
    };
    let by = if author.is_empty() {
        String::new()
    } else {
        format!(r#"<p class="author">{author}</p>"#)
    };
    format!(
        r#"<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{heading}</title>
<style>
body{{margin:0;padding:24px;font-family:Georgia,serif;color:#000;background:#fff;text-align:center}}
h1{{font-size:20px;font-weight:normal;margin:0 0 20px;color:#444}}
.cover{{display:block;margin:0 auto 18px;max-width:60%;max-height:40vh;box-shadow:0 2px 8px rgba(0,0,0,.3)}}
.title{{font-size:26px;margin:0 0 6px}}
.author{{font-size:18px;color:#444;margin:0 0 6px}}
.size{{font-size:16px;color:#666;margin:0 0 28px}}
a.dl{{display:block;box-sizing:border-box;width:100%;max-width:420px;margin:0 auto;padding:22px 16px;font-size:24px;color:#fff;background:#000;text-decoration:none;border-radius:8px}}
.hint{{font-size:16px;color:#444;margin:28px auto 0;max-width:420px;line-height:1.4}}
</style></head><body>
<h1>{heading}</h1>
{cover}<p class="title">{title}</p>
{by}<p class="size">{size}</p>
<a class="dl" href="/{href}" download="{title_attr}">{download}</a>
<p class="hint">{hint}</p>
</body></html>
"#,
        title_attr = html_escape(&served.filename),
    )
}

fn content_type_for(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("png") => "image/png",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("svg") => "image/svg+xml",
        _ => "application/octet-stream",
    }
}

/// The `Content-Disposition` a reader saves the file by. Both forms: the plain
/// `filename=` for browsers that read only that (with non-ASCII flattened to
/// `_`, never dropped — a name must survive), and RFC 5987 `filename*=` with
/// the real UTF-8 name for the ones that do.
fn content_disposition(filename: &str) -> String {
    let ascii: String = filename
        .chars()
        .map(|c| if c.is_ascii() && c != '"' && c != '\\' { c } else { '_' })
        .collect();
    format!(
        "attachment; filename=\"{ascii}\"; filename*=UTF-8''{}",
        percent_encode(filename)
    )
}

/// Build the response for a resolved route. Disk is read only for `Book` and
/// `Cover` — the two routes whose existence was decided by the chosen book, not
/// by the request.
fn respond(route: &Route, served: &Served) -> Response {
    match route {
        Route::Page => Response::new(200, "text/html; charset=utf-8", page_html(served).into_bytes()),
        Route::Cover => match &served.cover_path {
            Some(p) => match std::fs::read(p) {
                Ok(bytes) => Response::new(200, content_type_for(p), bytes),
                Err(_) => Response::text(404, "no cover"),
            },
            None => Response::text(404, "no cover"),
        },
        Route::Book => match std::fs::read(&served.path) {
            Ok(bytes) => {
                let mut r = Response::new(200, "application/epub+zip", bytes);
                r.headers.push(("Content-Disposition".into(), content_disposition(&served.filename)));
                r
            }
            Err(e) => Response::text(500, &format!("cannot read book: {e}")),
        },
        Route::Head(inner) => {
            let mut r = respond(inner, served);
            r.body.clear(); // Content-Length stays: that is what HEAD is for
            r
        }
        Route::NotFound => Response::text(404, "not found"),
        Route::MethodNotAllowed => {
            let mut r = Response::text(405, "GET only");
            r.headers.push(("Allow".into(), "GET, HEAD".into()));
            r
        }
        Route::BadRequest => Response::text(400, "bad request"),
    }
}

// ── the server ───────────────────────────────────────────────────────────────

/// Read one request head (up to the blank line), answer it, close. Returns
/// whether a full `Book` body was written — the fetch signal.
async fn serve_one(mut stream: TcpStream, served: Arc<Served>) -> std::io::Result<bool> {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    loop {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.len() >= MAX_HEAD {
            break;
        }
    }
    let head = String::from_utf8_lossy(&buf);
    let r = route(&head, &served.filename);
    let is_book = r == Route::Book;
    // Reading the file is blocking; a book is tens of MB and the runtime is
    // shared with the window.
    let served2 = Arc::clone(&served);
    let response = tokio::task::spawn_blocking(move || respond(&r, &served2))
        .await
        .unwrap_or_else(|_| Response::text(500, "internal"));
    stream.write_all(&response.head_bytes()).await?;
    stream.write_all(&response.body).await?;
    stream.flush().await?;
    let _ = stream.shutdown().await;
    Ok(is_book && response.status == 200)
}

/// Accept until the idle clock runs out. Each fetch restarts the clock, so a
/// reader that took nine minutes to find the page still has ten to download.
async fn accept_loop(
    listener: TcpListener,
    served: Arc<Served>,
    fetched: Arc<AtomicBool>,
    fetch_count: Arc<AtomicU32>,
) {
    let mut deadline = Instant::now() + IDLE_LIMIT;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return;
        }
        let accepted = match tokio::time::timeout(remaining, listener.accept()).await {
            Ok(Ok(a)) => a,
            Ok(Err(_)) => continue,
            Err(_) => return, // idle limit
        };
        let (stream, _peer) = accepted;
        let served = Arc::clone(&served);
        let fetched = Arc::clone(&fetched);
        let fetch_count = Arc::clone(&fetch_count);
        tauri::async_runtime::spawn(async move {
            if let Ok(Ok(true)) = tokio::time::timeout(CONN_TIMEOUT, serve_one(stream, served)).await {
                fetched.store(true, Ordering::SeqCst);
                fetch_count.fetch_add(1, Ordering::SeqCst);
            }
        });
        deadline = Instant::now() + IDLE_LIMIT;
    }
}

/// Bind on `ip`: the preferred port, retried briefly, and any free port only
/// as a last resort.
///
/// The retry is not politeness, it is the address itself. A restart — ticking
/// the KEPUB box, or picking the book again — closes the old listener and
/// opens a new one, and the kernel does not hand the port back the instant the
/// socket is dropped. The first version fell straight through to port 0 and
/// put `http://192.168.1.23:64381` on screen, five digits to type on an
/// e-reader's keyboard instead of four, for a port that was free a moment
/// later. `start_on` now waits for the old task before rebinding, and this
/// covers what remains: a listener from a previous *process* in TIME_WAIT, or
/// a genuinely occupied 8123.
async fn bind(ip: IpAddr) -> std::io::Result<TcpListener> {
    let mut last = None;
    for attempt in 0..10 {
        match TcpListener::bind(SocketAddr::new(ip, PREFERRED_PORT)).await {
            Ok(l) => return Ok(l),
            Err(e) => {
                last = Some(e);
                if attempt < 9 {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        }
    }
    match TcpListener::bind(SocketAddr::new(ip, 0)).await {
        Ok(l) => Ok(l),
        Err(_) => Err(last.unwrap_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::AddrInUse, "no port available")
        })),
    }
}

/// Start serving `served` on `ip`, replacing any live send. Public so the test
/// can bind loopback; the Tauri command binds `lan_ip()`.
pub async fn start_on(state: &EreaderSendState, ip: IpAddr, served: Served) -> Result<SendInfo, String> {
    // Take the old send OUT of the state and wait for its accept loop to end
    // before binding. `abort()` only asks; the listening socket lives until the
    // task actually stops, and a bind that races it loses port 8123.
    let previous = state.live.lock().map_err(|e| e.to_string())?.take();
    if let Some(mut live) = previous {
        if let Some(task) = live.task.take() {
            task.abort();
            // The join resolves as soon as the abort lands (as a cancelled
            // `JoinError`), which is exactly the moment the listener drops.
            // Bounded, so a task wedged in a write cannot hold Send shut.
            let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
        }
    }
    let listener = bind(ip).await.map_err(|e| format!("cannot listen on {ip}: {e}"))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let info = SendInfo {
        url: format!("http://{ip}:{port}"),
        port,
        filename: served.filename.clone(),
        size_bytes: served.size_bytes,
    };
    let fetched = Arc::new(AtomicBool::new(false));
    let fetch_count = Arc::new(AtomicU32::new(0));
    let task = tauri::async_runtime::spawn(accept_loop(
        listener,
        Arc::new(served),
        Arc::clone(&fetched),
        Arc::clone(&fetch_count),
    ));
    let live = Live { info: info.clone(), fetched, fetch_count, task: Some(task) };
    *state.live.lock().map_err(|e| e.to_string())? = Some(live);
    Ok(info)
}

/// Stop the live send, if any. Dropping `Live` aborts the accept loop; the
/// listener closes with it.
pub fn stop(state: &EreaderSendState) {
    if let Ok(mut guard) = state.live.lock() {
        *guard = None;
    }
}

pub fn status(state: &EreaderSendState) -> SendStatus {
    let guard = match state.live.lock() {
        Ok(g) => g,
        Err(_) => return SendStatus::default(),
    };
    match guard.as_ref() {
        // The accept loop may have ended on its idle clock while the handle is
        // still held; `is_finished` is what tells the pane the address is dead.
        Some(live) if live.task().is_some_and(|t| !t.inner().is_finished()) => SendStatus {
            active: true,
            fetched: live.fetched.load(Ordering::SeqCst),
            fetch_count: live.fetch_count.load(Ordering::SeqCst),
            url: Some(live.info.url.clone()),
            filename: Some(live.info.filename.clone()),
        },
        Some(live) => SendStatus {
            active: false,
            fetched: live.fetched.load(Ordering::SeqCst),
            fetch_count: live.fetch_count.load(Ordering::SeqCst),
            url: None,
            filename: None,
        },
        None => SendStatus::default(),
    }
}

/// Describe a file for serving: size from disk, the wire name from the file's
/// own name (that is what `build_output_filename` chose and what the reader
/// should show).
pub fn describe(
    path: &Path,
    title: String,
    author: String,
    cover_path: Option<PathBuf>,
    page: PageStrings,
) -> Result<Served, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{} is not a file", path.display()));
    }
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| "book has no filename".to_string())?
        .to_string();
    Ok(Served {
        path: path.to_path_buf(),
        filename,
        size_bytes: meta.len(),
        title,
        author,
        cover_path: cover_path.filter(|p| p.is_file()),
        page,
    })
}

// ── Tauri commands ───────────────────────────────────────────────────────────

/// The book's jacket on disk, the way `get_book_cover` finds it: `meta.json`'s
/// `cover` entry in the book's work directory. `None` when there is none.
fn cover_path_for(epub_id: &str) -> Option<PathBuf> {
    let book_dir = crate::db::state_db_path().parent()?.join(epub_id);
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(book_dir.join("meta.json")).ok()?).ok()?;
    let name = meta.get("cover")?.as_str()?;
    if name.is_empty() {
        return None;
    }
    Some(book_dir.join(name))
}

/// Start a send: bind the LAN address and serve `path`. `title`/`author` and
/// `page` are already localized by the frontend; `epub_id` finds the jacket.
/// Errors are for the pane to show — `no-network` is the one a user can act
/// on, and the pane has its own sentence for it.
#[tauri::command]
pub async fn start_ereader_send(
    state: tauri::State<'_, EreaderSendState>,
    path: String,
    title: String,
    author: Option<String>,
    epub_id: Option<String>,
    page: PageStrings,
) -> Result<SendInfo, String> {
    let ip = lan_ip().ok_or_else(|| "no-network".to_string())?;
    let served = describe(
        Path::new(&path),
        title,
        author.unwrap_or_default(),
        epub_id.as_deref().and_then(cover_path_for),
        page,
    )?;
    start_on(&state, IpAddr::V4(ip), served).await
}

#[tauri::command]
pub fn stop_ereader_send(state: tauri::State<'_, EreaderSendState>) {
    stop(&state);
}

#[tauri::command]
pub fn ereader_send_status(state: tauri::State<'_, EreaderSendState>) -> SendStatus {
    status(&state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    fn served_fixture(dir: &Path) -> Served {
        let book = dir.join("Author - Titel (Swedish).epub");
        std::fs::write(&book, b"PK\x03\x04 not really a zip but bytes").unwrap();
        let cover = dir.join("cover.jpg");
        std::fs::write(&cover, b"\xFF\xD8jpegbytes").unwrap();
        describe(
            &book,
            "Titel".into(),
            "Author".into(),
            Some(cover),
            PageStrings {
                heading: "Send to e-reader".into(),
                download: "Download".into(),
                hint: "Close the browser & <it> appears".into(),
            },
        )
        .unwrap()
    }

    #[test]
    fn route_picks_the_three_pages_and_nothing_else() {
        let f = "Author - Titel (Swedish).epub";
        assert_eq!(route("GET / HTTP/1.1\r\nHost: x\r\n\r\n", f), Route::Page);
        assert_eq!(route("GET /index.html HTTP/1.1\r\n\r\n", f), Route::Page);
        assert_eq!(route("GET /cover HTTP/1.1\r\n\r\n", f), Route::Cover);
        assert_eq!(
            route("GET /Author%20-%20Titel%20%28Swedish%29.epub HTTP/1.1\r\n\r\n", f),
            Route::Book
        );
        // A cache-buster changes nothing.
        assert_eq!(
            route("GET /Author%20-%20Titel%20%28Swedish%29.epub?x=1 HTTP/1.0\r\n\r\n", f),
            Route::Book
        );
        assert_eq!(route("GET /other.epub HTTP/1.1\r\n\r\n", f), Route::NotFound);
        assert_eq!(route("GET /../etc/passwd HTTP/1.1\r\n\r\n", f), Route::NotFound);
        assert_eq!(route("POST / HTTP/1.1\r\n\r\n", f), Route::MethodNotAllowed);
        assert_eq!(route("PUT /cover HTTP/1.1\r\n\r\n", f), Route::MethodNotAllowed);
        assert_eq!(route("GET / SPEAK\r\n\r\n", f), Route::BadRequest);
        assert_eq!(route("", f), Route::BadRequest);
        assert_eq!(route("GET /%zz HTTP/1.1\r\n\r\n", f), Route::BadRequest);
        assert_eq!(
            route("HEAD /Author%20-%20Titel%20%28Swedish%29.epub HTTP/1.1\r\n\r\n", f),
            Route::Head(Box::new(Route::Book))
        );
        assert_eq!(route("HEAD /nope HTTP/1.1\r\n\r\n", f), Route::NotFound);
    }

    #[test]
    fn percent_roundtrip_covers_swedish_and_punctuation() {
        let name = "Åsa Öberg - Något (Swedish).kepub.epub";
        let enc = percent_encode(name);
        assert!(enc.is_ascii());
        assert!(!enc.contains(' ') && !enc.contains('('));
        assert_eq!(percent_decode(&enc).unwrap(), name);
        assert_eq!(percent_decode("%C3").is_some(), false, "truncated UTF-8 is refused");
        assert_eq!(percent_decode("%4").is_none(), true);
    }

    #[test]
    fn the_page_is_static_escaped_and_links_the_encoded_filename() {
        let dir = tempfile::tempdir().unwrap();
        let s = served_fixture(dir.path());
        let html = page_html(&s);
        assert!(html.contains(r#"href="/Author%20-%20Titel%20%28Swedish%29.epub""#));
        assert!(html.contains("&lt;it&gt;"), "hint text is escaped");
        assert!(html.contains(r#"src="/cover""#));
        assert!(!html.contains("<script"), "no script on an e-ink browser page");
        // No cover → no <img>.
        let mut no_cover = s.clone();
        no_cover.cover_path = None;
        assert!(!page_html(&no_cover).contains("<img"));
    }

    #[test]
    fn respond_reads_disk_only_for_book_and_cover() {
        let dir = tempfile::tempdir().unwrap();
        let s = served_fixture(dir.path());
        let book = respond(&Route::Book, &s);
        assert_eq!(book.status, 200);
        assert!(book.headers.iter().any(|(k, v)| k == "Content-Type" && v == "application/epub+zip"));
        let cd = &book.headers.iter().find(|(k, _)| k == "Content-Disposition").unwrap().1;
        assert!(cd.starts_with("attachment; filename=\"Author - Titel (Swedish).epub\""));
        assert!(cd.contains("filename*=UTF-8''Author%20-%20Titel"));
        assert_eq!(book.body, std::fs::read(&s.path).unwrap());

        let head = respond(&Route::Head(Box::new(Route::Book)), &s);
        assert!(head.body.is_empty());
        assert!(head.headers.iter().any(|(k, v)| k == "Content-Length" && v == &s.size_bytes.to_string()));

        let cover = respond(&Route::Cover, &s);
        assert!(cover.headers.iter().any(|(k, v)| k == "Content-Type" && v == "image/jpeg"));

        // Remove the files: the error routes must not care.
        std::fs::remove_file(&s.path).unwrap();
        assert_eq!(respond(&Route::NotFound, &s).status, 404);
        let mna = respond(&Route::MethodNotAllowed, &s);
        assert_eq!(mna.status, 405);
        assert!(mna.headers.iter().any(|(k, v)| k == "Allow" && v == "GET, HEAD"));
        assert_eq!(respond(&Route::Book, &s).status, 500, "a vanished book is a 500, not a panic");
    }

    #[test]
    fn head_bytes_are_http_1_1_with_connection_close() {
        let r = Response::text(404, "x");
        let head = String::from_utf8(r.head_bytes()).unwrap();
        assert!(head.starts_with("HTTP/1.1 404 Not Found\r\n"));
        assert!(head.contains("Connection: close\r\n"));
        assert!(head.ends_with("\r\n\r\n"));
    }

    #[test]
    fn content_disposition_keeps_a_name_for_ascii_only_readers() {
        let cd = content_disposition("Åsa \"Ö\".epub");
        assert!(cd.starts_with("attachment; filename=\"_sa ___.epub\""));
        assert!(cd.contains("filename*=UTF-8''%C3%85sa"));
    }

    fn get(addr: SocketAddr, req: &str) -> (String, Vec<u8>) {
        let mut s = std::net::TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut raw = Vec::new();
        s.read_to_end(&mut raw).unwrap();
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        (String::from_utf8_lossy(&raw[..split]).into_owned(), raw[split + 4..].to_vec())
    }

    /// The real thing on loopback: bind, fetch the page, fetch the book, watch
    /// the fetch flag flip, stop, and see the port close.
    #[test]
    fn serves_page_and_book_over_a_real_socket_and_stops() {
        let dir = tempfile::tempdir().unwrap();
        let s = served_fixture(dir.path());
        let filename = s.filename.clone();
        let book_bytes = std::fs::read(&s.path).unwrap();
        let state = EreaderSendState::default();
        // `start_on` spawns onto tauri's global runtime, so the listener has to
        // be created there too — a tokio socket lives in the runtime it was
        // bound in, and a second runtime here would put the two apart.
        let info = tauri::async_runtime::block_on(
            start_on(&state, IpAddr::V4(Ipv4Addr::LOCALHOST), s),
        )
        .unwrap();
        assert!(info.url.starts_with("http://127.0.0.1:"));
        assert_eq!(info.filename, filename);
        let addr: SocketAddr = format!("127.0.0.1:{}", info.port).parse().unwrap();

        let st = status(&state);
        assert!(st.active && !st.fetched);

        let (head, body) = get(addr, "GET / HTTP/1.1\r\nHost: t\r\n\r\n");
        assert!(head.starts_with("HTTP/1.1 200 OK"));
        assert!(String::from_utf8_lossy(&body).contains("Download"));
        assert!(!status(&state).fetched, "the page is not the book");

        let (head, body) = get(addr, &format!("HEAD /{} HTTP/1.1\r\n\r\n", percent_encode(&filename)));
        assert!(head.starts_with("HTTP/1.1 200 OK"));
        assert!(body.is_empty());
        assert!(!status(&state).fetched, "HEAD is not a fetch");

        let (head, body) = get(addr, &format!("GET /{} HTTP/1.1\r\n\r\n", percent_encode(&filename)));
        assert!(head.starts_with("HTTP/1.1 200 OK"));
        assert!(head.contains("Content-Type: application/epub+zip"));
        assert_eq!(body, book_bytes);
        // The flag is set after the write completes, on the runtime; give it a beat.
        let t0 = Instant::now();
        while !status(&state).fetched && t0.elapsed() < Duration::from_secs(3) {
            std::thread::sleep(Duration::from_millis(10));
        }
        let st = status(&state);
        assert!(st.fetched && st.fetch_count == 1, "{st:?}");

        let (head, _) = get(addr, "POST / HTTP/1.1\r\n\r\n");
        assert!(head.starts_with("HTTP/1.1 405"));

        stop(&state);
        assert!(!status(&state).active);
        let t0 = Instant::now();
        while std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_ok()
            && t0.elapsed() < Duration::from_secs(3)
        {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_err(),
            "the port must close when the send stops"
        );
    }

    /// A restart must keep the port. Ticking the KEPUB box restarts the send,
    /// and the first version put a five-digit fallback port on screen because
    /// it rebound before the old listener had let go — the address on the
    /// e-reader's keyboard changed under the user for no reason.
    #[test]
    fn restarting_a_send_keeps_the_same_port() {
        let dir = tempfile::tempdir().unwrap();
        let state = EreaderSendState::default();
        let ip = IpAddr::V4(Ipv4Addr::LOCALHOST);
        // Not PREFERRED_PORT: a developer machine may be running the real app
        // on 8123, and this test must not depend on that. `start_on` binds the
        // preferred port and falls back — so the assertion is that the SECOND
        // start lands where the first did, whichever that was.
        let first = tauri::async_runtime::block_on(
            start_on(&state, ip, served_fixture(dir.path())),
        )
        .unwrap();
        let second = tauri::async_runtime::block_on(
            start_on(&state, ip, served_fixture(dir.path())),
        )
        .unwrap();
        assert_eq!(first.port, second.port, "a restart moved the address");
        assert!(status(&state).active);
        stop(&state);
    }

    #[test]
    fn describe_refuses_a_missing_or_nameless_file() {
        let dir = tempfile::tempdir().unwrap();
        assert!(describe(&dir.path().join("nope.epub"), "".into(), "".into(), None, PageStrings::default()).is_err());
        assert!(describe(dir.path(), "".into(), "".into(), None, PageStrings::default()).is_err());
        // A cover that does not exist is dropped, not an error.
        let book = dir.path().join("b.epub");
        std::fs::write(&book, b"x").unwrap();
        let s = describe(&book, "t".into(), "a".into(), Some(dir.path().join("gone.jpg")), PageStrings::default()).unwrap();
        assert!(s.cover_path.is_none());
        assert_eq!(s.size_bytes, 1);
    }
}
