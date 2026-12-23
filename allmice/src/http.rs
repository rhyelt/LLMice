//! A small threaded HTTP/1.1 server: keep-alive, Content-Length and chunked request bodies, chunked streaming responses.
use crate::util::*;
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

enum Inner {
    Plain(TcpStream),
    Tls(Box<rustls::StreamOwned<rustls::ServerConnection, TcpStream>>),
}

/// One client connection, plain or TLS, shared by the request reader and the response writer. Reads and writes never
/// overlap (a request is read completely before the handler answers), so one lock is enough.
#[derive(Clone)]
pub struct Conn(Arc<Mutex<Inner>>);

impl Read for Conn {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match &mut *self.0.lock().unwrap_or_else(|e| e.into_inner()) {
            Inner::Plain(s) => s.read(buf),
            Inner::Tls(s) => s.read(buf),
        }
    }
}

impl Write for Conn {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match &mut *self.0.lock().unwrap_or_else(|e| e.into_inner()) {
            Inner::Plain(s) => s.write(buf),
            Inner::Tls(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match &mut *self.0.lock().unwrap_or_else(|e| e.into_inner()) {
            Inner::Plain(s) => s.flush(),
            Inner::Tls(s) => s.flush(),
        }
    }
}

impl Conn {
    fn close(&self) {
        if let Inner::Tls(s) = &mut *self.0.lock().unwrap_or_else(|e| e.into_inner()) {
            s.conn.send_close_notify();
            let _ = s.flush();
        }
    }
}

pub struct Req {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
    pub host: String,
    pub local: bool, // the peer is on this machine
    pub token: String, // the API key presented, from Authorization: Bearer or X-Api-Key
}

pub struct Resp {
    stream: Conn,
    head_only: bool,
    pub started: bool,
    chunked: bool,
}

fn reason(code: u16) -> &'static str {
    match code {
        100 => "Continue",
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Status",
    }
}

impl Resp {
    pub fn send(&mut self, code: u16, ctype: &str, data: &[u8]) -> ApiResult<()> {
        let head = format!(
            "HTTP/1.1 {} {}\r\nServer: allmice/{}\r\nContent-Type: {}\r\nContent-Length: {}\r\n\r\n",
            code,
            reason(code),
            VERSION,
            ctype,
            data.len()
        );
        self.started = true;
        self.stream.write_all(head.as_bytes())?;
        if !self.head_only {
            self.stream.write_all(data)?;
        }
        self.stream.flush()?;
        Ok(())
    }

    pub fn send_json(&mut self, code: u16, v: &Value) -> ApiResult<()> {
        let data = serde_json::to_vec(v).unwrap_or_default();
        self.send(code, "application/json; charset=utf-8", &data)
    }

    pub fn send_empty(&mut self) -> ApiResult<()> {
        self.send(200, "application/json; charset=utf-8", b"")
    }

    pub fn start_stream(&mut self, ctype: &str) -> ApiResult<()> {
        let head = format!("HTTP/1.1 200 OK\r\nServer: allmice/{}\r\nContent-Type: {}\r\nTransfer-Encoding: chunked\r\n\r\n", VERSION, ctype);
        self.started = true;
        self.chunked = true;
        self.stream.write_all(head.as_bytes())?;
        self.stream.flush()?;
        Ok(())
    }

    pub fn chunk(&mut self, data: &[u8]) -> ApiResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let mut buf = format!("{:x}\r\n", data.len()).into_bytes();
        buf.extend_from_slice(data);
        buf.extend_from_slice(b"\r\n");
        self.stream.write_all(&buf)?;
        self.stream.flush()?;
        Ok(())
    }

    pub fn chunk_json(&mut self, v: &Value) -> ApiResult<()> {
        let mut s = serde_json::to_vec(v).unwrap_or_default();
        s.push(b'\n');
        self.chunk(&s)
    }

    pub fn end_stream(&mut self) -> ApiResult<()> {
        self.stream.write_all(b"0\r\n\r\n")?;
        self.stream.flush()?;
        self.chunked = false;
        Ok(())
    }
}

/// Largest request body accepted (ALLMICE_MAX_BODY, in MiB). Chat requests with images are the big ones.
fn max_body() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_first(&["ALLMICE_MAX_BODY"]).and_then(|v| v.parse::<usize>().ok()).unwrap_or(512).saturating_mul(1 << 20))
}

const MAX_LINE: u64 = 16 * 1024;
const MAX_HEADERS: usize = 100;

/// One line of at most MAX_LINE bytes; None on end of input, an over-long line or an error.
fn read_line_capped(rd: &mut BufReader<Conn>, line: &mut String) -> Option<usize> {
    let n = rd.by_ref().take(MAX_LINE).read_line(line).ok()?;
    if n as u64 == MAX_LINE && !line.ends_with('\n') {
        return None;
    }
    Some(n)
}

fn read_request(rd: &mut BufReader<Conn>, out: &mut Conn) -> Option<(Req, bool)> {
    let mut line = String::new();
    loop {
        line.clear();
        if read_line_capped(rd, &mut line)? == 0 {
            return None;
        }
        if !line.trim().is_empty() {
            break;
        }
    }
    let mut parts = line.trim().split_whitespace();
    let method = parts.next()?.to_string();
    let target = parts.next()?.to_string();
    let version = parts.next().unwrap_or("HTTP/1.1").to_string();
    let mut content_length = 0usize;
    let mut close = version == "HTTP/1.0";
    let mut chunked = false;
    let mut expect = false;
    let mut seen_cl = false;
    let (mut host, mut token) = (String::new(), String::new());
    let mut n_headers = 0;
    loop {
        line.clear();
        if read_line_capped(rd, &mut line)? == 0 {
            return None;
        }
        n_headers += 1;
        if n_headers > MAX_HEADERS {
            return None;
        }
        let l = line.trim_end();
        if l.is_empty() {
            break;
        }
        if let Some((k, v_raw)) = l.split_once(':') {
            let (k, v) = (k.trim().to_ascii_lowercase(), v_raw.trim().to_ascii_lowercase());
            match k.as_str() {
                "host" => host = v_raw.trim().to_string(),
                "x-api-key" => token = v_raw.trim().to_string(),
                "authorization" => {
                    let t = v_raw.trim();
                    // get(): a multibyte character across byte 7 must not panic
                    if let (Some(scheme), Some(rest)) = (t.get(..7), t.get(7..)) {
                        if scheme.eq_ignore_ascii_case("bearer ") {
                            token = rest.trim().to_string();
                        }
                    }
                }
                "content-length" => match v.parse::<usize>() {
                    // two different lengths, or none that parses, is how request smuggling starts: refuse
                    Ok(n) if !seen_cl || n == content_length => {
                        content_length = n;
                        seen_cl = true;
                    }
                    _ => {
                        let _ = out.write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        return None;
                    }
                },
                "connection" => {
                    if v.contains("close") {
                        close = true;
                    }
                }
                "transfer-encoding" => chunked = v.contains("chunked"),
                "expect" => expect = v.contains("100-continue"),
                _ => {}
            }
        }
    }
    if chunked && seen_cl {
        close = true; // both given: the chunks win, and the connection is not reused
    }
    if expect {
        out.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").ok()?;
    }
    let mut body = Vec::new();
    if chunked {
        loop {
            line.clear();
            read_line_capped(rd, &mut line)?;
            let n = usize::from_str_radix(line.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
            if n == 0 {
                loop {
                    line.clear();
                    if read_line_capped(rd, &mut line)? == 0 || line.trim().is_empty() {
                        break;
                    }
                }
                break;
            }
            if n > max_body() || body.len() + n > max_body() {
                return None;
            }
            // read what arrives instead of allocating the size the client claims
            let before = body.len();
            rd.by_ref().take(n as u64).read_to_end(&mut body).ok()?;
            if body.len() - before != n {
                return None;
            }
            let mut crlf = [0u8; 2];
            rd.read_exact(&mut crlf).ok()?;
        }
    } else if content_length > 0 {
        if content_length > max_body() {
            let _ = out.write_all(b"HTTP/1.1 413 Payload Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            return None;
        }
        rd.by_ref().take(content_length as u64).read_to_end(&mut body).ok()?;
        if body.len() != content_length {
            return None;
        }
    }
    let path = target.split('?').next().unwrap_or("/");
    let path = path.trim_end_matches('/');
    let path = if path.is_empty() { "/" } else { path };
    Some((Req { method, path: path.to_string(), body, host, local: false, token }, close))
}

/// Open connections, one thread each. A flood of idle sockets must not exhaust threads or memory.
static OPEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const MAX_CONNS: usize = 256;

struct ConnGuard;
impl Drop for ConnGuard {
    fn drop(&mut self) {
        OPEN.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

fn handle_conn(stream: TcpStream, handler: fn(&Req, &mut Resp) -> ApiResult<()>) {
    let _guard = ConnGuard;
    let _ = stream.set_nodelay(true);
    // a client that stops sending (keep-alive left open, half a request) must not hold its thread forever;
    // writes are not limited, a model can think for minutes between chunks
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(15)));
    // a client that stops reading must not pin its handler (and the model it holds loaded) forever
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(120)));
    let local_peer = stream.peer_addr().map(|a| a.ip().is_loopback()).unwrap_or(false);
    // the first byte of a TLS connection is a handshake record (0x16); anything else is plain HTTP
    let mut first = [0u8; 1];
    match stream.peek(&mut first) {
        Ok(1) => {}
        _ => return,
    }
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(300)));
    let conn = if first[0] == 0x16 {
        let cfg = match crate::tls::config() {
            Some(c) => c,
            None => return,
        };
        let sc = match rustls::ServerConnection::new(cfg) {
            Ok(c) => c,
            Err(_) => return,
        };
        Conn(Arc::new(Mutex::new(Inner::Tls(Box::new(rustls::StreamOwned::new(sc, stream))))))
    } else {
        if crate::tls::enabled() && !local_peer {
            let msg = "Plain HTTP is only accepted from this machine. Use https:// (see: allmice tls).\n";
            let mut s = &stream;
            let _ = s.write_all(format!("HTTP/1.1 426 Upgrade Required\r\nUpgrade: TLS/1.2\r\nConnection: close\r\nContent-Type: text/plain\r\nContent-Length: {}\r\n\r\n{}", msg.len(), msg).as_bytes());
            return;
        }
        Conn(Arc::new(Mutex::new(Inner::Plain(stream))))
    };
    serve_requests(conn, local_peer, handler);
}

fn serve_requests(conn: Conn, local_peer: bool, handler: fn(&Req, &mut Resp) -> ApiResult<()>) {
    struct CloseOnDrop(Conn);
    impl Drop for CloseOnDrop {
        fn drop(&mut self) {
            self.0.close();
        }
    }
    let _close = CloseOnDrop(conn.clone());
    let mut out = conn.clone();
    let mut rd = BufReader::new(conn);
    loop {
        let (mut req, close) = match read_request(&mut rd, &mut out) {
            Some(x) => x,
            None => return,
        };
        req.local = local_peer;
        let wstream = out.clone();
        let mut resp = Resp { stream: wstream, head_only: req.method == "HEAD", started: false, chunked: false };
        // a bug in one handler must answer 500 and keep the daemon (and every loaded model) alive
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handler(&req, &mut resp))).unwrap_or_else(|_| Err(ApiError::new(500, "internal error")));
        match res {
            Ok(()) => {}
            Err(e) if e.code == 0 => return,
            Err(e) => {
                if resp.started {
                    return; // headers already went out; the only honest thing left is to drop the connection
                }
                let _ = resp.send_json(e.code, &serde_json::json!({"error": e.msg}));
            }
        }
        if close {
            return;
        }
    }
}

pub fn serve(listener: TcpListener, handler: fn(&Req, &mut Resp) -> ApiResult<()>) {
    for conn in listener.incoming() {
        match conn {
            Ok(mut s) => {
                if OPEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst) >= MAX_CONNS {
                    OPEN.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    let _ = s.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    continue;
                }
                std::thread::spawn(move || handle_conn(s, handler));
            }
            // out of file descriptors or memory: retrying at once would spin a core at 100%
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(50)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    fn handler(req: &Req, resp: &mut Resp) -> ApiResult<()> {
        if req.path == "/boom" {
            panic!("handler bug");
        }
        resp.send(200, "text/plain", format!("ok {}", req.body.len()).as_bytes())
    }

    fn start() -> std::net::SocketAddr {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let a = l.local_addr().unwrap();
        std::thread::spawn(move || serve(l, handler));
        a
    }

    fn ask(a: std::net::SocketAddr, req: &[u8]) -> String {
        let mut s = TcpStream::connect(a).unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        s.write_all(req).unwrap();
        let mut out = Vec::new();
        let mut buf = [0u8; 512];
        while let Ok(n) = s.read(&mut buf) {
            if n == 0 {
                break;
            }
            out.extend_from_slice(&buf[..n]);
            if out.windows(4).any(|w| w == b"\r\n\r\n") && (out.starts_with(b"HTTP/1.1 400") || String::from_utf8_lossy(&out).contains("\r\n\r\nok") || String::from_utf8_lossy(&out).contains("\r\n\r\n{")) {
                break;
            }
        }
        String::from_utf8_lossy(&out).lines().next().unwrap_or("").to_string() + &String::from_utf8_lossy(&out).split("\r\n\r\n").nth(1).unwrap_or("")
    }

    #[test]
    fn a_panicking_handler_answers_500_and_the_server_survives() {
        let a = start();
        assert!(ask(a, b"GET /boom HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").starts_with("HTTP/1.1 500"));
        assert!(ask(a, b"GET /fine HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").starts_with("HTTP/1.1 200"));
    }

    #[test]
    fn a_multibyte_authorization_header_does_not_kill_the_connection() {
        let a = start();
        let r = ask(a, "GET /x HTTP/1.1\r\nHost: localhost\r\nAuthorization: Beare€x\r\nConnection: close\r\n\r\n".as_bytes());
        assert!(r.starts_with("HTTP/1.1 200"), "{}", r);
    }

    #[test]
    fn content_length_must_be_a_single_number() {
        let a = start();
        let post = |cl: &str| format!("POST /x HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{}\r\n{{}}", cl);
        assert!(ask(a, post("Content-Length: 2\r\n").as_bytes()).ends_with("ok 2"));
        assert!(ask(a, post("Content-Length: 2\r\nContent-Length: 2\r\n").as_bytes()).ends_with("ok 2"));
        assert!(ask(a, post("Content-Length: 2\r\nContent-Length: 50\r\n").as_bytes()).starts_with("HTTP/1.1 400"));
        assert!(ask(a, post("Content-Length: abc\r\n").as_bytes()).starts_with("HTTP/1.1 400"));
        assert!(ask(a, post("Content-Length: -1\r\n").as_bytes()).starts_with("HTTP/1.1 400"));
    }
}
