//! A small threaded HTTP/1.1 server: keep-alive, Content-Length and chunked request bodies, chunked streaming responses.
use crate::util::*;
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

pub struct Req {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
    pub host: String,
    pub token: String, // the API key presented, from Authorization: Bearer or X-Api-Key
}

pub struct Resp {
    stream: TcpStream,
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
fn read_line_capped(rd: &mut BufReader<TcpStream>, line: &mut String) -> Option<usize> {
    let n = rd.by_ref().take(MAX_LINE).read_line(line).ok()?;
    if n as u64 == MAX_LINE && !line.ends_with('\n') {
        return None;
    }
    Some(n)
}

fn read_request(rd: &mut BufReader<TcpStream>, out: &mut TcpStream) -> Option<(Req, bool)> {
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
                    if t.len() > 7 && t[..7].eq_ignore_ascii_case("bearer ") {
                        token = t[7..].trim().to_string();
                    }
                }
                "content-length" => content_length = v.parse().unwrap_or(0),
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
    Some((Req { method, path: path.to_string(), body, host, token }, close))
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
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(300)));
    let mut out = match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut rd = BufReader::new(stream);
    loop {
        let (req, close) = match read_request(&mut rd, &mut out) {
            Some(x) => x,
            None => return,
        };
        let wstream = match out.try_clone() {
            Ok(s) => s,
            Err(_) => return,
        };
        let mut resp = Resp { stream: wstream, head_only: req.method == "HEAD", started: false, chunked: false };
        match handler(&req, &mut resp) {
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
        if let Ok(mut s) = conn {
            if OPEN.fetch_add(1, std::sync::atomic::Ordering::SeqCst) >= MAX_CONNS {
                OPEN.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                let _ = s.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                continue;
            }
            std::thread::spawn(move || handle_conn(s, handler));
        }
    }
}
