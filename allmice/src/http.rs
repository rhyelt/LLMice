//! A small threaded HTTP/1.1 server: keep-alive, Content-Length and chunked request bodies, chunked streaming responses.
use crate::util::*;
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

pub struct Req {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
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
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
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

fn read_request(rd: &mut BufReader<TcpStream>, out: &mut TcpStream) -> Option<(Req, bool)> {
    let mut line = String::new();
    loop {
        line.clear();
        if rd.read_line(&mut line).ok()? == 0 {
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
    loop {
        line.clear();
        if rd.read_line(&mut line).ok()? == 0 {
            return None;
        }
        let l = line.trim_end();
        if l.is_empty() {
            break;
        }
        if let Some((k, v)) = l.split_once(':') {
            let (k, v) = (k.trim().to_ascii_lowercase(), v.trim().to_ascii_lowercase());
            match k.as_str() {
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
            rd.read_line(&mut line).ok()?;
            let n = usize::from_str_radix(line.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
            if n == 0 {
                loop {
                    line.clear();
                    if rd.read_line(&mut line).ok()? == 0 || line.trim().is_empty() {
                        break;
                    }
                }
                break;
            }
            let mut buf = vec![0u8; n];
            rd.read_exact(&mut buf).ok()?;
            body.extend_from_slice(&buf);
            let mut crlf = [0u8; 2];
            rd.read_exact(&mut crlf).ok()?;
        }
    } else if content_length > 0 {
        body = vec![0u8; content_length];
        rd.read_exact(&mut body).ok()?;
    }
    let path = target.split('?').next().unwrap_or("/");
    let path = path.trim_end_matches('/');
    let path = if path.is_empty() { "/" } else { path };
    Some((Req { method, path: path.to_string(), body }, close))
}

fn handle_conn(stream: TcpStream, handler: fn(&Req, &mut Resp) -> ApiResult<()>) {
    let _ = stream.set_nodelay(true);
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
        if let Ok(s) = conn {
            std::thread::spawn(move || handle_conn(s, handler));
        }
    }
}
