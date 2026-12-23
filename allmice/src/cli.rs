//! Command line: pull, list, ps, stop, rm, cp, show, create, run, quit. The server is started on demand.
use crate::api;
use crate::util::*;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, IsTerminal, Read, Write};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const USAGE: &str = "allmice: Ollama-compatible CLI and server on top of llmice.cpp

Usage:
  allmice quit                        stop the background server (any other command starts it on demand)
  allmice pull MODEL                  download a model from the registry
  allmice list                        list models
  allmice ps                          list loaded models
  allmice stop MODEL                  unload a model
  allmice rm MODEL...                 delete models
  allmice cp SOURCE DEST              copy a model
  allmice show MODEL [--modelfile|--template|--parameters|--license|--system]
  allmice create MODEL -f Modelfile   create a model
  allmice gguf FILE [--tensors]       dump a GGUF file's metadata and tensors
  allmice key new [NAME] | list | rm NAME   local API keys for the server
  allmice tls [new]                   show (or renew) the HTTPS certificate
  allmice connect opencode|claude|other [--model NAME] [--key KEY] [-- ARGS]
                                      set up (or launch) a coding tool to use allmice: address, key and model
  allmice run MODEL [PROMPT...]       chat with a model (stdin is used if piped)
  allmice -v | --version

Environment: ALLMICE_HOST, ALLMICE_MODELS, ALLMICE_CTX, ALLMICE_KEEP_ALIVE, ALLMICE_MAX_LOADED, ALLMICE_THREADS,
ALLMICE_THREADS_BATCH, ALLMICE_DAEMON_IDLE, ALLMICE_IDLE_DROP, ALLMICE_EXPERT_IDLE, ALLMICE_LAZY, ALLMICE_SPEC, ALLMICE_TRIATTN, ALLMICE_ENGINE.
";


fn on_term() {
    crate::util::STOP.store(true, Ordering::SeqCst);
}

pub fn main(args: Vec<String>) -> i32 {
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("");
    let rest = if args.is_empty() { &[][..] } else { &args[1..] };
    let r = match cmd {
        "" | "-h" | "--help" | "help" => {
            print!("{}", USAGE);
            Ok(())
        }
        "-v" | "--version" | "version" => {
            println!("allmice version {}", VERSION);
            Ok(())
        }
        "__daemon" => cmd_daemon(),
        "quit" | "shutdown" => cmd_quit(),
        "serve" | "start" => Err("allmice serve was removed: any command starts the server when it is needed (stop it with: allmice quit)".to_string()),
        "pull" => cmd_pull(rest),
        "list" | "ls" => cmd_list(),
        "ps" => cmd_ps(),
        "stop" => cmd_stop(rest),
        "rm" => cmd_rm(rest),
        "cp" => cmd_cp(rest),
        "show" => cmd_show(rest),
        "gguf" => crate::gguf::main(rest),
        "key" | "keys" => crate::auth::main(rest),
        "tls" | "cert" => crate::tls::main(rest),
        "connect" => crate::connect::main(rest),
        "create" => cmd_create(rest),
        "run" => cmd_run(rest),
        "push" => Err("push is not supported by allmice".to_string()),
        other => {
            eprintln!("unknown command: {}\n\n{}", other, USAGE);
            return 2;
        }
    };
    match r {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("Error: {}", e);
            1
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// server
// ----------------------------------------------------------------------------------------------------------------------
/// The background server. Not a user command: any other command starts it when it is needed (see `ensure_server`).
fn cmd_daemon() -> Result<(), String> {
    let (host, port) = host_port();
    // bind first: the port opening is what the waiting command is polling for, so nothing else comes before it
    let listener = std::net::TcpListener::bind((host.as_str(), port)).map_err(|e| format!("cannot listen on {}:{}: {}", host, port, e))?;
    crate::auth::LOOPBACK.store(crate::auth::is_loopback_name(&host), std::sync::atomic::Ordering::Relaxed);
    LAST_ACTIVITY.store(now_secs() as u64, Ordering::SeqCst);
    crate::sys::on_terminate(on_term);
    api::init_manager();
    eprintln!("allmice {} listening on {}:{}{}", VERSION, host, port, if crate::tls::enabled() { " (HTTPS and local plain HTTP)" } else { "" });
    crate::http::serve(listener, api::route);
    Ok(())
}

/// Where the server is, when it is on this machine; None for a remote ALLMICE_HOST (nothing to start then).
fn local_addrs() -> Option<Vec<std::net::SocketAddr>> {
    use std::net::ToSocketAddrs;
    let (host, port) = host_port();
    let h = match host.as_str() {
        "" | "0.0.0.0" => "127.0.0.1".to_string(),
        "::" => "::1".to_string(),
        other => other.to_string(),
    };
    if !crate::auth::is_loopback_name(&h) {
        return None;
    }
    (h.as_str(), port).to_socket_addrs().ok().map(|a| a.collect())
}

fn port_open(addrs: &[std::net::SocketAddr]) -> bool {
    addrs.iter().any(|a| std::net::TcpStream::connect_timeout(a, Duration::from_millis(250)).is_ok())
}

fn agent(read_secs: u64) -> ureq::Agent {
    ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(5)).timeout_read(Duration::from_secs(read_secs)).build()
}

/// Add the CLI's own API key (ALLMICE_API_KEY or the private client.key) to a request.
fn authed(r: ureq::Request) -> ureq::Request {
    match crate::auth::client_key() {
        Some(k) => r.set("Authorization", &format!("Bearer {}", k)),
        None => r,
    }
}

/// Make sure a server answers, starting one in the background if this is a local address and none is running. The wait
/// polls the port every millisecond, so a command that has to start the daemon pays only the daemon's own start-up.
pub fn ensure_server() -> Result<(), String> {
    let addrs = match local_addrs() {
        Some(a) => a,
        None => return Ok(()), // a remote server: the request itself reports whether it is reachable
    };
    if port_open(&addrs) {
        return Ok(());
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let logdir = std::path::Path::new(cache_dir()).join("logs");
    let _ = std::fs::create_dir_all(&logdir);
    let logfile = logdir.join("server.log");
    let big = std::fs::metadata(&logfile).map(|m| m.len() > (1 << 20)).unwrap_or(false);
    let log = std::fs::OpenOptions::new().create(true).write(true).append(!big).truncate(big).open(&logfile).map_err(|e| e.to_string())?;
    let mut c = std::process::Command::new(exe);
    c.arg("__daemon").stdin(std::process::Stdio::null()).stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log);
    crate::sys::detach(&mut c);
    let mut child = c.spawn().map_err(|e| e.to_string())?;
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut exited = false;
    while Instant::now() < deadline {
        if port_open(&addrs) {
            return Ok(());
        }
        // a daemon that exits early lost the race to another command's daemon, or could not bind: keep polling the
        // port for the winner, but do not wait on the dead process
        if !exited && matches!(child.try_wait(), Ok(Some(_))) {
            exited = true;
        }
        std::thread::sleep(Duration::from_millis(if exited { 20 } else { 1 }));
    }
    Err(format!("could not start the allmice server (see {})", logfile.display()))
}

/// `allmice quit`: stop the background server (and with it every loaded model). Does not start one.
fn cmd_quit() -> Result<(), String> {
    match local_addrs() {
        Some(a) if !port_open(&a) => {
            println!("allmice is not running");
            return Ok(());
        }
        _ => {}
    }
    post("/api/shutdown", &json!({}), 10)?;
    println!("allmice stopped");
    Ok(())
}

fn err_text(e: ureq::Error) -> String {
    match e {
        ureq::Error::Status(_, r) => {
            let mut s = String::new();
            let _ = r.into_reader().read_to_string(&mut s);
            serde_json::from_str::<Value>(&s).ok().and_then(|v| v.get("error").and_then(|e| e.as_str()).map(|e| e.to_string())).unwrap_or(s)
        }
        other => other.to_string(),
    }
}

/// Run a request; if the connection is refused, the on-demand daemon ended itself between `ensure_server` and now (idle
/// timeout, `allmice quit` from another terminal): start it again and retry once.
fn retry_if_down<T>(f: impl Fn() -> Result<T, ureq::Error>) -> Result<T, ureq::Error> {
    match f() {
        Err(ureq::Error::Transport(t)) if t.kind() == ureq::ErrorKind::ConnectionFailed && ensure_server().is_ok() => f(),
        r => r,
    }
}

fn post(path: &str, body: &Value, read_secs: u64) -> Result<ureq::Response, String> {
    let text = body.to_string();
    retry_if_down(|| authed(agent(read_secs).post(&format!("{}{}", base_url(), path))).set("Content-Type", "application/json").send_string(&text)).map_err(err_text)
}

fn post_json(path: &str, body: &Value) -> Result<Value, String> {
    let r = post(path, body, 3600)?;
    let mut s = String::new();
    r.into_reader().read_to_string(&mut s).map_err(|e| e.to_string())?;
    if s.trim().is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_str(&s).map_err(|e| e.to_string())
}

fn get_json(path: &str) -> Result<Value, String> {
    let r = retry_if_down(|| authed(agent(30).get(&format!("{}{}", base_url(), path))).call()).map_err(err_text)?;
    let mut s = String::new();
    r.into_reader().read_to_string(&mut s).map_err(|e| e.to_string())?;
    serde_json::from_str(&s).map_err(|e| e.to_string())
}

fn ndjson(r: ureq::Response, mut f: impl FnMut(Value) -> Result<bool, String>) -> Result<(), String> {
    for line in BufReader::new(r.into_reader()).split(b'\n') {
        let line = line.map_err(|e| e.to_string())?;
        if line.iter().all(|b| b.is_ascii_whitespace()) {
            continue;
        }
        let v: Value = serde_json::from_slice(&line).map_err(|e| e.to_string())?;
        if let Some(e) = v.get("error").and_then(|e| e.as_str()) {
            return Err(e.to_string());
        }
        if !f(v)? {
            break;
        }
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------------------------------
// formatting
// ----------------------------------------------------------------------------------------------------------------------
fn fmt_bytes(n: f64) -> String {
    let mut n = n;
    for u in ["B", "KB", "MB", "GB", "TB"] {
        if n < 1000.0 || u == "TB" {
            return if u == "B" { format!("{} B", n as u64) } else { format!("{:.1} {}", n, u) };
        }
        n /= 1000.0;
    }
    String::new()
}

fn ago(iso: &str) -> String {
    let d = (now_secs() - unix_from_iso(iso)).max(0.0) as u64;
    let (n, u) = if d < 60 {
        (d, "second")
    } else if d < 3600 {
        (d / 60, "minute")
    } else if d < 86400 {
        (d / 3600, "hour")
    } else if d < 86400 * 30 {
        (d / 86400, "day")
    } else if d < 86400 * 365 {
        (d / 86400 / 30, "month")
    } else {
        (d / 86400 / 365, "year")
    };
    format!("{} {}{} ago", n, u, if n == 1 { "" } else { "s" })
}

fn table(rows: &[Vec<String>]) {
    if rows.is_empty() {
        return;
    }
    let cols = rows[0].len();
    let widths: Vec<usize> = (0..cols).map(|c| rows.iter().map(|r| r[c].chars().count()).max().unwrap_or(0)).collect();
    for r in rows {
        let line: Vec<String> = r.iter().enumerate().map(|(i, c)| if i + 1 == cols { c.clone() } else { format!("{:<w$}", c, w = widths[i]) }).collect();
        println!("{}", line.join("   ").trim_end());
    }
}

struct Progress {
    open_line: bool,
    last_draw: Instant,
}

impl Progress {
    fn new() -> Self {
        Progress { open_line: false, last_draw: Instant::now() - Duration::from_secs(5) }
    }

    fn event(&mut self, ev: &Value) {
        let status = jstr(ev, "status").unwrap_or("");
        let total = ev.get("total").and_then(|t| t.as_f64()).unwrap_or(0.0);
        let done = ev.get("completed").and_then(|t| t.as_f64()).unwrap_or(0.0);
        if total > 0.0 {
            if self.last_draw.elapsed() < Duration::from_millis(200) && done < total {
                return;
            }
            self.last_draw = Instant::now();
            eprint!("\r{:<24} {:5.1}% {}/{}   ", status, done / total * 100.0, fmt_bytes(done), fmt_bytes(total));
            self.open_line = true;
        } else {
            if self.open_line {
                eprintln!();
                self.open_line = false;
            }
            eprintln!("{}", status);
        }
    }

    fn finish(&mut self) {
        if self.open_line {
            eprintln!();
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// simple commands
// ----------------------------------------------------------------------------------------------------------------------
fn one_arg<'a>(a: &'a [String], what: &str) -> Result<&'a str, String> {
    a.first().map(|s| s.as_str()).ok_or_else(|| format!("missing {}", what))
}

fn cmd_pull(a: &[String]) -> Result<(), String> {
    let model = one_arg(a, "model name")?;
    ensure_server()?;
    let r = post("/api/pull", &json!({"model": model, "stream": true}), 3600)?;
    let mut p = Progress::new();
    let res = ndjson(r, |ev| {
        p.event(&ev);
        Ok(true)
    });
    p.finish();
    res
}

fn cmd_list() -> Result<(), String> {
    ensure_server()?;
    let d = get_json("/api/tags")?;
    let mut rows = vec![vec!["NAME".to_string(), "ID".into(), "SIZE".into(), "MODIFIED".into()]];
    for m in d["models"].as_array().cloned().unwrap_or_default() {
        rows.push(vec![
            jstr(&m, "name").unwrap_or("").into(),
            jstr(&m, "digest").unwrap_or("").chars().take(12).collect(),
            fmt_bytes(m["size"].as_f64().unwrap_or(0.0)),
            ago(jstr(&m, "modified_at").unwrap_or("")),
        ]);
    }
    table(&rows);
    Ok(())
}

fn cmd_ps() -> Result<(), String> {
    ensure_server()?;
    let d = get_json("/api/ps")?;
    let mut rows = vec![vec!["NAME".to_string(), "SIZE".into(), "RAM".into(), "THREADS".into(), "CONTEXT".into(), "UNTIL".into()]];
    for m in d["models"].as_array().cloned().unwrap_or_default() {
        let exp = jstr(&m, "expires_at").unwrap_or("");
        let until = if exp.starts_with("0001") {
            "Forever".to_string()
        } else {
            let left = (unix_from_iso(exp) - now_secs()).max(0.0) as u64;
            format!("{} minutes from now", (left + 59) / 60)
        };
        rows.push(vec![
            jstr(&m, "name").unwrap_or("").into(),
            fmt_bytes(m["size"].as_f64().unwrap_or(0.0)),
            fmt_bytes(m["rss"].as_f64().unwrap_or(0.0)),
            format!("{}+{}", m["threads"], m["threads_batch"]),
            m["context_length"].to_string(),
            until,
        ]);
    }
    table(&rows);
    Ok(())
}

fn cmd_stop(a: &[String]) -> Result<(), String> {
    let model = one_arg(a, "model name")?;
    ensure_server()?;
    post_json("/api/generate", &json!({"model": model, "keep_alive": 0}))?;
    println!("stopped {}", model);
    Ok(())
}

fn cmd_rm(a: &[String]) -> Result<(), String> {
    if a.is_empty() {
        return Err("missing model name".into());
    }
    ensure_server()?;
    for m in a {
        let r = retry_if_down(|| authed(agent(60).request("DELETE", &format!("{}/api/delete", base_url()))).set("Content-Type", "application/json").send_string(&json!({"model": m}).to_string()));
        match r {
            Ok(_) => println!("deleted '{}'", m),
            Err(e) => return Err(err_text(e)),
        }
    }
    Ok(())
}

fn cmd_cp(a: &[String]) -> Result<(), String> {
    if a.len() < 2 {
        return Err("usage: allmice cp SOURCE DEST".into());
    }
    ensure_server()?;
    post_json("/api/copy", &json!({"source": a[0], "destination": a[1]}))?;
    println!("copied '{}' to '{}'", a[0], a[1]);
    Ok(())
}

fn cmd_show(a: &[String]) -> Result<(), String> {
    let model = a.iter().find(|x| !x.starts_with("--")).ok_or("missing model name")?;
    ensure_server()?;
    let d = post_json("/api/show", &json!({"model": model}))?;
    let flag = a.iter().find(|x| x.starts_with("--")).map(|s| s.as_str());
    let field = |k: &str| print!("{}", jstr(&d, k).unwrap_or(""));
    match flag {
        Some("--modelfile") => field("modelfile"),
        Some("--template") => field("template"),
        Some("--parameters") => field("parameters"),
        Some("--license") => field("license"),
        Some("--system") => field("system"),
        Some(f) => return Err(format!("unknown flag {}", f)),
        None => {
            let det = &d["details"];
            println!("  Model");
            println!("    architecture    {}", det["family"].as_str().unwrap_or(""));
            println!("    parameters      {}", det["parameter_size"].as_str().unwrap_or(""));
            println!("    quantization    {}", det["quantization_level"].as_str().unwrap_or(""));
            if let Some(info) = d["model_info"].as_object() {
                for (k, v) in info {
                    if k.ends_with("context_length") {
                        println!("    context length  {}", v);
                    }
                    if k.ends_with("embedding_length") {
                        println!("    embedding length {}", v);
                    }
                }
            }
            println!("  Capabilities");
            for c in d["capabilities"].as_array().cloned().unwrap_or_default() {
                println!("    {}", c.as_str().unwrap_or(""));
            }
            if let Some(p) = d["parameters"].as_str().filter(|p| !p.is_empty()) {
                println!("  Parameters");
                for l in p.lines() {
                    println!("    {}", l);
                }
            }
            if let Some(s) = d["system"].as_str() {
                println!("  System");
                println!("    {}", s);
            }
        }
    }
    Ok(())
}

fn cmd_create(a: &[String]) -> Result<(), String> {
    let mut file = "Modelfile".to_string();
    let mut model: Option<String> = None;
    let mut i = 0;
    while i < a.len() {
        if a[i] == "-f" || a[i] == "--file" {
            file = a.get(i + 1).cloned().ok_or("-f needs a path")?;
            i += 1;
        } else if !a[i].starts_with('-') && model.is_none() {
            model = Some(a[i].clone());
        }
        i += 1;
    }
    let model = model.ok_or("missing model name")?;
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {}", file, e))?;
    ensure_server()?;
    let r = post("/api/create", &json!({"model": model, "modelfile": text, "stream": true}), 3600)?;
    let mut p = Progress::new();
    let res = ndjson(r, |ev| {
        p.event(&ev);
        Ok(true)
    });
    p.finish();
    res
}

// ----------------------------------------------------------------------------------------------------------------------
// run: one-shot and interactive chat
// ----------------------------------------------------------------------------------------------------------------------
struct Turn {
    content: String,
    final_ev: Value,
}

/// Stream one chat turn, printing as it arrives. Thinking text is grey between "Thinking..." and "...done thinking.".
fn stream_chat(model: &str, messages: &[Value], opts: &Value) -> Result<Turn, String> {
    let mut body = json!({"model": model, "messages": messages, "stream": true});
    if opts.as_object().map(|o| !o.is_empty()).unwrap_or(false) {
        body["options"] = opts.clone();
    }
    let r = post("/api/chat", &body, 3600)?;
    let mut content = String::new();
    let mut thinking = false;
    let mut last = json!({});
    let mut out = std::io::stdout();
    ndjson(r, |ev| {
        if ev["done"].as_bool().unwrap_or(false) {
            last = ev;
            return Ok(false);
        }
        let m = &ev["message"];
        if let Some(t) = m["thinking"].as_str().filter(|t| !t.is_empty()) {
            if !thinking {
                thinking = true;
                let _ = writeln!(out, "\x1b[90mThinking...");
            }
            let _ = write!(out, "{}", t);
            let _ = out.flush();
        }
        if let Some(c) = m["content"].as_str().filter(|c| !c.is_empty()) {
            if thinking {
                thinking = false;
                let _ = write!(out, "\n...done thinking.\x1b[0m\n\n");
            }
            content.push_str(c);
            let _ = write!(out, "{}", c);
            let _ = out.flush();
        }
        Ok(true)
    })?;
    if thinking {
        let _ = write!(out, "\n...done thinking.\x1b[0m\n");
    }
    println!();
    Ok(Turn { content, final_ev: last })
}

fn print_stats(f: &Value) {
    let g = |k: &str| f[k].as_f64().unwrap_or(0.0);
    let rate = |n: f64, d: f64| if d > 0.0 { n / (d / 1e9) } else { 0.0 };
    eprintln!();
    eprintln!("total duration:       {:.3}s", g("total_duration") / 1e9);
    eprintln!("load duration:        {:.3}s", g("load_duration") / 1e9);
    eprintln!("prompt eval count:    {} token(s)", g("prompt_eval_count") as i64);
    eprintln!("prompt eval duration: {:.3}s", g("prompt_eval_duration") / 1e9);
    eprintln!("prompt eval rate:     {:.2} tokens/s", rate(g("prompt_eval_count"), g("prompt_eval_duration")));
    eprintln!("eval count:           {} token(s)", g("eval_count") as i64);
    eprintln!("eval duration:        {:.3}s", g("eval_duration") / 1e9);
    eprintln!("eval rate:            {:.2} tokens/s", rate(g("eval_count"), g("eval_duration")));
}

struct Session {
    turns: u64,
    tokens: f64,
    secs: f64,
}

fn session_line(s: &Session) -> String {
    if s.turns == 0 || s.tokens == 0.0 {
        return "nothing generated this session".into();
    }
    format!("{} token(s) in {} message(s), {:.2} tokens/s", s.tokens as i64, s.turns, if s.secs > 0.0 { s.tokens / s.secs } else { 0.0 })
}

fn plain_line() -> Option<String> {
    let mut s = String::new();
    match std::io::stdin().lock().read_line(&mut s) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(s.trim_end_matches(['\n', '\r']).to_string()),
    }
}

/// Raw-mode line reader. Calls `on_first_key` once at the first keystroke, so the model can start paging in while the
/// user is still typing. Returns None on EOF.
fn read_line(prompt: &str, on_first_key: &mut dyn FnMut()) -> Option<String> {
    if !std::io::stdin().is_terminal() {
        return plain_line();
    }
    match crate::sys::raw_line(prompt, on_first_key) {
        Some(r) => r,
        None => {
            print!("{}", prompt);
            let _ = std::io::stdout().flush();
            plain_line()
        }
    }
}

fn same_model(a: &str, b: &str) -> bool {
    match (crate::store::ModelName::parse(a), crate::store::ModelName::parse(b)) {
        (Ok(a), Ok(b)) => a.short() == b.short(),
        _ => false,
    }
}

fn disk_size(model: &str) -> Option<f64> {
    let tags = get_json("/api/tags").ok()?;
    tags["models"].as_array()?.iter().find(|m| jstr(m, "name").map(|n| same_model(n, model)).unwrap_or(false)).and_then(|m| m["size"].as_f64())
}

fn cmd_run(a: &[String]) -> Result<(), String> {
    let mut keep: Option<String> = None;
    let mut verbose = false;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < a.len() {
        match a[i].as_str() {
            "--keepalive" | "--keep-alive" => {
                keep = a.get(i + 1).cloned();
                i += 1;
            }
            "--verbose" => verbose = true,
            x if x.starts_with("--") => {}
            _ => positional.push(a[i].clone()),
        }
        i += 1;
    }
    if positional.is_empty() {
        return Err("missing model name".into());
    }
    let model = positional.remove(0);
    let mut prompt = positional.join(" ");
    ensure_server()?;
    let info = post_json("/api/show", &json!({"model": model}))?;
    if prompt.is_empty() && !std::io::stdin().is_terminal() {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).map_err(|e| e.to_string())?;
        prompt = s.trim().to_string();
    }
    let mut opts = json!({});
    if !prompt.is_empty() {
        let mut messages = Vec::new();
        if let Some(s) = info["system"].as_str().filter(|s| !s.is_empty()) {
            let _ = s; // the server injects the model's own system layer
        }
        messages.push(json!({"role": "user", "content": prompt}));
        let t = stream_chat(&model, &messages, &opts)?;
        if verbose {
            print_stats(&t.final_ev);
        }
        return Ok(());
    }
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return Err("no prompt given".into());
    }
    let det = &info["details"];
    println!(
        "Loading... {} · {} params · {} · {} on disk",
        model,
        det["parameter_size"].as_str().filter(|s| !s.is_empty()).unwrap_or("?"),
        det["quantization_level"].as_str().filter(|s| !s.is_empty()).unwrap_or("?"),
        disk_size(&model).map(fmt_bytes).unwrap_or_else(|| "?".into())
    );
    let mut load = json!({"model": model});
    if let Some(k) = &keep {
        load["keep_alive"] = json!(k);
    }
    let r = post_json("/api/generate", &load)?;
    let load_s = r["load_duration"].as_f64().unwrap_or(0.0) / 1e9;
    let ps = get_json("/api/ps")?;
    let me = ps["models"].as_array().and_then(|a| a.iter().find(|m| jstr(m, "name").map(|n| same_model(n, &model)).unwrap_or(false))).cloned().unwrap_or(json!({}));
    println!(
        "Loaded! {} · {} in RAM · {} decode + {} prompt threads · context {}",
        if load_s > 0.05 { format!("{:.1}s", load_s) } else { "already in memory".into() },
        fmt_bytes(me["rss"].as_f64().unwrap_or(0.0)),
        me["threads"],
        me["threads_batch"],
        me["context_length"]
    );
    println!("Chat with this model! '/exit' to exit and offload the model, '/help' to list more commands.");
    let mut messages: Vec<Value> = Vec::new();
    let mut sess = Session { turns: 0, tokens: 0.0, secs: 0.0 };
    let m2 = model.clone();
    let mut hint = move || {
        let m = m2.clone();
        std::thread::spawn(move || {
            let _ = post("/api/wake", &json!({"model": m}), 10);
        });
    };
    loop {
        let line = match read_line(">> ", &mut hint) {
            Some(l) => l,
            None => break,
        };
        let mut text = line.trim().to_string();
        if text.is_empty() {
            continue;
        }
        if text.starts_with("\"\"\"") {
            let rest = text[3..].to_string();
            if rest.len() >= 3 && rest.ends_with("\"\"\"") {
                text = rest[..rest.len() - 3].trim().to_string();
            } else {
                let mut buf = vec![rest];
                while let Some(l) = read_line("... ", &mut || {}) {
                    if l.trim_end().ends_with("\"\"\"") {
                        buf.push(l.trim_end().trim_end_matches("\"\"\"").to_string());
                        break;
                    }
                    buf.push(l);
                }
                text = buf.join("\n").trim().to_string();
            }
        }
        if text.starts_with('/') || text.starts_with("'/") {
            let t = text.trim_start_matches('\'').trim_end_matches('\'').to_string();
            let mut parts = t.split_whitespace();
            match parts.next().unwrap_or("") {
                "/exit" | "/bye" => break,
                "/clear" => {
                    messages.retain(|m| m["role"] == "system");
                    println!("Cleared session context");
                }
                "/set" => match (parts.next(), parts.next(), parts.next()) {
                    (Some("parameter"), Some(k), Some(v)) => {
                        let val: Value = v.parse::<i64>().map(|n| json!(n)).or_else(|_| v.parse::<f64>().map(|n| json!(n))).unwrap_or(json!(v));
                        opts[k] = val;
                        println!("Set parameter '{}' to '{}'", k, v);
                    }
                    (Some("system"), _, _) => {
                        let s = t.splitn(3, ' ').nth(2).unwrap_or("").to_string();
                        messages.retain(|m| m["role"] != "system");
                        messages.insert(0, json!({"role": "system", "content": s}));
                        println!("Set system message.");
                    }
                    (Some("verbose"), _, _) => {
                        verbose = true;
                        println!("Set 'verbose' mode.");
                    }
                    (Some("quiet"), _, _) => {
                        verbose = false;
                        println!("Set 'quiet' mode.");
                    }
                    _ => println!("Usage: /set parameter <name> <value> | system <text> | verbose | quiet"),
                },
                "/show" => {
                    let _ = cmd_show(&[model.clone()]);
                }
                "/stats" => println!("{}", session_line(&sess)),
                "/help" | "/?" => {
                    println!("Available Commands:\n  /set parameter NAME VALUE  set a sampling option\n  /set system TEXT           set the system message\n  /set verbose|quiet         toggle timing stats\n  /show                      show model information\n  /stats                     tokens and speed this session\n  /clear                     clear the conversation\n  /exit, /bye                offload the model and quit\n\nUse \"\"\" to begin and end a multi-line message.");
                }
                other => println!("Unknown command '{}'. Type /help for available commands.", other),
            }
            continue;
        }
        messages.push(json!({"role": "user", "content": text}));
        match stream_chat(&model, &messages, &opts) {
            Ok(t) => {
                messages.push(json!({"role": "assistant", "content": t.content}));
                sess.turns += 1;
                sess.tokens += t.final_ev["eval_count"].as_f64().unwrap_or(0.0);
                sess.secs += t.final_ev["eval_duration"].as_f64().unwrap_or(0.0) / 1e9;
                if verbose {
                    print_stats(&t.final_ev);
                }
            }
            Err(e) => {
                messages.pop();
                eprintln!("Error: {}", e);
            }
        }
    }
    println!("Offloading... {}", session_line(&sess));
    let _ = post_json("/api/generate", &json!({"model": model, "keep_alive": 0}));
    println!("Goodbye!");
    Ok(())
}
