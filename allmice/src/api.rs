//! HTTP API: Ollama-compatible endpoints and the OpenAI-compatible /v1 proxy.
use crate::create::create_model;
use crate::engine::{local_agent, Engine, Manager};
use crate::http::{Req, Resp};
use crate::pull::pull_model;
use crate::store::*;
use crate::util::*;
use serde_json::{json, Map, Value};
use std::io::{BufRead, BufReader, Read};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

static MGR: OnceLock<&'static Manager> = OnceLock::new();

pub fn init_manager() -> &'static Manager {
    MGR.get_or_init(Manager::new)
}

fn mgr() -> &'static Manager {
    MGR.get().expect("manager not initialised")
}

// ----------------------------------------------------------------------------------------------------------------------
// option / request translation
// ----------------------------------------------------------------------------------------------------------------------
fn default_options(m: &Value) -> Map<String, Value> {
    let t = layer_text(m, "params");
    if t.trim().is_empty() {
        return Map::new();
    }
    match serde_json::from_str::<Value>(&t) {
        Ok(Value::Object(o)) => o,
        _ => Map::new(),
    }
}

/// Ollama option name -> llama.cpp server name. `tfs_z` has no equivalent and is dropped.
const SAMPLING_MAP: [(&str, Option<&str>); 14] = [
    ("temperature", Some("temperature")),
    ("top_p", Some("top_p")),
    ("top_k", Some("top_k")),
    ("min_p", Some("min_p")),
    ("seed", Some("seed")),
    ("repeat_penalty", Some("repeat_penalty")),
    ("presence_penalty", Some("presence_penalty")),
    ("frequency_penalty", Some("frequency_penalty")),
    ("repeat_last_n", Some("repeat_last_n")),
    ("mirostat", Some("mirostat")),
    ("mirostat_tau", Some("mirostat_tau")),
    ("mirostat_eta", Some("mirostat_eta")),
    ("typical_p", Some("typical_p")),
    ("tfs_z", None),
];

fn build_sampling(opts: &Map<String, Value>) -> Map<String, Value> {
    let mut out = Map::new();
    for (k, dst) in SAMPLING_MAP {
        if let (Some(dst), Some(v)) = (dst, opts.get(k)) {
            if !v.is_null() {
                out.insert(dst.to_string(), v.clone());
            }
        }
    }
    if let Some(n) = opts.get("num_predict").and_then(|v| v.as_i64()) {
        if n >= 0 {
            out.insert("n_predict".into(), json!(n));
        }
    }
    match opts.get("stop") {
        Some(Value::String(s)) if !s.is_empty() => {
            out.insert("stop".into(), json!([s]));
        }
        Some(Value::Array(a)) if !a.is_empty() => {
            out.insert("stop".into(), Value::Array(a.clone()));
        }
        _ => {}
    }
    out
}

fn resolve_format(fmt: Option<&Value>) -> Option<Value> {
    match fmt {
        Some(Value::String(s)) if s == "json" => Some(json!({"type": "json_object"})),
        Some(v @ Value::Object(_)) => Some(json!({"type": "json_schema", "json_schema": {"name": "output", "schema": v, "strict": true}})),
        _ => None,
    }
}

fn to_openai_messages(messages: &[Value], system: Option<&str>) -> Value {
    let mut out: Vec<Value> = Vec::new();
    if let Some(s) = system.filter(|s| !s.is_empty()) {
        out.push(json!({"role": "system", "content": s}));
    }
    for msg in messages {
        let role = jstr(msg, "role").unwrap_or("user");
        let content = jstr(msg, "content").unwrap_or("");
        let images: Vec<&Value> = msg.get("images").and_then(|i| i.as_array()).map(|a| a.iter().collect()).unwrap_or_default();
        let mut entry = json!({"role": role});
        if !images.is_empty() {
            let mut parts: Vec<Value> = Vec::new();
            if !content.is_empty() {
                parts.push(json!({"type": "text", "text": content}));
            }
            for im in images {
                if let Some(s) = im.as_str() {
                    parts.push(json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", s)}}));
                }
            }
            entry["content"] = Value::Array(parts);
        } else {
            entry["content"] = json!(content);
        }
        if let Some(tcs) = msg.get("tool_calls").and_then(|t| t.as_array()).filter(|t| !t.is_empty()) {
            let calls: Vec<Value> = tcs
                .iter()
                .enumerate()
                .map(|(i, tc)| {
                    let f = tc.get("function").cloned().unwrap_or(json!({}));
                    let args = f.get("arguments").cloned().unwrap_or(json!({}));
                    json!({"id": tc.get("id").and_then(|x| x.as_str()).map(|s| s.to_string()).unwrap_or(format!("call_{}", i)),
                           "type": "function",
                           "function": {"name": f.get("name").cloned().unwrap_or(json!("")), "arguments": serde_json::to_string(&args).unwrap_or_default()}})
                })
                .collect();
            entry["tool_calls"] = Value::Array(calls);
        }
        if role == "tool" {
            let id = jstr(msg, "tool_call_id").or_else(|| jstr(msg, "tool_name")).unwrap_or("call_0");
            entry["tool_call_id"] = json!(id);
            if let Some(n) = jstr(msg, "tool_name").filter(|n| !n.is_empty()) {
                entry["name"] = json!(n);
            }
        }
        out.push(entry);
    }
    Value::Array(out)
}

fn from_openai_tool_calls(tcs: &Value) -> Value {
    let mut out = Vec::new();
    for tc in tcs.as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
        let f = tc.get("function").cloned().unwrap_or(json!({}));
        let mut args = f.get("arguments").cloned().unwrap_or(json!({}));
        if let Some(s) = args.as_str() {
            args = if s.is_empty() { json!({}) } else { serde_json::from_str(s).unwrap_or(json!({})) };
        }
        out.push(json!({"function": {"name": f.get("name").cloned().unwrap_or(json!("")), "arguments": args}}));
    }
    Value::Array(out)
}

fn upstream_json(url: &str, payload: &Value) -> ApiResult<ureq::Response> {
    match local_agent(3600).post(url).set("Authorization", &crate::engine::engine_auth()).set("Content-Type", "application/json").send_string(&serde_json::to_string(payload).unwrap_or_default()) {
        Ok(r) => Ok(r),
        Err(ureq::Error::Status(code, resp)) => {
            let mut body = String::new();
            let _ = resp.into_reader().take(2000).read_to_string(&mut body);
            Err(ApiError::new(code, format!("engine error: {}", body.chars().take(500).collect::<String>())))
        }
        Err(e) => Err(ApiError::new(502, format!("engine unreachable: {}", e))),
    }
}

fn read_json(r: ureq::Response) -> ApiResult<Value> {
    let mut b = Vec::new();
    r.into_reader().read_to_end(&mut b).map_err(|e| ApiError::new(502, format!("engine read failed: {}", e)))?;
    serde_json::from_slice(&b).map_err(|e| ApiError::new(502, format!("engine sent invalid JSON: {}", e)))
}

/// Call `f` for every `data:` event of a server-sent-events body.
fn sse_for_each(r: ureq::Response, mut f: impl FnMut(Value) -> ApiResult<()>) -> ApiResult<()> {
    let rd = BufReader::new(r.into_reader());
    for line in rd.split(b'\n') {
        let line = line.map_err(|e| ApiError::new(502, format!("engine read failed: {}", e)))?;
        let s = String::from_utf8_lossy(&line);
        let s = s.trim();
        let data = match s.strip_prefix("data:") {
            Some(d) => d.trim(),
            None => continue,
        };
        if data == "[DONE]" {
            return Ok(());
        }
        if let Ok(v) = serde_json::from_str::<Value>(data) {
            f(v)?;
        }
    }
    Ok(())
}

fn chat_payload(model_opts: &Map<String, Value>, req: &Value, messages: Value, stream: bool, tools: Option<&Value>) -> Value {
    let mut opts = model_opts.clone();
    if let Some(o) = req.get("options").and_then(|o| o.as_object()) {
        for (k, v) in o {
            opts.insert(k.clone(), v.clone());
        }
    }
    let mut body = json!({"messages": messages, "stream": stream, "cache_prompt": true});
    let mut s = build_sampling(&opts);
    if let Some(n) = s.remove("n_predict") {
        body["max_tokens"] = n;
    }
    for (k, v) in s {
        body[k] = v;
    }
    if let Some(rf) = resolve_format(req.get("format")) {
        body["response_format"] = rf;
    }
    if let Some(t) = tools.filter(|t| !t.is_null() && t.as_array().map(|a| !a.is_empty()).unwrap_or(true)) {
        body["tools"] = t.clone();
    }
    match req.get("think") {
        None | Some(Value::Null) | Some(Value::String(_)) => {}
        Some(Value::Bool(b)) => body["chat_template_kwargs"] = json!({"enable_thinking": *b}),
        Some(other) => body["chat_template_kwargs"] = json!({"enable_thinking": !matches!(other, Value::Number(n) if n.as_f64() == Some(0.0))}),
    }
    if stream {
        body["stream_options"] = json!({"include_usage": true});
    }
    body
}

fn stats_from(t0: Instant, load_ns: i64, timings: Option<&Value>, usage: Option<&Value>) -> Map<String, Value> {
    let num = |v: Option<&Value>, k: &str| v.and_then(|x| x.get(k)).and_then(|x| x.as_f64());
    let pe = num(timings, "prompt_n").or_else(|| num(usage, "prompt_tokens")).unwrap_or(0.0) as i64;
    let ev = num(timings, "predicted_n").or_else(|| num(usage, "completion_tokens")).unwrap_or(0.0) as i64;
    let mut m = Map::new();
    m.insert("total_duration".into(), json!(t0.elapsed().as_nanos() as i64));
    m.insert("load_duration".into(), json!(load_ns));
    m.insert("prompt_eval_count".into(), json!(pe));
    m.insert("prompt_eval_duration".into(), json!((num(timings, "prompt_ms").unwrap_or(0.0) * 1e6) as i64));
    m.insert("eval_count".into(), json!(ev));
    m.insert("eval_duration".into(), json!((num(timings, "predicted_ms").unwrap_or(0.0) * 1e6) as i64));
    m
}

fn with_stats(mut base: Value, st: Map<String, Value>) -> Value {
    for (k, v) in st {
        base[k] = v;
    }
    base
}

// ----------------------------------------------------------------------------------------------------------------------
// routing
// ----------------------------------------------------------------------------------------------------------------------
pub fn route(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let _active = ActiveGuard::new(); // an idle daemon never ends while a request (a long pull, a generation) is running
    if let Err((code, msg)) = crate::auth::check(req) {
        return Err(ApiError::new(code, msg));
    }
    let (m, p) = (req.method.as_str(), req.path.as_str());
    match (m, p) {
        ("GET", "/") => resp.send(200, "text/plain; charset=utf-8", b"Allmice is running"),
        ("HEAD", "/") => resp.send(200, "text/plain; charset=utf-8", b""),
        ("GET", "/api/version") => resp.send_json(200, &json!({"version": VERSION})),
        ("GET", "/api/tags") | ("HEAD", "/api/tags") => api_tags(resp),
        ("GET", "/api/ps") => api_ps(resp),
        ("POST", "/api/show") => api_show(req, resp),
        ("POST", "/api/wake") => api_wake(req, resp),
        ("POST", "/api/generate") => api_generate(req, resp),
        ("POST", "/api/chat") => api_chat(req, resp),
        ("POST", "/api/embed") => api_embed(req, resp),
        ("POST", "/api/embeddings") => api_embeddings(req, resp),
        ("POST", "/api/pull") => api_pull(req, resp),
        ("POST", "/api/shutdown") => {
            if !req.local {
                return Err(ApiError::new(403, "only this machine may stop the server"));
            }
            STOP.store(true, std::sync::atomic::Ordering::SeqCst);
            resp.send_empty()
        }
        ("POST", "/api/push") => Err(ApiError::new(501, "push is not supported by allmice")),
        ("POST", "/api/create") => api_create(req, resp),
        ("POST", "/api/copy") => api_copy(req, resp),
        ("DELETE", "/api/delete") => api_delete(req, resp),
        ("GET", "/v1/models") => v1_models(resp),
        ("POST", "/v1/chat/completions") => v1_proxy(req, resp, "/v1/chat/completions"),
        ("POST", "/v1/completions") => v1_proxy(req, resp, "/v1/completions"),
        ("POST", "/v1/embeddings") => v1_proxy(req, resp, "/v1/embeddings"),
        ("POST", "/v1/messages") => api_messages(req, resp),
        ("POST", "/v1/messages/count_tokens") => api_count_tokens(req, resp),
        ("GET", p) if p.starts_with("/v1/models/") => v1_model(resp, &p["/v1/models/".len()..]),
        _ => Err(ApiError::new(404, "404 page not found")),
    }
}

fn body_json(req: &Req) -> ApiResult<Value> {
    if req.body.is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_slice(&req.body).map_err(|_| ApiError::new(400, "invalid JSON"))
}

fn model_req(v: &Value) -> ApiResult<String> {
    jstr(v, "model").filter(|s| !s.is_empty()).map(|s| s.to_string()).ok_or_else(|| ApiError::new(400, "model is required"))
}

fn model_or_name(v: &Value) -> Option<String> {
    jstr(v, "model").filter(|s| !s.is_empty()).or_else(|| jstr(v, "name").filter(|s| !s.is_empty())).map(|s| s.to_string())
}

fn has_images(req: &Value) -> bool {
    if req.get("images").and_then(|i| i.as_array()).map(|a| !a.is_empty()).unwrap_or(false) {
        return true;
    }
    req.get("messages").and_then(|m| m.as_array()).map(|ms| ms.iter().any(|m| m.get("images").and_then(|i| i.as_array()).map(|a| !a.is_empty()).unwrap_or(false))).unwrap_or(false)
}

fn num_ctx(req: &Value) -> Option<u64> {
    req.get("options").and_then(|o| o.get("num_ctx")).and_then(|n| n.as_u64())
}

fn keep_of(req: &Value) -> Value {
    req.get("keep_alive").cloned().unwrap_or(Value::Null)
}

fn details_of(cfg: &Value, meta: &Map<String, Value>, families_fallback_arch: bool) -> Value {
    let arch = meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let family = cfg.get("model_family").cloned().unwrap_or(json!(arch));
    let families = match cfg.get("model_families").and_then(|f| f.as_array()).filter(|f| !f.is_empty()) {
        Some(f) => Value::Array(f.clone()),
        None => {
            if families_fallback_arch {
                json!([arch])
            } else {
                json!([])
            }
        }
    };
    let psize = match cfg.get("model_type").and_then(|t| t.as_str()).filter(|t| !t.is_empty()) {
        Some(t) => t.to_string(),
        None => human_params(meta),
    };
    json!({"parent_model": "", "format": "gguf", "family": family, "families": families, "parameter_size": psize,
           "quantization_level": cfg.get("file_type").cloned().unwrap_or(json!(""))})
}

// ----------------------------------------------------------------------------------------------------------------------
// model info endpoints
// ----------------------------------------------------------------------------------------------------------------------
fn api_tags(resp: &mut Resp) -> ApiResult<()> {
    let mut models = Vec::new();
    for (name, m) in list_models() {
        let cfg = model_config(&m);
        let meta = layers_of(&m, "model").first().and_then(|l| jstr(l, "digest")).and_then(|d| read_gguf_meta(&blob_path(d)).ok()).unwrap_or_default();
        models.push(json!({"name": name.short(), "model": name.short(), "modified_at": iso_from_unix(mtime_of(&m)),
                           "size": model_size(&m), "digest": model_digest(&m), "details": details_of(&cfg, &meta, true)}));
    }
    resp.send_json(200, &json!({"models": models}))
}

fn api_wake(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let body = body_json(req)?;
    let raw = model_or_name(&body).ok_or_else(|| ApiError::new(400, "model is required"))?;
    resp.send_json(200, &json!({"model": raw, "woken": mgr().wake(&raw)}))
}

fn api_ps(resp: &mut Resp) -> ApiResult<()> {
    let mut out = Vec::new();
    for e in mgr().ps() {
        let (expires, load_ns, threads, tb, idle_drop) = {
            let st = e.st.lock().unwrap();
            (st.expires, st.load_ns, st.threads, st.threads_batch, st.idle_drop)
        };
        let exp = if expires.is_infinite() { "0001-01-01T00:00:00Z".to_string() } else { iso_from_unix(expires) };
        out.push(json!({"name": e.name, "model": e.name, "size": e.size, "digest": "", "details": {"format": "gguf"},
                        "expires_at": exp, "size_vram": 0, "context_length": e.ctx,
                        "rss": e.rss(), "load_duration": load_ns, "threads": threads, "threads_batch": tb, "idle_drop": idle_drop}));
    }
    resp.send_json(200, &json!({"models": out}))
}

fn modelfile_text(m: &Value) -> String {
    let mut lines = vec!["# Modelfile generated by allmice".to_string()];
    let from = layers_of(m, "model").first().and_then(|l| jstr(l, "digest")).map(|d| blob_path(d).display().to_string()).unwrap_or_default();
    lines.push(format!("FROM {}", from));
    let t = layer_text(m, "template");
    if !t.is_empty() {
        lines.push(format!("TEMPLATE \"\"\"{}\"\"\"", t));
    }
    let s = layer_text(m, "system");
    if !s.is_empty() {
        lines.push(format!("SYSTEM \"\"\"{}\"\"\"", s));
    }
    for (k, v) in default_options(m) {
        let items: Vec<Value> = match v {
            Value::Array(a) => a,
            other => vec![other],
        };
        for item in items {
            let t = match &item {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            lines.push(format!("PARAMETER {} {}", k, t));
        }
    }
    lines.join("\n") + "\n"
}

fn api_show(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let body = body_json(req)?;
    let raw = model_or_name(&body).ok_or_else(|| ApiError::new(400, "model is required"))?;
    let (_name, m, path) = mgr().resolve(&raw)?;
    let meta = read_gguf_meta(&path).map_err(|e| ApiError::new(500, e))?;
    let cfg = model_config(&m);
    let tmpl = meta.get("tokenizer.chat_template").and_then(|v| v.as_str()).unwrap_or("");
    let mut caps = vec!["completion"];
    if !layers_of(&m, "projector").is_empty() {
        caps.push("vision");
    }
    if tmpl.contains("tools") {
        caps.push("tools");
    }
    if tmpl.contains("think") {
        caps.push("thinking");
    }
    let opts = default_options(&m);
    let mut plines: Vec<String> = Vec::new();
    for (k, v) in &opts {
        let items: Vec<&Value> = match v {
            Value::Array(a) => a.iter().collect(),
            other => vec![other],
        };
        for item in items {
            let t = match item {
                Value::String(s) => format!("{:?}", s),
                other => other.to_string(),
            };
            plines.push(format!("{:<30} {}", k, t));
        }
    }
    let params = plines.join("\n");
    let info: Map<String, Value> = meta
        .iter()
        .filter(|(k, _)| k.starts_with("general.") || k.ends_with("context_length") || k.ends_with("embedding_length") || k.ends_with("block_count"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let template = layer_text(&m, "template");
    let mut res = json!({"license": layer_text(&m, "license"), "modelfile": modelfile_text(&m), "parameters": params,
                         "template": if template.is_empty() { "{{ .Prompt }}".to_string() } else { template },
                         "details": details_of(&cfg, &meta, false), "model_info": info, "capabilities": caps,
                         "modified_at": iso_from_unix(mtime_of(&m))});
    let sysm = layer_text(&m, "system");
    if !sysm.is_empty() {
        res["system"] = json!(sysm);
    }
    resp.send_json(200, &res)
}

// ----------------------------------------------------------------------------------------------------------------------
// generation endpoints
// ----------------------------------------------------------------------------------------------------------------------
struct Lease {
    e: Arc<Engine>,
    keep: Value,
}

impl Lease {
    fn new(raw: &str, ctx: Option<u64>, images: bool, keep: Value) -> ApiResult<Lease> {
        let e = mgr().acquire(raw, ctx, images, &keep)?;
        Ok(Lease { e, keep })
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        mgr().release(&self.e, &self.keep);
    }
}

/// Load time, reported once: on the first response after the engine started. Later requests report 0, as Ollama does.
fn load_ns(e: &Engine) -> i64 {
    let mut st = e.st.lock().unwrap();
    if st.load_reported {
        return 0;
    }
    st.load_reported = true;
    st.load_ns
}

fn finish_reason(r: &str) -> &'static str {
    if r == "length" {
        "length"
    } else {
        "stop"
    }
}

fn api_chat(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let body = body_json(req)?;
    let raw = model_req(&body)?;
    let (_n, m, _p) = mgr().resolve(&raw)?;
    let stream = jbool(&body, "stream", true);
    let msgs: Vec<Value> = body.get("messages").and_then(|m| m.as_array()).cloned().unwrap_or_default();
    if msgs.is_empty() {
        return load_only(resp, &raw, &body, "chat");
    }
    let mut pre: Vec<Value> = Vec::new();
    let sysm = layer_text(&m, "system");
    if !sysm.is_empty() && !msgs.iter().any(|x| jstr(x, "role") == Some("system")) {
        pre.push(json!({"role": "system", "content": sysm}));
    }
    let lease = Lease::new(&raw, num_ctx(&body), has_images(&body), keep_of(&body))?;
    let e = &lease.e;
    let tools = body.get("tools").filter(|t| t.as_array().map(|a| !a.is_empty()).unwrap_or(false));
    let all: Vec<Value> = pre.into_iter().chain(msgs.into_iter()).collect();
    let payload = chat_payload(&default_options(&m), &body, to_openai_messages(&all, None), stream && tools.is_none(), tools);
    let t0 = Instant::now();
    if !stream || tools.is_some() {
        let mut p = payload.clone();
        p["stream"] = json!(false);
        let d = read_json(upstream_json(&e.url("/v1/chat/completions"), &p)?)?;
        let ch = d["choices"][0].clone();
        let cm = ch.get("message").cloned().unwrap_or(json!({}));
        let mut msg = json!({"role": "assistant", "content": cm.get("content").and_then(|c| c.as_str()).unwrap_or("")});
        if let Some(r) = cm.get("reasoning_content").and_then(|r| r.as_str()).filter(|r| !r.is_empty()) {
            msg["thinking"] = json!(r);
        }
        if let Some(tc) = cm.get("tool_calls").filter(|t| t.as_array().map(|a| !a.is_empty()).unwrap_or(false)) {
            msg["tool_calls"] = from_openai_tool_calls(tc);
        }
        let fr = ch.get("finish_reason").and_then(|f| f.as_str());
        let reason = if matches!(fr, Some("tool_calls") | Some("stop") | None) { "stop" } else { "length" };
        let out = with_stats(
            json!({"model": raw, "created_at": now_iso(), "message": msg, "done_reason": reason, "done": true}),
            stats_from(t0, load_ns(e), d.get("timings"), d.get("usage")),
        );
        if stream {
            resp.start_stream("application/x-ndjson")?;
            resp.chunk_json(&out)?;
            return resp.end_stream();
        }
        return resp.send_json(200, &out);
    }
    resp.start_stream("application/x-ndjson")?;
    let (mut last_t, mut usage, mut reason) = (None::<Value>, None::<Value>, "stop");
    let r = upstream_json(&e.url("/v1/chat/completions"), &payload)?;
    sse_for_each(r, |ev| {
        if let Some(t) = ev.get("timings").filter(|t| !t.is_null()) {
            last_t = Some(t.clone());
        }
        if let Some(u) = ev.get("usage").filter(|u| !u.is_null()) {
            usage = Some(u.clone());
        }
        for ch in ev.get("choices").and_then(|c| c.as_array()).map(|a| a.as_slice()).unwrap_or(&[]) {
            let delta = ch.get("delta").cloned().unwrap_or(json!({}));
            if let Some(f) = ch.get("finish_reason").and_then(|f| f.as_str()) {
                reason = finish_reason(f);
            }
            let c = delta.get("content").and_then(|c| c.as_str()).unwrap_or("");
            let th = delta.get("reasoning_content").and_then(|c| c.as_str()).unwrap_or("");
            if !c.is_empty() || !th.is_empty() {
                let mut msg = json!({"role": "assistant", "content": c});
                if !th.is_empty() {
                    msg["thinking"] = json!(th);
                }
                resp.chunk_json(&json!({"model": raw, "created_at": now_iso(), "message": msg, "done": false}))?;
            }
        }
        Ok(())
    })?;
    let fin = with_stats(
        json!({"model": raw, "created_at": now_iso(), "message": {"role": "assistant", "content": ""}, "done_reason": reason, "done": true}),
        stats_from(t0, load_ns(e), last_t.as_ref(), usage.as_ref()),
    );
    resp.chunk_json(&fin)?;
    resp.end_stream()
}

fn api_generate(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let body = body_json(req)?;
    let raw = model_req(&body)?;
    let (_n, m, _p) = mgr().resolve(&raw)?;
    let stream = jbool(&body, "stream", true);
    let prompt = jstr(&body, "prompt").unwrap_or("").to_string();
    let suffix = jstr(&body, "suffix").filter(|s| !s.is_empty());
    if prompt.is_empty() && suffix.is_none() {
        return load_only(resp, &raw, &body, "generate");
    }
    let lease = Lease::new(&raw, num_ctx(&body), has_images(&body), keep_of(&body))?;
    let e = &lease.e;
    let t0 = Instant::now();
    let sysm = jstr(&body, "system").filter(|s| !s.is_empty()).map(|s| s.to_string()).unwrap_or_else(|| layer_text(&m, "system"));
    if jbool(&body, "raw", false) || suffix.is_some() {
        let mut p = json!({"prompt": prompt, "stream": stream, "cache_prompt": true});
        let mut opts = default_options(&m);
        if let Some(o) = body.get("options").and_then(|o| o.as_object()) {
            for (k, v) in o {
                opts.insert(k.clone(), v.clone());
            }
        }
        for (k, v) in build_sampling(&opts) {
            p[k] = v;
        }
        if let Some(rf) = resolve_format(body.get("format")) {
            if rf["type"] == "json_schema" {
                p["json_schema"] = rf["json_schema"]["schema"].clone();
            }
        }
        if stream {
            resp.start_stream("application/x-ndjson")?;
            let (mut last_t, mut stop_type) = (None::<Value>, None::<String>);
            let r = upstream_json(&e.url("/completion"), &p)?;
            sse_for_each(r, |ev| {
                if ev.get("stop").and_then(|s| s.as_bool()).unwrap_or(false) {
                    last_t = ev.get("timings").cloned();
                    stop_type = ev.get("stop_type").and_then(|s| s.as_str()).map(|s| s.to_string());
                    return Ok(());
                }
                if let Some(c) = ev.get("content").and_then(|c| c.as_str()).filter(|c| !c.is_empty()) {
                    resp.chunk_json(&json!({"model": raw, "created_at": now_iso(), "response": c, "done": false}))?;
                }
                Ok(())
            })?;
            let fin = with_stats(
                json!({"model": raw, "created_at": now_iso(), "response": "", "done": true, "done_reason": if stop_type.as_deref() == Some("limit") { "length" } else { "stop" }}),
                stats_from(t0, load_ns(e), last_t.as_ref(), None),
            );
            resp.chunk_json(&fin)?;
            return resp.end_stream();
        }
        let d = read_json(upstream_json(&e.url("/completion"), &p)?)?;
        let out = with_stats(
            json!({"model": raw, "created_at": now_iso(), "response": d.get("content").and_then(|c| c.as_str()).unwrap_or(""), "done": true,
                   "done_reason": if d.get("stop_type").and_then(|s| s.as_str()) == Some("limit") { "length" } else { "stop" }}),
            stats_from(t0, load_ns(e), d.get("timings"), None),
        );
        return resp.send_json(200, &out);
    }
    let mut user = json!({"role": "user", "content": prompt});
    if let Some(im) = body.get("images").filter(|i| i.as_array().map(|a| !a.is_empty()).unwrap_or(false)) {
        user["images"] = im.clone();
    }
    let payload = chat_payload(&default_options(&m), &body, to_openai_messages(&[user], Some(&sysm)), stream, None);
    if !stream {
        let mut p = payload.clone();
        p["stream"] = json!(false);
        let d = read_json(upstream_json(&e.url("/v1/chat/completions"), &p)?)?;
        let ch = d["choices"][0].clone();
        let cm = ch.get("message").cloned().unwrap_or(json!({}));
        let mut out = json!({"model": raw, "created_at": now_iso(), "response": cm.get("content").and_then(|c| c.as_str()).unwrap_or(""), "done": true,
                             "done_reason": finish_reason(ch.get("finish_reason").and_then(|f| f.as_str()).unwrap_or(""))});
        if let Some(r) = cm.get("reasoning_content").and_then(|r| r.as_str()).filter(|r| !r.is_empty()) {
            out["thinking"] = json!(r);
        }
        return resp.send_json(200, &with_stats(out, stats_from(t0, load_ns(e), d.get("timings"), d.get("usage"))));
    }
    resp.start_stream("application/x-ndjson")?;
    let (mut last_t, mut usage, mut reason) = (None::<Value>, None::<Value>, "stop");
    let r = upstream_json(&e.url("/v1/chat/completions"), &payload)?;
    sse_for_each(r, |ev| {
        if let Some(t) = ev.get("timings").filter(|t| !t.is_null()) {
            last_t = Some(t.clone());
        }
        if let Some(u) = ev.get("usage").filter(|u| !u.is_null()) {
            usage = Some(u.clone());
        }
        for ch in ev.get("choices").and_then(|c| c.as_array()).map(|a| a.as_slice()).unwrap_or(&[]) {
            let delta = ch.get("delta").cloned().unwrap_or(json!({}));
            if let Some(f) = ch.get("finish_reason").and_then(|f| f.as_str()) {
                reason = finish_reason(f);
            }
            let c = delta.get("content").and_then(|c| c.as_str()).unwrap_or("");
            let th = delta.get("reasoning_content").and_then(|c| c.as_str()).unwrap_or("");
            if !c.is_empty() || !th.is_empty() {
                let mut chunk = json!({"model": raw, "created_at": now_iso(), "response": c, "done": false});
                if !th.is_empty() {
                    chunk["thinking"] = json!(th);
                }
                resp.chunk_json(&chunk)?;
            }
        }
        Ok(())
    })?;
    let fin = with_stats(
        json!({"model": raw, "created_at": now_iso(), "response": "", "done": true, "done_reason": reason}),
        stats_from(t0, load_ns(e), last_t.as_ref(), usage.as_ref()),
    );
    resp.chunk_json(&fin)?;
    resp.end_stream()
}

fn load_only(resp: &mut Resp, raw: &str, req: &Value, kind: &str) -> ApiResult<()> {
    let keep = keep_of(req);
    let ka = parse_duration(&keep, mgr().default_keep);
    let mut base = json!({"model": raw, "created_at": now_iso(), "done": true});
    if ka == 0.0 {
        mgr().unload(raw);
        base["done_reason"] = json!("unload");
    } else {
        let t_load = Instant::now();
        let e = mgr().acquire(raw, num_ctx(req), false, &keep)?;
        mgr().release(&e, &keep);
        base["done_reason"] = json!("load");
        base["load_duration"] = json!(load_ns(&e));
        base["total_duration"] = json!(t_load.elapsed().as_nanos() as i64);
    }
    if kind == "chat" {
        base["message"] = json!({"role": "assistant", "content": ""});
    } else {
        base["response"] = json!("");
    }
    resp.send_json(200, &base)
}

// ----------------------------------------------------------------------------------------------------------------------
// embeddings
// ----------------------------------------------------------------------------------------------------------------------
fn embed(raw: &str, inputs: Value, keep: Value, req: &Value) -> ApiResult<(Vec<Value>, i64, i64, i64)> {
    let lease = Lease::new(raw, num_ctx(req), false, keep)?;
    let t0 = Instant::now();
    let d = read_json(upstream_json(&lease.e.url("/v1/embeddings"), &json!({"input": inputs, "model": raw}))?)?;
    let mut items: Vec<Value> = d.get("data").and_then(|x| x.as_array()).cloned().unwrap_or_default();
    items.sort_by_key(|x| x.get("index").and_then(|i| i.as_i64()).unwrap_or(0));
    let mut vecs = Vec::new();
    for item in items {
        let v: Vec<f64> = item.get("embedding").and_then(|e| e.as_array()).map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let n = if n == 0.0 { 1.0 } else { n };
        vecs.push(Value::Array(v.iter().map(|x| json!(x / n)).collect()));
    }
    let ntok = d.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(|t| t.as_i64()).unwrap_or(0);
    Ok((vecs, ntok, t0.elapsed().as_nanos() as i64, load_ns(&lease.e)))
}

fn api_embed(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let body = body_json(req)?;
    let raw = model_req(&body)?;
    let inp = body.get("input").filter(|i| !i.is_null()).ok_or_else(|| ApiError::new(400, "input is required"))?;
    let inputs = if inp.is_string() { json!([inp]) } else { inp.clone() };
    let (vecs, ntok, total, load) = embed(&raw, inputs, keep_of(&body), &body)?;
    resp.send_json(200, &json!({"model": raw, "embeddings": vecs, "total_duration": total, "load_duration": load, "prompt_eval_count": ntok}))
}

fn api_embeddings(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let body = body_json(req)?;
    let raw = model_req(&body)?;
    let (vecs, _, _, _) = embed(&raw, json!([jstr(&body, "prompt").unwrap_or("")]), keep_of(&body), &body)?;
    resp.send_json(200, &json!({"embedding": vecs.into_iter().next().unwrap_or(json!([]))}))
}

// ----------------------------------------------------------------------------------------------------------------------
// model management
// ----------------------------------------------------------------------------------------------------------------------
fn api_pull(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let body = body_json(req)?;
    let raw = model_or_name(&body).ok_or_else(|| ApiError::new(400, "model is required"))?;
    if jbool(&body, "stream", true) {
        resp.start_stream("application/x-ndjson")?;
        let mut gone = false;
        let r = pull_model(&raw, &mut |ev| {
            if resp.chunk_json(&ev).is_err() {
                gone = true;
                return false;
            }
            true
        });
        if gone {
            return Err(ApiError::new(0, ""));
        }
        if let Err(e) = r {
            resp.chunk_json(&json!({"error": e}))?;
        }
        resp.end_stream()
    } else {
        pull_model(&raw, &mut |_| true).map_err(|e| ApiError::new(500, e))?;
        resp.send_json(200, &json!({"status": "success"}))
    }
}

fn api_copy(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let body = body_json(req)?;
    let src = ModelName::parse(jstr(&body, "source").unwrap_or("")).map_err(|e| ApiError::new(400, e))?;
    let dst = ModelName::parse(jstr(&body, "destination").unwrap_or("")).map_err(|e| ApiError::new(400, e))?;
    if !src.manifest_path().is_file() {
        return Err(ApiError::new(404, format!("model '{}' not found", jstr(&body, "source").unwrap_or(""))));
    }
    if let Some(p) = dst.manifest_path().parent() {
        std::fs::create_dir_all(p).map_err(|e| ApiError::new(500, e.to_string()))?;
    }
    copy_atomic(&src.manifest_path(), &dst.manifest_path()).map_err(|e| ApiError::new(500, e.to_string()))?;
    resp.send_empty()
}

fn api_delete(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let body = body_json(req)?;
    let raw = model_or_name(&body).unwrap_or_default();
    let name = ModelName::parse(&raw).map_err(|e| ApiError::new(400, e))?;
    let m = read_manifest(&name).ok_or_else(|| ApiError::new(404, format!("model '{}' not found", raw)))?;
    mgr().unload(&raw);
    let mp = name.manifest_path();
    std::fs::remove_file(&mp).map_err(|e| ApiError::new(500, e.to_string()))?;
    let mut d = mp.parent().map(|p| p.to_path_buf());
    for _ in 0..3 {
        match d {
            Some(dir) if std::fs::remove_dir(&dir).is_ok() => d = dir.parent().map(|p| p.to_path_buf()),
            _ => break,
        }
    }
    let mut used = std::collections::HashSet::new();
    for (_, other) in list_models() {
        if let Some(ls) = other.get("layers").and_then(|l| l.as_array()) {
            for l in ls {
                if let Some(dg) = jstr(l, "digest") {
                    used.insert(dg.to_string());
                }
            }
        }
        if let Some(dg) = other.get("config").and_then(|c| jstr(c, "digest")) {
            used.insert(dg.to_string());
        }
    }
    let mut all: Vec<Value> = m.get("layers").and_then(|l| l.as_array()).cloned().unwrap_or_default();
    if let Some(c) = m.get("config") {
        all.push(c.clone());
    }
    for l in all {
        if let Some(dg) = jstr(&l, "digest") {
            if !used.contains(dg) {
                let _ = std::fs::remove_file(blob_path(dg));
            }
        }
    }
    resp.send_empty()
}

fn api_create(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let body = body_json(req)?;
    let raw = model_or_name(&body).ok_or_else(|| ApiError::new(400, "model is required"))?;
    let stream = jbool(&body, "stream", true);
    let mut events: Vec<Value> = Vec::new();
    let r = create_model(&raw, &body, req.local, &mut |ev| events.push(ev));
    if let Err(msg) = r {
        if stream {
            resp.start_stream("application/x-ndjson")?;
            for ev in &events {
                resp.chunk_json(ev)?;
            }
            resp.chunk_json(&json!({"error": msg}))?;
            return resp.end_stream();
        }
        return Err(ApiError::new(400, msg));
    }
    if stream {
        resp.start_stream("application/x-ndjson")?;
        for ev in &events {
            resp.chunk_json(ev)?;
        }
        resp.end_stream()
    } else {
        resp.send_json(200, &json!({"status": "success"}))
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// OpenAI compatible
// ----------------------------------------------------------------------------------------------------------------------
fn v1_models(resp: &mut Resp) -> ApiResult<()> {
    let data: Vec<Value> = list_models().iter().map(|(n, m)| json!({"id": n.short(), "object": "model", "created": mtime_of(m) as i64, "owned_by": "library"})).collect();
    resp.send_json(200, &json!({"object": "list", "data": data}))
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let hexval = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hexval(b[i + 1]), hexval(b[i + 2])) {
                out.push(h * 16 + l);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

fn v1_model(resp: &mut Resp, mid: &str) -> ApiResult<()> {
    let mid = percent_decode(mid);
    let name = ModelName::parse(&mid).map_err(|e| ApiError::new(400, e))?;
    let m = read_manifest(&name).ok_or_else(|| ApiError::new(404, format!("model '{}' not found", mid)))?;
    resp.send_json(200, &json!({"id": name.short(), "object": "model", "created": mtime_of(&m) as i64, "owned_by": "library"}))
}

/// Everything a chat or completion request needs before it goes to the engine: the model is resolved and loaded
/// (`ctx` asks for a context size), the model's default sampling options and system layer are applied.
fn v1_prepare(body_in: &Value, path: &str, ctx: Option<u64>) -> ApiResult<(Lease, Value, bool)> {
    let raw = model_req(body_in)?;
    let (_n, m, _p) = mgr().resolve(&raw)?;
    let stream = jbool(body_in, "stream", false);
    let has_img = body_in
        .get("messages")
        .and_then(|ms| ms.as_array())
        .map(|ms| ms.iter().any(|x| x.get("content").and_then(|c| c.as_array()).map(|parts| parts.iter().any(|p| jstr(p, "type") == Some("image_url"))).unwrap_or(false)))
        .unwrap_or(false);
    let lease = Lease::new(&raw, ctx, has_img, Value::Null)?;
    let mut body = body_in.clone();
    body["cache_prompt"] = json!(true);
    for (k, v) in default_options(&m) {
        if let Some((_, Some(dst))) = SAMPLING_MAP.iter().find(|(name, _)| *name == k) {
            if body.get(&k).is_none() {
                body[*dst] = v;
            }
        }
    }
    if path == "/v1/chat/completions" {
        let sysm = layer_text(&m, "system");
        let msgs: Vec<Value> = body.get("messages").and_then(|m| m.as_array()).cloned().unwrap_or_default();
        if !sysm.is_empty() && !msgs.iter().any(|x| jstr(x, "role") == Some("system")) {
            let mut all = vec![json!({"role": "system", "content": sysm})];
            all.extend(msgs);
            body["messages"] = Value::Array(all);
        }
    }
    Ok((lease, body, stream))
}

fn v1_proxy(req: &Req, resp: &mut Resp, path: &str) -> ApiResult<()> {
    let body_in = body_json(req)?;
    let (lease, body, stream) = v1_prepare(&body_in, path, None)?;
    let r = upstream_json(&lease.e.url(path), &body)?;
    if stream {
        resp.start_stream("text/event-stream")?;
        let mut rd = BufReader::new(r.into_reader());
        let mut line = Vec::new();
        loop {
            line.clear();
            let n = rd.read_until(b'\n', &mut line).map_err(|e| ApiError::new(502, format!("engine read failed: {}", e)))?;
            if n == 0 {
                break;
            }
            resp.chunk(&line)?;
        }
        resp.end_stream()
    } else {
        let mut data = Vec::new();
        r.into_reader().read_to_end(&mut data).map_err(|e| ApiError::new(502, format!("engine read failed: {}", e)))?;
        resp.send(200, "application/json; charset=utf-8", &data)
    }
}

/// Context size for Anthropic-style requests: coding agents send tens of thousands of tokens of instructions and tool
/// definitions before the first question, so the default 4096 would reject them.
fn agent_ctx() -> u64 {
    env_or(&["ALLMICE_AGENT_CTX"], "32768").parse().unwrap_or(32768)
}

fn anthropic_error(code: u16, msg: &str) -> Value {
    let ty = match code {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        _ => "api_error",
    };
    json!({"type": "error", "error": {"type": ty, "message": msg}})
}

fn api_messages(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    match messages_inner(req, resp) {
        Err(e) if e.code != 0 && !resp.started => resp.send_json(e.code, &anthropic_error(e.code, &e.msg)),
        other => other,
    }
}

fn messages_inner(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let body_in = body_json(req)?;
    let model = model_req(&body_in)?;
    let oa = crate::anthropic::to_openai(&body_in).map_err(|e| ApiError::new(400, e))?;
    let (lease, body, stream) = v1_prepare(&oa, "/v1/chat/completions", Some(agent_ctx()))?;
    let r = upstream_json(&lease.e.url("/v1/chat/completions"), &body)?;
    if !stream {
        let d = read_json(r)?;
        return resp.send_json(200, &crate::anthropic::from_openai(&d, &model));
    }
    resp.start_stream("text/event-stream")?;
    let mut st = crate::anthropic::StreamState::new(&model, crate::anthropic::estimate_tokens(&body_in));
    for e in st.start() {
        resp.chunk(e.as_bytes())?;
    }
    sse_for_each(r, |c| {
        for e in st.on_chunk(&c) {
            resp.chunk(e.as_bytes())?;
        }
        Ok(())
    })?;
    for e in st.finish() {
        resp.chunk(e.as_bytes())?;
    }
    resp.end_stream()
}

fn api_count_tokens(req: &Req, resp: &mut Resp) -> ApiResult<()> {
    let body = body_json(req)?;
    resp.send_json(200, &json!({"input_tokens": crate::anthropic::estimate_tokens(&body)}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_decode_never_panics_and_decodes() {
        assert_eq!(percent_decode("a%2Fb"), "a/b");
        assert_eq!(percent_decode("%41%42"), "AB");
        assert_eq!(percent_decode("100%"), "100%");
        assert_eq!(percent_decode("%"), "%");
        assert_eq!(percent_decode("%zz"), "%zz");
        assert_eq!(percent_decode("%a€"), "%a€");
        assert_eq!(percent_decode("€%€€"), "€%€€");
        assert_eq!(percent_decode("%E2%82%AC"), "€");
        assert_eq!(percent_decode(""), "");
    }
}
