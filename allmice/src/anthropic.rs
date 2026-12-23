//! Anthropic Messages API (`/v1/messages`) on top of the engine's OpenAI-style chat endpoint, so tools that only speak
//! the Anthropic protocol (Claude Code) can use local models. These are pure translations; the HTTP side is in api.rs.
use serde_json::{json, Map, Value};
use std::collections::HashMap;

fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v.get(k).and_then(|x| x.as_str()).unwrap_or("")
}

/// Text of a string, or of the text blocks of an array.
fn text_of(v: &Value) -> String {
    match v {
        Value::String(t) => t.clone(),
        Value::Array(a) => a.iter().filter(|b| s(b, "type") == "text" || b.get("type").is_none()).map(|b| s(b, "text")).collect::<Vec<_>>().join("\n\n"),
        _ => String::new(),
    }
}

/// A rough prompt size (about 3 characters per token) for `count_tokens` and the first stream event; exact counts would
/// need the engine and a loaded model.
pub fn estimate_tokens(req: &Value) -> u64 {
    let mut n = 0usize;
    for k in ["system", "messages", "tools"] {
        if let Some(v) = req.get(k) {
            n += v.to_string().len();
        }
    }
    (n / 3) as u64 + 1
}

fn image_part(b: &Value) -> Option<Value> {
    let src = b.get("source")?;
    let url = match s(src, "type") {
        "base64" => format!("data:{};base64,{}", s(src, "media_type"), s(src, "data")),
        "url" => s(src, "url").to_string(),
        _ => return None,
    };
    Some(json!({"type": "image_url", "image_url": {"url": url}}))
}

fn result_text(b: &Value) -> String {
    let t = match b.get("content") {
        Some(Value::Array(a)) => a.iter().map(|x| if s(x, "type") == "image" { "[image]".to_string() } else { s(x, "text").to_string() }).collect::<Vec<_>>().join("\n"),
        Some(v) => text_of(v),
        None => String::new(),
    };
    if b.get("is_error").and_then(|e| e.as_bool()).unwrap_or(false) { format!("Error: {}", t) } else { t }
}

/// Anthropic request -> OpenAI chat request.
pub fn to_openai(req: &Value) -> Result<Value, String> {
    let mut msgs: Vec<Value> = Vec::new();
    if let Some(sys) = req.get("system") {
        let t = text_of(sys);
        if !t.is_empty() {
            msgs.push(json!({"role": "system", "content": t}));
        }
    }
    let arr = req.get("messages").and_then(|m| m.as_array()).ok_or("messages is required")?;
    for m in arr {
        let role = if s(m, "role") == "assistant" { "assistant" } else { "user" };
        match m.get("content") {
            Some(Value::String(t)) => msgs.push(json!({"role": role, "content": t})),
            Some(Value::Array(blocks)) => {
                let (mut parts, mut text, mut calls, mut results) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for b in blocks {
                    match s(b, "type") {
                        "text" => {
                            text.push(s(b, "text").to_string());
                            parts.push(json!({"type": "text", "text": s(b, "text")}));
                        }
                        "image" => {
                            if let Some(p) = image_part(b) {
                                parts.push(p);
                            }
                        }
                        "tool_use" => calls.push(json!({"id": s(b, "id"), "type": "function", "function": {"name": s(b, "name"), "arguments": b.get("input").cloned().unwrap_or(json!({})).to_string()}})),
                        "tool_result" => results.push(json!({"role": "tool", "tool_call_id": s(b, "tool_use_id"), "content": result_text(b)})),
                        _ => {} // thinking, redacted_thinking, documents: not understood by the engine
                    }
                }
                if role == "assistant" {
                    if !text.is_empty() || !calls.is_empty() {
                        let mut o = json!({"role": "assistant", "content": text.join("\n")});
                        if !calls.is_empty() {
                            o["tool_calls"] = Value::Array(calls);
                        }
                        msgs.push(o);
                    }
                } else {
                    msgs.extend(results); // tool results must directly follow the assistant message that asked for them
                    let only_text = parts.iter().all(|p| s(p, "type") == "text");
                    if !parts.is_empty() {
                        msgs.push(json!({"role": "user", "content": if only_text { Value::String(text.join("\n")) } else { Value::Array(parts) }}));
                    }
                }
            }
            _ => {}
        }
    }
    let mut out = Map::new();
    out.insert("model".into(), json!(s(req, "model")));
    out.insert("messages".into(), Value::Array(msgs));
    let stream = req.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    out.insert("stream".into(), json!(stream));
    if stream {
        out.insert("stream_options".into(), json!({"include_usage": true}));
    }
    for k in ["max_tokens", "temperature", "top_p", "top_k"] {
        if let Some(v) = req.get(k).filter(|v| !v.is_null()) {
            out.insert(k.into(), v.clone());
        }
    }
    if let Some(st) = req.get("stop_sequences").filter(|v| v.as_array().map(|a| !a.is_empty()).unwrap_or(false)) {
        out.insert("stop".into(), st.clone());
    }
    if let Some(ts) = req.get("tools").and_then(|t| t.as_array()) {
        let tools: Vec<Value> = ts
            .iter()
            .filter(|t| t.get("input_schema").is_some()) // server-side tools (web search, ...) have no schema and cannot run here
            .map(|t| json!({"type": "function", "function": {"name": s(t, "name"), "description": s(t, "description"), "parameters": t["input_schema"]}}))
            .collect();
        if !tools.is_empty() {
            out.insert("tools".into(), Value::Array(tools));
            match req.get("tool_choice").map(|c| s(c, "type")) {
                Some("any") => {
                    out.insert("tool_choice".into(), json!("required"));
                }
                Some("tool") => {
                    out.insert("tool_choice".into(), json!({"type": "function", "function": {"name": s(&req["tool_choice"], "name")}}));
                }
                Some("none") => {
                    out.insert("tool_choice".into(), json!("none"));
                }
                _ => {}
            }
        }
    }
    Ok(Value::Object(out))
}

fn stop_reason(finish: &str) -> &'static str {
    match finish {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        _ => "end_turn",
    }
}

pub fn new_id() -> String {
    let mut b = [0u8; 12];
    let _ = getrandom::getrandom(&mut b);
    format!("msg_{}", crate::store::hex(&b))
}

fn parse_args(a: &str) -> Value {
    serde_json::from_str::<Value>(a).ok().filter(|v| v.is_object()).unwrap_or_else(|| json!({}))
}

/// OpenAI chat response -> Anthropic message.
pub fn from_openai(resp: &Value, model: &str) -> Value {
    let choice = &resp["choices"][0];
    let msg = &choice["message"];
    let mut content: Vec<Value> = Vec::new();
    let text = msg.get("content").and_then(|c| c.as_str()).unwrap_or("");
    if !text.is_empty() {
        content.push(json!({"type": "text", "text": text}));
    }
    if let Some(calls) = msg.get("tool_calls").and_then(|c| c.as_array()) {
        for c in calls {
            content.push(json!({"type": "tool_use", "id": s(c, "id"), "name": s(&c["function"], "name"), "input": parse_args(s(&c["function"], "arguments"))}));
        }
    }
    if content.is_empty() {
        content.push(json!({"type": "text", "text": ""}));
    }
    let has_calls = content.iter().any(|c| s(c, "type") == "tool_use");
    let finish = if has_calls { "tool_calls" } else { s(choice, "finish_reason") };
    json!({"id": new_id(), "type": "message", "role": "assistant", "model": model, "content": content,
           "stop_reason": stop_reason(finish), "stop_sequence": null,
           "usage": {"input_tokens": resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0), "output_tokens": resp["usage"]["completion_tokens"].as_u64().unwrap_or(0)}})
}

fn ev(name: &str, data: Value) -> String {
    format!("event: {}\ndata: {}\n\n", name, data)
}

enum Open {
    None,
    Text(usize),
    Tool(usize),
}

/// Turns the engine's OpenAI stream chunks into Anthropic stream events.
pub struct StreamState {
    model: String,
    est_input: u64,
    next: usize,
    open: Open,
    tools: HashMap<u64, usize>,
    finish: String,
    usage: (u64, u64),
    emitted: bool,
}

impl StreamState {
    pub fn new(model: &str, est_input: u64) -> StreamState {
        StreamState { model: model.to_string(), est_input, next: 0, open: Open::None, tools: HashMap::new(), finish: String::new(), usage: (0, 0), emitted: false }
    }

    pub fn start(&self) -> Vec<String> {
        vec![
            ev("message_start", json!({"type": "message_start", "message": {"id": new_id(), "type": "message", "role": "assistant", "model": self.model, "content": [], "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": self.est_input, "output_tokens": 1}}})),
            ev("ping", json!({"type": "ping"})),
        ]
    }

    fn close(&mut self, out: &mut Vec<String>) {
        let idx = match self.open {
            Open::Text(i) | Open::Tool(i) => i,
            Open::None => return,
        };
        out.push(ev("content_block_stop", json!({"type": "content_block_stop", "index": idx})));
        self.open = Open::None;
    }

    pub fn on_chunk(&mut self, c: &Value) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(u) = c.get("usage").filter(|u| u.is_object()) {
            self.usage = (u["prompt_tokens"].as_u64().unwrap_or(self.usage.0), u["completion_tokens"].as_u64().unwrap_or(self.usage.1));
        }
        let choice = &c["choices"][0];
        let delta = &choice["delta"];
        if let Some(t) = delta.get("content").and_then(|t| t.as_str()).filter(|t| !t.is_empty()) {
            if !matches!(self.open, Open::Text(_)) {
                self.close(&mut out);
                let i = self.next;
                self.next += 1;
                out.push(ev("content_block_start", json!({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})));
                self.open = Open::Text(i);
            }
            if let Open::Text(i) = self.open {
                out.push(ev("content_block_delta", json!({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": t}})));
                self.emitted = true;
            }
        }
        if let Some(calls) = delta.get("tool_calls").and_then(|t| t.as_array()) {
            for tc in calls {
                let oi = tc.get("index").and_then(|i| i.as_u64()).unwrap_or(0);
                if !self.tools.contains_key(&oi) {
                    self.close(&mut out);
                    let i = self.next;
                    self.next += 1;
                    let id = if s(tc, "id").is_empty() { format!("toolu_{}", &new_id()[4..]) } else { s(tc, "id").to_string() };
                    out.push(ev("content_block_start", json!({"type": "content_block_start", "index": i, "content_block": {"type": "tool_use", "id": id, "name": s(&tc["function"], "name"), "input": {}}})));
                    self.tools.insert(oi, i);
                    self.open = Open::Tool(i);
                    self.emitted = true;
                }
                let args = s(&tc["function"], "arguments");
                if !args.is_empty() {
                    out.push(ev("content_block_delta", json!({"type": "content_block_delta", "index": self.tools[&oi], "delta": {"type": "input_json_delta", "partial_json": args}})));
                }
            }
        }
        if let Some(f) = choice.get("finish_reason").and_then(|f| f.as_str()) {
            self.finish = f.to_string();
        }
        out
    }

    pub fn finish(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.emitted {
            out.push(ev("content_block_start", json!({"type": "content_block_start", "index": self.next, "content_block": {"type": "text", "text": ""}})));
            self.open = Open::Text(self.next);
            self.next += 1;
        }
        self.close(&mut out);
        let reason = if !self.tools.is_empty() { "tool_use" } else { stop_reason(&self.finish) };
        out.push(ev("message_delta", json!({"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": null}, "usage": {"input_tokens": self.usage.0, "output_tokens": self.usage.1}})));
        out.push(ev("message_stop", json!({"type": "message_stop"})));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_translation_orders_tool_results_and_maps_tools() {
        let req = json!({"model": "m", "max_tokens": 50, "system": [{"type": "text", "text": "Be brief."}], "stream": true,
            "tools": [{"name": "read", "description": "d", "input_schema": {"type": "object"}}, {"type": "web_search_20250305", "name": "web_search"}],
            "tool_choice": {"type": "any"}, "stop_sequences": ["END"],
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}, {"type": "tool_use", "id": "t1", "name": "read", "input": {"p": "a"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "data"}]}, {"type": "text", "text": "go on"}]}]});
        let o = to_openai(&req).unwrap();
        let m = o["messages"].as_array().unwrap();
        let roles: Vec<&str> = m.iter().map(|x| x["role"].as_str().unwrap()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool", "user"]);
        assert_eq!(m[2]["tool_calls"][0]["function"]["arguments"], "{\"p\":\"a\"}");
        assert_eq!(m[3]["tool_call_id"], "t1");
        assert_eq!(m[3]["content"], "data");
        assert_eq!(o["tools"].as_array().unwrap().len(), 1);
        assert_eq!(o["tool_choice"], "required");
        assert_eq!(o["stop"][0], "END");
        assert_eq!(o["stream_options"]["include_usage"], true);
    }

    #[test]
    fn images_become_data_urls() {
        let req = json!({"model": "m", "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}, {"type": "text", "text": "what"}]}]});
        let o = to_openai(&req).unwrap();
        assert_eq!(o["messages"][0]["content"][0]["image_url"]["url"], "data:image/png;base64,AAAA");
    }

    #[test]
    fn response_translation() {
        let r = json!({"choices": [{"message": {"content": "hello", "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": "{\"x\":1}"}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}});
        let a = from_openai(&r, "m");
        assert_eq!(a["stop_reason"], "tool_use");
        assert_eq!(a["content"][0]["text"], "hello");
        assert_eq!(a["content"][1]["input"]["x"], 1);
        assert_eq!(a["usage"]["input_tokens"], 7);
        let empty = from_openai(&json!({"choices": [{"message": {"content": null}, "finish_reason": "length"}]}), "m");
        assert_eq!(empty["stop_reason"], "max_tokens");
        assert_eq!(empty["content"][0]["type"], "text");
    }

    #[test]
    fn stream_translation_text_then_tool() {
        let mut st = StreamState::new("m", 5);
        let mut all = st.start();
        for c in [
            json!({"choices": [{"delta": {"content": "He"}}]}),
            json!({"choices": [{"delta": {"content": "llo"}}]}),
            json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "read", "arguments": ""}}]}}]}),
            json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"a\":"}}]}}]}),
            json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 9, "completion_tokens": 4}}),
        ] {
            all.extend(st.on_chunk(&c));
        }
        all.extend(st.finish());
        let names: Vec<&str> = all.iter().map(|e| e.lines().next().unwrap()).collect();
        assert_eq!(
            names,
            ["event: message_start", "event: ping", "event: content_block_start", "event: content_block_delta", "event: content_block_delta", "event: content_block_stop",
             "event: content_block_start", "event: content_block_delta", "event: content_block_delta", "event: content_block_stop", "event: message_delta", "event: message_stop"]
        );
        let last = &all[all.len() - 2];
        assert!(last.contains("\"stop_reason\":\"tool_use\"") && last.contains("\"output_tokens\":4"));
        assert!(all[8].contains("\"partial_json\":\"1}\""));
    }

    #[test]
    fn empty_stream_still_has_a_block() {
        let mut st = StreamState::new("m", 1);
        let all = st.finish();
        assert_eq!(all.len(), 4);
        assert!(all[0].contains("content_block_start") && all[3].contains("message_stop"));
    }
}
