//! `allmice connect TOOL`: give a coding tool everything it needs (address, key, model) so nothing is typed by hand.
use crate::store::list_models;
use crate::util::*;
use serde_json::{json, Map, Value};
use std::path::PathBuf;

/// Address a tool on this machine should use. Plain http: a self-signed certificate would be rejected by the tool.
fn base() -> String {
    let (host, port) = host_port();
    match host.as_str() {
        "" | "0.0.0.0" => format!("http://127.0.0.1:{}", port),
        "::" => format!("http://[::1]:{}", port),
        h if h.contains(':') => format!("http://[{}]:{}", h, port),
        h => format!("http://{}:{}", h, port),
    }
}

fn agent_ctx() -> u64 {
    env_or(&["ALLMICE_AGENT_CTX"], "32768").parse().unwrap_or(32768)
}

struct Opts {
    tool: String,
    model: Option<String>,
    key: Option<String>,
    rest: Vec<String>,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { tool: String::new(), model: None, key: None, rest: Vec::new() };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--" => {
                o.rest = args[i + 1..].to_vec();
                break;
            }
            "--model" | "-m" => {
                o.model = Some(args.get(i + 1).ok_or("--model needs a name")?.clone());
                i += 1;
            }
            "--key" => {
                o.key = Some(args.get(i + 1).ok_or("--key needs a value")?.clone());
                i += 1;
            }
            t if !t.starts_with('-') && o.tool.is_empty() => o.tool = t.to_string(),
            other => return Err(format!("unknown option: {}", other)),
        }
        i += 1;
    }
    if o.tool.is_empty() {
        return Err("usage: allmice connect opencode|claude|other [--model NAME] [--key KEY] [-- ARGS]".into());
    }
    Ok(o)
}

/// The key to hand to the tool. With no keys defined the API is open and any text works; otherwise a key of its own is
/// made for this tool (and replaced on every connect, because only hashes are stored and an old key cannot be shown).
fn key_for(tool: &str, given: &Option<String>) -> Result<(String, bool), String> {
    if let Some(k) = given {
        return Ok((k.clone(), false));
    }
    if crate::auth::has_keys() {
        return Ok((crate::auth::replace_key(&format!("connect-{}", tool))?, true));
    }
    Ok(("allmice".to_string(), false))
}

fn models(chosen: &Option<String>) -> Result<(Vec<String>, String), String> {
    let all: Vec<String> = list_models().into_iter().map(|(n, _)| n.short()).collect();
    if all.is_empty() {
        return Err("no models yet: run `allmice pull MODEL` first".into());
    }
    let model = match chosen {
        Some(m) if all.contains(m) => m.clone(),
        Some(m) => return Err(format!("model {:?} is not installed (see: allmice list)", m)),
        None => all[0].clone(), // list_models puts the most recently used or changed first
    };
    Ok((all, model))
}

fn opencode_path() -> Option<PathBuf> {
    let dir = match std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        Some(x) => PathBuf::from(x),
        None => PathBuf::from(crate::sys::home_dir()?).join(".config"),
    };
    Some(dir.join("opencode"))
}

fn opencode(o: &Opts) -> Result<(), String> {
    crate::cli::ensure_server()?;
    let (all, model) = models(&o.model)?;
    let (key, made) = key_for("opencode", &o.key)?;
    let mut ms = Map::new();
    for m in &all {
        ms.insert(m.clone(), json!({"name": m, "limit": {"context": agent_ctx(), "output": 8192}}));
    }
    // the older `provider` layout: it is fully described by opencode's published schema (the newer `providers` one is too,
    // but its runtime package name is not), and opencode still reads it
    let entry = json!({"npm": "@ai-sdk/openai-compatible", "name": "allmice", "options": {"baseURL": format!("{}/v1", base()), "apiKey": key}, "models": ms});
    let dir = opencode_path().ok_or("cannot find the home directory")?;
    let file = dir.join("opencode.json");
    let manual = |why: &str| {
        println!("{}\nAdd this under \"provider\" in your opencode config yourself:\n\"allmice\": {}", why, serde_json::to_string_pretty(&entry).unwrap_or_default());
    };
    if dir.join("opencode.jsonc").exists() {
        manual("opencode.jsonc exists (comments cannot be preserved by this tool), so nothing was changed.");
        return Ok(());
    }
    let mut cfg: Value = match std::fs::read(&file) {
        Ok(b) => match serde_json::from_slice::<Value>(&b) {
            Ok(v) if v.is_object() => v,
            _ => {
                manual(&format!("{} is not plain JSON, so nothing was changed.", file.display()));
                return Ok(());
            }
        },
        Err(_) => json!({"$schema": "https://opencode.ai/config.json"}),
    };
    if file.exists() {
        let bak = dir.join("opencode.json.allmice-bak");
        if !bak.exists() {
            std::fs::copy(&file, &bak).map_err(|e| format!("backup failed: {}", e))?;
        }
    }
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let obj = cfg.as_object_mut().ok_or("config is not an object")?;
    obj.entry("provider").or_insert_with(|| json!({}));
    if let Some(p) = obj.get_mut("provider").and_then(|p| p.as_object_mut()) {
        p.insert("allmice".into(), entry);
    }
    let set_default = !obj.contains_key("model");
    if set_default {
        obj.insert("model".into(), json!(format!("allmice/{}", model)));
    }
    write_atomic(&file, serde_json::to_string_pretty(&cfg).unwrap_or_default().as_bytes()).map_err(|e| e.to_string())?;
    println!("opencode is set up: {}", file.display());
    println!("  address {}/v1, {} models, key {}", base(), all.len(), if made { "made for opencode (stored there; only its hash is kept by allmice)" } else if o.key.is_some() { "as given" } else { "none needed (the API is open)" });
    if set_default {
        println!("  default model: allmice/{}", model);
    } else {
        println!("  your default model was left alone; pick one with /models (allmice/{} is available)", model);
    }
    println!("  backup of the old file: opencode.json.allmice-bak (kept from the first run)");
    Ok(())
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let exts: &[&str] = if cfg!(windows) { &[".exe", ".cmd", ".bat", ""] } else { &[""] };
    std::env::split_paths(&std::env::var_os("PATH")?).flat_map(|d| exts.iter().map(move |e| d.join(format!("{}{}", name, e)))).find(|p| p.is_file())
}

fn claude(o: &Opts) -> Result<(), String> {
    crate::cli::ensure_server()?;
    let (_all, model) = models(&o.model)?;
    let (key, _) = key_for("claude", &o.key)?;
    // only for the process started below: the settings of your normal Claude Code are not touched
    let env: Vec<(&str, String)> = vec![
        ("ANTHROPIC_BASE_URL", base()),
        ("ANTHROPIC_AUTH_TOKEN", key),
        ("ANTHROPIC_MODEL", model.clone()),
        ("ANTHROPIC_SMALL_FAST_MODEL", model.clone()),
        ("ANTHROPIC_DEFAULT_OPUS_MODEL", model.clone()),
        ("ANTHROPIC_DEFAULT_SONNET_MODEL", model.clone()),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL", model.clone()),
        ("CLAUDE_CODE_MAX_CONTEXT_TOKENS", agent_ctx().to_string()),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1".to_string()),
    ];
    let exe = match find_in_path("claude") {
        Some(p) => p,
        None => {
            println!("`claude` was not found in PATH. Set these in the shell that starts it:");
            for (k, v) in &env {
                println!("export {}={:?}", k, v);
            }
            return Ok(());
        }
    };
    eprintln!("allmice: starting Claude Code on {} at {} (only this run; your own Claude Code settings are unchanged)", model, base());
    let mut c = std::process::Command::new(exe);
    c.args(&o.rest).envs(env.iter().map(|(k, v)| (*k, v.as_str())));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(format!("cannot start claude: {}", c.exec()))
    }
    #[cfg(not(unix))]
    {
        let st = c.status().map_err(|e| format!("cannot start claude: {}", e))?;
        std::process::exit(st.code().unwrap_or(1));
    }
}

fn other(o: &Opts) -> Result<(), String> {
    crate::cli::ensure_server()?;
    let (all, model) = models(&o.model)?;
    let (key, made) = key_for("other", &o.key)?;
    println!("Any tool with an OpenAI-style \"custom endpoint\":");
    println!("  base URL  {}/v1", base());
    println!("  API key   {}{}", key, if made { "   (new; shown only now)" } else { "" });
    println!("  model     {}   (installed: {})", model, all.join(", "));
    println!("Ollama-style tools: base URL {} (no /v1).", base());
    println!("Anthropic-style tools: base URL {}, auth token as above.", base());
    Ok(())
}

pub fn main(args: &[String]) -> Result<(), String> {
    let o = parse(args)?;
    match o.tool.as_str() {
        "opencode" => opencode(&o),
        "claude" | "claude-code" => claude(&o),
        "other" | "hermes" | "generic" | "openai" => other(&o),
        t => Err(format!("unknown tool {:?}; use opencode, claude or other", t)),
    }
}
