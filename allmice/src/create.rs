//! Modelfile parsing and `create`: build a model manifest from a base model or a .gguf file.
use crate::pull::pull_model;
use crate::store::*;
use crate::util::*;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

pub struct Spec {
    pub from: Option<String>,
    pub params: Map<String, Value>,
    pub system: Option<String>,
    pub template: Option<String>,
    pub license: Option<String>,
    pub messages: Vec<Value>,
    pub adapters: Vec<String>,
}

fn unquote(s: &str) -> &str {
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

pub fn parse_modelfile(text: &str) -> Result<Spec, String> {
    let mut out = Spec { from: None, params: Map::new(), system: None, template: None, license: None, messages: Vec::new(), adapters: Vec::new() };
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i].trim();
        i += 1;
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (cmd, arg) = match line.split_once(char::is_whitespace) {
            Some((a, b)) => (a.to_uppercase(), b.trim_start().to_string()),
            None => (line.to_uppercase(), String::new()),
        };
        let mut arg = arg;
        if arg.starts_with("\"\"\"") {
            let body = arg[3..].to_string();
            if body.ends_with("\"\"\"") && body.len() >= 3 {
                arg = body[..body.len() - 3].to_string();
            } else {
                let mut buf = vec![body];
                while i < lines.len() {
                    let ln = lines[i];
                    i += 1;
                    let t = ln.trim_end();
                    if t.ends_with("\"\"\"") {
                        buf.push(t[..t.len() - 3].to_string());
                        break;
                    }
                    buf.push(ln.to_string());
                }
                arg = buf.join("\n");
            }
        } else {
            arg = unquote(&arg).to_string();
        }
        match cmd.as_str() {
            "FROM" => out.from = Some(arg.trim().to_string()),
            "PARAMETER" => {
                let (k, v) = arg.split_once(' ').unwrap_or((arg.as_str(), ""));
                let v = unquote(v.trim());
                let val: Value = if let Ok(n) = v.parse::<i64>() {
                    json!(n)
                } else if let Ok(f) = v.parse::<f64>() {
                    json!(f)
                } else {
                    json!(v)
                };
                if k == "stop" {
                    let e = out.params.entry("stop".to_string()).or_insert_with(|| json!([]));
                    if let Some(a) = e.as_array_mut() {
                        a.push(val);
                    }
                } else {
                    out.params.insert(k.to_string(), val);
                }
            }
            "SYSTEM" => out.system = Some(arg),
            "TEMPLATE" => out.template = Some(arg),
            "LICENSE" => out.license = Some(arg),
            "MESSAGE" => {
                let (role, content) = arg.split_once(' ').unwrap_or((arg.as_str(), ""));
                out.messages.push(json!({"role": role, "content": content.trim()}));
            }
            "ADAPTER" => out.adapters.push(arg.trim().to_string()),
            other => return Err(format!("unknown Modelfile command: {}", other)),
        }
    }
    if out.from.is_none() {
        return Err("no FROM line in Modelfile".into());
    }
    Ok(out)
}

fn put_blob_data(data: &[u8]) -> Result<Value, String> {
    let digest = format!("sha256:{}", sha256_hex(data));
    let dst = blob_path(&digest);
    if let Some(p) = dst.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    // a file of the wrong size is the leftover of an interrupted write by an older version: replace it
    if std::fs::metadata(&dst).map(|m| !m.is_file() || m.len() != data.len() as u64).unwrap_or(true) {
        write_atomic(&dst, data).map_err(|e| e.to_string())?;
    }
    Ok(json!({"digest": digest, "size": data.len()}))
}

fn put_blob_file(src: &Path) -> Result<Value, String> {
    let mut f = std::fs::File::open(src).map_err(|e| format!("{}: {}", src.display(), e))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 22];
    let mut size = 0u64;
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        size += n as u64;
    }
    let digest = format!("sha256:{}", hex(&h.finalize()));
    let dst = blob_path(&digest);
    if let Some(p) = dst.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    if std::fs::metadata(&dst).map(|m| !m.is_file() || m.len() != size).unwrap_or(true) && std::fs::hard_link(src, &dst).is_err() {
        copy_atomic(src, &dst).map_err(|e| e.to_string())?;
    }
    Ok(json!({"digest": digest, "size": size}))
}

fn with_media(mut info: Value, media: &str) -> Value {
    info["mediaType"] = json!(media);
    info
}

/// Replace (or, with `data` None, remove) the layer of kind `kind`.
fn replace_layer(layers: &mut Vec<Value>, kind: &str, data: Option<&[u8]>) -> Result<(), String> {
    let suffix = format!(".{}", kind);
    layers.retain(|l| !jstr(l, "mediaType").unwrap_or("").ends_with(&suffix));
    if let Some(d) = data {
        layers.push(with_media(put_blob_data(d)?, &format!("application/vnd.ollama.image.{}", kind)));
    }
    Ok(())
}

/// A weights or adapter file must start with the GGUF magic: a model request may not be used to copy arbitrary files
/// (keys, shell history, ...) into the model store.
fn require_gguf(path: &Path) -> Result<(), String> {
    let mut magic = [0u8; 4];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut magic)).map_err(|e| format!("{}: {}", path.display(), e))?;
    if &magic != b"GGUF" {
        return Err(format!("{}: not a GGUF file", path.display()));
    }
    Ok(())
}

/// `local` is true when the request came from this machine; only then may it name files on this machine.
pub fn create_model(raw: &str, req: &Value, local: bool, emit: &mut dyn FnMut(Value)) -> Result<(), String> {
    let name = ModelName::parse(raw)?;
    let mut spec = match jstr(req, "modelfile").filter(|s| !s.is_empty()) {
        Some(t) => Some(parse_modelfile(t)?),
        None => None,
    };
    let base_name = spec.as_ref().and_then(|s| s.from.clone()).or_else(|| jstr(req, "from").map(|s| s.to_string())).filter(|s| !s.is_empty()).ok_or("'from' is required")?;
    let mut spec = spec.take().unwrap_or(Spec { from: None, params: Map::new(), system: None, template: None, license: None, messages: Vec::new(), adapters: Vec::new() });
    if let Some(s) = jstr(req, "system") {
        spec.system = Some(s.to_string());
    }
    if let Some(s) = jstr(req, "template") {
        spec.template = Some(s.to_string());
    }
    if let Some(s) = jstr(req, "license") {
        spec.license = Some(s.to_string());
    }
    if let Some(p) = req.get("parameters").and_then(|p| p.as_object()) {
        for (k, v) in p {
            spec.params.insert(k.clone(), v.clone());
        }
    }
    if let Some(m) = req.get("messages").and_then(|m| m.as_array()).filter(|m| !m.is_empty()) {
        spec.messages = m.clone();
    }
    let mut layers: Vec<Value> = Vec::new();
    let mut config = json!({"model_format": "gguf", "model_family": "", "model_families": [], "model_type": "", "file_type": "", "renderer": "", "parser": ""});
    emit(json!({"status": "reading model metadata"}));
    let base_path = expanduser(&base_name);
    if Path::new(&base_path).is_file() {
        if !local {
            return Err("creating a model from a file path is only allowed for requests from this machine".into());
        }
        let gp = std::fs::canonicalize(&base_path).map_err(|e| e.to_string())?;
        require_gguf(&gp)?;
        let meta = read_gguf_meta(&gp)?;
        emit(json!({"status": "creating new layer sha256"}));
        let info = put_blob_file(&gp)?;
        layers.push(with_media(info, "application/vnd.ollama.image.model"));
        let arch = meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("").to_string();
        config["model_family"] = json!(arch);
        config["model_families"] = json!([arch]);
        config["model_type"] = json!(human_params(&meta));
        config["file_type"] = json!(meta.get("general.file_type").and_then(|v| v.as_i64()).map(ftype_name).unwrap_or(""));
    } else {
        let bn = ModelName::parse(&base_name)?;
        let bm = match read_manifest(&bn) {
            Some(m) => m,
            None => {
                emit(json!({"status": format!("pulling {}", base_name)}));
                pull_model(&base_name, &mut |_| true)?;
                read_manifest(&bn).ok_or_else(|| format!("model '{}' not found", base_name))?
            }
        };
        if let (Some(c), Some(bc)) = (config.as_object_mut(), model_config(&bm).as_object()) {
            for (k, v) in bc {
                c.insert(k.clone(), v.clone());
            }
        }
        const KEEP: [&str; 8] = ["model", "projector", "adapter", "template", "license", "system", "params", "messages"];
        if let Some(ls) = bm.get("layers").and_then(|l| l.as_array()) {
            for l in ls {
                let mt = jstr(l, "mediaType").unwrap_or("");
                if mt.starts_with("application/vnd.ollama.image.") && KEEP.contains(&mt.rsplit('.').next().unwrap_or("")) {
                    layers.push(json!({"mediaType": mt, "digest": l["digest"], "size": l["size"]}));
                }
            }
        }
    }
    if let Some(s) = &spec.system {
        emit(json!({"status": "creating system layer"}));
        replace_layer(&mut layers, "system", Some(s.as_bytes()))?;
    }
    if let Some(s) = &spec.template {
        replace_layer(&mut layers, "template", Some(s.as_bytes()))?;
    }
    if let Some(s) = &spec.license {
        replace_layer(&mut layers, "license", Some(s.as_bytes()))?;
    }
    if !spec.messages.is_empty() {
        replace_layer(&mut layers, "messages", Some(serde_json::to_string(&spec.messages).unwrap_or_default().as_bytes()))?;
    }
    for a in &spec.adapters {
        if !local {
            return Err("ADAPTER file paths are only allowed for requests from this machine".into());
        }
        emit(json!({"status": "creating adapter layer"}));
        let ap = std::fs::canonicalize(expanduser(a)).map_err(|e| format!("{}: {}", a, e))?;
        require_gguf(&ap)?;
        let info = put_blob_file(&ap)?;
        layers.push(with_media(info, "application/vnd.ollama.image.adapter"));
    }
    if !spec.params.is_empty() {
        let mut old = Map::new();
        for l in &layers {
            if jstr(l, "mediaType").unwrap_or("").ends_with(".params") {
                if let Some(Value::Object(o)) = jstr(l, "digest").and_then(|d| std::fs::read(blob_path(d)).ok()).and_then(|b| serde_json::from_slice(&b).ok()) {
                    old = o;
                }
            }
        }
        for (k, v) in &spec.params {
            old.insert(k.clone(), v.clone());
        }
        replace_layer(&mut layers, "params", Some(serde_json::to_string(&Value::Object(old)).unwrap_or_default().as_bytes()))?;
    }
    emit(json!({"status": "writing manifest"}));
    let cfg = put_blob_data(serde_json::to_string(&config).unwrap_or_default().as_bytes())?;
    let manifest = json!({"schemaVersion": 2, "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
                          "config": with_media(cfg, "application/vnd.docker.container.image.v1+json"), "layers": layers});
    let mp = name.manifest_path();
    if let Some(p) = mp.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    write_atomic(&mp, serde_json::to_string(&manifest).unwrap_or_default().as_bytes()).map_err(|e| e.to_string())?;
    emit(json!({"status": "success"}));
    Ok(())
}
