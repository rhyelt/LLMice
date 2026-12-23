//! Model names, the Ollama-compatible model store, and GGUF header metadata.
use crate::util::*;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct ModelName {
    pub host: String,
    pub ns: String,
    pub name: String,
    pub tag: String,
}

impl ModelName {
    pub fn parse(raw: &str) -> Result<ModelName, String> {
        let raw = raw.trim();
        let (mut host, mut ns, mut tag) = (REGISTRY.to_string(), "library".to_string(), "latest".to_string());
        let mut rest = raw.to_string();
        if let Some((a, _)) = rest.clone().split_once('@') {
            rest = a.to_string();
        }
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() >= 3 {
            host = parts[0].to_string();
            ns = parts[1].to_string();
            rest = parts[2..].join("/");
        } else if parts.len() == 2 {
            if parts[0].contains('.') || parts[0].contains(':') || parts[0] == "localhost" {
                host = parts[0].to_string();
                rest = parts[1].to_string();
            } else {
                ns = parts[0].to_string();
                rest = parts[1].to_string();
            }
        }
        if let Some((a, b)) = rest.clone().rsplit_once(':') {
            rest = a.to_string();
            tag = b.to_string();
        }
        // every part becomes a directory or file name under the models directory, so none may escape it
        let ok_part = |p: &str, extra: &[char]| {
            !p.is_empty() && p.len() <= 255 && !p.chars().all(|c| c == '.') && p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+') || extra.contains(&c))
        };
        if !ok_part(&host, &[':']) || !ok_part(&ns, &[]) || !ok_part(&rest, &[]) || !ok_part(&tag, &[]) {
            return Err(format!("invalid model name: {:?}", raw));
        }
        Ok(ModelName { host, ns, name: rest, tag })
    }

    pub fn short(&self) -> String {
        let mut s = if self.ns == "library" && self.host == REGISTRY { self.name.clone() } else { format!("{}/{}", self.ns, self.name) };
        if self.host != REGISTRY {
            s = format!("{}/{}", self.host, s);
        }
        format!("{}:{}", s, self.tag)
    }

    pub fn manifest_path(&self) -> PathBuf {
        Path::new(models_dir()).join("manifests").join(&self.host).join(&self.ns).join(&self.name).join(&self.tag)
    }
}

/// `sha256:` followed by 64 lowercase hex digits: the only digest form that may name a file.
pub fn valid_digest(d: &str) -> bool {
    d.strip_prefix("sha256:").map(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))).unwrap_or(false)
}

pub fn blob_path(digest: &str) -> PathBuf {
    // a digest from a registry or a manifest is data, not a path: anything else maps to a name that never exists
    let name = if valid_digest(digest) { digest.replace(':', "-") } else { "invalid-digest".to_string() };
    Path::new(models_dir()).join("blobs").join(name)
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex(&h.finalize())
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{:02x}", x)).collect()
}

fn mtime_secs(p: &Path) -> f64 {
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Manifest JSON plus `_raw_digest` (sha256 of the file) and `_mtime`.
pub fn read_manifest(name: &ModelName) -> Option<Value> {
    let p = name.manifest_path();
    let raw = std::fs::read(&p).ok()?;
    let mut m: Value = serde_json::from_slice(&raw).ok()?;
    let obj = m.as_object_mut()?;
    obj.insert("_raw_digest".into(), json!(format!("sha256:{}", sha256_hex(&raw))));
    obj.insert("_mtime".into(), json!(mtime_secs(&p)));
    Some(m)
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk_files(&p, out);
            } else {
                out.push(p);
            }
        }
    }
}

pub fn list_models() -> Vec<(ModelName, Value)> {
    let root = Path::new(models_dir()).join("manifests");
    let mut files = Vec::new();
    walk_files(&root, &mut files);
    let mut out = Vec::new();
    for f in files {
        let rel: Vec<String> = match f.strip_prefix(&root) {
            Ok(r) => r.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect(),
            Err(_) => continue,
        };
        if rel.len() < 4 {
            continue;
        }
        let (host, ns, tag) = (&rel[0], &rel[1], &rel[rel.len() - 1]);
        let nm = rel[2..rel.len() - 1].join("/");
        if let Ok(name) = ModelName::parse(&format!("{}/{}/{}:{}", host, ns, nm, tag)) {
            if let Some(m) = read_manifest(&name) {
                out.push((name, m));
            }
        }
    }
    out.sort_by(|a, b| mtime_of(&b.1).partial_cmp(&mtime_of(&a.1)).unwrap_or(std::cmp::Ordering::Equal));
    out
}

pub fn mtime_of(m: &Value) -> f64 {
    m.get("_mtime").and_then(|x| x.as_f64()).unwrap_or(0.0)
}

pub fn layers_of(m: &Value, mediatype: &str) -> Vec<Value> {
    let want = format!("application/vnd.ollama.image.{}", mediatype);
    m.get("layers")
        .and_then(|l| l.as_array())
        .map(|a| a.iter().filter(|l| jstr(l, "mediaType") == Some(want.as_str())).cloned().collect())
        .unwrap_or_default()
}

pub fn layer_text(m: &Value, mediatype: &str) -> String {
    let ls = layers_of(m, mediatype);
    match ls.first().and_then(|l| jstr(l, "digest")) {
        Some(d) => std::fs::read(blob_path(d)).map(|b| String::from_utf8_lossy(&b).to_string()).unwrap_or_default(),
        None => String::new(),
    }
}

pub fn model_digest(m: &Value) -> String {
    if let Some(ls) = m.get("layers").and_then(|l| l.as_array()) {
        for l in ls {
            if jstr(l, "mediaType") == Some("application/vnd.docker.distribution.manifest.v2+json") {
                if let Some(d) = jstr(l, "digest") {
                    return d.split(':').nth(1).unwrap_or("").to_string();
                }
            }
        }
    }
    jstr(m, "_raw_digest").unwrap_or("").split(':').nth(1).unwrap_or("").to_string()
}

pub fn model_size(m: &Value) -> u64 {
    let layers: u64 = m.get("layers").and_then(|l| l.as_array()).map(|a| a.iter().map(|l| l.get("size").and_then(|s| s.as_u64()).unwrap_or(0)).sum()).unwrap_or(0);
    layers + m.get("config").and_then(|c| c.get("size")).and_then(|s| s.as_u64()).unwrap_or(0)
}

pub fn model_config(m: &Value) -> Value {
    m.get("config")
        .and_then(|c| jstr(c, "digest"))
        .and_then(|d| std::fs::read(blob_path(d)).ok())
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_else(|| json!({}))
}

// ----------------------------------------------------------------------------------------------------------------------
// GGUF header metadata
// ----------------------------------------------------------------------------------------------------------------------
fn gguf_keep(k: &str) -> bool {
    k.starts_with("general.")
        || k == "tokenizer.chat_template"
        || k == "tokenizer.ggml.model"
        || [".context_length", ".embedding_length", ".block_count", ".attention.head_count", ".attention.head_count_kv", ".pooling_type", ".expert_count"]
            .iter()
            .any(|s| k.ends_with(s) && k.len() > s.len())
}

fn scalar_size(t: u32) -> Option<usize> {
    match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn read_scalar<R: Read>(r: &mut R, t: u32) -> std::io::Result<Value> {
    let mut b = [0u8; 8];
    let n = scalar_size(t).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "bad gguf type"))?;
    r.read_exact(&mut b[..n])?;
    Ok(match t {
        0 => json!(b[0]),
        1 => json!(b[0] as i8),
        2 => json!(u16::from_le_bytes([b[0], b[1]])),
        3 => json!(i16::from_le_bytes([b[0], b[1]])),
        4 => json!(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        5 => json!(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        6 => json!(f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64),
        7 => json!(b[0] != 0),
        10 => json!(u64::from_le_bytes(b)),
        11 => json!(i64::from_le_bytes(b)),
        _ => json!(f64::from_le_bytes(b)),
    })
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn invalid(msg: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg.to_string())
}

/// Longest string a kept metadata value may have (the biggest real one is a chat template of some KB).
const MAX_KEPT_STRING: u64 = 16 << 20;

/// Skip `n` bytes. A size taken from the file is never trusted as an offset: one above i64::MAX would seek backwards.
fn skip(r: &mut BufReader<File>, n: u64) -> std::io::Result<()> {
    r.seek_relative(i64::try_from(n).map_err(|_| invalid("gguf length out of range"))?)
}

fn read_value(r: &mut BufReader<File>, t: u32, keep: bool) -> std::io::Result<Option<Value>> {
    if scalar_size(t).is_some() {
        return Ok(Some(read_scalar(r, t)?));
    }
    if t == 8 {
        let n = read_u64(r)?;
        if keep {
            if n > MAX_KEPT_STRING {
                return Err(invalid("gguf string too long"));
            }
            let mut buf = vec![0u8; n as usize];
            r.read_exact(&mut buf)?;
            return Ok(Some(Value::String(String::from_utf8_lossy(&buf).to_string())));
        }
        skip(r, n)?;
        return Ok(None);
    }
    if t == 9 {
        let et = read_u32(r)?;
        let n = read_u64(r)?;
        if let Some(sz) = scalar_size(et) {
            if keep && n <= 64 {
                let mut v = Vec::new();
                for _ in 0..n {
                    v.push(read_scalar(r, et)?);
                }
                return Ok(Some(Value::Array(v)));
            }
            skip(r, (sz as u64).checked_mul(n).ok_or_else(|| invalid("gguf array too large"))?)?;
            return Ok(None);
        }
        for _ in 0..n {
            read_value(r, et, false)?;
        }
        return Ok(None);
    }
    Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("bad gguf type {}", t)))
}

pub fn read_gguf_meta(path: &Path) -> Result<Map<String, Value>, String> {
    let size = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    let key = &sha256_hex(format!("{}:{}", path.display(), size).as_bytes())[..40];
    let cp = Path::new(cache_dir()).join(format!("gguf-{}.json", key));
    if let Ok(b) = std::fs::read(&cp) {
        if let Ok(Value::Object(m)) = serde_json::from_slice(&b) {
            return Ok(m);
        }
    }
    let f = File::open(path).map_err(|e| e.to_string())?;
    let mut r = BufReader::with_capacity(1 << 20, f);
    let mut meta = Map::new();
    let res: std::io::Result<()> = (|| {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a GGUF file"));
        }
        read_u32(&mut r)?;
        read_u64(&mut r)?;
        let nkv = read_u64(&mut r)?;
        for _ in 0..nkv {
            let kn = read_u64(&mut r)?;
            if kn > (1 << 16) {
                return Err(invalid("gguf key too long"));
            }
            let mut kb = vec![0u8; kn as usize];
            r.read_exact(&mut kb)?;
            let k = String::from_utf8_lossy(&kb).to_string();
            let t = read_u32(&mut r)?;
            let keep = gguf_keep(&k);
            let v = read_value(&mut r, t, keep)?;
            if keep {
                if let Some(v) = v {
                    meta.insert(k, v);
                }
            }
        }
        Ok(())
    })();
    res.map_err(|e| format!("{}: {}", path.display(), e))?;
    let _ = std::fs::create_dir_all(cache_dir());
    let _ = write_atomic(&cp, &serde_json::to_vec(&Value::Object(meta.clone())).unwrap_or_default());
    Ok(meta)
}

pub fn human_params(meta: &Map<String, Value>) -> String {
    let n = match meta.get("general.parameter_count").and_then(|v| v.as_f64()) {
        Some(n) if n > 0.0 => n,
        _ => return String::new(),
    };
    for (div, suf) in [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")] {
        if n >= div {
            let v = n / div;
            return if v < 100.0 { format!("{:.1}{}", v, suf).replace(&format!(".0{}", suf), suf) } else { format!("{}{}", v as u64, suf) };
        }
    }
    format!("{}", n as u64)
}

pub fn ftype_name(n: i64) -> &'static str {
    match n {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        32 => "BF16",
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_model_names_parse() {
        for n in [
            "gemma4:e4b", "qwen3.5:4b", "smollm2:135M", "llama3", "user/model", "user/model:Q4_K_M", "hf.co/user/model:Q4_K_M",
            "registry.ollama.ai/library/llama3:8b", "localhost:5000/ns/m:t", "host.io:8080/a/b-c_d.e:v1+x",
        ] {
            assert!(ModelName::parse(n).is_ok(), "{} should parse", n);
        }
        let m = ModelName::parse("hf.co/user/model:Q4_K_M").unwrap();
        assert_eq!((m.host.as_str(), m.ns.as_str(), m.name.as_str(), m.tag.as_str()), ("hf.co", "user", "model", "Q4_K_M"));
    }

    #[test]
    fn names_cannot_leave_the_models_directory() {
        for n in [
            "", "..", "a/b/../../../../tmp/zz", "x:../../../../tmp/zz", "../../etc/passwd", "h.io/../../ns/n:t", "a/b/c%00:t", "a\\b:t",
            "a b", "model:", "/abs/path", "a/b/c/d/e", "x:..", "host/./n:t",
        ] {
            let r = ModelName::parse(n);
            assert!(r.is_err(), "{:?} must be rejected, got {:?}", n, r);
        }
    }

    #[test]
    fn only_full_sha256_digests_name_files() {
        let good = format!("sha256:{}", "ab".repeat(32));
        assert!(valid_digest(&good));
        for d in ["", "sha256:", "sha256:abc", "../../x", "sha256:../../../../../../../../../../../../../../../../../../../../x", &good.to_uppercase(), &format!("{}/", good)] {
            assert!(!valid_digest(d), "{:?}", d);
        }
        assert!(blob_path("../../x").ends_with("blobs/invalid-digest"));
        assert!(blob_path(&good).ends_with(format!("blobs/sha256-{}", "ab".repeat(32))));
    }
}

#[cfg(test)]
mod gguf_tests {
    use super::*;

    fn le32(v: u32) -> Vec<u8> { v.to_le_bytes().to_vec() }
    fn le64(v: u64) -> Vec<u8> { v.to_le_bytes().to_vec() }
    fn key(k: &str) -> Vec<u8> { [le64(k.len() as u64), k.as_bytes().to_vec()].concat() }

    /// A GGUF header with one key/value pair whose payload is whatever the test builds.
    fn crafted(name: &str, body: Vec<u8>) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("allmice-gguf-{}-{}.gguf", std::process::id(), name));
        let mut b = b"GGUF".to_vec();
        b.extend(le32(3));
        b.extend(le64(0)); // tensors
        b.extend(le64(1)); // one key
        b.extend(body);
        std::fs::write(&p, b).unwrap();
        p
    }

    #[test]
    fn hostile_headers_fail_cleanly_instead_of_crashing() {
        // a string of 2^64-1 bytes in a key that is kept, an array whose byte size overflows, a negative-looking skip
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("hugestr", [key("general.name"), le32(8), le64(u64::MAX)].concat()),
            ("hugestr2", [key("general.name"), le32(8), le64(1 << 40)].concat()),
            ("skipstr", [key("tokenizer.chat_template"), le32(8), le64(u64::MAX - 5)].concat()),
            ("hugearr", [key("tokenizer.ggml.tokens"), le32(9), le32(4), le64(u64::MAX)].concat()),
            ("hugearr8", [key("tokenizer.ggml.scores"), le32(9), le32(10), le64(1 << 62)].concat()),
            ("strarr", [key("tokenizer.ggml.merges"), le32(9), le32(8), le64(u64::MAX)].concat()),
        ];
        for (name, body) in cases {
            let p = crafted(name, body);
            let r = std::panic::catch_unwind(|| read_gguf_meta(&p));
            let _ = std::fs::remove_file(&p);
            assert!(matches!(r, Ok(Err(_))), "{}: must be an error, not a panic or success: {:?}", name, r.map(|x| x.map(|m| m.len())));
        }
    }

    #[test]
    fn a_normal_small_file_still_reads() {
        let p = crafted("ok", [key("general.name"), le32(8), le64(3), b"abc".to_vec()].concat());
        let m = read_gguf_meta(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(m.get("general.name").and_then(|v| v.as_str()), Some("abc"));
    }
}
