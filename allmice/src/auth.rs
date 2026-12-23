//! Local API keys. `allmice key new` makes a key and stores only its SHA-256, so there is no account and no remote
//! service: paste the key into any client that asks for an API key and it is sent as `Authorization: Bearer KEY`.
//! With no key created the API stays open (as Ollama is); with at least one key every request needs one.
use crate::http::Req;
use crate::store::{hex, sha256_hex};
use crate::util::*;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::SystemTime;

/// Set by the daemon when it listens on a loopback address: then the Host header must be a loopback name too, which stops
/// DNS-rebinding pages from reaching an open API.
pub static LOOPBACK: AtomicBool = AtomicBool::new(false);

struct Cache {
    mtime: Option<SystemTime>,
    hashes: Vec<[u8; 32]>,
}

static CACHE: Mutex<Cache> = Mutex::new(Cache { mtime: None, hashes: Vec::new() });

fn keys_path() -> PathBuf {
    PathBuf::from(crate::sys::config_dir()).join("keys.json")
}

fn client_key_path() -> PathBuf {
    PathBuf::from(crate::sys::config_dir()).join("client.key")
}

fn load_entries() -> Vec<Value> {
    std::fs::read(keys_path()).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).and_then(|v| v.get("keys").and_then(|k| k.as_array().cloned())).unwrap_or_default()
}

fn save_entries(keys: &[Value]) -> Result<(), String> {
    let dir = PathBuf::from(crate::sys::config_dir());
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {}", dir.display(), e))?;
    write_private(&keys_path(), serde_json::to_string_pretty(&json!({"keys": keys})).unwrap_or_default().as_bytes())
}

/// Write a file only the owner can read, through a temporary file so a crash never leaves half a key list.
pub fn write_private(path: &PathBuf, data: &[u8]) -> Result<(), String> {
    use std::io::Write;
    let tmp = path.with_extension("tmp");
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    let mut f = o.open(&tmp).map_err(|e| format!("{}: {}", tmp.display(), e))?;
    f.write_all(data).map_err(|e| e.to_string())?;
    drop(f);
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

fn from_hex(h: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap_or(0);
    }
    out
}

fn hash_of(token: &str) -> [u8; 32] {
    from_hex(&sha256_hex(token.as_bytes()))
}

/// The accepted key hashes, reloaded when the key file changes so `allmice key new` needs no restart.
fn hashes() -> Vec<[u8; 32]> {
    let mtime = std::fs::metadata(keys_path()).and_then(|m| m.modified()).ok();
    let mut c = CACHE.lock().unwrap();
    if c.mtime != mtime || (mtime.is_none() && !c.hashes.is_empty()) {
        c.hashes = load_entries()
            .iter()
            .filter_map(|e| e.get("hash").and_then(|h| h.as_str()))
            .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(from_hex)
            .collect();
        c.mtime = mtime;
    }
    c.hashes.clone()
}

fn ct_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// True for localhost names and loopback IP literals only. A prefix match is not enough: 127.0.0.1.evil.com is a
/// public name that an attacker's DNS can point at this machine.
pub fn is_loopback_name(name: &str) -> bool {
    let n = name.trim().to_ascii_lowercase();
    n == "localhost" || n.ends_with(".localhost") || n.parse::<std::net::IpAddr>().map(|ip| ip.is_loopback()).unwrap_or(false)
}

fn is_loopback_host(host: &str) -> bool {
    let h = host.trim();
    if h.is_empty() {
        return true; // HTTP/1.0 clients may send no Host header
    }
    let name = if let Some(rest) = h.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else if h.matches(':').count() == 1 {
        h.split(':').next().unwrap_or("")
    } else {
        h
    };
    is_loopback_name(name)
}

/// Gate for every request. Returns the status and message to answer with when the request is refused.
pub fn check(req: &Req) -> Result<(), (u16, String)> {
    let keys = hashes();
    if keys.is_empty() {
        if LOOPBACK.load(Ordering::Relaxed) && !is_loopback_host(&req.host) {
            return Err((403, "refused: this server only answers requests addressed to localhost".to_string()));
        }
        return Ok(());
    }
    // liveness probes (the CLI and most clients use them to find the server) carry no data
    if matches!((req.method.as_str(), req.path.as_str()), ("GET" | "HEAD", "/") | ("GET", "/api/version")) {
        return Ok(());
    }
    let presented = hash_of(&req.token);
    let mut ok = false;
    for k in &keys {
        ok |= ct_eq(k, &presented); // no early exit: every key is compared
    }
    if ok && !req.token.is_empty() {
        Ok(())
    } else {
        Err((401, "unauthorized: send an API key as 'Authorization: Bearer KEY' (create one with: allmice key new)".to_string()))
    }
}

fn random_key() -> Result<String, String> {
    let mut b = [0u8; 32];
    getrandom::getrandom(&mut b).map_err(|e| format!("no secure random source: {}", e))?;
    Ok(format!("am-{}", hex(&b)))
}

/// The key the CLI itself sends, if any: ALLMICE_API_KEY, else the private client.key file.
pub fn client_key() -> Option<String> {
    env_first(&["ALLMICE_API_KEY"]).or_else(|| std::fs::read_to_string(client_key_path()).ok().map(|s| s.trim().to_string())).filter(|s| !s.is_empty())
}

fn add_key(name: &str) -> Result<String, String> {
    let mut keys = load_entries();
    if keys.iter().any(|k| k.get("name").and_then(|n| n.as_str()) == Some(name)) {
        return Err(format!("a key named {:?} already exists (remove it first: allmice key rm {})", name, name));
    }
    let key = random_key()?;
    keys.push(json!({"name": name, "prefix": &key[..7], "hash": hex(&hash_of(&key)), "created": iso_from_unix(now_secs())}));
    save_entries(&keys)?;
    Ok(key)
}

/// A fresh key under `name`, replacing an older one of that name. Only for callers that need the key text to give to a tool.
pub fn replace_key(name: &str) -> Result<String, String> {
    let mut keys = load_entries();
    keys.retain(|k| k.get("name").and_then(|n| n.as_str()) != Some(name));
    save_entries(&keys)?;
    add_key(name)
}

pub fn has_keys() -> bool {
    !load_entries().is_empty()
}

pub fn main(args: &[String]) -> Result<(), String> {
    match args.first().map(|s| s.as_str()) {
        Some("new") | Some("create") => {
            let name = args.get(1).map(|s| s.as_str()).unwrap_or("key");
            if name.is_empty() || name.len() > 64 || !name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) {
                return Err("key names may only use letters, digits and - _ .".into());
            }
            // the CLI needs a key of its own the moment the API closes
            if load_entries().is_empty() && client_key().is_none() {
                let ck = add_key("allmice-cli")?;
                write_private(&client_key_path(), ck.as_bytes())?;
            }
            let key = add_key(name)?;
            println!("{}", key);
            eprintln!("Key {:?} created. Copy it now: only its hash is stored, so it cannot be shown again.\nPaste it into the API key field of your app. The API now requires a key (the allmice command line uses its own).", name);
            Ok(())
        }
        Some("list") | Some("ls") | None => {
            let keys = load_entries();
            if keys.is_empty() {
                println!("No keys: the API is open to local clients. Create one with: allmice key new");
            }
            for k in keys {
                let g = |f: &str| k.get(f).and_then(|v| v.as_str()).unwrap_or("").to_string();
                println!("{:<20} {}...  {}", g("name"), g("prefix"), g("created"));
            }
            Ok(())
        }
        Some("rm") | Some("revoke") | Some("delete") => {
            let name = args.get(1).ok_or("usage: allmice key rm NAME")?;
            let mut keys = load_entries();
            let before = keys.len();
            keys.retain(|k| k.get("name").and_then(|n| n.as_str()) != Some(name.as_str()));
            if keys.len() == before {
                return Err(format!("no key named {:?}", name));
            }
            // removing the last user key reopens the API, so the CLI's own key goes with it
            if keys.iter().all(|k| k.get("name").and_then(|n| n.as_str()) == Some("allmice-cli")) {
                keys.clear();
                let _ = std::fs::remove_file(client_key_path());
            }
            save_entries(&keys)?;
            println!("Key {:?} removed.", name);
            Ok(())
        }
        Some(other) => Err(format!("unknown key command {:?}; use: allmice key new [NAME] | list | rm NAME", other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_hosts() {
        for h in ["localhost", "localhost:11434", "127.0.0.1", "127.0.0.1:11435", "[::1]:11434", "[::1]", "app.localhost", ""] {
            assert!(is_loopback_host(h), "{:?}", h);
        }
        for h in ["evil.com", "evil.com:11434", "192.168.1.5:11434", "127.0.0.1.evil.com", "localhost.evil.com", "10.0.0.1"] {
            assert!(!is_loopback_host(h), "{:?}", h);
        }
    }

    #[test]
    fn hashing_and_compare() {
        let a = hash_of("am-one");
        assert!(ct_eq(&a, &hash_of("am-one")));
        assert!(!ct_eq(&a, &hash_of("am-two")));
        assert!(!ct_eq(&a, &hash_of("")));
    }

    #[test]
    fn keys_are_random_and_well_formed() {
        let (a, b) = (random_key().unwrap(), random_key().unwrap());
        assert_ne!(a, b);
        assert_eq!(a.len(), 67);
        assert!(a.starts_with("am-") && a[3..].bytes().all(|c| c.is_ascii_hexdigit()));
    }
}
