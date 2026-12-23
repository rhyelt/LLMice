//! Environment, time and small shared helpers.
use serde_json::Value;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

pub const VERSION: &str = "0.2.0";
pub const REGISTRY: &str = "registry.ollama.ai";

/// First non-empty environment variable among `names`.
pub fn env_first(names: &[&str]) -> Option<String> {
    for n in names {
        if let Ok(v) = std::env::var(n) {
            if !v.is_empty() {
                return Some(v);
            }
        }
    }
    None
}

pub fn env_or(names: &[&str], default: &str) -> String {
    env_first(names).unwrap_or_else(|| default.to_string())
}

pub fn expanduser(p: &str) -> String {
    if p == "~" || p.starts_with("~/") || p.starts_with("~\\") {
        if let Some(home) = crate::sys::home_dir() {
            return format!("{}{}", home, &p[1..]);
        }
    }
    p.to_string()
}

pub fn models_dir() -> &'static str {
    static V: OnceLock<String> = OnceLock::new();
    V.get_or_init(|| expanduser(&env_or(&["ALLMICE_MODELS", "OLLAMA_MODELS"], "~/.ollama/models")))
}

pub fn cache_dir() -> &'static str {
    static V: OnceLock<String> = OnceLock::new();
    V.get_or_init(crate::sys::cache_dir)
}

pub fn default_ctx() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_or(&["ALLMICE_CTX"], "4096").parse().unwrap_or(4096))
}

pub fn max_loaded() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| env_or(&["ALLMICE_MAX_LOADED", "OLLAMA_MAX_LOADED_MODELS"], "1").parse().unwrap_or(1))
}

pub fn host_port() -> (String, u16) {
    let mut h = env_or(&["ALLMICE_HOST", "OLLAMA_HOST"], "127.0.0.1:11434");
    for p in ["http://", "https://"] {
        if let Some(rest) = h.strip_prefix(p) {
            h = rest.to_string();
            break;
        }
    }
    if !h.contains(':') {
        h.push_str(":11434");
    }
    let (host, port) = h.rsplit_once(':').unwrap_or((&h, "11434"));
    let host = if host.is_empty() { "127.0.0.1" } else { host };
    (host.to_string(), port.parse().unwrap_or(11434))
}

pub fn base_url() -> String {
    let (h, p) = host_port();
    let h = if h == "0.0.0.0" || h.is_empty() { "127.0.0.1".to_string() } else { h };
    format!("http://{}:{}", h, p)
}

pub fn now_secs() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// UTC ISO-8601 with microseconds, e.g. 2026-12-19T13:06:07.236737Z
pub fn iso_from_unix(secs: f64) -> String {
    let total_us = (secs * 1e6).round() as i64;
    let days = total_us.div_euclid(86_400_000_000);
    let rem = total_us.rem_euclid(86_400_000_000);
    let (h, m, s, us) = (rem / 3_600_000_000, rem / 60_000_000 % 60, rem / 1_000_000 % 60, rem % 1_000_000);
    // civil-from-days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if mo <= 2 { y + 1 } else { y };
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:06}Z", y, mo, d, h, m, s, us)
}

pub fn now_iso() -> String {
    iso_from_unix(now_secs())
}

/// Parse an ISO timestamp produced by `iso_from_unix` back to unix seconds (0.0 on failure).
pub fn unix_from_iso(s: &str) -> f64 {
    let b = s.as_bytes();
    if b.len() < 19 {
        return 0.0;
    }
    let num = |a: usize, z: usize| s.get(a..z).and_then(|t| t.parse::<i64>().ok());
    let (y, mo, d, h, mi, se) = match (num(0, 4), num(5, 7), num(8, 10), num(11, 13), num(14, 16), num(17, 19)) {
        (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) => (a, b, c, d, e, f),
        _ => return 0.0,
    };
    let y2 = if mo <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2.rem_euclid(400);
    let mp = if mo > 2 { mo - 3 } else { mo + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let mut frac = 0.0;
    if b.get(19) == Some(&b'.') {
        let digits: String = s[20..].chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            frac = format!("0.{}", digits).parse::<f64>().unwrap_or(0.0);
        }
    }
    (days * 86_400 + h * 3600 + mi * 60 + se) as f64 + frac
}

/// keep_alive: seconds (number), "5m", "10s", "1h", "-1" (forever), 0 (unload now). Returns seconds, -1 = forever.
pub fn parse_duration(v: &Value, default: f64) -> f64 {
    match v {
        Value::Null => default,
        Value::Number(n) => {
            let f = n.as_f64().unwrap_or(0.0);
            if f < 0.0 {
                -1.0
            } else {
                f
            }
        }
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() {
                return default;
            }
            let (num, mult) = if let Some(x) = t.strip_suffix("ms") {
                (x, 0.001)
            } else if let Some(x) = t.strip_suffix('s') {
                (x, 1.0)
            } else if let Some(x) = t.strip_suffix('m') {
                (x, 60.0)
            } else if let Some(x) = t.strip_suffix('h') {
                (x, 3600.0)
            } else {
                (t, 1.0)
            };
            match num.parse::<f64>() {
                Ok(n) if num.chars().all(|c| c.is_ascii_digit() || c == '.' || c == '-') => {
                    if n < 0.0 {
                        -1.0
                    } else {
                        n * mult
                    }
                }
                _ => default,
            }
        }
        _ => default,
    }
}

/// Error type shared by the HTTP handlers. code 0 means "the client went away" and is never reported.
#[derive(Debug)]
pub struct ApiError {
    pub code: u16,
    pub msg: String,
}

impl ApiError {
    pub fn new(code: u16, msg: impl Into<String>) -> Self {
        ApiError { code, msg: msg.into() }
    }
}

impl From<std::io::Error> for ApiError {
    fn from(_: std::io::Error) -> Self {
        ApiError { code: 0, msg: String::new() }
    }
}

pub type ApiResult<T> = Result<T, ApiError>;

pub fn jstr<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(|x| x.as_str())
}

/// `req.get(key, default)` for booleans (null counts as missing).
pub fn jbool(v: &Value, key: &str, default: bool) -> bool {
    match v.get(key) {
        Some(Value::Bool(b)) => *b,
        Some(Value::Null) | None => default,
        Some(other) => !matches!(other, Value::Number(n) if n.as_f64() == Some(0.0)) && !matches!(other, Value::String(s) if s.is_empty()),
    }
}

fn tmp_sibling(path: &std::path::Path) -> std::path::PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    path.with_file_name(format!(".{}.{}.{}.tmp", name, std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)))
}

/// Write a file so that readers see either the old content or the new, never half of it, and a crash cannot leave a
/// truncated file under the final name.
pub fn write_atomic(path: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
    let tmp = tmp_sibling(path);
    let r = std::fs::write(&tmp, data).and_then(|_| std::fs::rename(&tmp, path));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

/// Copy a file to `dst` with the same guarantee as `write_atomic`.
pub fn copy_atomic(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    let tmp = tmp_sibling(dst);
    let r = std::fs::copy(src, &tmp).and_then(|_| std::fs::rename(&tmp, dst));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_write_replaces_and_leaves_no_temp_files() {
        let d = std::env::temp_dir().join(format!("allmice-test-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("x.json");
        write_atomic(&f, b"one").unwrap();
        write_atomic(&f, b"two!").unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), b"two!");
        let src = d.join("src.bin");
        std::fs::write(&src, b"payload").unwrap();
        copy_atomic(&src, &d.join("dst.bin")).unwrap();
        assert_eq!(std::fs::read(d.join("dst.bin")).unwrap(), b"payload");
        assert!(write_atomic(&d.join("no/such/dir/f"), b"x").is_err());
        let left: Vec<_> = std::fs::read_dir(&d).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".tmp")).collect();
        assert!(left.is_empty(), "temp files left behind");
        let _ = std::fs::remove_dir_all(&d);
    }
}

/// Set when the daemon is asked to end (signal or `allmice quit`).
pub static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Requests being answered right now, and when the last one began (unix seconds): what an idle daemon waits on.
pub static ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub static LAST_ACTIVITY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub struct ActiveGuard;
impl ActiveGuard {
    pub fn new() -> ActiveGuard {
        ACTIVE.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        LAST_ACTIVITY.store(now_secs() as u64, std::sync::atomic::Ordering::SeqCst);
        ActiveGuard
    }
}
impl Drop for ActiveGuard {
    fn drop(&mut self) {
        LAST_ACTIVITY.store(now_secs() as u64, std::sync::atomic::Ordering::SeqCst);
        ACTIVE.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// A panic while a lock is held (the handlers run under `catch_unwind`) poisons the mutex, and `lock().unwrap()` would then
/// panic in every later request, leaving the daemon alive but unusable. The data behind these locks stays consistent
/// between statements, so a poisoned lock is simply taken over.
pub trait Lk<T> {
    fn lk(&self) -> MutexGuard<'_, T>;
}

impl<T> Lk<T> for Mutex<T> {
    fn lk(&self) -> MutexGuard<'_, T> {
        self.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod lk_tests {
    use super::*;

    #[test]
    fn poisoned_lock_is_taken_over() {
        let m = std::sync::Arc::new(Mutex::new(5));
        let m2 = m.clone();
        let _ = std::thread::spawn(move || {
            let _g = m2.lock().unwrap();
            panic!("poison it");
        })
        .join();
        assert!(m.lock().is_err());
        assert_eq!(*m.lk(), 5);
    }
}
