//! Registry client: pull a model (manifest, config and layers) with resume and sha256 verification.
use crate::store::*;
use crate::util::write_atomic;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::time::{Duration, Instant};

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(60)).timeout_read(Duration::from_secs(60)).build()
}

fn fetch_bytes(ag: &ureq::Agent, url: &str, accept: &str) -> Result<Vec<u8>, String> {
    match ag.get(url).set("Accept", accept).call() {
        Ok(r) => {
            let mut b = Vec::new();
            // a manifest is a few KB; a registry that sends more is broken or hostile
            r.into_reader().take(16 << 20).read_to_end(&mut b).map_err(|e| format!("pull model manifest: {}", e))?;
            Ok(b)
        }
        Err(ureq::Error::Status(404, _)) => Err("pull model manifest: file does not exist".into()),
        Err(ureq::Error::Status(c, _)) => Err(format!("pull model manifest: HTTP {}", c)),
        Err(e) => Err(format!("pull model manifest: {}", e)),
    }
}

/// Blobs being downloaded right now. Two pulls of the same layer (a double click, two terminals) would append to the
/// same `-partial` file and corrupt it, so the second waits for the first and then finds the finished blob.
static PULLING: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

struct BlobLock(String);

impl BlobLock {
    fn take(digest: &str) -> BlobLock {
        loop {
            {
                let mut g = PULLING.lock().unwrap_or_else(|e| e.into_inner());
                if !g.iter().any(|d| d == digest) {
                    g.push(digest.to_string());
                    return BlobLock(digest.to_string());
                }
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }
}

impl Drop for BlobLock {
    fn drop(&mut self) {
        PULLING.lock().unwrap_or_else(|e| e.into_inner()).retain(|d| d != &self.0);
    }
}

pub fn pull_model(raw_name: &str, emit: &mut dyn FnMut(Value) -> bool) -> Result<(), String> {
    // emit returns false when the consumer is gone (client disconnected): stop pulling
    macro_rules! say {
        ($e:expr) => {
            if !emit($e) {
                return Err("cancelled".to_string());
            }
        };
    }
    let name = ModelName::parse(raw_name)?;
    // plain http only for a registry on this machine (tests, a local mirror)
    let local = name.host.starts_with("127.0.0.1") || name.host.starts_with("localhost") || name.host.starts_with("[::1]");
    let base = format!("{}://{}/v2/{}/{}", if local { "http" } else { "https" }, name.host, name.ns, name.name);
    say!(json!({"status": "pulling manifest"}));
    let accept = "application/vnd.docker.distribution.manifest.v2+json";
    let ag = agent();
    let mut manifest_raw = fetch_bytes(&ag, &format!("{}/manifests/{}", base, name.tag), accept)?;
    let mut manifest: Value = serde_json::from_slice(&manifest_raw).map_err(|e| format!("bad manifest: {}", e))?;
    if manifest.get("mediaType").and_then(|v| v.as_str()).map(|s| s.ends_with("manifest.list.v2+json")).unwrap_or(false) {
        let pick = manifest
            .get("manifests")
            .and_then(|m| m.as_array())
            .and_then(|a| a.iter().find(|x| x.get("runner").and_then(|r| r.as_str()).unwrap_or("llamacpp") == "llamacpp" || x.get("format").and_then(|f| f.as_str()) == Some("gguf")))
            .cloned()
            .ok_or("no compatible manifest in manifest list")?;
        let dg = pick.get("digest").and_then(|d| d.as_str()).ok_or("manifest list entry has no digest")?;
        manifest_raw = fetch_bytes(&ag, &format!("{}/manifests/{}", base, dg), accept)?;
        manifest = serde_json::from_slice(&manifest_raw).map_err(|e| format!("bad manifest: {}", e))?;
    }
    let mut todo: Vec<Value> = vec![manifest.get("config").cloned().ok_or("manifest has no config")?];
    if let Some(ls) = manifest.get("layers").and_then(|l| l.as_array()) {
        todo.extend(ls.iter().cloned());
    }
    let blobs = std::path::Path::new(models_dir_str()).join("blobs");
    std::fs::create_dir_all(&blobs).map_err(|e| e.to_string())?;
    for layer in todo {
        let digest = layer.get("digest").and_then(|d| d.as_str()).ok_or("layer has no digest")?.to_string();
        if !valid_digest(&digest) {
            return Err(format!("registry sent an invalid layer digest: {:?}", digest));
        }
        let size = layer.get("size").and_then(|s| s.as_u64()).unwrap_or(0);
        let dst = blob_path(&digest);
        let _lock = BlobLock::take(&digest);
        let label = format!("pulling {}", &digest.split(':').nth(1).unwrap_or("")[..12.min(digest.split(':').nth(1).unwrap_or("").len())]);
        if std::fs::metadata(&dst).map(|m| m.is_file() && m.len() == size).unwrap_or(false) {
            say!(json!({"status": label, "digest": digest, "total": size, "completed": size}));
            continue;
        }
        let part = std::path::PathBuf::from(format!("{}-partial", dst.display()));
        let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        let mut hasher = Sha256::new();
        if have > 0 {
            let mut f = File::open(&part).map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = f.read(&mut buf).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
        }
        // A slow link drops connections: keep what was written and ask for the rest with a Range request, instead of
        // failing the whole pull (or, on a clean early close, throwing the partial file away at the digest check).
        let mut done = have;
        let mut last = Instant::now() - Duration::from_secs(10);
        let mut attempts = 0u32;
        loop {
            if size > 0 && done >= size {
                break;
            }
            let mut req = ag.get(&format!("{}/blobs/{}", base, digest));
            if done > 0 {
                req = req.set("Range", &format!("bytes={}-", done));
            }
            let outcome: Result<(), String> = (|| {
                let resp = match req.call() {
                    Ok(r) => r,
                    Err(ureq::Error::Status(416, _)) => {
                        let _ = std::fs::remove_file(&part);
                        return Err("bad partial file, retry".into());
                    }
                    Err(ureq::Error::Status(c, _)) => return Err(format!("pull blob: HTTP {}", c)),
                    Err(e) => return Err(format!("pull blob: {}", e)),
                };
                if done > 0 && resp.status() != 206 {
                    // the server ignored the range: start the file over
                    done = 0;
                    hasher = Sha256::new();
                }
                let mut out = if done > 0 { OpenOptions::new().append(true).open(&part) } else { File::create(&part) }.map_err(|e| e.to_string())?;
                let mut rd = resp.into_reader();
                let mut buf = vec![0u8; 1 << 20];
                loop {
                    let n = rd.read(&mut buf).map_err(|e| format!("pull blob: {}", e))?;
                    if n == 0 {
                        return Ok(());
                    }
                    out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
                    hasher.update(&buf[..n]);
                    done += n as u64;
                    attempts = 0; // progress resets the retry budget
                    if last.elapsed() > Duration::from_millis(250) {
                        say!(json!({"status": label, "digest": digest, "total": size, "completed": done}));
                        last = Instant::now();
                    }
                }
            })();
            match outcome {
                Ok(()) if size == 0 || done >= size => break,
                Ok(()) => {} // closed early: ask for the rest
                Err(e) if e.starts_with("pull blob: HTTP 4") || e == "bad partial file, retry" => return Err(e),
                Err(_) => {}
            }
            attempts += 1;
            if attempts > 8 {
                return Err("pull blob: the connection kept closing before the download finished".into());
            }
            std::thread::sleep(Duration::from_secs((1u64 << attempts.min(4)).min(10)));
        }
        say!(json!({"status": label, "digest": digest, "total": size, "completed": done}));
        say!(json!({"status": "verifying sha256 digest"}));
        if format!("sha256:{}", hex(&hasher.finalize())) != digest {
            let _ = std::fs::remove_file(&part);
            return Err(format!("digest mismatch for {}, please retry", digest));
        }
        std::fs::rename(&part, &dst).map_err(|e| e.to_string())?;
    }
    say!(json!({"status": "writing manifest"}));
    let mp = name.manifest_path();
    if let Some(p) = mp.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    write_atomic(&mp, &manifest_raw).map_err(|e| e.to_string())?;
    say!(json!({"status": "success"}));
    Ok(())
}

fn models_dir_str() -> &'static str {
    crate::util::models_dir()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_pull_of_the_same_blob_waits_for_the_first() {
        let d = format!("sha256:{}", "cd".repeat(32));
        let first = BlobLock::take(&d);
        let d2 = d.clone();
        let t0 = std::time::Instant::now();
        let h = std::thread::spawn(move || {
            let _second = BlobLock::take(&d2);
            t0.elapsed()
        });
        std::thread::sleep(Duration::from_millis(500));
        // another digest is not blocked
        let _other = BlobLock::take(&format!("sha256:{}", "ef".repeat(32)));
        drop(first);
        let waited = h.join().unwrap();
        assert!(waited >= Duration::from_millis(450), "second pull did not wait: {:?}", waited);
    }
}
