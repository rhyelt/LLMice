//! HTTPS for the API: a self-signed certificate made on first use and kept in the config directory.
//! The same port answers both HTTPS and plain HTTP (the first byte of a connection tells them apart); plain HTTP is
//! only accepted from this machine, so API keys never cross a network unencrypted.
use rustls::pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer};
use rustls::ServerConfig;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::Arc;

fn dir() -> PathBuf {
    PathBuf::from(crate::sys::config_dir()).join("tls")
}

fn names() -> Vec<String> {
    let mut n: Vec<String> = ["localhost", "127.0.0.1", "::1"].iter().map(|s| s.to_string()).collect();
    let (host, _) = crate::util::host_port();
    if !matches!(host.as_str(), "0.0.0.0" | "::" | "" | "localhost" | "127.0.0.1" | "::1") {
        n.push(host);
    }
    let hn = std::env::var("HOSTNAME").ok().or_else(|| std::env::var("COMPUTERNAME").ok()).or_else(|| std::fs::read_to_string("/etc/hostname").ok());
    if let Some(h) = hn.map(|h| h.trim().to_string()).filter(|h| !h.is_empty() && h.len() < 254 && h.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.')) {
        n.push(h);
    }
    if let Some(extra) = crate::util::env_first(&["ALLMICE_TLS_NAMES"]) {
        n.extend(extra.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()));
    }
    n.sort();
    n.dedup();
    n
}

fn write_private(path: &PathBuf, data: &[u8]) -> Result<(), String> {
    crate::auth::write_private(path, data)
}

/// Make a new certificate and key. The names are stored beside them so a changed host name triggers a new one.
fn generate() -> Result<(), String> {
    let d = dir();
    std::fs::create_dir_all(&d).map_err(|e| format!("{}: {}", d.display(), e))?;
    let names = names();
    let key = rcgen::KeyPair::generate().map_err(|e| e.to_string())?;
    let mut params = rcgen::CertificateParams::new(names.clone()).map_err(|e| e.to_string())?;
    params.distinguished_name.push(rcgen::DnType::CommonName, "allmice");
    let cert = params.self_signed(&key).map_err(|e| e.to_string())?;
    write_private(&d.join("key.pem"), key.serialize_pem().as_bytes())?;
    write_private(&d.join("cert.pem"), cert.pem().as_bytes())?;
    write_private(&d.join("names.txt"), names.join("\n").as_bytes())
}

fn ensure() -> Result<(), String> {
    let d = dir();
    let have = d.join("cert.pem").is_file() && d.join("key.pem").is_file();
    let same = std::fs::read_to_string(d.join("names.txt")).map(|s| s == names().join("\n")).unwrap_or(false);
    if have && same {
        Ok(())
    } else {
        generate()
    }
}

fn load_cert() -> Result<Vec<CertificateDer<'static>>, String> {
    CertificateDer::pem_file_iter(dir().join("cert.pem")).map_err(|e| e.to_string())?.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
}

/// HTTPS is on unless ALLMICE_TLS=off.
pub fn enabled() -> bool {
    !matches!(crate::util::env_first(&["ALLMICE_TLS"]).as_deref(), Some("off" | "0" | "false" | "no"))
}

/// The server configuration, built when the first HTTPS connection arrives (a daemon that only talks plain HTTP to its
/// own command line never reads or makes a certificate), or None when it cannot be set up.
pub fn config() -> Option<Arc<ServerConfig>> {
    static CFG: std::sync::OnceLock<Option<Arc<ServerConfig>>> = std::sync::OnceLock::new();
    CFG.get_or_init(|| if enabled() { build_config() } else { None }).clone()
}

fn build_config() -> Option<Arc<ServerConfig>> {
    let built = (|| -> Result<Arc<ServerConfig>, String> {
        ensure()?;
        let certs = load_cert()?;
        let key = PrivateKeyDer::from_pem_file(dir().join("key.pem")).map_err(|e| e.to_string())?;
        // the ring backend has no post-quantum key exchange (that needs aws-lc, a heavier C build); the deprecation note is about that
        #[allow(deprecated)]
        let provider = rustls::crypto::ring::default_provider();
        let cfg = ServerConfig::builder_with_provider(Arc::new(provider))
            .with_safe_default_protocol_versions()
            .map_err(|e| e.to_string())?
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .map_err(|e| e.to_string())?;
        Ok(Arc::new(cfg))
    })();
    match built {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("allmice: HTTPS is off, certificate setup failed: {}", e);
            None
        }
    }
}

fn fingerprint(cert: &[u8]) -> String {
    let h = Sha256::digest(cert);
    h.iter().map(|b| format!("{:02X}", b)).collect::<Vec<_>>().join(":")
}

pub fn main(args: &[String]) -> Result<(), String> {
    if matches!(args.first().map(|s| s.as_str()), Some("new" | "renew" | "regenerate")) {
        generate()?;
        println!("New certificate created. Clients that trusted the old one must trust this one.");
    } else {
        ensure()?;
    }
    let certs = load_cert()?;
    let first = certs.first().ok_or("certificate file is empty")?;
    println!("Certificate: {}", dir().join("cert.pem").display());
    println!("SHA-256:     {}", fingerprint(first));
    println!("Names:       {}", names().join(", "));
    println!("\nThe certificate is self-signed. Make a client trust it by giving it that file, for example:\n  curl --cacert {} https://localhost:11434/api/version\nPlain http://localhost works without it; connections from other machines must use https.", dir().join("cert.pem").display());
    Ok(())
}
