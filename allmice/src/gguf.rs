//! `allmice gguf FILE`: dump the metadata and tensor table of a GGUF file without Python (replaces gguf_dump.py).
//! Only the header is read, so it takes milliseconds whatever the size of the file.
use serde_json::{json, Map, Value};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::sync::Arc;
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::path::Path;

/// ggml tensor types: id, name, values per block, bytes per block (read from the ggml library itself).
const TYPES: [(u32, &str, u64, u64); 36] = [
    (0, "F32", 1, 4), (1, "F16", 1, 2), (2, "Q4_0", 32, 18), (3, "Q4_1", 32, 20), (6, "Q5_0", 32, 22), (7, "Q5_1", 32, 24),
    (8, "Q8_0", 32, 34), (9, "Q8_1", 32, 36), (10, "Q2_K", 256, 84), (11, "Q3_K", 256, 110), (12, "Q4_K", 256, 144),
    (13, "Q5_K", 256, 176), (14, "Q6_K", 256, 210), (15, "Q8_K", 256, 292), (16, "IQ2_XXS", 256, 66), (17, "IQ2_XS", 256, 74),
    (18, "IQ3_XXS", 256, 98), (19, "IQ1_S", 256, 50), (20, "IQ4_NL", 32, 18), (21, "IQ3_S", 256, 110), (22, "IQ2_S", 256, 82),
    (23, "IQ4_XS", 256, 136), (24, "I8", 1, 1), (25, "I16", 1, 2), (26, "I32", 1, 4), (27, "I64", 1, 8), (28, "F64", 1, 8),
    (29, "IQ1_M", 256, 56), (30, "BF16", 1, 2), (34, "TQ1_0", 256, 54), (35, "TQ2_0", 256, 66), (39, "MXFP4", 32, 17),
    (40, "NVFP4", 64, 36), (41, "Q1_0", 128, 18), (42, "Q2_0", 64, 18), (43, "F8_E4M3", 1, 1),
];

fn type_name(t: u32) -> String {
    TYPES.iter().find(|x| x.0 == t).map(|x| x.1.to_string()).unwrap_or_else(|| format!("type{}", t))
}

/// Exact size of a tensor's data in bytes, from its shape and type; None for a type this table does not know.
pub fn tensor_bytes(t: &Tensor) -> Option<u64> {
    let (_, _, blck, size) = *TYPES.iter().find(|x| x.0 == t.ty)?;
    let mut n: u64 = 1;
    for d in &t.dims {
        n = n.checked_mul(*d)?;
    }
    if n % blck != 0 {
        return None;
    }
    (n / blck).checked_mul(size)
}

fn bad(msg: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, msg.to_string())
}

fn rd<const N: usize>(r: &mut impl Read) -> std::io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn rd_str(r: &mut impl Read) -> std::io::Result<String> {
    let n = u64::from_le_bytes(rd::<8>(r)?);
    if n > (16 << 20) {
        return Err(bad("string too long"));
    }
    let mut b = vec![0u8; n as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).to_string())
}

fn scalar(r: &mut impl Read, t: u32) -> std::io::Result<Value> {
    Ok(match t {
        0 => json!(rd::<1>(r)?[0]),
        1 => json!(rd::<1>(r)?[0] as i8),
        2 => json!(u16::from_le_bytes(rd(r)?)),
        3 => json!(i16::from_le_bytes(rd(r)?)),
        4 => json!(u32::from_le_bytes(rd(r)?)),
        5 => json!(i32::from_le_bytes(rd(r)?)),
        6 => json!(format!("{}", f32::from_le_bytes(rd(r)?)).parse::<f64>().unwrap_or(0.0)), // shortest f32 text, no f64 noise
        7 => json!(rd::<1>(r)?[0] != 0),
        10 => json!(u64::from_le_bytes(rd(r)?)),
        11 => json!(i64::from_le_bytes(rd(r)?)),
        12 => json!(f64::from_le_bytes(rd(r)?)),
        _ => return Err(bad("unknown value type")),
    })
}

fn scalar_size(t: u32) -> Option<u64> {
    match t {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn value_type_name(t: u32) -> &'static str {
    match t {
        0 => "UINT8", 1 => "INT8", 2 => "UINT16", 3 => "INT16", 4 => "UINT32", 5 => "INT32", 6 => "FLOAT32",
        7 => "BOOL", 8 => "STRING", 9 => "ARRAY", 10 => "UINT64", 11 => "INT64", 12 => "FLOAT64", _ => "?",
    }
}

/// An array is reported as its length and its first `keep` elements.
fn value(r: &mut BufReader<File>, t: u32, keep: usize) -> std::io::Result<(Value, Option<u64>)> {
    if t == 8 {
        return Ok((Value::String(rd_str(r)?), None));
    }
    if t != 9 {
        return Ok((scalar(r, t)?, None));
    }
    let et = u32::from_le_bytes(rd(r)?);
    let n = u64::from_le_bytes(rd(r)?);
    let mut head = Vec::new();
    if let Some(sz) = scalar_size(et) {
        for i in 0..n {
            if (i as usize) < keep {
                head.push(scalar(r, et)?);
            } else {
                let rest = sz.checked_mul(n - i).and_then(|b| i64::try_from(b).ok()).ok_or_else(|| bad("array too large"))?;
                r.seek_relative(rest)?;
                break;
            }
        }
    } else {
        for i in 0..n {
            if (i as usize) < keep {
                head.push(value(r, et, 0)?.0);
            } else {
                // nested arrays are not used by llama.cpp; strings have to be skipped one by one
                let l = u64::from_le_bytes(rd(r)?);
                r.seek_relative(i64::try_from(l).map_err(|_| bad("string too long"))?)?;
            }
        }
    }
    Ok((Value::Array(head), Some(n)))
}

pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    pub offset: u64,
}

pub struct Gguf {
    pub version: u32,
    pub meta: Vec<(String, u32, Value, Option<u64>, u64)>, // key, value type, value (array head), array length, file offset of the value
    pub tensors: Vec<Tensor>,
    pub data_start: u64,
    pub file_len: u64,
}

pub fn read(path: &Path, array_keep: usize) -> Result<Gguf, String> {
    let f = File::open(path).map_err(|e| format!("{}: {}", path.display(), e))?;
    let file_len = f.metadata().map_err(|e| e.to_string())?.len();
    let mut r = BufReader::with_capacity(1 << 20, f);
    (|| -> std::io::Result<Gguf> {
        if &rd::<4>(&mut r)? != b"GGUF" {
            return Err(bad("not a GGUF file"));
        }
        let version = u32::from_le_bytes(rd(&mut r)?);
        if !(1..=3).contains(&version) {
            return Err(bad("unsupported GGUF version (or a big-endian file)"));
        }
        let n_tensors = u64::from_le_bytes(rd(&mut r)?);
        let n_kv = u64::from_le_bytes(rd(&mut r)?);
        let mut meta = Vec::new();
        let mut alignment = 32u64;
        for _ in 0..n_kv {
            let k = rd_str(&mut r)?;
            let t = u32::from_le_bytes(rd(&mut r)?);
            let at = r.stream_position()?;
            let (v, n) = value(&mut r, t, array_keep)?;
            if k == "general.alignment" {
                alignment = v.as_u64().unwrap_or(32).max(1);
            }
            meta.push((k, t, v, n, at));
        }
        let mut tensors = Vec::new();
        for _ in 0..n_tensors {
            let name = rd_str(&mut r)?;
            let nd = u32::from_le_bytes(rd(&mut r)?);
            if nd > 8 {
                return Err(bad("bad tensor rank"));
            }
            let mut dims = Vec::new();
            for _ in 0..nd {
                dims.push(u64::from_le_bytes(rd(&mut r)?));
            }
            let ty = u32::from_le_bytes(rd(&mut r)?);
            let offset = u64::from_le_bytes(rd(&mut r)?);
            tensors.push(Tensor { name, dims, ty, offset });
        }
        let end = r.stream_position()?;
        let data_start = end.div_ceil(alignment) * alignment;
        r.seek(SeekFrom::Start(0))?;
        Ok(Gguf { version, meta, tensors, data_start, file_len })
    })()
    .map_err(|e| format!("{}: {}", path.display(), e))
}

fn short(v: &Value, max: usize) -> String {
    match v {
        Value::String(s) => {
            let one: String = s.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
            if one.chars().count() > max {
                format!("{:?}...", one.chars().take(max).collect::<String>())
            } else {
                format!("{:?}", one)
            }
        }
        other => other.to_string(),
    }
}

fn human(n: u64) -> String {
    let u = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut x = n as f64;
    let mut i = 0;
    while x >= 1024.0 && i < u.len() - 1 {
        x /= 1024.0;
        i += 1;
    }
    if i == 0 { format!("{} B", n) } else { format!("{:.2} {}", x, u[i]) }
}

/// Size of each tensor in bytes: computed from shape and type; for an unknown type, the distance to the next tensor's
/// offset (which includes alignment padding), the last one running to the end of the file.
fn sizes(g: &Gguf) -> Vec<u64> {
    let mut order: Vec<usize> = (0..g.tensors.len()).collect();
    order.sort_by_key(|&i| g.tensors[i].offset);
    let mut out = vec![0u64; g.tensors.len()];
    for (p, &i) in order.iter().enumerate() {
        let end = order.get(p + 1).map(|&j| g.tensors[j].offset).unwrap_or(g.file_len.saturating_sub(g.data_start));
        out[i] = tensor_bytes(&g.tensors[i]).unwrap_or_else(|| end.saturating_sub(g.tensors[i].offset));
    }
    out
}

// ----------------------------------------------------------------------------------------------------------------------
// hash: replaces gguf_hash.py
// ----------------------------------------------------------------------------------------------------------------------
const UUID_NAMESPACE_LLAMA_CPP: [u8; 16] = [0xef, 0x00, 0x12, 0x06, 0xda, 0xdc, 0x5f, 0x6d, 0xa1, 0x5f, 0x33, 0x59, 0xe5, 0x77, 0xd4, 0xe5];

enum Msg {
    Begin,
    Data(Arc<Vec<u8>>),
    End,
}

fn uuid_v5(digest: &[u8]) -> String {
    let mut b = [0u8; 16];
    b.copy_from_slice(&digest[..16]);
    b[6] = (b[6] & 0x0f) | 0x50;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h: Vec<String> = b.iter().map(|x| format!("{:02x}", x)).collect();
    format!("{}-{}-{}-{}-{}", h[0..4].concat(), h[4..6].concat(), h[6..8].concat(), h[8..10].concat(), h[10..16].concat())
}

fn hexs(d: &[u8]) -> String {
    d.iter().map(|b| format!("{:02x}", b)).collect()
}

/// `allmice gguf hash FILE [--no-layer]`: sha1 and sha256 of every tensor's data, and of all of it together, plus the
/// llama.cpp UUID. The file is read once; sha256 and sha1 run on two threads while the next chunk is read.
fn hash_cmd(args: &[String]) -> Result<(), String> {
    let mut path = None;
    let mut no_layer = false;
    for a in args {
        match a.as_str() {
            "--no-layer" => no_layer = true,
            p if !p.starts_with('-') && path.is_none() => path = Some(p.to_string()),
            other => return Err(format!("unknown option: {}", other)),
        }
    }
    let path = path.ok_or("usage: allmice gguf hash FILE [--no-layer]")?;
    let g = read(Path::new(&path), 0)?;
    // layout check: every tensor must have a known size and lie inside the data area without overlapping the next one
    let mut order: Vec<usize> = (0..g.tensors.len()).collect();
    order.sort_by_key(|&i| g.tensors[i].offset);
    let data_len = g.file_len.saturating_sub(g.data_start);
    for (p, &i) in order.iter().enumerate() {
        let t = &g.tensors[i];
        let n = tensor_bytes(t).ok_or_else(|| format!("tensor {}: unsupported type or shape ({})", t.name, type_name(t.ty)))?;
        let end = order.get(p + 1).map(|&j| g.tensors[j].offset).unwrap_or(data_len);
        if t.offset.checked_add(n).map(|e| e > end.min(data_len)).unwrap_or(true) {
            return Err(format!("tensor {} does not fit in the file (truncated or corrupt)", t.name));
        }
    }
    let skip = |n: &str| n.ends_with(".attention.masked_bias") || n.ends_with(".attention.bias") || n.ends_with(".rotary_emb.inv_freq");
    let list: Vec<&Tensor> = g.tensors.iter().filter(|t| !skip(&t.name)).collect();

    // one thread per hash: the hashes are independent, so they run side by side while the next chunk is read
    struct Worker {
        tx: std::sync::mpsc::SyncSender<Msg>,
        h: std::thread::JoinHandle<(Vec<String>, Vec<u8>)>,
    }
    fn worker<H: Digest + Clone + Send + 'static>(mut total: H, per_layer: bool) -> Worker {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Msg>(3);
        let h = std::thread::spawn(move || {
            let (mut layer, mut per) = (total.clone(), Vec::new());
            let blank = H::new();
            for m in rx {
                match m {
                    Msg::Begin => layer = blank.clone(),
                    Msg::Data(d) => {
                        if per_layer {
                            layer.update(&d[..]);
                        } else {
                            total.update(&d[..]);
                        }
                    }
                    Msg::End => {
                        if per_layer {
                            per.push(hexs(&layer.clone().finalize()));
                        }
                    }
                }
            }
            (per, if per_layer { Vec::new() } else { total.finalize().to_vec() })
        });
        Worker { tx, h }
    }
    let mut uuid_h = Sha1::new();
    uuid_h.update(UUID_NAMESPACE_LLAMA_CPP);
    let total1 = worker(Sha1::new(), false);
    let total256 = worker(Sha256::new(), false);
    let totalu = worker(uuid_h, false);
    let layer1 = if no_layer { None } else { Some(worker(Sha1::new(), true)) };
    let layer256 = if no_layer { None } else { Some(worker(Sha256::new(), true)) };
    let all: Vec<&Worker> = [Some(&total1), Some(&total256), Some(&totalu), layer1.as_ref(), layer256.as_ref()].into_iter().flatten().collect();

    let read_all = || -> std::io::Result<()> {
        let mut f = File::open(&path)?;
        for t in &list {
            let n = tensor_bytes(t).unwrap_or(0);
            f.seek(SeekFrom::Start(g.data_start + t.offset))?;
            for w in &all {
                let _ = w.tx.send(Msg::Begin);
            }
            let mut left = n;
            while left > 0 {
                let take = left.min(8 << 20) as usize;
                let mut buf = vec![0u8; take];
                f.read_exact(&mut buf)?;
                let d = Arc::new(buf);
                for w in &all {
                    if w.tx.send(Msg::Data(d.clone())).is_err() {
                        return Err(bad("hash worker stopped"));
                    }
                }
                left -= take as u64;
            }
            for w in &all {
                let _ = w.tx.send(Msg::End);
            }
        }
        Ok(())
    };
    let io = read_all();
    let fin = |w: Worker| -> Result<(Vec<String>, Vec<u8>), String> {
        drop(w.tx);
        w.h.join().map_err(|_| "hash thread failed".to_string())
    };
    drop(all);
    let t1 = hexs(&fin(total1)?.1);
    let t256 = hexs(&fin(total256)?.1);
    let uuid = uuid_v5(&fin(totalu)?.1);
    let p1 = layer1.map(|w| fin(w)).transpose()?.map(|x| x.0).unwrap_or_default();
    let p256 = layer256.map(|w| fin(w)).transpose()?.map(|x| x.0).unwrap_or_default();
    io.map_err(|e| format!("{}: {}", path, e))?;
    if !no_layer {
        for (i, t) in list.iter().enumerate() {
            println!("sha1      {}  {}:{}", p1[i], path, t.name);
            println!("sha256    {}  {}:{}", p256[i], path, t.name);
        }
    }
    println!("sha1      {}  {}", t1, path);
    println!("sha256    {}  {}", t256, path);
    println!("uuid      {}  {}", uuid, path);
    Ok(())
}

// ----------------------------------------------------------------------------------------------------------------------
// set: replaces gguf_set_metadata.py
// ----------------------------------------------------------------------------------------------------------------------
fn parse_scalar(t: u32, text: &str) -> Result<Vec<u8>, String> {
    let int = |lo: i128, hi: i128| -> Result<i128, String> {
        let v: i128 = text.trim().parse().map_err(|_| format!("{:?} is not an integer", text))?;
        if v < lo || v > hi { Err(format!("{} is out of range for this field ({}..{})", v, lo, hi)) } else { Ok(v) }
    };
    Ok(match t {
        0 => vec![int(0, 255)? as u8],
        1 => (int(-128, 127)? as i8).to_le_bytes().to_vec(),
        2 => (int(0, 65535)? as u16).to_le_bytes().to_vec(),
        3 => (int(-32768, 32767)? as i16).to_le_bytes().to_vec(),
        4 => (int(0, u32::MAX as i128)? as u32).to_le_bytes().to_vec(),
        5 => (int(i32::MIN as i128, i32::MAX as i128)? as i32).to_le_bytes().to_vec(),
        6 => text.trim().parse::<f32>().map_err(|_| format!("{:?} is not a number", text))?.to_le_bytes().to_vec(),
        7 => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "1" => vec![1],
            "false" | "0" | "" => vec![0],
            _ => return Err(format!("invalid value {:?} for a bool field, use true/false or 1/0", text)),
        },
        10 => (int(0, u64::MAX as i128)? as u64).to_le_bytes().to_vec(),
        11 => (int(i64::MIN as i128, i64::MAX as i128)? as i64).to_le_bytes().to_vec(),
        12 => text.trim().parse::<f64>().map_err(|_| format!("{:?} is not a number", text))?.to_le_bytes().to_vec(),
        _ => return Err("only simple (number or bool) values can be changed".into()),
    })
}

/// `allmice gguf set FILE KEY VALUE [--dry-run] [--force]`: change one number or bool in place; only the bytes of that
/// value are written, so the rest of the file is untouched.
fn set_cmd(args: &[String]) -> Result<(), String> {
    let (mut dry, mut force) = (false, false);
    let mut pos: Vec<&String> = Vec::new();
    for a in args {
        match a.as_str() {
            "--dry-run" => dry = true,
            "--force" => force = true,
            o if o.starts_with("--") => return Err(format!("unknown option: {}", o)),
            _ => pos.push(a),
        }
    }
    if pos.len() != 3 {
        return Err("usage: allmice gguf set FILE KEY VALUE [--dry-run] [--force]".into());
    }
    let (path, key, text) = (pos[0], pos[1], pos[2]);
    let g = read(Path::new(path), 0)?;
    let (_, t, cur, n, at) = g.meta.iter().find(|m| &m.0 == key).ok_or_else(|| format!("field {:?} not found", key))?;
    if n.is_some() || scalar_size(*t).is_none() {
        return Err(format!("this tool only changes simple values; {:?} is {}", key, if n.is_some() { "an array" } else { value_type_name(*t) }));
    }
    let bytes = parse_scalar(*t, text)?;
    let mut old = vec![0u8; bytes.len()];
    {
        let mut f = File::open(path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(*at)).and_then(|_| f.read_exact(&mut old)).map_err(|e| e.to_string())?;
    }
    println!("* {} ({}): {} -> {}", key, value_type_name(*t), cur, text.trim());
    if old == bytes {
        println!("- already set to the requested value");
        return Ok(());
    }
    if dry {
        return Ok(());
    }
    if !force {
        eprintln!("*** Changing fields in a GGUF file can make it unusable. Proceed at your own risk. ***\nType YES to continue:");
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).map_err(|e| e.to_string())?;
        if line.trim() != "YES" {
            println!("Nothing changed.");
            return Ok(());
        }
    }
    let mut f = std::fs::OpenOptions::new().write(true).open(path).map_err(|e| format!("{}: {}", path, e))?;
    f.seek(SeekFrom::Start(*at)).and_then(|_| f.write_all(&bytes)).and_then(|_| f.sync_data()).map_err(|e| e.to_string())?;
    println!("* Field changed.");
    Ok(())
}

pub fn main(args: &[String]) -> Result<(), String> {
    match args.first().map(|s| s.as_str()) {
        Some("hash") => return hash_cmd(&args[1..]),
        Some("set") => return set_cmd(&args[1..]),
        _ => {}
    }
    let mut path = None;
    let (mut tensors, mut all, mut as_json) = (false, false, false);
    for a in args {
        match a.as_str() {
            "--tensors" | "-t" => tensors = true,
            "--all" | "-a" => all = true,
            "--json" => as_json = true,
            "-h" | "--help" => {
                println!("Usage: allmice gguf FILE [--tensors] [--all] [--json]\n  --tensors  also list every tensor\n  --all      print long strings and arrays in full\n  --json     machine-readable output\n       allmice gguf hash FILE [--no-layer]       sha1, sha256 and UUID of the tensor data\n       allmice gguf set FILE KEY VALUE [--dry-run] [--force]   change one number or bool in place");
                return Ok(());
            }
            p if !p.starts_with('-') && path.is_none() => path = Some(p.to_string()),
            other => return Err(format!("unknown option: {}", other)),
        }
    }
    let path = path.ok_or("usage: allmice gguf FILE [--tensors] [--all] [--json]")?;
    let g = read(Path::new(&path), if all { usize::MAX } else { 8 })?;
    let sz = sizes(&g);

    if as_json {
        let mut m = Map::new();
        for (k, _, v, n, _) in &g.meta {
            m.insert(k.clone(), match n { Some(n) => json!({"length": n, "head": v}), None => v.clone() });
        }
        let ts: Vec<Value> = g.tensors.iter().zip(&sz).map(|(t, s)| json!({"name": t.name, "shape": t.dims, "type": type_name(t.ty), "offset": t.offset, "bytes": s})).collect();
        println!("{}", serde_json::to_string_pretty(&json!({"version": g.version, "data_start": g.data_start, "metadata": m, "tensors": if tensors { Value::Array(ts) } else { Value::Null }, "n_tensors": g.tensors.len()})).unwrap_or_default());
        return Ok(());
    }

    println!("{}: GGUF v{}, {} on disk, {} metadata keys, {} tensors", path, g.version, human(g.file_len), g.meta.len(), g.tensors.len());
    for (k, t, v, n, _) in &g.meta {
        match n {
            Some(n) => {
                let items: Vec<String> = v.as_array().map(|a| a.iter().map(|x| short(x, if all { usize::MAX } else { 40 })).collect()).unwrap_or_default();
                let more = if (items.len() as u64) < *n { ", ..." } else { "" };
                println!("  {:<44} {}[{}] = [{}{}]", k, value_type_name(*t), n, items.join(", "), more);
            }
            None => println!("  {:<44} {} = {}", k, value_type_name(*t), short(v, if all { usize::MAX } else { 120 })),
        }
    }
    // a summary by quantisation type is what people look for first
    let mut by_type: Vec<(String, u64, u64)> = Vec::new();
    for (t, s) in g.tensors.iter().zip(&sz) {
        let n = type_name(t.ty);
        match by_type.iter_mut().find(|(x, _, _)| *x == n) {
            Some(e) => { e.1 += 1; e.2 += s; }
            None => by_type.push((n, 1, *s)),
        }
    }
    by_type.sort_by(|a, b| b.2.cmp(&a.2));
    println!("Tensors by type:");
    for (n, c, s) in &by_type {
        println!("  {:<8} {:>5} tensors {:>12}", n, c, human(*s));
    }
    if tensors {
        println!("Tensor table:");
        for (t, s) in g.tensors.iter().zip(&sz) {
            let shape: Vec<String> = t.dims.iter().map(|d| d.to_string()).collect();
            println!("  {:<48} {:<8} [{}] {}", t.name, type_name(t.ty), shape.join(", "), human(*s));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn le64(v: u64) -> Vec<u8> { v.to_le_bytes().to_vec() }

    fn file(name: &str, body: Vec<u8>) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("allmice-dump-{}-{}.gguf", std::process::id(), name));
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(le64(0));
        b.extend(le64(1));
        b.extend(body);
        std::fs::write(&p, b).unwrap();
        p
    }

    #[test]
    fn hostile_headers_are_errors() {
        let key = [le64(1), b"k".to_vec()].concat();
        let cases = vec![
            ("str", [key.clone(), 8u32.to_le_bytes().to_vec(), le64(u64::MAX)].concat()),
            ("arr", [key.clone(), 9u32.to_le_bytes().to_vec(), 4u32.to_le_bytes().to_vec(), le64(u64::MAX)].concat()),
            ("arrstr", [key.clone(), 9u32.to_le_bytes().to_vec(), 8u32.to_le_bytes().to_vec(), le64(3), le64(u64::MAX)].concat()),
        ];
        for (n, body) in cases {
            let p = file(n, body);
            let r = std::panic::catch_unwind(|| read(&p, 8));
            let _ = std::fs::remove_file(&p);
            assert!(matches!(r, Ok(Err(_))), "{}", n);
        }
    }

    #[test]
    fn small_file_reads() {
        let body = [le64(1), b"k".to_vec(), 8u32.to_le_bytes().to_vec(), le64(2), b"hi".to_vec()].concat();
        let p = file("ok", body);
        let g = read(&p, 8).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(g.meta[0].2, json!("hi"));
    }

    #[test]
    fn scalar_parsing_checks_ranges() {
        assert_eq!(parse_scalar(4, "4096").unwrap(), 4096u32.to_le_bytes());
        assert!(parse_scalar(4, "-1").is_err());
        assert!(parse_scalar(4, "4294967296").is_err());
        assert_eq!(parse_scalar(5, "-2").unwrap(), (-2i32).to_le_bytes());
        assert_eq!(parse_scalar(0, "255").unwrap(), [255]);
        assert!(parse_scalar(0, "256").is_err());
        assert_eq!(parse_scalar(7, "TRUE").unwrap(), [1]);
        assert_eq!(parse_scalar(7, "0").unwrap(), [0]);
        assert!(parse_scalar(7, "maybe").is_err());
        assert_eq!(parse_scalar(6, "0.5").unwrap(), 0.5f32.to_le_bytes());
        assert!(parse_scalar(8, "x").is_err());
        assert_eq!(parse_scalar(10, "18446744073709551615").unwrap(), u64::MAX.to_le_bytes());
    }

    #[test]
    fn tensor_sizes_follow_the_type_table() {
        let t = |ty, dims: Vec<u64>| Tensor { name: "x".into(), dims, ty, offset: 0 };
        assert_eq!(tensor_bytes(&t(0, vec![10, 3])), Some(120)); // F32
        assert_eq!(tensor_bytes(&t(12, vec![256, 4])), Some(4 * 144)); // Q4_K
        assert_eq!(tensor_bytes(&t(8, vec![64, 2])), Some(4 * 34)); // Q8_0
        assert_eq!(tensor_bytes(&t(12, vec![100, 1])), None); // not a whole number of blocks
        assert_eq!(tensor_bytes(&t(99, vec![4])), None); // unknown type
        assert_eq!(tensor_bytes(&t(0, vec![u64::MAX, 4])), None); // overflow
    }

    #[test]
    fn uuid_has_version_and_variant_bits() {
        let u = uuid_v5(&[0xffu8; 20]);
        assert_eq!(u, "ffffffff-ffff-5fff-bfff-ffffffffffff");
    }
}
