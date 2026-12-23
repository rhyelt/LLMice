//! `allmice gguf FILE`: dump the metadata and tensor table of a GGUF file without Python (replaces gguf_dump.py).
//! Only the header is read, so it takes milliseconds whatever the size of the file.
use serde_json::{json, Map, Value};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const TYPE_NAMES: [(u32, &str); 38] = [
    (0, "F32"), (1, "F16"), (2, "Q4_0"), (3, "Q4_1"), (6, "Q5_0"), (7, "Q5_1"), (8, "Q8_0"), (9, "Q8_1"),
    (10, "Q2_K"), (11, "Q3_K"), (12, "Q4_K"), (13, "Q5_K"), (14, "Q6_K"), (15, "Q8_K"), (16, "IQ2_XXS"),
    (17, "IQ2_XS"), (18, "IQ3_XXS"), (19, "IQ1_S"), (20, "IQ4_NL"), (21, "IQ3_S"), (22, "IQ2_S"), (23, "IQ4_XS"),
    (24, "I8"), (25, "I16"), (26, "I32"), (27, "I64"), (28, "F64"), (29, "IQ1_M"), (30, "BF16"), (34, "TQ1_0"),
    (35, "TQ2_0"), (39, "MXFP4"), (40, "NVFP4"), (41, "Q1_0"), (42, "Q2_0"), (43, "F8_E4M3"), (4, "Q4_2"), (5, "Q4_3"),
];

fn type_name(t: u32) -> String {
    TYPE_NAMES.iter().find(|(i, _)| *i == t).map(|(_, n)| n.to_string()).unwrap_or_else(|| format!("type{}", t))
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
    pub meta: Vec<(String, u32, Value, Option<u64>)>, // key, value type, value (array head), array length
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
            let (v, n) = value(&mut r, t, array_keep)?;
            if k == "general.alignment" {
                alignment = v.as_u64().unwrap_or(32).max(1);
            }
            meta.push((k, t, v, n));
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

/// Size of each tensor in bytes: the distance to the next tensor's offset (the last one runs to the end of the file).
fn sizes(g: &Gguf) -> Vec<u64> {
    let mut order: Vec<usize> = (0..g.tensors.len()).collect();
    order.sort_by_key(|&i| g.tensors[i].offset);
    let mut out = vec![0u64; g.tensors.len()];
    for (p, &i) in order.iter().enumerate() {
        let end = order.get(p + 1).map(|&j| g.tensors[j].offset).unwrap_or(g.file_len.saturating_sub(g.data_start));
        out[i] = end.saturating_sub(g.tensors[i].offset);
    }
    out
}

pub fn main(args: &[String]) -> Result<(), String> {
    let mut path = None;
    let (mut tensors, mut all, mut as_json) = (false, false, false);
    for a in args {
        match a.as_str() {
            "--tensors" | "-t" => tensors = true,
            "--all" | "-a" => all = true,
            "--json" => as_json = true,
            "-h" | "--help" => {
                println!("Usage: allmice gguf FILE [--tensors] [--all] [--json]\n  --tensors  also list every tensor\n  --all      print long strings and arrays in full\n  --json     machine-readable output");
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
        for (k, _, v, n) in &g.meta {
            m.insert(k.clone(), match n { Some(n) => json!({"length": n, "head": v}), None => v.clone() });
        }
        let ts: Vec<Value> = g.tensors.iter().zip(&sz).map(|(t, s)| json!({"name": t.name, "shape": t.dims, "type": type_name(t.ty), "offset": t.offset, "bytes": s})).collect();
        println!("{}", serde_json::to_string_pretty(&json!({"version": g.version, "metadata": m, "tensors": if tensors { Value::Array(ts) } else { Value::Null }, "n_tensors": g.tensors.len()})).unwrap_or_default());
        return Ok(());
    }

    println!("{}: GGUF v{}, {} on disk, {} metadata keys, {} tensors", path, g.version, human(g.file_len), g.meta.len(), g.tensors.len());
    for (k, t, v, n) in &g.meta {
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
}
