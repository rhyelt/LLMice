//! One llmice-server process per loaded model, plus the manager that loads, reuses and unloads them.
use crate::store::*;
use crate::sys::{self, ENGINE_EXE};
use crate::util::*;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{channel, Sender};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

// ----------------------------------------------------------------------------------------------------------------------
// engine lookup, thread defaults, spawning
// ----------------------------------------------------------------------------------------------------------------------
fn exe_dir() -> PathBuf {
    std::env::current_exe().ok().and_then(|p| std::fs::canonicalize(p).ok()).and_then(|p| p.parent().map(|d| d.to_path_buf())).unwrap_or_else(|| PathBuf::from("."))
}

fn is_exec(p: &PathBuf) -> bool {
    crate::sys::is_exec(p)
}

pub fn find_engine() -> Option<PathBuf> {
    let here = exe_dir();
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Some(e) = env_first(&["ALLMICE_ENGINE"]) {
        cands.push(PathBuf::from(e));
    }
    cands.push(here.join(format!("../build/bin/{}", ENGINE_EXE)));
    cands.push(here.join(format!("../../../build/bin/{}", ENGINE_EXE))); // allmice/target/release -> repo root
    cands.push(here.join(format!("../../build/bin/{}", ENGINE_EXE)));
    cands.push(here.join(ENGINE_EXE));
    if let Some(path) = std::env::var_os("PATH") {
        for d in std::env::split_paths(&path) {
            cands.push(d.join(ENGINE_EXE));
        }
    }
    cands.into_iter().find(is_exec).and_then(|p| std::fs::canonicalize(p).ok())
}

/// (logical, decode) thread counts. Decode is memory-bound: on SMT CPUs one extra thread per two physical cores
/// matches all-logical speed with about 20% less CPU time (measured on a 2c/4t laptop). Prompt processing is
/// compute-bound and uses every logical CPU.
pub fn default_threads() -> (usize, usize) {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let phys = sys::physical_cores().unwrap_or(logical);
    if phys >= logical {
        return (logical, logical);
    }
    (logical, logical.min(phys + (phys / 2).max(1)))
}

struct SpawnReq {
    cmd: Vec<String>,
    env: Vec<(String, String)>,
    log: File,
    reply: Sender<std::io::Result<Child>>,
}

/// PR_SET_PDEATHSIG fires when the spawning *thread* exits, so every engine is spawned from one permanent thread.
fn spawner() -> &'static Mutex<Sender<SpawnReq>> {
    static S: OnceLock<Mutex<Sender<SpawnReq>>> = OnceLock::new();
    S.get_or_init(|| {
        let (tx, rx) = channel::<SpawnReq>();
        std::thread::spawn(move || {
            for req in rx {
                let mut c = Command::new(&req.cmd[0]);
                c.args(&req.cmd[1..]).envs(req.env.iter().cloned()).stdin(Stdio::null());
                match (req.log.try_clone(), req.log.try_clone()) {
                    (Ok(o), Ok(e)) => {
                        c.stdout(Stdio::from(o)).stderr(Stdio::from(e));
                    }
                    _ => {}
                }
                sys::die_with_parent(&mut c);
                let r = c.spawn();
                if let Ok(child) = &r {
                    sys::after_spawn(child);
                }
                let _ = req.reply.send(r);
            }
        });
        Mutex::new(tx)
    })
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").and_then(|l| l.local_addr()).map(|a| a.port()).unwrap_or(0)
}

/// Secret shared by this daemon and the engines it starts, made fresh at every daemon start. The engine refuses requests
/// without it (LLAMA_API_KEY, passed in the environment because /proc/PID/cmdline is readable by every user), so another
/// program on this machine cannot talk to an engine's loopback port directly.
pub fn engine_token() -> &'static str {
    static T: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut b = [0u8; 32];
        getrandom::getrandom(&mut b).expect("no secure random source for the engine key");
        crate::store::hex(&b)
    })
}

pub fn engine_auth() -> String {
    format!("Bearer {}", engine_token())
}

pub fn local_agent(read_secs: u64) -> ureq::Agent {
    ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10)).timeout_read(Duration::from_secs(read_secs)).build()
}

// ----------------------------------------------------------------------------------------------------------------------
// Engine
// ----------------------------------------------------------------------------------------------------------------------
pub struct EState {
    pub busy: i64,
    pub expires: f64,
    pub keep_alive: f64,
    pub child: Option<Child>,
    pub load_ns: i64,
    pub load_reported: bool,
    pub threads: usize,
    pub threads_batch: usize,
    pub idle_drop: u64,
}

pub struct Engine {
    pub name: String,
    pub path: PathBuf,
    pub mmproj: Option<PathBuf>,
    pub ctx: u64,
    pub embedding: bool,
    pub lora: Vec<PathBuf>,
    pub port: u16,
    pub size: u64,
    pub st: Mutex<EState>,
}

impl Engine {
    pub fn new(name: &str, path: PathBuf, mmproj: Option<PathBuf>, ctx: u64, embedding: bool, lora: Vec<PathBuf>) -> Engine {
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        Engine {
            name: name.to_string(),
            path,
            mmproj,
            ctx,
            embedding,
            lora,
            port: free_port(),
            size,
            st: Mutex::new(EState { busy: 0, expires: now_secs() + 300.0, keep_alive: 300.0, child: None, load_ns: 0, load_reported: false, threads: 0, threads_batch: 0, idle_drop: 0 }),
        }
    }

    pub fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{}", self.port, path)
    }

    /// Resident memory of the engine process in bytes (0 if unavailable).
    pub fn rss(&self) -> u64 {
        self.st.lock().unwrap().child.as_ref().map(sys::rss).unwrap_or(0)
    }

    pub fn alive(&self) -> bool {
        match self.st.lock().unwrap().child.as_mut() {
            Some(c) => matches!(c.try_wait(), Ok(None)),
            None => false,
        }
    }

    pub fn start(&self) -> Result<(), String> {
        let exe = find_engine().ok_or("llmice-server not found; build llmice.cpp or set ALLMICE_ENGINE")?;
        let (logical, decode) = default_threads();
        let threads = env_or(&["ALLMICE_THREADS", "OLLAMA_NUM_THREAD"], &decode.to_string());
        let batch = env_or(&["ALLMICE_THREADS_BATCH"], &logical.to_string());
        let mut cmd: Vec<String> = vec![
            exe.to_string_lossy().to_string(),
            "-m".into(),
            self.path.to_string_lossy().to_string(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            self.port.to_string(),
            "-t".into(),
            threads.clone(),
            "-tb".into(),
            batch.clone(),
            "-c".into(),
            self.ctx.to_string(),
            "-np".into(),
            "1".into(),
            "--jinja".into(),
            "--reasoning-format".into(),
            "deepseek".into(),
            "--no-webui".into(),
            "--cache-reuse".into(),
            "256".into(),
        ];
        let mut idle_drop_secs = 0u64;
        // lazy tensor reads: lookup-only tables (e.g. per-layer embeddings) stay on disk, same speed, less RAM
        cmd.extend(["--lazy-mode".into(), env_or(&["ALLMICE_LAZY"], "on")]);
        // idle drop: after N idle seconds the weights leave RAM (process, context and KV cache stay); the next
        // request reads them back sequentially. Off by default: waking costs about 8 s for a 5 GB model on SATA.
        let idle_drop = env_or(&["ALLMICE_IDLE_DROP"], "0");
        if !idle_drop.is_empty() && idle_drop.chars().all(|c| c.is_ascii_digit()) && idle_drop.parse::<u64>().unwrap_or(0) > 0 {
            cmd.extend(["--idle-drop-seconds".into(), idle_drop.clone()]);
            idle_drop_secs = idle_drop.parse().unwrap_or(0);
        }
        // TriAttention: keep about N tokens of KV cache per conversation, evicting the least useful (off by default)
        let tri = env_or(&["ALLMICE_TRIATTN"], "0");
        if tri.parse::<u64>().map(|v| v > 0).unwrap_or(false) && !self.embedding {
            cmd.extend(["--triattn-budget".into(), tri]);
        }
        // models larger than RAM: keep part of the layers resident, read the rest ahead and release it after use (MoE:
        // only the selected experts). "auto" uses the available RAM or the cgroup limit and does nothing when the model
        // fits. ALLMICE_MAX_RESIDENT takes MiB, "auto" or "off".
        let resident = env_or(&["ALLMICE_MAX_RESIDENT"], "auto");
        if resident != "off" && resident != "0" && (resident == "auto" || resident.chars().all(|c| c.is_ascii_digit())) {
            cmd.extend(["--max-resident".into(), resident]);
        }
        // dedicated GPUs: llmice-server offloads automatically when it was built with CUDA, HIP, Vulkan, Metal or SYCL;
        // these two override that (layers on the GPU, e.g. 99 or 0; device list, e.g. CUDA0,CUDA1)
        let ngl = env_or(&["ALLMICE_GPU_LAYERS"], "");
        if !ngl.is_empty() && (ngl == "auto" || ngl == "all" || ngl.chars().all(|c| c.is_ascii_digit())) {
            cmd.extend(["-ngl".into(), ngl]);
        }
        let dev = env_or(&["ALLMICE_DEVICE"], "");
        if !dev.is_empty() && dev.chars().all(|c| c.is_ascii_alphanumeric() || c == ',' || c == '_' || c == '-') {
            cmd.extend(["--device".into(), dev]);
        }
        let spec = env_or(&["ALLMICE_SPEC"], "ngram-mod");
        if spec != "none" && !self.embedding {
            cmd.extend(["--spec-type".into(), spec]);
        }
        if self.embedding {
            cmd.push("--embedding".into());
        }
        if let Some(mm) = &self.mmproj {
            cmd.extend(["--mmproj".into(), mm.to_string_lossy().to_string()]);
        }
        if !self.lora.is_empty() {
            cmd.extend(["--lora".into(), self.lora.iter().map(|p| p.to_string_lossy().to_string()).collect::<Vec<_>>().join(",")]);
        }
        // MoE models: page an expert out of RAM when the router has not picked it for N seconds (untested on real MoE models)
        let mut envs: Vec<(String, String)> = vec![("LLAMA_API_KEY".into(), engine_token().to_string())];
        let expert_idle = env_or(&["ALLMICE_EXPERT_IDLE"], "0");
        if expert_idle.parse::<f64>().map(|v| v > 0.0).unwrap_or(false) {
            envs.push(("LLMICE_EXPERT_IDLE_S".into(), expert_idle));
        }
        let logdir = std::path::Path::new(cache_dir()).join("logs");
        let _ = std::fs::create_dir_all(&logdir);
        let safe: String = self.name.chars().map(|c| if c.is_alphanumeric() || c == '_' || c == '.' || c == '-' { c } else { '_' }).collect();
        let logpath = logdir.join(format!("{}.log", safe));
        let log = File::create(&logpath).map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        let (tx, rx) = channel();
        spawner().lock().unwrap().send(SpawnReq { cmd, env: envs, log, reply: tx }).map_err(|e| e.to_string())?;
        let child = rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        {
            let mut st = self.st.lock().unwrap();
            st.child = Some(child);
            st.threads = threads.parse().unwrap_or(0);
            st.threads_batch = batch.parse().unwrap_or(0);
            st.idle_drop = idle_drop_secs;
        }
        let ag = local_agent(2);
        let deadline = Instant::now() + Duration::from_secs(600);
        while Instant::now() < deadline {
            {
                let mut st = self.st.lock().unwrap();
                if let Some(c) = st.child.as_mut() {
                    if let Ok(Some(status)) = c.try_wait() {
                        return Err(format!("engine exited with {} (see {})", status, logpath.display()));
                    }
                }
            }
            if let Ok(r) = ag.get(&self.url("/health")).call() {
                if r.status() == 200 {
                    self.st.lock().unwrap().load_ns = t0.elapsed().as_nanos() as i64;
                    return Ok(());
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        self.stop();
        Err("engine start timed out".into())
    }

    pub fn stop(&self) {
        let child = self.st.lock().unwrap().child.take();
        if let Some(mut c) = child {
            if matches!(c.try_wait(), Ok(None)) {
                sys::terminate(&c);
                let t0 = Instant::now();
                while t0.elapsed() < Duration::from_secs(8) {
                    if matches!(c.try_wait(), Ok(Some(_))) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// Manager
// ----------------------------------------------------------------------------------------------------------------------
pub struct Manager {
    engines: Mutex<HashMap<String, Arc<Engine>>>,
    /// Loading a model is serialised (two loads at once would compete for RAM and the disk), but only loads wait here:
    /// requests for models that are already loaded, `ps` and `release` use the map lock, which is never held while an
    /// engine starts or stops.
    load_gate: Mutex<()>,
    pub default_keep: f64,
}

type Map = HashMap<String, Arc<Engine>>;

/// Seconds without requests and without loaded models before the on-demand daemon exits (ALLMICE_DAEMON_IDLE, 0 = never).
fn daemon_idle_secs() -> f64 {
    env_or(&["ALLMICE_DAEMON_IDLE"], "600").parse::<f64>().unwrap_or(600.0)
}

impl Manager {
    pub fn new() -> &'static Manager {
        let m: &'static Manager = Box::leak(Box::new(Manager {
            engines: Mutex::new(HashMap::new()),
            load_gate: Mutex::new(()),
            default_keep: parse_duration(&json!(env_or(&["ALLMICE_KEEP_ALIVE", "OLLAMA_KEEP_ALIVE"], "5m")), 300.0),
        }));
        // the one background thread of the daemon: unloads expired models, handles termination, ends an idle daemon
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(1));
            if STOP.load(Ordering::SeqCst) {
                m.stop_all();
                std::process::exit(0);
            }
            let (victims, empty) = {
                let mut g = m.engines.lock().unwrap();
                let dead: Vec<String> = g
                    .iter()
                    .filter(|(_, e)| {
                        if !e.alive() {
                            return true; // alive() takes the state lock itself, so it is called before this function takes it
                        }
                        let st = e.st.lock().unwrap();
                        st.busy == 0 && st.expires <= now_secs()
                    })
                    .map(|(k, _)| k.clone())
                    .collect();
                let v: Vec<Arc<Engine>> = dead.iter().filter_map(|k| g.remove(k)).collect();
                (v, g.is_empty())
            };
            for e in victims {
                e.stop(); // outside the map lock: stopping can take seconds
            }
            let idle = daemon_idle_secs();
            if empty && idle > 0.0 && ACTIVE.load(Ordering::SeqCst) == 0 && now_secs() - LAST_ACTIVITY.load(Ordering::SeqCst) as f64 > idle {
                std::process::exit(0); // nothing is loaded, so there is nothing to stop; any command starts the daemon again
            }
        });
        m
    }

    pub fn resolve(&self, raw: &str) -> ApiResult<(ModelName, Value, PathBuf)> {
        let name = ModelName::parse(raw).map_err(|e| ApiError::new(400, e))?;
        let m = read_manifest(&name).ok_or_else(|| ApiError::new(404, format!("model '{}' not found", raw)))?;
        let mp = layers_of(&m, "model");
        let digest = mp.first().and_then(|l| jstr(l, "digest")).ok_or_else(|| ApiError::new(404, format!("model '{}' has no weights layer", raw)))?.to_string();
        Ok((name, m, blob_path(&digest)))
    }

    fn touch(&self, e: &Engine, keep: &Value) {
        let ka = parse_duration(keep, self.default_keep);
        let mut st = e.st.lock().unwrap();
        st.keep_alive = ka;
        st.expires = if ka < 0.0 { f64::INFINITY } else { now_secs() + ka };
    }

    /// Return a loaded Engine with busy incremented. The caller must call release().
    pub fn acquire(&self, raw: &str, ctx: Option<u64>, need_mmproj: bool, keep: &Value) -> ApiResult<Arc<Engine>> {
        let (name, m, path) = self.resolve(raw)?;
        let key = name.short();
        let meta = read_gguf_meta(&path).map_err(|e| ApiError::new(500, e))?;
        let arch = meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
        let embedding = meta.keys().any(|k| k.ends_with(".pooling_type")) && ["bert", "nomic-bert", "jina-bert-v2", "modern-bert", "neo-bert"].contains(&arch);
        let mctx = meta.iter().find(|(k, v)| k.ends_with(".context_length") && v.is_u64()).and_then(|(_, v)| v.as_u64()).unwrap_or(default_ctx());
        let asked = ctx.filter(|c| *c > 0).unwrap_or(default_ctx());
        let want_ctx = if mctx > 0 { asked.min(mctx) } else { asked };
        let proj = layers_of(&m, "projector");
        let mmproj = if need_mmproj { proj.first().and_then(|l| jstr(l, "digest")).map(blob_path) } else { None };
        let lora: Vec<PathBuf> = layers_of(&m, "adapter").iter().filter_map(|l| jstr(l, "digest").map(blob_path)).collect();

        let matches = |e: &Arc<Engine>| e.alive() && e.ctx == want_ctx && (mmproj.is_none() || e.mmproj.is_some()) && e.embedding == embedding;
        let hit = |this: &Manager, g: &Map| -> Option<Arc<Engine>> {
            let e = g.get(&key).filter(|e| matches(e))?.clone();
            e.st.lock().unwrap().busy += 1;
            this.touch(&e, keep);
            Some(e)
        };
        if let Some(e) = hit(self, &self.engines.lock().unwrap()) {
            return Ok(e);
        }
        let _gate = self.load_gate.lock().unwrap();
        let mut victims: Vec<Arc<Engine>> = Vec::new();
        {
            let mut g = self.engines.lock().unwrap();
            if let Some(e) = hit(self, &g) {
                return Ok(e); // another request loaded it while this one waited for the gate
            }
            if let Some(old) = g.remove(&key) {
                victims.push(old); // loaded with another context size or without the projector
            }
            while g.len() >= max_loaded() {
                let victim = g
                    .iter()
                    .filter(|(_, x)| x.st.lock().unwrap().busy == 0)
                    .min_by(|a, b| {
                        let ea = a.1.st.lock().unwrap().expires;
                        let eb = b.1.st.lock().unwrap().expires;
                        ea.partial_cmp(&eb).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(k, _)| k.clone());
                match victim.and_then(|k| g.remove(&k)) {
                    Some(v) => victims.push(v),
                    None => break,
                }
            }
        }
        for v in victims {
            v.stop(); // frees the RAM before the new engine starts, without blocking other requests
        }
        let e = Arc::new(Engine::new(&key, path, mmproj, want_ctx, embedding, lora));
        e.start().map_err(|err| ApiError::new(500, err))?;
        e.st.lock().unwrap().busy += 1;
        self.engines.lock().unwrap().insert(key, e.clone());
        self.touch(&e, keep);
        Ok(e)
    }

    pub fn release(&self, e: &Arc<Engine>, keep: &Value) {
        let expired_idle = {
            let mut g = self.engines.lock().unwrap();
            {
                let mut st = e.st.lock().unwrap();
                st.busy = (st.busy - 1).max(0);
            }
            if !keep.is_null() {
                self.touch(e, keep);
            } else {
                let ka = e.st.lock().unwrap().keep_alive;
                if ka == self.default_keep {
                    self.touch(e, &Value::Null);
                } else {
                    self.touch(e, &json!(ka));
                }
            }
            let (expired, idle) = {
                let st = e.st.lock().unwrap();
                (st.expires <= now_secs(), st.busy == 0)
            };
            if expired && idle && g.get(&e.name).map(|x| Arc::ptr_eq(x, e)).unwrap_or(false) {
                g.remove(&e.name)
            } else {
                None
            }
        };
        if let Some(v) = expired_idle {
            v.stop();
        }
    }

    pub fn unload(&self, raw: &str) {
        if let Ok(n) = ModelName::parse(raw) {
            let v = self.engines.lock().unwrap().remove(&n.short());
            if let Some(v) = v {
                v.stop();
            }
        }
    }

    /// Wake hint: if the model is loaded and its weights were paged out by ALLMICE_IDLE_DROP, start reading them back
    /// now so the next request does not wait for the SSD. Returns true if an engine was told.
    pub fn wake(&self, raw: &str) -> bool {
        let key = match ModelName::parse(raw) {
            Ok(n) => n.short(),
            Err(_) => return false,
        };
        let port = {
            let g = self.engines.lock().unwrap();
            g.get(&key).filter(|e| e.alive()).map(|e| e.port)
        };
        match port {
            Some(p) => local_agent(5).post(&format!("http://127.0.0.1:{}/wake", p)).set("Authorization", &engine_auth()).send_bytes(b"").is_ok(),
            None => false,
        }
    }

    pub fn stop_all(&self) {
        let all: Vec<Arc<Engine>> = {
            let mut g = self.engines.lock().unwrap();
            g.drain().map(|(_, e)| e).collect()
        };
        for e in all {
            e.stop();
        }
    }

    pub fn ps(&self) -> Vec<Arc<Engine>> {
        let g = self.engines.lock().unwrap();
        g.values().filter(|e| e.alive()).cloned().collect()
    }
}
