//! The few places where Linux, macOS and Windows differ: process lifetime, signals, CPU topology, memory use and the
//! raw terminal.
use std::path::Path;
use std::process::{Child, Command};

/// Name of the engine executable.
pub const ENGINE_EXE: &str = if cfg!(windows) { "llmice-server.exe" } else { "llmice-server" };

pub fn is_exec(p: &Path) -> bool {
    let Ok(m) = std::fs::metadata(p) else { return false };
    if !m.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        m.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

pub fn home_dir() -> Option<String> {
    let v = if cfg!(windows) { std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) } else { std::env::var_os("HOME") };
    v.map(|h| h.to_string_lossy().to_string())
}

/// Directory for logs and caches.
pub fn cache_dir() -> String {
    #[cfg(windows)]
    {
        if let Some(d) = std::env::var_os("LOCALAPPDATA") {
            return format!("{}\\allmice", d.to_string_lossy());
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(h) = home_dir() {
            return format!("{}/Library/Caches/allmice", h);
        }
    }
    match home_dir() {
        Some(h) => format!("{}/.cache/allmice", h),
        None => ".allmice-cache".to_string(),
    }
}

/// Directory for settings and secrets (the API key list).
pub fn config_dir() -> String {
    #[cfg(windows)]
    {
        if let Some(d) = std::env::var_os("APPDATA") {
            return format!("{}\\allmice", d.to_string_lossy());
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(h) = home_dir() {
            return format!("{}/Library/Application Support/allmice", h);
        }
    }
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME") {
        if !x.is_empty() {
            return format!("{}/allmice", x.to_string_lossy());
        }
    }
    match home_dir() {
        Some(h) => format!("{}/.config/allmice", h),
        None => ".allmice-config".to_string(),
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// signals
// ----------------------------------------------------------------------------------------------------------------------
static TERM_HANDLER: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

#[cfg(unix)]
extern "C" fn on_signal(_: libc::c_int) {
    if let Some(f) = TERM_HANDLER.get() {
        f();
    }
}

#[cfg(windows)]
unsafe extern "system" fn on_ctrl(_: u32) -> i32 {
    if let Some(f) = TERM_HANDLER.get() {
        f();
    }
    1
}

/// Call `f` (async-signal-safe: set a flag) on SIGTERM / SIGINT / Ctrl+C / console close.
pub fn on_terminate(f: fn()) {
    let _ = TERM_HANDLER.set(f);
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGTERM, on_signal as *const () as usize);
        libc::signal(libc::SIGINT, on_signal as *const () as usize);
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }
    #[cfg(windows)]
    unsafe {
        windows_sys::Win32::System::Console::SetConsoleCtrlHandler(Some(on_ctrl), 1);
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// processes
// ----------------------------------------------------------------------------------------------------------------------
/// Make the background server outlive the terminal that started it.
pub fn detach(c: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            c.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        c.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    }
}

/// Ask the OS to kill an engine when allmice dies, even by SIGKILL. Linux: PR_SET_PDEATHSIG (it fires when the
/// spawning *thread* exits, so spawn from one permanent thread). Other systems: the engine watches `LLMICE_PARENT_PID`
/// (see `before_spawn` for Windows, which uses a job object instead).
pub fn die_with_parent(c: &mut Command) {
    c.env("LLMICE_PARENT_PID", std::process::id().to_string());
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            c.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                Ok(())
            });
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        c.creation_flags(CREATE_NO_WINDOW);
    }
}

/// Windows: put the child in a job object that kills it when allmice exits. No-op elsewhere.
pub fn after_spawn(child: &Child) {
    #[cfg(windows)]
    unsafe {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::*;
        static JOB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let job = *JOB.get_or_init(|| {
            let h = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(h, JobObjectExtendedLimitInformation, &info as *const _ as *const _, std::mem::size_of_val(&info) as u32);
            h as usize
        });
        AssignProcessToJobObject(job as _, child.as_raw_handle() as _);
    }
    #[cfg(not(windows))]
    let _ = child;
}

/// Ask an engine to exit cleanly. Windows has no SIGTERM, so the caller falls back to `Child::kill`.
pub fn terminate(child: &Child) {
    #[cfg(unix)]
    unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
    }
    #[cfg(not(unix))]
    let _ = child;
}

/// Resident memory of a child process in bytes, 0 if unknown.
pub fn rss(child: &Child) -> u64 {
    #[cfg(target_os = "linux")]
    {
        return std::fs::read_to_string(format!("/proc/{}/status", child.id()))
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1).and_then(|x| x.parse::<u64>().ok())))
            .map(|kb| kb * 1024)
            .unwrap_or(0);
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        return Command::new("ps")
            .args(["-o", "rss=", "-p", &child.id().to_string()])
            .output()
            .ok()
            .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
            .map(|kb| kb * 1024)
            .unwrap_or(0);
    }
    #[cfg(windows)]
    unsafe {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        let mut pmc: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        if GetProcessMemoryInfo(child.as_raw_handle() as _, &mut pmc, pmc.cb) != 0 {
            return pmc.WorkingSetSize as u64;
        }
        0
    }
}

// ----------------------------------------------------------------------------------------------------------------------
// CPU topology
// ----------------------------------------------------------------------------------------------------------------------
/// Number of physical cores, if it can be found.
pub fn physical_cores() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let mut sib = std::collections::HashSet::new();
        for e in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
            let n = e.file_name().to_string_lossy().to_string();
            if n.len() > 3 && n.starts_with("cpu") && n[3..].chars().all(|c| c.is_ascii_digit()) {
                if let Ok(s) = std::fs::read_to_string(e.path().join("topology/thread_siblings_list")) {
                    sib.insert(s.trim().to_string());
                }
            }
        }
        return if sib.is_empty() { None } else { Some(sib.len()) };
    }
    #[cfg(target_os = "macos")]
    {
        let o = Command::new("sysctl").args(["-n", "hw.physicalcpu"]).output().ok()?;
        return String::from_utf8_lossy(&o.stdout).trim().parse().ok();
    }
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::SystemInformation::{GetLogicalProcessorInformation, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION};
        let mut len: u32 = 0;
        GetLogicalProcessorInformation(std::ptr::null_mut(), &mut len);
        if len == 0 {
            return None;
        }
        let n = len as usize / std::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
        let mut buf: Vec<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> = vec![std::mem::zeroed(); n];
        if GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut len) == 0 {
            return None;
        }
        let cores = buf.iter().filter(|i| i.Relationship == RelationProcessorCore).count();
        return if cores > 0 { Some(cores) } else { None };
    }
    #[allow(unreachable_code)]
    None
}

// ----------------------------------------------------------------------------------------------------------------------
// terminal
// ----------------------------------------------------------------------------------------------------------------------
/// Raw-mode line editor with a hook on the first keystroke. Returns `None` if there is no raw mode on this platform
/// or stdin is not a terminal, so the caller reads a plain line instead; `Some(None)` is end of input.
#[cfg(unix)]
pub fn raw_line(prompt: &str, on_first_key: &mut dyn FnMut()) -> Option<Option<String>> {
    use std::io::Write;
    print!("{}", prompt);
    let _ = std::io::stdout().flush();
    unsafe {
        let mut old: libc::termios = std::mem::zeroed();
        if libc::tcgetattr(0, &mut old) != 0 {
            return None;
        }
        let mut raw = old;
        raw.c_lflag &= !(libc::ICANON | libc::ECHO);
        raw.c_cc[libc::VMIN] = 1;
        raw.c_cc[libc::VTIME] = 0;
        libc::tcsetattr(0, libc::TCSADRAIN, &raw);
        let mut buf: Vec<u8> = Vec::new();
        let mut first = true;
        let redraw = |buf: &Vec<u8>| {
            print!("\r\x1b[2K{}{}", prompt, String::from_utf8_lossy(buf));
            let _ = std::io::stdout().flush();
        };
        let result = loop {
            let mut b = [0u8; 1];
            let n = libc::read(0, b.as_mut_ptr() as *mut libc::c_void, 1);
            if n <= 0 {
                break if buf.is_empty() { None } else { Some(String::from_utf8_lossy(&buf).to_string()) };
            }
            if first {
                first = false;
                on_first_key();
            }
            match b[0] {
                b'\n' | b'\r' => {
                    println!();
                    break Some(String::from_utf8_lossy(&buf).to_string());
                }
                4 if buf.is_empty() => {
                    println!();
                    break None;
                }
                3 => {
                    println!("^C");
                    break Some(String::new());
                }
                127 | 8 => {
                    while let Some(last) = buf.pop() {
                        if last & 0xC0 != 0x80 {
                            break;
                        }
                    }
                    redraw(&buf);
                }
                27 => {
                    // swallow an escape sequence (arrow keys etc.) without blocking on a lone Esc
                    let mut tio = raw;
                    tio.c_cc[libc::VMIN] = 0;
                    tio.c_cc[libc::VTIME] = 1;
                    libc::tcsetattr(0, libc::TCSANOW, &tio);
                    let mut x = [0u8; 1];
                    if libc::read(0, x.as_mut_ptr() as *mut libc::c_void, 1) == 1 && x[0] == b'[' {
                        while libc::read(0, x.as_mut_ptr() as *mut libc::c_void, 1) == 1 && !(0x40..=0x7e).contains(&x[0]) {}
                    }
                    libc::tcsetattr(0, libc::TCSANOW, &raw);
                }
                c if c >= 32 || c == b'\t' => {
                    buf.push(c);
                    if std::str::from_utf8(&buf).is_ok() {
                        redraw(&buf);
                    }
                }
                _ => {}
            }
        };
        libc::tcsetattr(0, libc::TCSADRAIN, &old);
        Some(result)
    }
}

/// Windows consoles edit the line themselves, so there is no first-keystroke hook there: the model wakes when the
/// line is sent.
#[cfg(not(unix))]
pub fn raw_line(_prompt: &str, _on_first_key: &mut dyn FnMut()) -> Option<Option<String>> {
    None
}
