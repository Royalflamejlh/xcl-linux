//! Diagnostic (`XCL_LOOK_STATS=2`): XCL's calls into the process's address space – those that
//! take the locks a look's `GetWriteWatch` waits for – by kind and by the thread that made them:
//! calls, wall time, CPU time in them (wall time off the CPU: waiting for a lock or a core) and
//! bytes covered (VirtualQuery: the region it sized, which it walks). Logged every 10 s with the
//! process's page faults. The title's own memory calls through kernelx count on its threads.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Clone, Copy)]
pub enum Kind { WatchReset, Watch, ResetWatch, Alloc, Free, Protect, Query, WorkingSet, Copy }
const KINDS: [&str; 9] = ["GetWriteWatch(reset)", "GetWriteWatch", "ResetWriteWatch", "VirtualAlloc", "VirtualFree", "VirtualProtect", "VirtualQuery", "QueryWorkingSetEx", "Read/WriteProcessMemory"];
const ROLES: [&str; 6] = ["submitting thread", "xcl-watch-walk", "xcl-look-ahead", "DirectStorage", "other XCL threads", "title/driver threads"];

/// [calls, ns, cycles, bytes, longest ns] of each kind on each role
static SUMS: [[AtomicU64; 5]; KINDS.len() * ROLES.len()] = [const { [const { AtomicU64::new(0) }; 5] }; KINDS.len() * ROLES.len()];

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_LOOK_STATS").is_ok_and(|v| v.trim() == "2"))
}

thread_local! {
    static ROLE: Cell<u8> = const { Cell::new(u8::MAX) };
}

/// The calling thread makes the title's submits (their looks).
pub fn mark_submitter() {
    ROLE.with(|r| r.set(0));
}

fn role() -> usize {
    ROLE.with(|r| {
        if r.get() == u8::MAX {
            let t = std::thread::current();
            r.set(match t.name().unwrap_or("") {
                "xcl-watch-walk" => 1,
                "xcl-look-ahead" => 2,
                n if n.starts_with("xcl-dstorage") || n.starts_with("xcl-ds-") => 3,
                n if n.starts_with("xcl") => 4,
                _ => 5,
            });
        }
        r.get() as usize
    })
}

#[link(name = "kernel32")]
extern "system" {
    fn QueryThreadCycleTime(thread: windows_sys::Win32::Foundation::HANDLE, cycles: *mut u64) -> i32;
}

fn cycles() -> u64 {
    let mut c = 0u64;
    unsafe { QueryThreadCycleTime(windows_sys::Win32::System::Threading::GetCurrentThread(), &mut c) };
    c
}

/// A timed call begins (None: not measured).
#[inline]
pub fn start() -> Option<(Instant, u64)> {
    on().then(|| (Instant::now(), cycles()))
}

/// The call `start` began was a `kind` over `bytes`.
pub fn done(t: Option<(Instant, u64)>, kind: Kind, bytes: usize) {
    let Some((t, c)) = t else { return };
    let ns = t.elapsed().as_nanos() as u64;
    let s = &SUMS[kind as usize * ROLES.len() + role()];
    for (k, v) in [1, ns, cycles().saturating_sub(c), bytes as u64].into_iter().enumerate() {
        s[k].fetch_add(v, Ordering::Relaxed);
    }
    s[4].fetch_max(ns, Ordering::Relaxed);
    static LOGGER: std::sync::Once = std::sync::Once::new();
    LOGGER.call_once(|| drop(std::thread::Builder::new().name("xcl-vm-stats".into()).spawn(log_loop)));
}

fn page_faults() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of_val(&c) as u32;
    unsafe { K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut c, c.cb) };
    (c.PageFaultCount as u64, c.WorkingSetSize as u64)
}

fn log_loop() {
    let (mut t, mut tsc, mut faults) = (Instant::now(), unsafe { core::arch::x86_64::_rdtsc() }, page_faults().0);
    loop {
        std::thread::sleep(std::time::Duration::from_secs(10));
        let (now, now_tsc, (now_faults, ws)) = (Instant::now(), unsafe { core::arch::x86_64::_rdtsc() }, page_faults());
        let secs = now.duration_since(t).as_secs_f64();
        // thread cycle time counts TSC ticks: ticks per ns over the window
        let per_ns = (now_tsc - tsc) as f64 / (secs * 1e9);
        crate::xlog_info!("vm calls (10 s): {:.0} page faults/s, working set {} MB", (now_faults - faults) as f64 / secs, ws >> 20);
        (t, tsc, faults) = (now, now_tsc, now_faults);
        for (r, role) in ROLES.iter().enumerate() {
            let parts: Vec<String> = KINDS
                .iter()
                .enumerate()
                .filter_map(|(k, kind)| {
                    let s: [u64; 5] = std::array::from_fn(|i| SUMS[k * ROLES.len() + r][i].swap(0, Ordering::Relaxed));
                    (s[0] > 0).then(|| {
                        let cpu = s[2] as f64 / per_ns.max(1e-9) * 100.0 / s[1].max(1) as f64;
                        format!("{kind} {:.0}/s {:.2} ms/s (cpu {cpu:.0} %, {:.0} µs each, longest {:.2} ms, {} MB/s)", s[0] as f64 / secs, s[1] as f64 / secs / 1e6, s[1] as f64 / s[0] as f64 / 1e3, s[4] as f64 / 1e6, (s[3] as f64 / secs) as u64 >> 20)
                    })
                })
                .collect();
            if !parts.is_empty() {
                crate::xlog_info!("vm calls (10 s) of the {role}: {}", parts.join("; "));
            }
        }
    }
}

/// `windows_sys::Win32::System::Memory` with XCL's address-space calls timed (`use … as mem` in
/// their place); the other process's calls stay as they are.
#[allow(non_snake_case)]
pub mod os {
    use super::{done, start, Kind};
    use std::ffi::c_void;
    pub use windows_sys::Win32::System::Memory::*;
    use windows_sys::Win32::System::Memory as raw;
    type HANDLE = windows_sys::Win32::Foundation::HANDLE;

    /// A wrapper of `$f` that counts as `$kind` over `$bytes` (of the arguments, and `r` the result).
    macro_rules! timed {
        ($f:path, $name:ident($($a:ident: $t:ty),*) -> $r:ty, |$res:ident| $kind:expr, $bytes:expr) => {
            pub unsafe fn $name($($a: $t),*) -> $r {
                let s = start();
                let $res = $f($($a),*);
                done(s, $kind, $bytes);
                $res
            }
        };
    }
    timed!(raw::VirtualAlloc, VirtualAlloc(a: *const c_void, n: usize, t: u32, p: u32) -> *mut c_void, |r| Kind::Alloc, n);
    timed!(raw::VirtualFree, VirtualFree(a: *mut c_void, n: usize, t: u32) -> i32, |r| Kind::Free, n);
    timed!(raw::VirtualProtect, VirtualProtect(a: *const c_void, n: usize, p: u32, old: *mut u32) -> i32, |r| Kind::Protect, n);
    timed!(raw::VirtualQuery, VirtualQuery(a: *const c_void, m: *mut MEMORY_BASIC_INFORMATION, len: usize) -> usize, |r| Kind::Query, if r != 0 { (*m).RegionSize } else { 0 });
    timed!(raw::VirtualQueryEx, VirtualQueryEx(h: HANDLE, a: *const c_void, m: *mut MEMORY_BASIC_INFORMATION, len: usize) -> usize, |r| Kind::Query, if r != 0 { (*m).RegionSize } else { 0 });
    timed!(raw::GetWriteWatch, GetWriteWatch(f: u32, a: *const c_void, n: usize, out: *mut *mut c_void, count: *mut usize, page: *mut u32) -> u32, |r| if f & 1 != 0 { Kind::WatchReset } else { Kind::Watch }, n);
    timed!(raw::ResetWriteWatch, ResetWriteWatch(a: *const c_void, n: usize) -> u32, |r| Kind::ResetWatch, n);
    // (bytes: the pages asked about, 16 bytes of `pv` each)
    timed!(windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx, K32QueryWorkingSetEx(h: HANDLE, pv: *mut c_void, cb: u32) -> i32, |r| Kind::WorkingSet, cb as usize / 16 * 4096);
    timed!(windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory, ReadProcessMemory(h: HANDLE, a: *const c_void, to: *mut c_void, n: usize, got: *mut usize) -> i32, |r| Kind::Copy, n);
    timed!(windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory, WriteProcessMemory(h: HANDLE, a: *const c_void, from: *const c_void, n: usize, put: *mut usize) -> i32, |r| Kind::Copy, n);
}
