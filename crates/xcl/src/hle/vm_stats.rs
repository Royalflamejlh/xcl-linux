//! Diagnostic (`XCL_LOOK_STATS=2`): XCL's calls into the process's address space – those that
//! take the locks a look's `GetWriteWatch` waits for – by kind and by the thread that made them:
//! calls, wall time, CPU time in them (wall time off the CPU: waiting for a lock or a core) and
//! bytes covered (VirtualQuery: the region it sized, which it walks). Logged every 10 s with the
//! process's page faults. The title's own memory calls through kernelx count on its threads; the
//! VirtualQuery calls kernelx passes on for the title count apart from XCL's own (`TitleQuery`).
//! The same sums per call site of XCL (and role) go into a small table, and the ten that took the
//! longest in the window are logged too, so a kind's time can be put on the code that spends it.
//! The title's queries are also counted by the memory they were about, answered by XCL or asked of
//! the system, and those asked by the title's code that made them (`title_query`).

use std::cell::Cell;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Clone, Copy)]
pub enum Kind { WatchReset, Watch, ResetWatch, Alloc, Free, Protect, Query, WorkingSet, Copy, TitleQuery, PhysicalPages, CommitSum }
const KINDS: [&str; 12] = ["GetWriteWatch(reset)", "GetWriteWatch", "ResetWriteWatch", "VirtualAlloc", "VirtualFree", "VirtualProtect", "VirtualQuery", "QueryWorkingSetEx", "Read/WriteProcessMemory", "VirtualQuery for the title", "physical page calls", "commit sums over the address space"];
const ROLES: [&str; 6] = ["submitting thread", "xcl-watch-walk", "xcl-look-ahead", "DirectStorage", "other XCL threads", "title/driver threads"];

/// [calls, ns, cycles, bytes, longest ns] of each kind on each role
static SUMS: [[AtomicU64; 5]; KINDS.len() * ROLES.len()] = [const { [const { AtomicU64::new(0) }; 5] }; KINDS.len() * ROLES.len()];

/// One call site's sums on one role: `key` is `site_key` (0: a free slot), `sums` are [calls, ns,
/// cycles, bytes] since the last log.
struct Site {
    key: AtomicU64,
    sums: [AtomicU64; 4],
}

/// The call sites seen so far (open addressing; a site that finds no slot counts in `SITES_LOST`).
static SITES: [Site; 512] = [const { Site { key: AtomicU64::new(0), sums: [const { AtomicU64::new(0) }; 4] } }; 512];
static SITES_LOST: AtomicU64 = AtomicU64::new(0);

/// A call site, the role of the thread and the kind as one non-zero key: the address of the
/// site's `Location` (user-mode, below 2^47) above role (4 bits) and kind (4 bits).
fn site_key(at: &'static Location<'static>, role: usize, kind: Kind) -> u64 {
    (at as *const Location as u64) << 8 | (role as u64 & 15) << 4 | (kind as u64 & 15)
}

/// The site, role and kind of a `site_key`.
fn site_of(key: u64) -> (&'static Location<'static>, usize, usize) {
    // SAFETY: keys are made only by `site_key` from a `&'static Location`
    (unsafe { &*((key >> 8) as *const Location<'static>) }, (key >> 4 & 15) as usize, (key & 15) as usize)
}

/// The slot of `key` in `table`, taken if it has none yet (None: the table is full).
fn site_slot(table: &[Site], key: u64) -> Option<&Site> {
    let mut i = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize % table.len();
    for _ in 0..table.len() {
        let s = &table[i];
        let k = s.key.load(Ordering::Relaxed);
        if k == key {
            return Some(s);
        }
        if k == 0 {
            match s.key.compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return Some(s),
                Err(k) if k == key => return Some(s),
                Err(_) => {}
            }
        }
        i = (i + 1) % table.len();
    }
    None
}

/// The `n` sites of `table` that took the longest since the last call, each with its [calls, ns,
/// cycles, bytes], longest first; the sums are taken (set to 0). One call site can have more than
/// one `Location` (a copy in each codegen unit its function is inlined into): their sums are added
/// up under the first, so the site is not split across lines nor pushed out of the top.
fn take_top(table: &[Site], n: usize) -> Vec<(u64, [u64; 4])> {
    let place = |key: u64| {
        let (at, role, kind) = site_of(key);
        (at.file(), at.line(), at.column(), role, kind)
    };
    let mut all: Vec<(u64, [u64; 4])> = Vec::new();
    for s in table {
        let key = s.key.load(Ordering::Relaxed);
        if key == 0 {
            continue;
        }
        let v: [u64; 4] = std::array::from_fn(|i| s.sums[i].swap(0, Ordering::Relaxed));
        if v[0] == 0 {
            continue;
        }
        match all.iter_mut().find(|(k, _)| place(*k) == place(key)) {
            Some((_, sums)) => sums.iter_mut().zip(v).for_each(|(a, b)| *a += b),
            None => all.push((key, v)),
        }
    }
    all.sort_by(|a, b| b.1[1].cmp(&a.1[1]).then(b.1[0].cmp(&a.1[0])));
    all.truncate(n);
    all
}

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

/// The call `start` began was a `kind` over `bytes`, made from the caller's call site (through
/// the `#[track_caller]` wrappers of `os`, the site that called the wrapper).
#[track_caller]
pub fn done(t: Option<(Instant, u64)>, kind: Kind, bytes: usize) {
    let Some((t, c)) = t else { return };
    let ns = t.elapsed().as_nanos() as u64;
    let role = role();
    let s = &SUMS[kind as usize * ROLES.len() + role];
    let v = [1, ns, cycles().saturating_sub(c), bytes as u64];
    for (k, v) in v.into_iter().enumerate() {
        s[k].fetch_add(v, Ordering::Relaxed);
    }
    s[4].fetch_max(ns, Ordering::Relaxed);
    match site_slot(&SITES, site_key(Location::caller(), role, kind)) {
        Some(site) => {
            for (k, v) in v.into_iter().enumerate() {
                site.sums[k].fetch_add(v, Ordering::Relaxed);
            }
        }
        None => {
            SITES_LOST.fetch_add(1, Ordering::Relaxed);
        }
    }
    log_soon();
}

fn log_soon() {
    static LOGGER: std::sync::Once = std::sync::Once::new();
    LOGGER.call_once(|| drop(std::thread::Builder::new().name("xcl-vm-stats".into()).spawn(log_loop)));
}

/// What one of the title's memory queries was about.
const PLACES: [&str; 8] = ["the coherent window", "the sparse windows", "the view windows", "graphics reservations", "images", "mapped files", "stacks", "other memory"];
const STATES: [&str; 3] = ["committed", "reserved", "free"];

/// [answered by XCL, asked of the system, ns asked, longest ns asked, region bytes asked] of each
/// place and state
static TITLE: [[AtomicU64; 5]; PLACES.len() * STATES.len()] = [const { [const { AtomicU64::new(0) }; 5] }; PLACES.len() * STATES.len()];

/// The callers of the title's queries the system answered: `key` the return address in the
/// title's code, `sums` [calls, ns, 0, 0].
static CALLERS: [Site; 256] = [const { Site { key: AtomicU64::new(0), sums: [const { AtomicU64::new(0) }; 4] } }; 256];

fn place_of(p: usize, m: Option<&windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION>) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_IMAGE, MEM_MAPPED};
    if let Some(u) = crate::gpu::uma::get() {
        if u.is_committed(p) {
            return 0;
        }
        if u.is_sparse(p) {
            return 1;
        }
        if u.is_view(p) {
            return 2;
        }
    }
    if crate::hle::kernelx::in_graphics_reservation(p) {
        return 3;
    }
    let (mut low, mut high) = (0usize, 0usize);
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut low, &mut high) };
    match m.map(|m| m.Type) {
        Some(MEM_IMAGE) => 4,
        Some(MEM_MAPPED) => 5,
        _ if (low..high).contains(&p) => 6,
        _ => 7,
    }
}

/// One of the title's memory queries (kernelx's VirtualQuery, VirtualQueryEx, XMemVirtualQuery)
/// about `p`, begun at `t`: answered by XCL, or `asked` of the system; `m` the answer (None: it
/// failed).
pub fn title_query(t: Option<(Instant, u64)>, p: usize, asked: bool, m: Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION>) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};
    let Some((t, _)) = t else { return };
    let ns = t.elapsed().as_nanos() as u64;
    let state = match m.map(|m| m.State) {
        Some(MEM_COMMIT) => 0,
        Some(MEM_RESERVE) => 1,
        _ => 2,
    };
    let s = &TITLE[place_of(p, m.as_ref()) * STATES.len() + state];
    log_soon();
    if !asked {
        s[0].fetch_add(1, Ordering::Relaxed);
        return;
    }
    s[1].fetch_add(1, Ordering::Relaxed);
    s[2].fetch_add(ns, Ordering::Relaxed);
    s[3].fetch_max(ns, Ordering::Relaxed);
    s[4].fetch_add(m.map_or(0, |m| m.RegionSize as u64), Ordering::Relaxed);
    match site_slot(&CALLERS, (caller() as u64).max(1)) {
        Some(c) => {
            c.sums[0].fetch_add(1, Ordering::Relaxed);
            c.sums[1].fetch_add(ns, Ordering::Relaxed);
        }
        None => {
            SITES_LOST.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The lines of the title's queries since the last call (their sums are taken): by place and
/// state, then the callers of those asked of the system that took the longest.
fn title_lines(secs: f64) -> Vec<String> {
    let per_s = |n: u64| n as f64 / secs;
    let parts: Vec<String> = TITLE
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            let s: [u64; 5] = std::array::from_fn(|k| s[k].swap(0, Ordering::Relaxed));
            (s[0] + s[1] > 0).then(|| {
                let asked = s[1].max(1) as f64;
                format!("{} {}: {:.0}/s answered by XCL, {:.0}/s asked in {:.2} ms/s ({:.0} µs each, longest {:.2} ms, regions of {} MB)", PLACES[i / STATES.len()], STATES[i % STATES.len()], per_s(s[0]), per_s(s[1]), per_s(s[2]) / 1e6, s[2] as f64 / asked / 1e3, s[3] as f64 / 1e6, (s[4] as f64 / asked) as u64 >> 20)
            })
        })
        .collect();
    let mut callers: Vec<(u64, u64, u64)> = CALLERS
        .iter()
        .filter_map(|c| {
            let (calls, ns) = (c.sums[0].swap(0, Ordering::Relaxed), c.sums[1].swap(0, Ordering::Relaxed));
            (calls > 0).then(|| (c.key.load(Ordering::Relaxed), calls, ns))
        })
        .collect();
    callers.sort_by(|a, b| b.2.cmp(&a.2));
    let callers: Vec<String> = callers.iter().take(5).map(|&(at, calls, ns)| format!("{} {:.0}/s {:.2} ms/s", crate::modules::describe_address(at as usize), per_s(calls), per_s(ns) / 1e6)).collect();
    let mut lines = Vec::new();
    if !parts.is_empty() {
        lines.push(format!("the title's memory queries (10 s): {}", parts.join("; ")));
    }
    if !callers.is_empty() {
        lines.push(format!("the title's memory queries asked of the system (10 s), by caller: {}", callers.join(", ")));
    }
    lines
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
        for (n, (key, s)) in take_top(&SITES, 10).into_iter().enumerate() {
            let (at, role, kind) = site_of(key);
            let cpu = s[2] as f64 / per_ns.max(1e-9) * 100.0 / s[1].max(1) as f64;
            crate::xlog_info!("vm call site {} (10 s): {} at {}:{} on the {}: {:.0}/s {:.2} ms/s (cpu {cpu:.0} %, {:.0} µs each, {} MB/s)", n + 1, KINDS[kind], at.file(), at.line(), ROLES[role], s[0] as f64 / secs, s[1] as f64 / secs / 1e6, s[1] as f64 / s[0] as f64 / 1e3, (s[3] as f64 / secs) as u64 >> 20);
        }
        for line in title_lines(secs) {
            crate::xlog_info!("{line}");
        }
        let lost = SITES_LOST.swap(0, Ordering::Relaxed);
        if lost > 0 {
            crate::xlog_info!("vm call sites (10 s): {lost} calls found the call-site table full");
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

    /// A wrapper of `$f` that counts as `$kind` over `$bytes` (of the arguments, and `r` the result),
    /// at the call site that called it.
    macro_rules! timed {
        ($f:path, $name:ident($($a:ident: $t:ty),*) -> $r:ty, |$res:ident| $kind:expr, $bytes:expr) => {
            #[track_caller]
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
    // (the title's own queries that kernelx passes on: apart from XCL's)
    timed!(raw::VirtualQuery, TitleVirtualQuery(a: *const c_void, m: *mut MEMORY_BASIC_INFORMATION, len: usize) -> usize, |r| Kind::TitleQuery, if r != 0 { (*m).RegionSize } else { 0 });
    timed!(raw::VirtualQueryEx, TitleVirtualQueryEx(h: HANDLE, a: *const c_void, m: *mut MEMORY_BASIC_INFORMATION, len: usize) -> usize, |r| Kind::TitleQuery, if r != 0 { (*m).RegionSize } else { 0 });
    timed!(raw::GetWriteWatch, GetWriteWatch(f: u32, a: *const c_void, n: usize, out: *mut *mut c_void, count: *mut usize, page: *mut u32) -> u32, |r| if f & 1 != 0 { Kind::WatchReset } else { Kind::Watch }, n);
    timed!(raw::ResetWriteWatch, ResetWriteWatch(a: *const c_void, n: usize) -> u32, |r| Kind::ResetWatch, n);
    // (bytes: the pages asked about, 16 bytes of `pv` each)
    timed!(windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx, K32QueryWorkingSetEx(h: HANDLE, pv: *mut c_void, cb: u32) -> i32, |r| Kind::WorkingSet, cb as usize / 16 * 4096);
    timed!(windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory, ReadProcessMemory(h: HANDLE, a: *const c_void, to: *mut c_void, n: usize, got: *mut usize) -> i32, |r| Kind::Copy, n);
    timed!(windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory, WriteProcessMemory(h: HANDLE, a: *const c_void, from: *const c_void, n: usize, put: *mut usize) -> i32, |r| Kind::Copy, n);
}

/// The first return address on the stack in the title's code (its exe or a game DLL), or the
/// wrapper's caller when none is (tests).
#[inline(never)]
fn caller() -> usize {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    let mut frames = [std::ptr::null_mut::<std::ffi::c_void>(); 6];
    let n = unsafe { RtlCaptureStackBackTrace(1, frames.len() as u32, frames.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    let f: Vec<usize> = frames[..n].iter().map(|&p| p as usize).collect();
    f.iter().copied().find(|&a| crate::modules::find_mapped_by_addr(a).is_some()).or_else(|| f.get(2).copied()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Vec<Site> {
        (0..8).map(|_| Site { key: AtomicU64::new(0), sums: [const { AtomicU64::new(0) }; 4] }).collect()
    }

    #[test]
    fn a_site_key_gives_back_its_site_role_and_kind() {
        let at = Location::caller();
        let (got, role, kind) = site_of(site_key(at, 5, Kind::TitleQuery));
        assert!(std::ptr::eq(got, at));
        assert_eq!((role, kind), (5, Kind::TitleQuery as usize));
        assert_eq!(KINDS[kind], "VirtualQuery for the title");
        assert_ne!(site_key(at, 0, Kind::WatchReset), 0);
    }

    #[test]
    fn sites_get_one_slot_each_until_the_table_is_full() {
        let t = table();
        let at = Location::caller();
        let a = site_slot(&t, site_key(at, 0, Kind::Query)).unwrap() as *const Site;
        assert_eq!(a, site_slot(&t, site_key(at, 0, Kind::Query)).unwrap() as *const Site);
        assert_ne!(a, site_slot(&t, site_key(at, 1, Kind::Query)).unwrap() as *const Site);
        for role in 2..8 {
            assert!(site_slot(&t, site_key(at, role, Kind::Query)).is_some());
        }
        assert!(site_slot(&t, site_key(at, 9, Kind::Query)).is_none());
        assert!(site_slot(&t, site_key(at, 0, Kind::Query)).is_some());
    }

    #[test]
    fn the_top_sites_are_the_longest_and_their_sums_are_taken() {
        let t = table();
        let at = Location::caller();
        for (role, ns) in [(0, 30u64), (1, 10), (2, 20), (3, 0)] {
            let s = site_slot(&t, site_key(at, role, Kind::Query)).unwrap();
            s.sums[0].store((ns > 0) as u64, Ordering::Relaxed);
            s.sums[1].store(ns, Ordering::Relaxed);
        }
        let top: Vec<(usize, u64)> = take_top(&t, 2).into_iter().map(|(k, s)| (site_of(k).1, s[1])).collect();
        assert_eq!(top, [(0, 30), (2, 20)]);
        assert!(take_top(&t, 10).is_empty());
    }

    #[test]
    fn the_titles_queries_count_by_place_state_and_caller() {
        use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};
        let x = 0u64;
        let p = &x as *const u64 as usize;
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        assert_ne!(unsafe { VirtualQuery(p as *const _, &mut m, std::mem::size_of_val(&m)) }, 0);
        title_query(Some((Instant::now(), 0)), p, true, Some(m));
        title_query(Some((Instant::now(), 0)), p, false, Some(m));
        title_query(None, p, true, Some(m));
        let lines = title_lines(1.0);
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].contains("stacks committed: 1/s answered by XCL, 1/s asked"), "{}", lines[0]);
        assert!(lines[1].contains("by caller: ") && lines[1].contains(" 1/s "), "{}", lines[1]);
        assert!(title_lines(1.0).is_empty());
    }

    /// Two `Location`s of one call site (copies in two codegen units) are one site in the top.
    #[test]
    fn copies_of_a_location_are_one_site() {
        let t = table();
        let at = Location::caller();
        let copy: &'static Location<'static> = Box::leak(Box::new(*at));
        assert!(!std::ptr::eq(at, copy));
        for (loc, ns) in [(at, 30u64), (copy, 25)] {
            let s = site_slot(&t, site_key(loc, 0, Kind::Query)).unwrap();
            s.sums[0].store(1, Ordering::Relaxed);
            s.sums[1].store(ns, Ordering::Relaxed);
        }
        let other = site_slot(&t, site_key(at, 1, Kind::Query)).unwrap();
        other.sums[0].store(1, Ordering::Relaxed);
        other.sums[1].store(40, Ordering::Relaxed);
        let top: Vec<(usize, [u64; 2])> = take_top(&t, 10).into_iter().map(|(k, s)| (site_of(k).1, [s[0], s[1]])).collect();
        assert_eq!(top, [(0, [2, 55]), (1, [1, 40])]);
    }
}
