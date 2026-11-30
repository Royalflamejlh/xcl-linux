//! A memory budget for the driver's pipeline compiles (`XCL_COMPILE_BUDGET_MB`).
//!
//! A driver's compiler takes memory by the size of the program, not by the pipeline: megabytes
//! of DXIL took gigabytes each, and with one such compile on each of ~30 pipeline workers a
//! retail title's process went from 16 GB to 49 GB of RAM in minutes. A compile is expected to
//! take `XCL_COMPILE_BYTES_PER_DXIL_BYTE` (4096) bytes for each byte of its DXIL, 64 MB at
//! least, and starts when that fits in the budget beside the compiles that run; one expected to
//! take more than the whole budget runs alone. After five-star-recomp's `CompileBudget`.
//!
//! `XCL_COMPILE_BUDGET_MB=<MB>`: the budget; 0: none. Unset: the physical RAM less 24 GB,
//! between 4 and 32 GB; for a preparation's worker processes, the physical memory available
//! when they start less 8 GB, 4 GB at least. Their compiles also start only in what is available
//! at that moment less the 8 GB, and the budget is that when it is more.
//!
//! The preparation's worker processes build one pipeline at a time each, and several of them
//! in a 10 - 17 GB compile at once ended the pass. They share one budget: their parent names a
//! file mapping and a mutex after its process id (`XCL_COMPILE_BUDGET_SHARED`), and the mapping
//! holds an entry for each compile that runs or waits, with its process id, so a worker that
//! dies leaves nothing behind once the others see it gone. A worker that cannot open them has a
//! budget of its own, the default divided by the workers (`XCL_COMPILE_BUDGET_WORKERS`).
//!
//! What each compile took is recorded (`compile_costs`), and a compile is expected to take what
//! the record says in place of the fixed number for each byte, unless
//! `XCL_COMPILE_BYTES_PER_DXIL_BYTE` is set, which then counts for those not on record.
//! The preparation's builders take the largest waiting program whose compile fits what is left
//! of the budget (`compile_costs::pick`). `XCL_COMPILE_SCHED=0`: nothing is recorded or read,
//! and the programs are built in the order they are translated. The workers take the pack's
//! records one after another from a count in the mapping, so none is left with a longer part
//! than the others; with `XCL_COMPILE_SCHED=0` each has every n-th record as before.
//!
//! When a pass of worker processes ends, its parent logs one line (`pass_line`): the pass's time,
//! where its workers' seconds went, the most memory it took against the budget, and how many
//! compiles were expected from the record.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, WAIT_TIMEOUT};
use windows_sys::Win32::System::Memory::{CreateFileMappingW, MapViewOfFile, FILE_MAP_ALL_ACCESS, PAGE_READWRITE};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{
    CreateMutexW, GetCurrentProcessId, OpenProcess, ReleaseMutex, WaitForSingleObject, INFINITE, PROCESS_SYNCHRONIZE,
};

const MB: u64 = 1 << 20;
const GB: u64 = 1 << 30;
const LEAST_ESTIMATE: u64 = 64 * MB;
const TITLE_RESERVE: u64 = 24 * GB;
const PASS_RESERVE: u64 = 8 * GB;

pub(crate) struct Budget {
    /// 0: no budget
    bytes: u64,
    state: Mutex<State>,
    freed: Condvar,
}

struct State {
    /// wider than a cost: estimates saturate at `u64::MAX`
    used: u128,
    running: usize,
    /// compiles over the whole budget waiting to run alone: nothing else starts meanwhile
    alone_waiting: usize,
    waited: u64,
    longest: Duration,
}

pub(crate) enum Admitted<'a> {
    Own(&'a Budget, u64),
    Shared(&'a Shared, Option<usize>),
}

impl Drop for Admitted<'_> {
    fn drop(&mut self) {
        match *self {
            Admitted::Own(budget, cost) => {
                let mut s = budget.state.lock().unwrap();
                s.used -= cost as u128;
                s.running -= 1;
                budget.freed.notify_all();
            }
            Admitted::Shared(shared, Some(entry)) => shared.locked(|holders| holders.release(entry)),
            Admitted::Shared(_, None) => {}
        }
    }
}

impl Budget {
    pub(crate) const fn new(bytes: u64) -> Budget {
        Budget {
            bytes,
            state: Mutex::new(State { used: 0, running: 0, alone_waiting: 0, waited: 0, longest: Duration::ZERO }),
            freed: Condvar::new(),
        }
    }

    fn fits(&self, s: &State, cost: u64) -> bool {
        if self.bytes == 0 {
            true
        } else if cost > self.bytes {
            s.running == 0
        } else {
            s.alone_waiting == 0 && s.used + cost as u128 <= self.bytes as u128
        }
    }

    /// A compile expected to take `cost` bytes is counted until the guard drops; with `waits` it
    /// starts only once it fits.
    pub(crate) fn enter(&self, cost: u64, waits: bool) -> Admitted<'_> {
        let mut s = self.state.lock().unwrap();
        if waits && !self.fits(&s, cost) {
            let alone = cost > self.bytes;
            let started = Instant::now();
            s.alone_waiting += usize::from(alone);
            while !self.fits(&s, cost) {
                s = self.freed.wait(s).unwrap();
            }
            s.alone_waiting -= usize::from(alone);
            s.waited += 1;
            s.longest = s.longest.max(started.elapsed());
        }
        s.used += cost as u128;
        s.running += 1;
        Admitted::Own(self, cost)
    }

    fn waits(&self) -> (u64, Duration) {
        let s = self.state.lock().unwrap();
        (s.waited, s.longest)
    }

    fn room(&self) -> (u64, bool) {
        let s = self.state.lock().unwrap();
        let left = if self.bytes == 0 { u64::MAX } else { (self.bytes as u128).saturating_sub(s.used) as u64 };
        (left, s.running == 0)
    }
}

const ENTRY: usize = 16;
const ENTRIES: usize = 256;
const RUNS: u32 = 1;
const WAITS: u32 = 2;
/// numbers of a pass after the entries of a shared budget's mapping
const COUNTS: usize = 8;
/// the budget from the memory available at the pass's start; 0: `Shared::bytes`
const START: usize = 0;
/// milliseconds in the driver, and waiting for memory; compiles, and those expected from a record
const COMPILE_MS: usize = 1;
const WAIT_MS: usize = 2;
const COMPILES: usize = 3;
const RECORDED: usize = 4;
/// the next record of the pack that no worker has taken
const NEXT: usize = 5;

/// The compiles of a shared budget in its mapping's bytes, 16 for each: process id, `RUNS` or
/// `WAITS` (0: free), expected bytes.
struct Holders<'a>(&'a mut [u8]);

impl Holders<'_> {
    fn len(&self) -> usize {
        self.0.len() / ENTRY
    }

    fn get(&self, i: usize) -> (u32, u32, u64) {
        let e = &self.0[i * ENTRY..][..ENTRY];
        (u32::from_le_bytes(e[..4].try_into().unwrap()), u32::from_le_bytes(e[4..8].try_into().unwrap()), u64::from_le_bytes(e[8..].try_into().unwrap()))
    }

    fn put(&mut self, i: usize, pid: u32, state: u32, cost: u64) {
        let e = &mut self.0[i * ENTRY..][..ENTRY];
        e[..4].copy_from_slice(&pid.to_le_bytes());
        e[4..8].copy_from_slice(&state.to_le_bytes());
        e[8..].copy_from_slice(&cost.to_le_bytes());
    }

    /// An entry for a compile of `pid` that waits; None: all are taken.
    fn claim(&mut self, pid: u32, cost: u64) -> Option<usize> {
        let i = (0..self.len()).find(|&i| self.get(i).1 == 0)?;
        self.put(i, pid, WAITS, cost);
        Some(i)
    }

    /// The compile of entry `i` runs from now, if it fits beside the others (`Budget::fits`) and
    /// takes no more than `most`, or nothing runs.
    fn start(&mut self, i: usize, budget: u64, most: u64) -> bool {
        let (pid, _, cost) = self.get(i);
        let (mut running, mut used, mut alone_waiting) = (0usize, 0u128, false);
        for (_, state, other) in (0..self.len()).filter(|&k| k != i).map(|k| self.get(k)) {
            match state {
                RUNS => {
                    running += 1;
                    used += other as u128;
                }
                WAITS => alone_waiting |= other > budget,
                _ => {}
            }
        }
        let fits = if cost > budget.min(most) { running == 0 } else { !alone_waiting && used + cost as u128 <= budget as u128 };
        if fits {
            self.put(i, pid, RUNS, cost);
        }
        fits
    }

    fn release(&mut self, i: usize) {
        self.put(i, 0, 0, 0);
    }

    fn room(&self, budget: u64) -> (u64, bool) {
        let running = || (0..self.len()).map(|i| self.get(i)).filter(|e| e.1 == RUNS);
        ((budget as u128).saturating_sub(running().map(|e| e.2 as u128).sum()) as u64, running().next().is_none())
    }

    /// The entries of processes that are gone are free again.
    fn prune(&mut self, alive: impl Fn(u32) -> bool) {
        for i in 0..self.len() {
            let (pid, state, _) = self.get(i);
            if state != 0 && !alive(pid) {
                self.release(i);
            }
        }
    }
}

/// A budget in a named file mapping, for the processes that open the same name.
pub(crate) struct Shared {
    mutex: usize,
    view: usize,
    bytes: u64,
    waits: Mutex<(u64, Duration)>,
}

impl Shared {
    const LOOK: Duration = Duration::from_millis(50);
    const SIZE: usize = ENTRY * ENTRIES + 8 * COUNTS;

    fn count(&self, i: usize) -> &AtomicU64 {
        unsafe { &*((self.view + ENTRY * ENTRIES) as *const AtomicU64).add(i) }
    }

    /// The budget now and the most one compile may take.
    fn now(&self) -> (u64, u64) {
        match self.count(START).load(Ordering::Relaxed) {
            0 => (self.bytes, u64::MAX),
            start => budget_now(start, available_physical()),
        }
    }

    fn open(name: &str, bytes: u64) -> Option<Shared> {
        let wide = |s: String| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        unsafe {
            let mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, Self::SIZE as u32, wide(format!("{name}-map")).as_ptr());
            if mapping.is_null() {
                return None;
            }
            let view = MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, Self::SIZE).Value;
            let mutex = CreateMutexW(std::ptr::null(), 0, wide(format!("{name}-lock")).as_ptr());
            if view.is_null() || mutex.is_null() {
                return None;
            }
            Some(Shared { mutex: mutex as usize, view: view as usize, bytes, waits: Mutex::new((0, Duration::ZERO)) })
        }
    }

    fn locked<R>(&self, f: impl FnOnce(&mut Holders) -> R) -> R {
        unsafe {
            // (abandoned by a process that died with it: this one has it all the same)
            WaitForSingleObject(self.mutex as _, INFINITE);
            let r = f(&mut Holders(std::slice::from_raw_parts_mut(self.view as *mut u8, ENTRY * ENTRIES)));
            ReleaseMutex(self.mutex as _);
            r
        }
    }

    /// `Budget::enter` among the processes; None: counted nowhere (every entry taken, by a
    /// compile that does not wait).
    fn enter(&self, cost: u64, waits: bool) -> Option<usize> {
        let pid = unsafe { GetCurrentProcessId() };
        let started = Instant::now();
        let mut entry = None;
        let mut waited = false;
        loop {
            let (budget, most) = self.now();
            let runs = self.locked(|holders| {
                if waited {
                    holders.prune(|other| other == pid || process_alive(other));
                }
                entry = entry.or_else(|| holders.claim(pid, cost));
                match entry {
                    Some(i) if waits => holders.start(i, budget, most),
                    Some(i) => {
                        holders.put(i, pid, RUNS, cost);
                        true
                    }
                    None => !waits,
                }
            });
            if runs {
                break;
            }
            waited = true;
            std::thread::sleep(Self::LOOK);
        }
        if waited {
            let mut w = self.waits.lock().unwrap();
            w.0 += 1;
            w.1 = w.1.max(started.elapsed());
        }
        entry
    }
}

fn process_alive(pid: u32) -> bool {
    unsafe {
        let process = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
        if process.is_null() {
            return false;
        }
        let alive = WaitForSingleObject(process, 0) == WAIT_TIMEOUT;
        CloseHandle(process);
        alive
    }
}

fn estimate(dxil_bytes: usize, per_byte: u64) -> u64 {
    (dxil_bytes as u64).saturating_mul(per_byte).max(LEAST_ESTIMATE)
}

fn budget_of(set: Option<&str>, total_physical: Option<u64>, workers: Option<&str>) -> u64 {
    if let Some(mb) = set.and_then(|v| v.trim().parse::<u64>().ok()) {
        return mb.saturating_mul(MB);
    }
    let workers = workers.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1).max(1);
    total_physical.unwrap_or(0).saturating_sub(TITLE_RESERVE).clamp(4 * GB, 32 * GB) / workers
}

const PER_BYTE: u64 = 4096;

fn per_byte_of(set: Option<&str>) -> Option<u64> {
    set.and_then(|v| v.trim().parse::<u64>().ok())
}

/// A pass's budget with `free` bytes of physical memory available at its start; 0: unknown.
fn pass_budget(free: Option<u64>) -> u64 {
    free.map_or(0, |free| free.saturating_sub(PASS_RESERVE).max(4 * GB))
}

/// The budget of a pass that started with `start`, and the most one compile may take, with
/// `free` bytes of physical memory available now.
fn budget_now(start: u64, free: Option<u64>) -> (u64, u64) {
    let Some(free) = free else { return (start, u64::MAX) };
    let most = free.saturating_sub(PASS_RESERVE);
    (start.max(most), most)
}

fn memory_status() -> Option<MEMORYSTATUSEX> {
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m)
}

fn total_physical() -> Option<u64> {
    memory_status().map(|m| m.ullTotalPhys)
}

fn available_physical() -> Option<u64> {
    memory_status().map(|m| m.ullAvailPhys)
}

enum Process {
    Own(Budget),
    Shared(Shared),
}

static BUDGET: OnceLock<(Process, Option<u64>, Option<crate::compile_costs::Costs>)> = OnceLock::new();

pub(crate) fn scheduled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_COMPILE_SCHED").map_or(true, |v| v.trim() != "0"))
}

/// A driver compile the budget counts and `compile_costs` measures until this drops.
pub(crate) struct Entered {
    _measured: Option<crate::compile_costs::Measured>,
    _admitted: Admitted<'static>,
    started: Instant,
}

impl Drop for Entered {
    fn drop(&mut self) {
        count(COMPILE_MS).fetch_add(self.started.elapsed().as_millis() as u64, Ordering::Relaxed);
    }
}

fn count(i: usize) -> &'static AtomicU64 {
    static OWN: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
    match &budget().0 {
        Process::Own(_) => &OWN[i],
        Process::Shared(shared) => shared.count(i),
    }
}

/// The count a preparation's workers take the pack's records from; None: each has its part.
pub(crate) fn pass_next() -> Option<&'static AtomicU64> {
    match &budget().0 {
        Process::Shared(shared) if scheduled() => Some(shared.count(NEXT)),
        _ => None,
    }
}

/// A builder waited this long with a program whose compile did not fit the budget.
pub(crate) fn waited(time: Duration) {
    count(WAIT_MS).fetch_add(time.as_millis() as u64, Ordering::Relaxed);
}

/// The worker processes that share the default budget of a worker that has its own, from their parent.
pub(crate) const WORKERS: &str = "XCL_COMPILE_BUDGET_WORKERS";
/// The name of the budget a preparation's worker processes share (`shared_name`), from their parent.
pub(crate) const SHARED: &str = "XCL_COMPILE_BUDGET_SHARED";

fn budget() -> &'static (Process, Option<u64>, Option<crate::compile_costs::Costs>) {
    BUDGET.get_or_init(|| {
        let var = |name| std::env::var(name).ok();
        let set = var("XCL_COMPILE_BUDGET_MB");
        let per_byte = per_byte_of(var("XCL_COMPILE_BYTES_PER_DXIL_BYTE").as_deref());
        let whole = budget_of(set.as_deref(), total_physical(), None);
        let shared = var(SHARED).filter(|_| whole != 0).and_then(|name| {
            let shared = Shared::open(&name, whole);
            if shared.is_none() {
                crate::xlog_warn!("Driver compile budget: {name} cannot be opened – this process has a budget of its own");
            }
            shared
        });
        let costs = scheduled().then(|| crate::compile_costs::Costs::of(crate::compile_costs::load(&crate::compile_costs::path())));
        let note = format!(
            "{} bytes expected for each byte of DXIL ({} MB at least){}", per_byte.unwrap_or(PER_BYTE), LEAST_ESTIMATE / MB,
            costs.as_ref().map_or_else(String::new, |c| format!(", {} compiles on record", c.len())),
        );
        let budget = match shared {
            Some(shared) => {
                match shared.count(START).load(Ordering::Relaxed) {
                    0 => crate::xlog_info!("Driver compile budget: {} MB shared with the other preparation workers, {note}", whole / MB),
                    start => crate::xlog_info!("Driver compile budget: {} MB of the memory available shared with the other preparation workers, {note}", start / MB),
                }
                Process::Shared(shared)
            }
            None => {
                let bytes = budget_of(set.as_deref(), total_physical(), var(WORKERS).as_deref());
                if bytes == 0 {
                    crate::xlog_info!("Driver compile budget: off (XCL_COMPILE_BUDGET_MB=0)");
                } else {
                    crate::xlog_info!("Driver compile budget: {} MB, {note}", bytes / MB);
                }
                Process::Own(Budget::new(bytes))
            }
        };
        (budget, per_byte, costs)
    })
}

/// `expected`, and whether a record says so.
fn expected_from(name: Option<&str>, dxil_bytes: usize) -> (u64, bool) {
    let (_, per_byte, costs) = budget();
    let known = costs.as_ref().zip(name).and_then(|(costs, name)| costs.expected(name, dxil_bytes, per_byte.is_none()));
    known.map_or_else(|| (estimate(dxil_bytes, per_byte.unwrap_or(PER_BYTE)), false), |(bytes, recorded)| (bytes.max(LEAST_ESTIMATE), recorded))
}

/// The bytes the driver compile of `dxil_bytes` under `name`, its driver blob's, is expected to take.
pub(crate) fn expected(name: Option<&str>, dxil_bytes: usize) -> u64 {
    expected_from(name, dxil_bytes).0
}

/// What is left of the budget beside the compiles that run, and whether none runs.
pub(crate) fn room() -> (u64, bool) {
    match &budget().0 {
        Process::Own(budget) => budget.room(),
        Process::Shared(shared) => {
            let (budget, most) = shared.now();
            let (left, idle) = shared.locked(|holders| holders.room(budget));
            (left.min(most), idle)
        }
    }
}

/// The budget takes a driver compile of `dxil_bytes`, after waiting for room with `waits`; its
/// cost is recorded under `name`, its driver blob's.
pub(crate) fn enter(name: Option<&str>, dxil_bytes: usize, waits: bool) -> Entered {
    let (cost, recorded) = expected_from(name, dxil_bytes);
    count(COMPILES).fetch_add(1, Ordering::Relaxed);
    count(RECORDED).fetch_add(recorded.into(), Ordering::Relaxed);
    let asked = Instant::now();
    let admitted = match &budget().0 {
        Process::Own(budget) => budget.enter(cost, waits),
        Process::Shared(shared) => Admitted::Shared(shared, shared.enter(cost, waits)),
    };
    waited(asked.elapsed());
    let measured = scheduled().then(|| {
        crate::compile_costs::measure(name.map(|name| (crate::compile_costs::path(), name.to_string())), dxil_bytes, cost)
    });
    Entered { _measured: measured, _admitted: admitted, started: Instant::now() }
}

fn made() -> Option<&'static (String, Shared)> {
    static MADE: OnceLock<Option<(String, Shared)>> = OnceLock::new();
    MADE.get_or_init(|| {
        let name = format!("Local\\xcl-compile-budget-{}", std::process::id());
        // (never closed: the workers come and go)
        let shared = Shared::open(&name, 0);
        if shared.is_none() {
            crate::xlog_warn!("Driver compile budget: {name} cannot be made – each preparation worker has a budget of its own");
        }
        shared.map(|shared| (name, shared))
    }).as_ref()
}

/// The name of the budget this process's preparation workers share, made at the first call;
/// None: it could not be made.
pub(crate) fn shared_name() -> Option<&'static str> {
    made().map(|(name, _)| name.as_str())
}

/// When the pass of preparation workers started, and the physical memory available then and
/// the least since.
static PASS: Mutex<Option<(Instant, u64, u64)>> = Mutex::new(None);

/// A pass of preparation workers starts: their budget is from the memory available now, their
/// counts from zero.
pub(crate) fn pass_begin() {
    let Some((_, shared)) = made() else { return };
    let free = available_physical();
    let follows = scheduled() && std::env::var_os("XCL_COMPILE_BUDGET_MB").is_none();
    shared.count(START).store(if follows { pass_budget(free) } else { 0 }, Ordering::Relaxed);
    for i in START + 1..COUNTS {
        shared.count(i).store(0, Ordering::Relaxed);
    }
    *PASS.lock().unwrap() = Some((Instant::now(), free.unwrap_or(0), free.unwrap_or(0)));
}

/// The pass's parent looks at the memory available while its workers run.
pub(crate) fn pass_look() {
    if let (Some(pass), Some(free)) = (PASS.lock().unwrap().as_mut(), available_physical()) {
        pass.2 = pass.2.min(free);
    }
}

/// One line on the pass that ends: where its workers' time went, and its memory.
pub(crate) fn pass_end(workers: usize) {
    let (Some((_, shared)), Some((started, free, least))) = (made(), PASS.lock().unwrap().take()) else { return };
    let count = |i| shared.count(i).load(Ordering::Relaxed);
    let budget = match count(START) {
        0 => budget_of(std::env::var("XCL_COMPILE_BUDGET_MB").ok().as_deref(), total_physical(), None),
        start => start,
    };
    crate::xlog_info!("{}", pass_line(workers, started.elapsed(), [count(COMPILE_MS), count(WAIT_MS), count(COMPILES), count(RECORDED)], free - least, budget));
}

fn pass_line(workers: usize, wall: Duration, [compile_ms, wait_ms, compiles, recorded]: [u64; 4], taken: u64, budget: u64) -> String {
    let all = workers as f64 * wall.as_secs_f64();
    let (compiling, waiting) = (compile_ms as f64 / 1000.0, wait_ms as f64 / 1000.0);
    format!(
        "Driver compiles of the preparation: {:.0} s with {workers} workers; of {all:.0} worker-seconds {compiling:.0} in the driver, \
         {waiting:.0} waiting for memory, {:.0} translating or with nothing left; {} MB of memory taken at most, budget {} MB; \
         {recorded} of {compiles} compiles expected from the record",
        wall.as_secs_f64(), (all - compiling - waiting).max(0.0), taken / MB, budget / MB,
    )
}

/// One line on the compiles that waited for the budget, when any did.
pub(crate) fn log_summary() {
    let (waited, longest) = match BUDGET.get() {
        Some((Process::Own(budget), ..)) => budget.waits(),
        Some((Process::Shared(shared), ..)) => *shared.waits.lock().unwrap(),
        None => return,
    };
    if waited != 0 {
        crate::xlog_info!("Driver compile budget: {waited} compiles waited for memory, the longest {} ms", longest.as_millis());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    const LOOK: Duration = Duration::from_millis(100);

    #[test]
    fn compiles_that_fit_run_together() {
        let budget = Budget::new(100);
        let _a = budget.enter(40, true);
        let _b = budget.enter(60, true);
        assert_eq!(budget.waits().0, 0);
    }

    #[test]
    fn a_compile_waits_until_one_that_runs_ends() {
        let budget = Budget::new(100);
        let first = budget.enter(60, true);
        let entered = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                let _second = budget.enter(60, true);
                entered.store(true, Ordering::Release);
            });
            std::thread::sleep(LOOK);
            assert!(!entered.load(Ordering::Acquire));
            drop(first);
        });
        assert!(entered.load(Ordering::Acquire));
        let (waited, longest) = budget.waits();
        assert_eq!(waited, 1);
        assert!(longest >= LOOK / 2);
    }

    #[test]
    fn a_compile_over_the_whole_budget_runs_alone() {
        let budget = Budget::new(100);
        drop(budget.enter(500, true));
        let small = budget.enter(10, true);
        let (big_in, small_in, big_done) = (AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| {
                let _big = budget.enter(500, true);
                big_in.store(true, Ordering::Release);
                while !big_done.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(5));
                }
            });
            std::thread::sleep(LOOK);
            assert!(!big_in.load(Ordering::Acquire), "not beside a running compile");
            s.spawn(|| {
                let _next = budget.enter(10, true);
                small_in.store(true, Ordering::Release);
            });
            std::thread::sleep(LOOK);
            assert!(!small_in.load(Ordering::Acquire), "nothing starts ahead of the one that waits to run alone");
            drop(small);
            while !big_in.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(5));
            }
            std::thread::sleep(LOOK);
            assert!(!small_in.load(Ordering::Acquire), "nothing starts beside it");
            big_done.store(true, Ordering::Release);
        });
        assert!(small_in.load(Ordering::Acquire));
    }

    #[test]
    fn a_compile_that_does_not_wait_is_counted() {
        let budget = Budget::new(100);
        let _full = budget.enter(100, true);
        let title = budget.enter(50, false);
        assert_eq!(budget.state.lock().unwrap().used, 150);
        assert_eq!(budget.room(), (0, false));
        drop(title);
        assert_eq!(budget.state.lock().unwrap().used, 100);
    }

    #[test]
    fn no_budget_at_zero() {
        let budget = Budget::new(0);
        let _a = budget.enter(u64::MAX, true);
        let _b = budget.enter(u64::MAX, true);
        assert_eq!(budget.waits().0, 0);
    }

    #[test]
    fn shared_compiles_wait_for_room_and_an_oversized_one_runs_alone() {
        let mut bytes = [0u8; 4 * ENTRY];
        let mut holders = Holders(&mut bytes);
        let a = holders.claim(1, 60).unwrap();
        let b = holders.claim(2, 60).unwrap();
        assert!(holders.start(a, 100, u64::MAX));
        assert!(!holders.start(b, 100, u64::MAX));
        let big = holders.claim(3, 500).unwrap();
        assert!(!holders.start(big, 100, u64::MAX), "not beside a running compile");
        holders.release(a);
        assert!(!holders.start(b, 100, u64::MAX), "nothing starts ahead of the one that waits to run alone");
        assert!(holders.start(big, 100, u64::MAX));
        assert!(!holders.start(b, 100, u64::MAX), "nothing starts beside it");
        holders.release(big);
        assert!(holders.start(b, 100, u64::MAX));
        let c = holders.claim(4, 40).unwrap();
        assert!(holders.start(c, 100, u64::MAX));
        assert!(holders.claim(5, 1).is_some() && holders.claim(6, 1).is_some());
        assert!(holders.claim(7, 1).is_none(), "every entry is taken");
        assert_eq!(holders.room(100), (0, false), "b and c run; those that wait take nothing");
        holders.release(b);
        assert_eq!(holders.room(100), (60, false));
        holders.release(c);
        assert_eq!(holders.room(100), (100, true));
    }

    #[test]
    fn a_pass_has_what_is_available_less_8_gb_and_a_compile_starts_in_what_is_available_now() {
        assert_eq!(pass_budget(Some(40 * GB)), 32 * GB);
        assert_eq!(pass_budget(Some(9 * GB)), 4 * GB);
        assert_eq!(pass_budget(None), 0);
        assert_eq!(budget_now(32 * GB, Some(40 * GB)), (32 * GB, 32 * GB));
        assert_eq!(budget_now(32 * GB, Some(20 * GB)), (32 * GB, 12 * GB), "memory went elsewhere");
        assert_eq!(budget_now(4 * GB, Some(50 * GB)), (42 * GB, 42 * GB), "memory came back");
        assert_eq!(budget_now(32 * GB, None), (32 * GB, u64::MAX));
        let mut bytes = [0u8; 4 * ENTRY];
        let mut holders = Holders(&mut bytes);
        let (a, b, c) = (holders.claim(1, 20).unwrap(), holders.claim(2, 50).unwrap(), holders.claim(3, 30).unwrap());
        assert!(holders.start(a, 100, 40));
        assert!(!holders.start(b, 100, 40), "fits the budget, not what is available");
        assert!(holders.start(c, 100, 40));
        holders.release(a);
        assert!(!holders.start(b, 100, 40));
        holders.release(c);
        assert!(holders.start(b, 100, 40), "nothing runs");
    }

    #[test]
    fn the_pass_line_says_where_the_worker_seconds_went() {
        assert_eq!(
            pass_line(4, Duration::from_secs(100), [250_000, 30_500, 900, 600], 12 * GB, 32 * GB),
            "Driver compiles of the preparation: 100 s with 4 workers; of 400 worker-seconds 250 in the driver, \
             30 waiting for memory, 120 translating or with nothing left; 12288 MB of memory taken at most, budget 32768 MB; \
             600 of 900 compiles expected from the record",
        );
    }

    #[test]
    fn a_dead_process_leaves_its_shared_budget() {
        let mut bytes = [0u8; 4 * ENTRY];
        let mut holders = Holders(&mut bytes);
        let dead = holders.claim(7, 90).unwrap();
        assert!(holders.start(dead, 100, u64::MAX));
        let dead_waiter = holders.claim(7, 500).unwrap();
        let live = holders.claim(8, 60).unwrap();
        assert!(!holders.start(live, 100, u64::MAX));
        holders.prune(|pid| pid != 7);
        assert_eq!(holders.get(dead), (0, 0, 0));
        assert_eq!(holders.get(dead_waiter), (0, 0, 0));
        assert!(holders.start(live, 100, u64::MAX));
        assert_eq!(holders.get(live), (8, RUNS, 60));
    }

    #[test]
    fn the_estimate_follows_the_dxil_size_from_64_mb() {
        assert_eq!(estimate(100, 4096), 64 * MB);
        assert_eq!(estimate(1 << 20, 4096), 4 * GB);
        assert_eq!(estimate(usize::MAX, 4096), u64::MAX);
    }

    #[test]
    fn the_default_budget_leaves_24_gb_and_is_divided_among_workers_without_a_shared_one() {
        assert_eq!(budget_of(None, Some(62 * GB), None), 32 * GB);
        assert_eq!(budget_of(None, Some(32 * GB), None), 8 * GB);
        assert_eq!(budget_of(None, Some(16 * GB), None), 4 * GB);
        assert_eq!(budget_of(None, None, None), 4 * GB);
        assert_eq!(budget_of(None, Some(62 * GB), Some("8")), 4 * GB);
        assert_eq!(budget_of(Some("0"), Some(62 * GB), Some("8")), 0);
        assert_eq!(budget_of(Some(" 6000 "), Some(62 * GB), Some("8")), 6000 * MB);
        assert_eq!(budget_of(Some("much"), Some(64 * GB), None), 32 * GB);
        assert_eq!(per_byte_of(None), None);
        assert_eq!(per_byte_of(Some("512")), Some(512));
    }
}
