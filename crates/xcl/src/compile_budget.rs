//! A memory budget for the driver's pipeline compiles (`XCL_COMPILE_BUDGET_MB`).
//!
//! A driver's compiler takes memory by the size of the program, not by the pipeline: megabytes
//! of DXIL took gigabytes each, and with one such compile on each of ~30 pipeline workers a
//! retail title's process went from 16 GB to 49 GB of RAM in minutes. A compile is expected to
//! take `XCL_COMPILE_BYTES_PER_DXIL_BYTE` (4096) bytes for each byte of its DXIL, 64 MB at
//! least, and starts when that fits in the budget beside the compiles that run; one expected to
//! take more than the whole budget runs alone. After five-star-recomp's `CompileBudget`.
//!
//! `XCL_COMPILE_BUDGET_MB=<MB>`: the budget of this process; 0: none. Unset: the physical RAM
//! less 24 GB, between 4 and 32 GB, divided among the preparation's worker processes
//! (`XCL_COMPILE_BUDGET_WORKERS`, set by their parent).

use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MB: u64 = 1 << 20;
const GB: u64 = 1 << 30;
const LEAST_ESTIMATE: u64 = 64 * MB;
const TITLE_RESERVE: u64 = 24 * GB;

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

pub(crate) struct Admitted<'a> {
    budget: &'a Budget,
    cost: u64,
}

impl Drop for Admitted<'_> {
    fn drop(&mut self) {
        let mut s = self.budget.state.lock().unwrap();
        s.used -= self.cost as u128;
        s.running -= 1;
        self.budget.freed.notify_all();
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
        Admitted { budget: self, cost }
    }

    fn waits(&self) -> (u64, Duration) {
        let s = self.state.lock().unwrap();
        (s.waited, s.longest)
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

fn per_byte_of(set: Option<&str>) -> u64 {
    set.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4096)
}

fn total_physical() -> Option<u64> {
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullTotalPhys)
}

static BUDGET: OnceLock<(Budget, u64)> = OnceLock::new();

/// The process's budget takes a driver compile of `dxil_bytes`, after waiting for room with `waits`.
pub(crate) fn enter(dxil_bytes: usize, waits: bool) -> Admitted<'static> {
    let (budget, per_byte) = BUDGET.get_or_init(|| {
        let var = |name| std::env::var(name).ok();
        let bytes = budget_of(var("XCL_COMPILE_BUDGET_MB").as_deref(), total_physical(), var(WORKERS).as_deref());
        let per_byte = per_byte_of(var("XCL_COMPILE_BYTES_PER_DXIL_BYTE").as_deref());
        if bytes == 0 {
            crate::xlog_info!("Driver compile budget: off (XCL_COMPILE_BUDGET_MB=0)");
        } else {
            crate::xlog_info!("Driver compile budget: {} MB, {per_byte} bytes expected for each byte of DXIL ({} MB at least)", bytes / MB, LEAST_ESTIMATE / MB);
        }
        (Budget::new(bytes), per_byte)
    });
    budget.enter(estimate(dxil_bytes, *per_byte), waits)
}

/// The worker processes that share the default budget, from their parent.
pub(crate) const WORKERS: &str = "XCL_COMPILE_BUDGET_WORKERS";

/// One line on the compiles that waited for the budget, when any did.
pub(crate) fn log_summary() {
    let Some((budget, _)) = BUDGET.get() else { return };
    let (waited, longest) = budget.waits();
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
    fn the_estimate_follows_the_dxil_size_from_64_mb() {
        assert_eq!(estimate(100, 4096), 64 * MB);
        assert_eq!(estimate(1 << 20, 4096), 4 * GB);
        assert_eq!(estimate(usize::MAX, 4096), u64::MAX);
    }

    #[test]
    fn the_default_budget_leaves_24_gb_and_is_shared_by_worker_processes() {
        assert_eq!(budget_of(None, Some(62 * GB), None), 32 * GB);
        assert_eq!(budget_of(None, Some(32 * GB), None), 8 * GB);
        assert_eq!(budget_of(None, Some(16 * GB), None), 4 * GB);
        assert_eq!(budget_of(None, None, None), 4 * GB);
        assert_eq!(budget_of(None, Some(62 * GB), Some("8")), 4 * GB);
        assert_eq!(budget_of(Some("0"), Some(62 * GB), Some("8")), 0);
        assert_eq!(budget_of(Some(" 6000 "), Some(62 * GB), Some("8")), 6000 * MB);
        assert_eq!(budget_of(Some("much"), Some(64 * GB), None), 32 * GB);
        assert_eq!(per_byte_of(None), 4096);
        assert_eq!(per_byte_of(Some("512")), 512);
    }
}
