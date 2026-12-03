//! `XCL_WINDOW_STATS=<seconds>`: every that many seconds a line for each memory window
//! (`gpu::uma`): what of it has memory on the GPU and what went up, was written, came back and
//! was filled since the line before; and a line for the addresses the title gave the GPU that lie
//! in no window, by path (`view_want::Path`), the first few of each logged where they are. Off by
//! default: each counter is then one branch.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use super::view_want::{Path, NAMES, PATHS};
use crate::gpu::uma::{Uma, MAX_HEAP_WINDOWS, WINDOW};

static SECONDS: OnceLock<Option<u64>> = OnceLock::new();

fn seconds() -> Option<u64> {
    *SECONDS.get_or_init(|| {
        let n = every(&std::env::var("XCL_WINDOW_STATS").ok()?)?;
        crate::xlog_info!("D3D12.X: XCL_WINDOW_STATS={n} - each memory window's traffic, and the addresses given outside every window, every {n} s");
        Some(n)
    })
}

/// The seconds between lines `XCL_WINDOW_STATS` asks for (None: off, 0 too).
fn every(v: &str) -> Option<u64> {
    v.trim().parse::<u64>().ok().filter(|&n| n != 0)
}

#[inline]
pub(super) fn enabled() -> bool {
    seconds().is_some()
}

#[derive(Clone, Copy)]
pub(super) enum Traffic {
    /// bytes copied up from the CPU
    Up,
    /// pages the write watch found written
    Written,
    /// bytes copied back to the CPU
    Back,
    /// GPU-view tiles given video memory and filled from the CPU view
    Filled,
}

const TRAFFIC: usize = 4;
/// the windows', and last what lies in none
const SLOTS: usize = MAX_HEAP_WINDOWS + 1;
/// addresses outside every window logged for each path
const FIRST: u64 = 8;

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
#[allow(clippy::declare_interior_mutable_const)]
const ZEROS: [AtomicU64; TRAFFIC] = [ZERO; TRAFFIC];
static COUNTS: [[AtomicU64; TRAFFIC]; SLOTS] = [ZEROS; SLOTS];
static OUTSIDE: [AtomicU64; PATHS] = [ZERO; PATHS];

fn on() -> Option<&'static Uma> {
    if enabled() {
        crate::gpu::uma::existing()
    } else {
        None
    }
}

fn add(u: &Uma, va: usize, what: Traffic, n: u64) {
    COUNTS[u.window_of(va).unwrap_or(MAX_HEAP_WINDOWS)][what as usize].fetch_add(n, Ordering::Relaxed);
}

#[inline]
pub(super) fn count(va: usize, what: Traffic, n: u64) {
    if let Some(u) = on() {
        add(u, va, what, n);
    }
}

/// The copies of a submitted upload (window address, CPU address, bytes).
#[inline]
pub(super) fn uploaded(copies: impl Iterator<Item = (usize, usize)>) {
    if let Some(u) = on() {
        for (a, n) in copies {
            add(u, a, Traffic::Up, n as u64);
            if super::shader_mem::enabled() {
                super::shader_mem::uploaded(u, a, n);
            }
        }
    }
}

#[inline]
pub(super) fn written(pages: &[usize]) {
    if let Some(u) = on() {
        for &p in pages {
            add(u, p, Traffic::Written, 1);
            if super::shader_mem::enabled() {
                super::shader_mem::written(u, p);
            }
        }
    }
}

/// The title gave the GPU `[va, va + len)` on `path`: counted when it lies in no window, and
/// the first `FIRST` of each path logged.
#[inline]
pub(super) fn given(path: Path, va: u64, len: u64) {
    if va == 0 {
        return;
    }
    if let Some(u) = on() {
        given_in(u, path, va, len);
    }
}

fn given_in(u: &Uma, path: Path, va: u64, len: u64) {
    let start = place(u, va as usize);
    // a root view's size is not known: its start places it
    let last = if path == Path::RootView { va } else { va.saturating_add(len.max(1) - 1) };
    if start.is_some_and(|(k, what)| in_run(u, k, what, last as usize)) {
        return;
    }
    if OUTSIDE[path as usize].fetch_add(1, Ordering::Relaxed) < FIRST {
        let region = start.map_or_else(|| region(va as usize).to_string(), |(k, _)| format!("only its start does, in window {k}"));
        crate::xlog_info!("{}", outside_address(path, va, len, &region));
    }
}

/// Whether `last` lies in window `k` or in the windows of kind `what` that run on from it
/// without a gap (one reservation can span adjacent sparse or view windows).
fn in_run(u: &Uma, k: usize, what: &str, last: usize) -> bool {
    let Some(end) = u.window_of(last) else { return false };
    end >= k && (k..=end).all(|j| kind(u, j) == Some(what) && (j == end || u.window(j).1 == WINDOW))
}

/// What the counters know of the window and the 64 KiB page of `va`, for a crash report
/// (empty: nothing counted). It reads the switch without waiting on its first read.
pub fn crash_part(va: usize) -> String {
    let Some(u) = crate::gpu::uma::existing() else { return String::new() };
    let mut s = String::new();
    if let Some(k) = u.window_of(va).filter(|_| SECONDS.get().is_some_and(Option::is_some)) {
        s = totals_part(std::array::from_fn(|i| COUNTS[k][i].load(Ordering::Relaxed)));
    }
    s + &super::shader_mem::page_part(u, va)
}

fn totals_part(t: [u64; TRAFFIC]) -> String {
    format!(
        "; its window so far {} KB up, {} pages written, {} KB read back, {} tiles filled",
        t[Traffic::Up as usize] >> 10,
        t[Traffic::Written as usize],
        t[Traffic::Back as usize] >> 10,
        t[Traffic::Filled as usize]
    )
}

/// What the title has at `va`, an address in no window.
pub(super) fn region(va: usize) -> &'static str {
    if crate::hle::kernelx::mirrors::source(va).is_some() {
        "a GPU view of the title's memory"
    } else if crate::hle::kernelx::in_graphics_reservation(va) {
        "a graphics reservation of the title's"
    } else if crate::gpu::shader::readable(va, 1) {
        "the title's plain memory"
    } else {
        "no memory committed"
    }
}

fn outside_address(path: Path, va: u64, len: u64, region: &str) -> String {
    format!("D3D12.X: XCL_WINDOW_STATS: {} at {va:#x} ({len} bytes) lies in no memory window: {region}", NAMES[path as usize])
}

/// Window `k` of `u`: its kind, or None when the layout has no window there.
pub fn kind(u: &Uma, k: usize) -> Option<&'static str> {
    match () {
        _ if u.is_sparse_window(k) => Some("sparse"),
        _ if u.is_committed_window(k) => Some("coherent"),
        _ if u.is_view_window(k) => Some("view"),
        _ => None,
    }
}

/// The window `va` lies in and its kind (None: no window).
fn place(u: &Uma, va: usize) -> Option<(usize, &'static str)> {
    let k = u.window_of(va)?;
    Some((k, kind(u, k)?))
}

#[derive(Clone, Copy)]
struct Totals {
    counts: [[u64; TRAFFIC]; SLOTS],
    outside: [u64; PATHS],
}

fn totals() -> Totals {
    Totals {
        counts: std::array::from_fn(|k| std::array::from_fn(|i| COUNTS[k][i].load(Ordering::Relaxed))),
        outside: std::array::from_fn(|i| OUTSIDE[i].load(Ordering::Relaxed)),
    }
}

fn delta(now: &[u64; TRAFFIC], before: &[u64; TRAFFIC]) -> [u64; TRAFFIC] {
    std::array::from_fn(|i| now[i].wrapping_sub(before[i]))
}

fn window_line(k: usize, kind: &str, (start, len): (usize, usize), mapped: u64, t: [u64; TRAFFIC]) -> String {
    format!(
        "D3D12.X: window {k} ({kind}, {start:#x}..{:#x}): {} MB mapped; since the last line {} KB up, {} pages written, {} KB read back, {} tiles filled",
        start + len,
        mapped >> 20,
        t[Traffic::Up as usize] >> 10,
        t[Traffic::Written as usize],
        t[Traffic::Back as usize] >> 10,
        t[Traffic::Filled as usize]
    )
}

fn outside_line(outside: &[u64; PATHS], written: u64) -> String {
    let parts: Vec<String> = (0..PATHS).filter(|&i| outside[i] != 0).map(|i| format!("{} {}", outside[i], NAMES[i])).collect();
    let total: u64 = outside.iter().sum();
    let by_path = if parts.is_empty() { String::new() } else { format!(" ({})", parts.join(", ")) };
    format!("D3D12.X: outside every window: since the last line {total} addresses given to the GPU{by_path}, {written} pages written")
}

fn lines(u: &Uma, mapped: &BTreeMap<usize, u64>, gpu: Option<&super::shader_mem::Taken>, now: &Totals, before: &Totals) -> Vec<String> {
    let mut out = Vec::new();
    for k in 0..MAX_HEAP_WINDOWS {
        let Some(kind) = kind(u, k) else { continue };
        let (start, len) = u.window(k);
        let bytes = if u.is_committed_window(k) { len as u64 } else { mapped.get(&start).copied().unwrap_or(0) };
        let t = delta(&now.counts[k], &before.counts[k]);
        let g = gpu.map(|g| g.windows[k]);
        if bytes != 0 || t.iter().any(|&n| n != 0) || g.is_some_and(|g| g != [0, 0]) {
            let part = g.map(super::shader_mem::gpu_part).unwrap_or_default();
            out.push(format!("{}{part}", window_line(k, kind, (start, len), bytes, t)));
        }
    }
    let outside: [u64; PATHS] = std::array::from_fn(|i| now.outside[i].wrapping_sub(before.outside[i]));
    let written = delta(&now.counts[MAX_HEAP_WINDOWS], &before.counts[MAX_HEAP_WINDOWS])[Traffic::Written as usize];
    let part = gpu.map(|g| format!("{}, {} new pages", super::shader_mem::gpu_part(g.outside), g.new_pages)).unwrap_or_default();
    out.push(format!("{}{part}", outside_line(&outside, written)));
    out
}

fn log(now: &Totals, before: &Totals) {
    let Some(u) = crate::gpu::uma::existing() else { return };
    let gpu = super::shader_mem::take(u, false);
    for line in lines(u, &super::sparse::mapped_by_window(), gpu.as_ref(), now, before) {
        crate::xlog_info!("{line}");
    }
}

/// Starts the lines (`XCL_WINDOW_STATS`).
pub fn start() {
    let Some(every) = seconds() else {
        if super::shader_mem::enabled() {
            crate::xlog_warn!("D3D12.X: XCL_SHADER_MEM_STATS: the counts are read on the XCL_WINDOW_STATS lines, and that is not set");
        }
        return;
    };
    let _ = std::thread::Builder::new().name("xcl-window-stats".into()).spawn(move || {
        let mut before = totals();
        loop {
            std::thread::sleep(Duration::from_secs(every));
            let now = totals();
            log(&now, &before);
            before = now;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::uma::WINDOW;

    /// With 16 windows an address is in its sparse, coherent or view window; below the base,
    /// past a coherent window's committed bytes and past the last window it is in none.
    #[test]
    fn an_address_is_placed_in_its_window_or_none() {
        let u = Uma::for_runtime_windows(16 << 20, 16 << 20, MAX_HEAP_WINDOWS).expect("16-window aperture");
        let b = u.base();
        assert_eq!(place(&u, b + 0x2001_0000), Some((0, "sparse")));
        assert_eq!(place(&u, b + 2 * WINDOW + 5), Some((2, "sparse")));
        assert_eq!(place(&u, b + 3 * WINDOW), Some((3, "coherent")));
        assert_eq!(place(&u, b + 3 * WINDOW + (16 << 20)), None, "past the committed bytes");
        assert_eq!(place(&u, b + 4 * WINDOW + 0x1000), Some((4, "view")));
        assert_eq!(place(&u, b + 9 * WINDOW + WINDOW - 1), Some((9, "view")));
        assert_eq!(place(&u, b + 10 * WINDOW), None, "the empty windows after the views");
        assert_eq!(place(&u, b - 1), None, "below the base");
        assert_eq!(place(&u, b + MAX_HEAP_WINDOWS * WINDOW), None, "past the last window");
    }

    /// With 4 windows there are no view windows: an address where 16 would have them lies in
    /// none.
    #[test]
    fn a_view_address_with_four_windows_is_in_no_window() {
        let u = Uma::for_runtime_windows(16 << 20, 512 << 20, 4).expect("4-window aperture");
        let b = u.base();
        assert_eq!(place(&u, b), Some((0, "sparse")));
        assert_eq!(place(&u, b + 3 * WINDOW), Some((3, "coherent")));
        assert_eq!(place(&u, b + 4 * WINDOW + 0x1000), None);
        assert!(!u.is_view(b + 4 * WINDOW + 0x1000));
    }

    #[test]
    fn traffic_adds_to_its_window_and_addresses_in_one_are_not_outside() {
        let u = Uma::for_runtime_windows(16 << 20, 16 << 20, MAX_HEAP_WINDOWS).expect("16-window aperture");
        let b = u.base();
        let before = totals();
        add(&u, b + 0x1000, Traffic::Up, 0x3000);
        add(&u, b + 4 * WINDOW + 0x10, Traffic::Back, 0x400);
        add(&u, b + 4 * WINDOW + 0x10, Traffic::Filled, 1);
        add(&u, b + 10 * WINDOW, Traffic::Written, 1);
        add(&u, b - 0x1000, Traffic::Written, 1);
        given_in(&u, Path::RootView, (b + 4 * WINDOW) as u64, 64);
        given_in(&u, Path::RootView, (b + 3 * WINDOW + (16 << 20)) as u64, 64);
        given_in(&u, Path::Cbv, (b + 3 * WINDOW + (16 << 20) - 1) as u64, 2);
        given_in(&u, Path::Cbv, (b + 3 * WINDOW + (16 << 20) - 2) as u64, 2);
        given_in(&u, Path::Cbv, (b + WINDOW - 1) as u64, 2);
        given_in(&u, Path::Cbv, (b + 3 * WINDOW - 1) as u64, 2);
        given_in(&u, Path::Cbv, (b + 10 * WINDOW - 1) as u64, 2);
        given_in(&u, Path::RootView, (b + 3 * WINDOW + (16 << 20) - 1) as u64, 64 << 10);
        given_in(&u, Path::MeshStage, (b + 10 * WINDOW) as u64, 64);
        let now = totals();
        assert_eq!(delta(&now.counts[0], &before.counts[0]), [0x3000, 0, 0, 0]);
        assert_eq!(delta(&now.counts[4], &before.counts[4]), [0, 0, 0x400, 1]);
        assert_eq!(delta(&now.counts[MAX_HEAP_WINDOWS], &before.counts[MAX_HEAP_WINDOWS]), [0, 2, 0, 0]);
        let mapped = BTreeMap::from([(b, 2 << 20), (b + 2 * WINDOW, 0)]);
        assert_eq!(
            lines(&u, &mapped, None, &now, &before),
            [
                window_line(0, "sparse", (b, WINDOW), 2 << 20, [0x3000, 0, 0, 0]),
                window_line(3, "coherent", (b + 3 * WINDOW, 16 << 20), 16 << 20, [0; TRAFFIC]),
                window_line(4, "view", (b + 4 * WINDOW, WINDOW), 0, [0, 0, 0x400, 1]),
                "D3D12.X: outside every window: since the last line 5 addresses given to the GPU (3 constant buffer views, 1 root views, 1 mesh stage views), 2 pages written".to_string(),
            ]
        );
    }

    #[test]
    fn zero_seconds_is_off() {
        assert_eq!([every("0"), every(" 10 "), every("on")], [None, Some(10), None]);
    }

    #[test]
    fn the_lines_name_the_window_and_the_paths_outside() {
        let t = [3 << 20, 1200, 64 << 10, 52];
        assert_eq!(
            window_line(5, "view", (0x50_0000_0000, WINDOW), 1536 << 20, t),
            "D3D12.X: window 5 (view, 0x5000000000..0x5100000000): 1536 MB mapped; since the last line 3072 KB up, 1200 pages written, 64 KB read back, 52 tiles filled"
        );
        let mut outside = [0u64; PATHS];
        assert_eq!(outside_line(&outside, 0), "D3D12.X: outside every window: since the last line 0 addresses given to the GPU, 0 pages written");
        outside[Path::RootView as usize] = 12;
        outside[Path::MeshStage as usize] = 3;
        assert_eq!(
            outside_line(&outside, 40),
            "D3D12.X: outside every window: since the last line 15 addresses given to the GPU (12 root views, 3 mesh stage views), 40 pages written"
        );
        assert_eq!(
            outside_address(Path::MeshStage, 0x7f12_3400_0000, 0x1_0000, "a GPU view of the title's memory"),
            "D3D12.X: XCL_WINDOW_STATS: mesh stage views at 0x7f1234000000 (65536 bytes) lies in no memory window: a GPU view of the title's memory"
        );
        assert_eq!(delta(&[5, 0, 0, 0], &[2, 0, 0, 0]), [3, 0, 0, 0]);
        assert_eq!(totals_part(t), "; its window so far 3072 KB up, 1200 pages written, 64 KB read back, 52 tiles filled");
    }
}
