//! `XCL_SHADER_MEM_STATS=1` (with `XCL_HEAP_WINDOWS=1`): translated programs count their accesses
//! through the memory windows (`recomp::MEM_STATS`, `dxil::Lw::count_access`) into a buffer in
//! system memory that the `XCL_WINDOW_STATS` lines read: each window's reads and writes in console
//! lane 0 (one access of each wave's memory instruction), and the 64 KiB pages accessed outside
//! every window, the first `FIRST` logged where they lie. Nothing is moved.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::gpu::dxil::lower_window::{STAT_DWORDS, STAT_FAULTS, STAT_PAGES};
use crate::gpu::uma::{Uma, MAX_HEAP_WINDOWS, WINDOW};

/// pages outside every window logged in a run
const FIRST: usize = 32;

pub fn enabled() -> bool {
    crate::gpu::recomp::pso::shader_mem_stats() && crate::gpu::recomp::pso::heap_windows()
}

/// the mapped statistics buffer (0: none)
static AT: AtomicUsize = AtomicUsize::new(0);

/// The statistics buffer as a raw UAV at `at` of the shared heap, made the first time
/// (`console_heap::set_window_views`); a null view if it cannot be made.
pub(super) unsafe fn set_view(dev: &ID3D12Device, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    static BUF: OnceLock<Option<usize>> = OnceLock::new();
    let bytes = STAT_DWORDS as u64 * 4;
    let buf = *BUF.get_or_init(|| match buffer(dev, bytes) {
        Ok(b) => {
            crate::xlog_info!("D3D12.X: XCL_SHADER_MEM_STATS=1 - translated programs count their accesses through the memory windows ({} MB in system memory)", bytes >> 20);
            Some(b.into_raw() as usize)
        }
        Err(e) => {
            crate::xlog_warn!("D3D12.X: XCL_SHADER_MEM_STATS: no statistics buffer ({e}): nothing is counted");
            None
        }
    });
    let raw = buf.unwrap_or(0) as *mut std::ffi::c_void;
    let r = ID3D12Resource::from_raw_borrowed(&raw);
    dev.CreateUnorderedAccessView(r, None::<&ID3D12Resource>, Some(&crate::gpu::recomp::runner::raw_window_uav(bytes)), at);
}

unsafe fn buffer(dev: &ID3D12Device, bytes: u64) -> Result<ID3D12Resource, String> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).map_err(|e| e.to_string())?;
    let r = r.ok_or("no buffer")?;
    let mut p = std::ptr::null_mut();
    r.Map(0, None, Some(&mut p)).map_err(|e| format!("Map: {e}"))?;
    std::ptr::write_bytes(p.cast::<u8>(), 0, bytes as usize);
    AT.store(p as usize, Ordering::Release);
    Ok(r)
}

/// The window page (`k << 16 | offset >> 16`) of `va`, in no matter which kind of window.
fn page_of(u: &Uma, va: usize) -> Option<usize> {
    let off = va.checked_sub(u.base())?;
    (off < MAX_HEAP_WINDOWS * WINDOW).then_some(off >> 16)
}

/// per window page: the CPU's 4 KiB pages found written, the bytes uploaded
fn cpu_counts() -> &'static [AtomicU64] {
    static C: OnceLock<Box<[AtomicU64]>> = OnceLock::new();
    C.get_or_init(|| (0..2 * STAT_PAGES as usize).map(|_| AtomicU64::new(0)).collect())
}

/// The write watch found the CPU page at `va` written (`window_stats::written`).
pub(super) fn written(u: &Uma, va: usize) {
    if let Some(p) = page_of(u, va) {
        cpu_counts()[2 * p].fetch_add(1, Ordering::Relaxed);
    }
}

/// `[va, va + n)` went up to video memory (`window_stats::uploaded`).
pub(super) fn uploaded(u: &Uma, va: usize, n: usize) {
    let mut at = va;
    while at < va + n {
        let next = ((at >> 16) + 1) << 16;
        let Some(p) = page_of(u, at) else { return };
        cpu_counts()[2 * p + 1].fetch_add((next.min(va + n) - at) as u64, Ordering::Relaxed);
        at = next;
    }
}

/// What the counts were at the line before, per window page (reads, writes) and last the pair
/// outside every window; the pages outside seen so far.
#[derive(Default)]
struct Seen {
    before: Vec<u32>,
    pages: HashSet<u32>,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

/// What the GPU did since the line before (`window_stats::log`).
pub(super) struct Taken {
    /// per window (reads, writes) in console lane 0
    pub windows: [[u64; 2]; MAX_HEAP_WINDOWS],
    /// … outside every window
    pub outside: [u64; 2],
    /// pages outside every window seen for the first time
    pub new_pages: usize,
}

/// Reads the statistics buffer: the counts since the line before, the new pages outside every
/// window (the first `FIRST` of the run logged).
pub(super) fn take() -> Option<Taken> {
    let at = AT.load(Ordering::Acquire) as *mut u32;
    if at.is_null() {
        return None;
    }
    let mut g = SEEN.lock().unwrap();
    let s = g.get_or_insert_with(|| Seen { before: vec![0; 2 * (STAT_PAGES as usize + 1)], ..Default::default() });
    let mut fresh = Vec::new();
    for i in 0..STAT_FAULTS as usize {
        // the GPU writes these meanwhile: a page missed now comes again
        let v = unsafe { at.add(i).read_volatile() };
        if v != 0 {
            unsafe { at.add(i).write_volatile(0) };
            if s.pages.insert(v - 1) {
                fresh.push(v - 1);
            }
        }
    }
    let mut t = Taken { windows: [[0; 2]; MAX_HEAP_WINDOWS], outside: [0; 2], new_pages: fresh.len() };
    for (i, b) in s.before.iter_mut().enumerate() {
        let now = unsafe { at.add(STAT_FAULTS as usize + i).read_volatile() };
        let d = now.wrapping_sub(*b) as u64;
        *b = now;
        let page = i / 2;
        match page.checked_div(1 << 16).filter(|&k| k < MAX_HEAP_WINDOWS) {
            Some(k) => t.windows[k][i % 2] += d,
            None => t.outside[i % 2] += d,
        }
    }
    let logged = s.pages.len() - fresh.len();
    for &p in fresh.iter().take(FIRST.saturating_sub(logged)) {
        let va = (p as usize) << 16;
        crate::xlog_info!("{}", fault_line(va, super::window_stats::region(va)));
    }
    Some(t)
}

fn fault_line(va: usize, region: &str) -> String {
    format!("D3D12.X: XCL_SHADER_MEM_STATS: a shader reached the 64 KiB page at {va:#x}, in no memory window: {region}")
}

/// The ` GPU …` part of a window's line.
pub(super) fn gpu_part(rw: [u64; 2]) -> String {
    format!("; GPU {} reads, {} writes (lane 0)", rw[0], rw[1])
}

/// The GPU's accesses and the CPU's writes and uploads at the window page of `va` so far, read
/// live (empty: not counted).
pub(super) fn page_part(u: &Uma, va: usize) -> String {
    let at = AT.load(Ordering::Acquire) as *const u32;
    let Some(p) = page_of(u, va).filter(|_| !at.is_null()) else { return String::new() };
    let rw = [0, 1].map(|i| unsafe { at.add(STAT_FAULTS as usize + 2 * p + i).read_volatile() } as u64);
    let c = cpu_counts();
    format!("{}, CPU {} pages written, {} KB uploaded at the page", gpu_part(rw), c[2 * p].load(Ordering::Relaxed), c[2 * p + 1].load(Ordering::Relaxed) >> 10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_are_numbered_by_window_and_uploads_split_at_page_ends() {
        let u = Uma::for_runtime_windows(16 << 20, 512 << 20, MAX_HEAP_WINDOWS).expect("16-window aperture");
        let b = u.base();
        assert_eq!(page_of(&u, b), Some(0));
        assert_eq!(page_of(&u, b + 5 * WINDOW + 0x3_0000), Some(5 << 16 | 3));
        assert_eq!(page_of(&u, b - 1), None);
        assert_eq!(page_of(&u, b + MAX_HEAP_WINDOWS * WINDOW), None);
        let at = b + 7 * WINDOW + 0xF000;
        uploaded(&u, at, 0x2_2000);
        let c = cpu_counts();
        let p = 7 << 16;
        assert_eq!([0, 1, 2, 3].map(|i| c[2 * (p + i) + 1].load(Ordering::Relaxed)), [0x1000, 0x1_0000, 0x1_0000, 0x1000]);
    }

    #[test]
    fn a_page_outside_is_logged_where_it_lies() {
        assert_eq!(fault_line(0x1_0000, "no memory committed"), "D3D12.X: XCL_SHADER_MEM_STATS: a shader reached the 64 KiB page at 0x10000, in no memory window: no memory committed");
    }
}
