//! `XCL_SHADER_MEM_STATS=1` (with `XCL_HEAP_WINDOWS=1`): translated programs count their accesses
//! through the memory windows (`recomp::MEM_STATS`, `dxil::Lw::count_access`) into a buffer in
//! system memory that the `XCL_WINDOW_STATS` lines read: each window's reads and writes in console
//! lane 0 (one access of each wave's memory instruction), and the 64 KiB pages accessed outside
//! every window, the first `FIRST` logged where they lie. With each line, and at exit,
//! `placement_<n>.tsv` in the logs folder: per allocation of the title's (`XCL_TRACE_MEM`'s
//! routes), and per window for the pages none holds, the GPU accesses counted, the pages the CPU
//! wrote, the bytes uploaded and a suggestion (`suggest`). Nothing is moved.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::gpu::dxil::lower_window::{STAT_DWORDS, STAT_FAULTS, STAT_PAGES};
use crate::gpu::uma::{Uma, MAX_HEAP_WINDOWS, WINDOW};

/// pages outside every window logged in a run
const FIRST: usize = 32;
/// the bytes a counted access stands for: one wave's (`suggest`)
const WAVE_BYTES: u64 = 256;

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

/// The title's allocations of 64 KiB or more: base → (bytes, route), as `XCL_TRACE_MEM` names them.
static ALLOCATIONS: Mutex<BTreeMap<usize, (usize, &'static str)>> = Mutex::new(BTreeMap::new());

/// kernelx gave the title `[at, at + bytes)` by `route` (`kernelx::trace_mem`).
pub fn allocated(route: &'static str, at: usize, bytes: usize) {
    if at != 0 && enabled() {
        ALLOCATIONS.lock().unwrap().insert(at, (bytes, route));
    }
}

/// What the counts were at the line before and the totals since the start, per window page
/// (reads, writes) and last the pair outside every window; the pages outside seen so far.
#[derive(Default)]
struct Seen {
    before: Vec<u32>,
    total: Vec<u64>,
    pages: HashSet<u32>,
    lines: u32,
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
/// window (the first `FIRST` of the run logged); writes `placement_<n>.tsv`.
pub(super) fn take(u: &Uma) -> Option<Taken> {
    let at = AT.load(Ordering::Acquire) as *mut u32;
    if at.is_null() {
        return None;
    }
    let mut g = SEEN.lock().unwrap();
    let s = g.get_or_insert_with(|| Seen { before: vec![0; 2 * (STAT_PAGES as usize + 1)], total: vec![0; 2 * (STAT_PAGES as usize + 1)], ..Default::default() });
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
    for (i, (b, total)) in s.before.iter_mut().zip(s.total.iter_mut()).enumerate() {
        let now = unsafe { at.add(STAT_FAULTS as usize + i).read_volatile() };
        let d = now.wrapping_sub(*b) as u64;
        *b = now;
        *total += d;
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
    s.lines += 1;
    write_table(u, &s.total, s.lines);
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

/// What to do with memory of window kind `kind` that the GPU accessed `gpu` times (lane 0) and
/// the CPU wrote `written` pages of and uploaded `up` bytes into: the PCIe bytes it would cost
/// in the other place against what it costs here, a counted access standing for `WAVE_BYTES`,
/// a written page for its 4 KiB, with a margin of 4. Coherent memory the GPU reads over PCIe
/// more than the CPU would upload: "video memory"; sparse or view memory uploaded more than the
/// GPU would read over PCIe: "coherent". Under 100 accesses nothing is said: what views read
/// (textures, vertex and constant buffers) is not counted.
pub(super) fn suggest(kind: &str, gpu: u64, written: u64, up: u64) -> &'static str {
    match kind {
        "coherent" if gpu >= 100 && gpu * WAVE_BYTES > 4 * written * 4096 => "video memory",
        "sparse" | "view" if gpu >= 100 && up > 4 * gpu * WAVE_BYTES => "coherent",
        _ => "",
    }
}

/// A row of the table: (gpu reads, gpu writes, cpu pages written, bytes uploaded) of window
/// pages `pages`.
fn sums(total: &[u64], pages: std::ops::Range<usize>) -> [u64; 4] {
    let cpu = cpu_counts();
    let mut r = [0u64; 4];
    for p in pages {
        r[0] += total[2 * p];
        r[1] += total[2 * p + 1];
        r[2] += cpu[2 * p].load(Ordering::Relaxed);
        r[3] += cpu[2 * p + 1].load(Ordering::Relaxed);
    }
    r
}

pub(super) fn row(base: usize, bytes: usize, route: &str, window: &str, kind: &str, s: [u64; 4]) -> String {
    format!("{base:#x}\t{bytes}\t{route}\t{window}\t{kind}\t{}\t{}\t{}\t{}\t{}\n", s[0], s[1], s[2], s[3] >> 10, suggest(kind, s[0] + s[1], s[2], s[3]))
}

fn write_table(u: &Uma, total: &[u64], n: u32) {
    let Some(dir) = crate::state::boot().map(|b| b.logs_dir()) else { return };
    let mut rows: Vec<(u64, String)> = Vec::new();
    let mut held = vec![false; STAT_PAGES as usize];
    for (&base, &(bytes, route)) in ALLOCATIONS.lock().unwrap().iter() {
        let (Some(first), Some(last)) = (page_of(u, base), page_of(u, base + bytes - 1)) else { continue };
        held[first..=last].iter_mut().for_each(|h| *h = true);
        let s = sums(total, first..last + 1);
        if s.iter().any(|&x| x != 0) {
            let k = first >> 16;
            let kind = super::window_stats::kind(u, k).unwrap_or("none");
            rows.push((s[0] + s[1], row(base, bytes, route, &k.to_string(), kind, s)));
        }
    }
    for k in 0..MAX_HEAP_WINDOWS {
        let mut s = [0u64; 4];
        for p in (k << 16)..((k + 1) << 16) {
            if !held[p] {
                let r = sums(total, p..p + 1);
                s.iter_mut().zip(r).for_each(|(a, b)| *a += b);
            }
        }
        if s.iter().any(|&x| x != 0) {
            let kind = super::window_stats::kind(u, k).unwrap_or("none");
            rows.push((s[0] + s[1], row(u.window(k).0, WINDOW, "(no allocation recorded)", &k.to_string(), kind, s)));
        }
    }
    let p = STAT_PAGES as usize;
    let outside = [total[2 * p], total[2 * p + 1], 0, 0];
    rows.push((outside[0] + outside[1], row(0, 0, "(outside every window)", "-", "none", outside)));
    rows.sort_by(|a, b| b.0.cmp(&a.0));
    let mut out = String::from("base\tbytes\troute\twindow\tkind\tgpu_reads\tgpu_writes\tcpu_pages_written\tupload_kb\tsuggestion\n");
    for (_, r) in rows {
        out.push_str(&r);
    }
    let path = dir.join(format!("placement_{n}.tsv"));
    if let Err(e) = std::fs::write(&path, out) {
        crate::xlog_warn!("XCL_SHADER_MEM_STATS: {}: {e}", path.display());
    }
}

/// The run ends: a last line's worth of counts in a table (`report::write_final`).
pub fn end() {
    if let Some(u) = crate::gpu::uma::get() {
        let _ = take(u);
    }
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
    fn the_suggestion_weighs_what_would_cross_pcie() {
        assert_eq!(suggest("coherent", 10_000, 10, 0), "video memory");
        assert_eq!(suggest("coherent", 10_000, 1_000, 0), "");
        assert_eq!(suggest("coherent", 50, 0, 0), "", "too few accesses to say");
        assert_eq!(suggest("sparse", 1_000, 0, 64 << 20), "coherent");
        assert_eq!(suggest("view", 100_000, 0, 64 << 20), "");
        assert_eq!(suggest("sparse", 0, 0, 512 << 20), "", "views' reads are not counted");
        assert_eq!(
            row(0x50_0000_0000, 0x10_0000, "VirtualAlloc (graphics, coherent window)", "4", "coherent", [900, 100, 2, 8192]),
            "0x5000000000\t1048576\tVirtualAlloc (graphics, coherent window)\t4\tcoherent\t900\t100\t2\t8\tvideo memory\n"
        );
        assert_eq!(fault_line(0x1_0000, "no memory committed"), "D3D12.X: XCL_SHADER_MEM_STATS: a shader reached the 64 KiB page at 0x10000, in no memory window: no memory committed");
    }
}
