//! `XCL_SHADER_MEM_STATS=1` (with `XCL_HEAP_WINDOWS=1`): translated programs count their accesses
//! through the memory windows (`recomp::MEM_STATS`, `dxil::Lw::count_access`) into a buffer in
//! system memory that the `XCL_WINDOW_STATS` lines read: each window's reads and writes in console
//! lane 0 (one access of each wave's memory instruction), and the 64 KiB pages accessed outside
//! every window, the first `FIRST` logged where they lie. With each line, and at exit,
//! `placement_<n>.tsv` in the logs folder: per allocation of the title's (`XCL_TRACE_MEM`'s
//! routes), and per window for the pages none holds, the GPU accesses counted, the pages the CPU
//! wrote, the bytes uploaded and a suggestion (`suggest`). Nothing is moved. Each page also keeps
//! its last `STAT_SLOTS` writing programs, for `writers`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::gpu::dxil::lower_window::{STAT_DWORDS, STAT_FAULTS, STAT_PAGES, STAT_SLOTS, STAT_WRITERS};
use crate::gpu::uma::{Uma, MAX_HEAP_WINDOWS, WINDOW};

/// pages outside every window logged in a run
const FIRST: usize = 128;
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

/// The title's allocations of 64 KiB or more in the windows: base → (bytes, route), as
/// `XCL_TRACE_MEM` names them.
static ALLOCATIONS: Mutex<BTreeMap<usize, (usize, &'static str)>> = Mutex::new(BTreeMap::new());

#[cfg(test)]
thread_local! {
    static RECORD_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the allocations are recorded: the switch, or a test on this thread.
fn recording() -> bool {
    #[cfg(test)]
    if RECORD_IN_TEST.with(|c| c.get()) {
        return true;
    }
    enabled()
}

/// kernelx gave the title `[at, at + bytes)` by `route` (`kernelx::trace_mem`).
pub fn allocated(route: &'static str, at: usize, bytes: usize) {
    if recording() && crate::gpu::uma::existing().is_some_and(|u| page_of(u, at).is_some()) {
        hold(&mut ALLOCATIONS.lock().unwrap(), route, at, bytes);
    }
}

/// The title released the allocation at `at`.
pub fn freed(at: usize) {
    if recording() {
        release(&mut ALLOCATIONS.lock().unwrap(), at);
    }
}

/// `[at, at + bytes)` by `route` in `a`, unless an allocation there holds it (a commit in a
/// reservation).
fn hold(a: &mut BTreeMap<usize, (usize, &'static str)>, route: &'static str, at: usize, bytes: usize) {
    if !a.range(..=at).next_back().is_some_and(|(&b, &(n, _))| at + bytes <= b + n) {
        a.insert(at, (bytes, route));
    }
}

/// The allocation at `at` and every one inside it leave `a`.
fn release(a: &mut BTreeMap<usize, (usize, &'static str)>, at: usize) {
    if let Some(&(bytes, _)) = a.get(&at) {
        a.retain(|&b, _| !(at..at + bytes).contains(&b));
    }
}

/// `program_id` → the shader (`[SHADER]` hash) of its code; None when two shaders' codes share it.
static NAMES: Mutex<BTreeMap<u32, Option<u64>>> = Mutex::new(BTreeMap::new());

/// The program `id` (`program_id`) is one of the shader `[SHADER]` `hash` names.
pub fn named(id: u32, hash: u64) {
    let mut n = NAMES.lock().unwrap();
    let name = n.entry(id).or_insert(Some(hash));
    if *name != Some(hash) {
        *name = None;
    }
}

#[cfg(test)]
pub fn name_of(id: u32) -> Option<u64> {
    NAMES.lock().unwrap().get(&id).copied().flatten()
}

/// What the counts were at the line before and the totals since the start, per window page
/// (reads, writes) and last the pair outside every window; the pages outside seen so far; per
/// page written, its writers with the frame of the last line that saw them write it.
#[derive(Default)]
struct Seen {
    before: Vec<u32>,
    total: Vec<u64>,
    pages: HashSet<u32>,
    lines: u32,
    writers: HashMap<u32, [(u32, u64); STAT_SLOTS as usize]>,
}

/// A page's writers now (`slots`, newest first) with the frame each was last seen writing: the
/// newest and those not there `before` at `frame`, the others when `before` says.
fn seen_writers(before: Option<&[(u32, u64); STAT_SLOTS as usize]>, slots: [u32; STAT_SLOTS as usize], frame: u64) -> [(u32, u64); STAT_SLOTS as usize] {
    let mut out = [(0, 0); STAT_SLOTS as usize];
    for (k, &id) in slots.iter().enumerate() {
        let old = before.and_then(|b| b.iter().find(|w| w.0 == id && id != 0));
        out[k] = (id, if k == 0 { frame } else { old.map_or(frame, |w| w.1) });
    }
    out
}

/// The live writer slots of window page `p`.
unsafe fn slots(at: *const u32, p: usize) -> [u32; STAT_SLOTS as usize] {
    std::array::from_fn(|k| at.add(STAT_WRITERS as usize + STAT_SLOTS as usize * p + k).read_volatile())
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
/// window (the first `FIRST` of the run logged); writes `placement_<n>.tsv`. At `exit` a lock
/// another thread holds is not waited for (that thread may have been ended), and no page is logged.
pub(super) fn take(u: &Uma, exit: bool) -> Option<Taken> {
    let at = AT.load(Ordering::Acquire) as *mut u32;
    if at.is_null() {
        return None;
    }
    let mut g = lock(&SEEN, exit)?;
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
        if d != 0 && i % 2 == 1 && page < STAT_PAGES as usize {
            let w = seen_writers(s.writers.get(&(page as u32)), unsafe { slots(at, page) }, super::present::presents());
            s.writers.insert(page as u32, w);
        }
        match page.checked_div(1 << 16).filter(|&k| k < MAX_HEAP_WINDOWS) {
            Some(k) => t.windows[k][i % 2] += d,
            None => t.outside[i % 2] += d,
        }
    }
    let logged = s.pages.len() - fresh.len();
    // (at exit `region` would take kernelx's locks, which an ended thread may hold)
    for &p in fresh.iter().take(if exit { 0 } else { FIRST.saturating_sub(logged) }) {
        let va = (p as usize) << 16;
        crate::xlog_info!("{}", fault_line(va, super::window_stats::region(va)));
    }
    s.lines += 1;
    let (total, lines) = (s.total.clone(), s.lines);
    drop(g);
    let allocations = lock(&ALLOCATIONS, exit)?.clone();
    write_table(&table(u, &total, &allocations), lines);
    Some(t)
}

fn lock<T>(m: &Mutex<T>, exit: bool) -> Option<MutexGuard<'_, T>> {
    if exit {
        m.try_lock().ok()
    } else {
        Some(m.lock().unwrap())
    }
}

/// The programs that stored last in the 64 KiB pages of `[va, va + len)` (at most 16 pages), newest
/// first, a line each; nothing without `XCL_SHADER_MEM_STATS`. Each wave's store is seen in its
/// console lane 0 only.
pub fn writers(va: usize, len: usize) -> Vec<String> {
    let at = AT.load(Ordering::Acquire) as *const u32;
    let Some(u) = crate::gpu::uma::existing().filter(|_| !at.is_null()) else { return Vec::new() };
    // (from the crash report: a lock held by the thread that faulted is left alone)
    let names = NAMES.try_lock().ok();
    let seen = SEEN.try_lock().ok();
    let mut out = Vec::new();
    for page in (va >> 16..=(va + len.max(1) - 1) >> 16).take(16) {
        let Some(p) = page_of(u, page << 16) else { continue };
        let live = unsafe { slots(at, p) };
        let known = seen.as_ref().and_then(|s| s.as_ref()).and_then(|s| s.writers.get(&(p as u32)));
        for (k, &id) in live.iter().enumerate().filter(|w| *w.1 != 0) {
            let shader = names.as_ref().and_then(|n| n.get(&id).copied());
            let frame = known.and_then(|w| w.iter().find(|w| w.0 == id)).map(|w| w.1);
            out.push(writer_line(page << 16, k, id, shader, frame));
        }
    }
    out
}

fn writer_line(page: usize, k: usize, id: u32, shader: Option<Option<u64>>, frame: Option<u64>) -> String {
    let shader = match shader {
        None => "shader not named".into(),
        Some(None) => "two or more shaders have this number".into(),
        Some(Some(h)) => format!("shader {h:016x}"),
    };
    let when = frame.map_or_else(|| "not yet seen by an XCL_WINDOW_STATS line".into(), |f| format!("last seen writing at frame {f}"));
    format!("GPU program {id:08x} ({shader}) stored in the 64 KiB page at {page:#x} (writer {} of {STAT_SLOTS}, newest first), {when}", k + 1)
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
fn sums(total: &[u64], pages: impl Iterator<Item = usize>) -> [u64; 4] {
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

/// The table: a row per allocation with counts (a page in two, as a commit in a reservation,
/// counted in the first by address), per window for the pages none holds, and for what lies
/// outside every window, the most accessed first.
fn table(u: &Uma, total: &[u64], allocations: &BTreeMap<usize, (usize, &'static str)>) -> String {
    let mut rows: Vec<(u64, String)> = Vec::new();
    let mut held = vec![false; STAT_PAGES as usize];
    for (&base, &(bytes, route)) in allocations {
        let (Some(first), Some(last)) = (page_of(u, base), page_of(u, base + bytes - 1)) else { continue };
        let own: Vec<usize> = (first..=last).filter(|&p| !held[p]).collect();
        own.iter().for_each(|&p| held[p] = true);
        let s = sums(total, own.into_iter());
        if s.iter().any(|&x| x != 0) {
            let k = first >> 16;
            let kind = super::window_stats::kind(u, k).unwrap_or("none");
            rows.push((s[0] + s[1], row(base, bytes, route, &k.to_string(), kind, s)));
        }
    }
    for k in 0..MAX_HEAP_WINDOWS {
        let s = sums(total, ((k << 16)..((k + 1) << 16)).filter(|&p| !held[p]));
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
    out
}

fn write_table(table: &str, n: u32) {
    let Some(dir) = crate::state::boot().map(|b| b.logs_dir()) else { return };
    let path = dir.join(format!("placement_{n}.tsv"));
    if let Err(e) = std::fs::write(&path, table) {
        crate::xlog_warn!("XCL_SHADER_MEM_STATS: {}: {e}", path.display());
    }
}

/// The run ends: a last line's worth of counts in a table (`report::write_final`).
pub fn end() {
    if !enabled() {
        return;
    }
    if let Some(u) = crate::gpu::uma::existing() {
        let _ = take(u, true);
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
    fn a_page_keeps_when_its_writers_were_seen() {
        let a = seen_writers(None, [7, 0, 0, 0], 10);
        assert_eq!(a, [(7, 10), (0, 10), (0, 10), (0, 10)]);
        let b = seen_writers(Some(&a), [9, 7, 0, 0], 20);
        assert_eq!(b, [(9, 20), (7, 10), (0, 20), (0, 20)]);
        let c = seen_writers(Some(&b), [7, 9, 0, 0], 30);
        assert_eq!(c[..2], [(7, 30), (9, 20)]);
        assert_eq!(
            writer_line(0x14_0123_0000, 0, 0x1a2b_3c4d, Some(Some(0x0123_4567_89ab_cdef)), Some(30)),
            "GPU program 1a2b3c4d (shader 0123456789abcdef) stored in the 64 KiB page at 0x1401230000 (writer 1 of 4, newest first), last seen writing at frame 30"
        );
        assert_eq!(
            writer_line(0x10_0000, 1, 5, None, None),
            "GPU program 00000005 (shader not named) stored in the 64 KiB page at 0x100000 (writer 2 of 4, newest first), not yet seen by an XCL_WINDOW_STATS line"
        );
    }

    #[test]
    fn a_program_number_two_shaders_share_names_neither() {
        let id = 0x5eed_0a11;
        named(id, 0x11);
        named(id, 0x11);
        assert_eq!(name_of(id), Some(0x11));
        named(id, 0x22);
        named(id, 0x11);
        assert_eq!(name_of(id), None);
        assert_eq!(
            writer_line(0x10_0000, 0, id, NAMES.lock().unwrap().get(&id).copied(), None),
            "GPU program 5eed0a11 (two or more shaders have this number) stored in the 64 KiB page at 0x100000 (writer 1 of 4, newest first), not yet seen by an XCL_WINDOW_STATS line"
        );
    }

    #[test]
    fn a_page_held_by_two_allocations_is_counted_in_the_first() {
        let u = Uma::for_runtime_windows(16 << 20, 512 << 20, MAX_HEAP_WINDOWS).expect("16-window aperture");
        let r = u.base() + WINDOW;
        let mut total = vec![0u64; 2 * (STAT_PAGES as usize + 1)];
        total[2 * (1 << 16 | 1)] = 500;
        total[2 * (1 << 16 | 8) + 1] = 7;
        let allocations = BTreeMap::from([(r, (0x4_0000, "reserve")), (r + 0x1_0000, (0x1_0000, "commit"))]);
        let t = table(&u, &total, &allocations);
        let other_tests = |l: &&str| l.split('\t').nth(3) != Some("7");
        assert_eq!(
            t.split_inclusive('\n').filter(other_tests).collect::<String>(),
            [
                "base\tbytes\troute\twindow\tkind\tgpu_reads\tgpu_writes\tcpu_pages_written\tupload_kb\tsuggestion\n".to_string(),
                row(r, 0x4_0000, "reserve", "1", "sparse", [500, 0, 0, 0]),
                row(r, WINDOW, "(no allocation recorded)", "1", "sparse", [0, 7, 0, 0]),
                row(0, 0, "(outside every window)", "-", "none", [0; 4]),
            ]
            .concat()
        );
    }

    #[test]
    fn a_commit_in_a_reservation_counts_as_the_reservation() {
        let u = Uma::for_runtime_windows(16 << 20, 512 << 20, MAX_HEAP_WINDOWS).expect("16-window aperture");
        let r = u.base() + WINDOW;
        let mut a = BTreeMap::new();
        hold(&mut a, "reserve", r, 0x4_0000);
        hold(&mut a, "commit", r, 0x1_0000);
        hold(&mut a, "commit", r + 0x2_0000, 0x2_0000);
        assert_eq!(a, BTreeMap::from([(r, (0x4_0000, "reserve"))]));
        let mut total = vec![0u64; 2 * (STAT_PAGES as usize + 1)];
        total[2 * (1 << 16 | 3)] = 9;
        let other_tests = |l: &&str| l.split('\t').nth(3) != Some("7");
        assert_eq!(
            table(&u, &total, &a).split_inclusive('\n').filter(other_tests).nth(1),
            Some(row(r, 0x4_0000, "reserve", "1", "sparse", [9, 0, 0, 0]).as_str())
        );
    }

    #[test]
    fn a_release_takes_every_allocation_inside_it_and_the_address_takes_a_new_route() {
        let u = Uma::for_runtime_windows(16 << 20, 512 << 20, MAX_HEAP_WINDOWS).expect("16-window aperture");
        let r = u.base() + WINDOW;
        let mut a = BTreeMap::from([(r, (0x4_0000, "reserve")), (r + 0x1_0000, (0x1_0000, "commit")), (r + 0x10_0000, (0x1_0000, "other"))]);
        release(&mut a, r + 0x8_0000);
        assert_eq!(a.len(), 3, "no allocation there");
        release(&mut a, r);
        assert_eq!(a, BTreeMap::from([(r + 0x10_0000, (0x1_0000, "other"))]));
        hold(&mut a, "reused", r + 0x1_0000, 0x1_0000);
        let mut total = vec![0u64; 2 * (STAT_PAGES as usize + 1)];
        total[2 * (1 << 16 | 1) + 1] = 5;
        let other_tests = |l: &&str| l.split('\t').nth(3) != Some("7");
        assert_eq!(
            table(&u, &total, &a).split_inclusive('\n').filter(other_tests).nth(1),
            Some(row(r + 0x1_0000, 0x1_0000, "reused", "1", "sparse", [0, 5, 0, 0]).as_str())
        );
    }

    #[test]
    fn a_rejected_release_keeps_the_allocation() {
        use crate::hle::kernelx::{VirtualAlloc, VirtualFree, MEM_GRAPHICS};
        use windows_sys::Win32::System::Memory as mem;
        RECORD_IN_TEST.with(|c| c.set(true));
        unsafe {
            let sp = VirtualAlloc(std::ptr::null(), 0x1_0000, mem::MEM_RESERVE | MEM_GRAPHICS, mem::PAGE_READWRITE);
            assert!(!sp.is_null());
            let held = || ALLOCATIONS.lock().unwrap().contains_key(&(sp as usize));
            if !crate::gpu::uma::get().is_some_and(|u| u.is_sparse(sp as usize)) {
                eprintln!("SKIPPED a_rejected_release_keeps_the_allocation: no sparse window");
                VirtualFree(sp, 0, mem::MEM_RELEASE);
                return;
            }
            assert!(held());
            assert_eq!(VirtualFree(sp, 0x1000, mem::MEM_RELEASE), 0);
            assert!(held(), "a rejected release keeps the row");
            assert_eq!(VirtualFree(sp, 0, mem::MEM_RELEASE), 1);
            assert!(!held());
        }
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
    }

    #[test]
    fn a_page_outside_is_logged_where_it_lies() {
        assert_eq!(fault_line(0x1_0000, "no memory committed"), "D3D12.X: XCL_SHADER_MEM_STATS: a shader reached the 64 KiB page at 0x10000, in no memory window: no memory committed");
    }
}
