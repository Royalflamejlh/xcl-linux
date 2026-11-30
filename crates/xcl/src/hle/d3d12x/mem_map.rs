//! `XCL_MEM_MAP=<seconds>`: every that many seconds, and once at exit, `mem_map_<n>.tsv` in the
//! logs folder: a row for each resource XCL knows, with the D3D12 object it is (the pointer own
//! vkd3d-proton's `VKD3D_MEMORY_LOG` names it by), what it is to the title, the bytes XCL counts
//! for it on the card, in system memory and as a CPU copy, and how it was used since the table
//! before. Off by default: each counter is then one branch.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{ID3D12Heap, ID3D12Object, ID3D12Resource, D3D12_RESOURCE_DIMENSION_BUFFER};

use super::placements::Desc;
use super::sharded::Sharded;

fn seconds() -> Option<u64> {
    static N: OnceLock<Option<u64>> = OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("XCL_MEM_MAP").ok()?.trim().parse::<u64>().ok()?.max(1);
        crate::xlog_info!("D3D12.X: XCL_MEM_MAP={n} - a table of the resources XCL knows every {n} s and at exit (logs/mem_map_<n>.tsv)");
        Some(n)
    })
}

#[inline]
pub(super) fn enabled() -> bool {
    seconds().is_some()
}

#[derive(Clone, Copy)]
pub(super) enum Count {
    /// a barrier, a copy or a descriptor table of the title named it
    Used,
    /// looks that found CPU-written pages under it
    CpuWrites,
    Uploads,
    UploadBytes,
    Readbacks,
    ReadbackBytes,
}

const COUNTS: usize = 6;
/// by resource, or by the address of a sparse window's block
static COUNTERS: Sharded<[u64; COUNTS]> = Sharded::new();

#[inline]
pub(super) fn count(key: usize, what: Count, n: u64) {
    if enabled() && key != 0 {
        COUNTERS.with(key, |c| c[what as usize] += n);
    }
}

/// the piece of a sparse window a row is for
pub(super) const BLOCK: usize = 2 << 20;

#[inline]
pub(super) fn sparse_uploaded(runs: &[(usize, usize)]) {
    if !enabled() {
        return;
    }
    for &(a, n) in runs {
        COUNTERS.with(a & !(BLOCK - 1), |c| {
            c[Count::CpuWrites as usize] += 1;
            c[Count::Uploads as usize] += 1;
            c[Count::UploadBytes as usize] += n as u64;
        });
    }
}

#[inline]
pub(super) fn sparse_read_back(address: usize, bytes: usize) {
    if enabled() {
        COUNTERS.with(address & !(BLOCK - 1), |c| {
            c[Count::Readbacks as usize] += 1;
            c[Count::ReadbackBytes as usize] += bytes as u64;
        });
    }
}

#[derive(Clone, Copy, Default)]
struct Adopted {
    heap: bool,
    buffer: bool,
    bytes: u64,
    desc: Desc,
}

/// the resources and heaps the title holds
static ADOPTED: Sharded<Adopted> = Sharded::new();

/// The title is given `obj`, a resource (or a heap).
pub(super) unsafe fn adopted(obj: *mut c_void, heap: bool) {
    let a = if heap {
        let Some(h) = ID3D12Heap::from_raw_borrowed(&obj) else { return };
        Adopted { heap, bytes: h.GetDesc().SizeInBytes, ..Default::default() }
    } else {
        let Some(r) = ID3D12Resource::from_raw_borrowed(&obj) else { return };
        let d = r.GetDesc();
        let buffer = d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
        Adopted { heap, buffer, bytes: if buffer { d.Width } else { 0 }, desc: Desc::of(&d) }
    };
    ADOPTED.insert(obj as usize, a);
}

#[inline]
pub(super) fn gone(obj: usize) {
    if enabled() {
        ADOPTED.remove(obj);
        COUNTERS.remove(obj);
    }
}

/// An object of XCL's own gets `name` for `VKD3D_MEMORY_LOG`.
pub(super) fn name<T: Interface>(obj: &T, name: &str) {
    if enabled() {
        if let Ok(o) = obj.cast::<ID3D12Object>() {
            let _ = unsafe { o.SetName(&windows::core::HSTRING::from(name)) };
        }
    }
}

/// by index of the shared heap: when a bound descriptor table last showed its descriptor
static SHOWN: OnceLock<Vec<AtomicU32>> = OnceLock::new();

#[inline]
pub(super) fn shown(index: u32, now: u32) {
    if let Some(s) = SHOWN.get().and_then(|s| s.get(index as usize)) {
        s.store(now, Ordering::Relaxed);
    }
}

fn last_shown(res: usize) -> u32 {
    let Some(shown) = SHOWN.get() else { return 0 };
    super::console_heap::naming(res).iter().filter_map(|&i| shown.get(i as usize)).map(|s| s.load(Ordering::Relaxed)).max().unwrap_or(0)
}

#[derive(Default)]
pub(super) struct Row {
    pub kind: &'static str,
    /// the D3D12 resource or heap (0: none)
    pub ptr: usize,
    /// one of several rows for pieces of `ptr`
    pub part: bool,
    /// its bytes are another row's too (a buffer over tiles, a pool's tiles under textures)
    pub alias: bool,
    /// the title's address (0: none)
    pub va: usize,
    pub bytes: u64,
    pub desc: Option<Desc>,
    /// as XCL counts them: on the card, GPU memory it asked for in system memory, a CPU copy
    pub card: u64,
    pub host: u64,
    pub cpu_copy: u64,
    /// of `card`: on pages other textures use too
    pub shared: u64,
    /// the counters' key when it is not `ptr`
    pub key: usize,
    pub note: String,
}

fn texture_kind(d: &Desc, sampled: &'static str) -> &'static str {
    match () {
        _ if d.flags & 0x2 != 0 => "depth",
        _ if d.flags & 0x1 != 0 => "render target",
        _ if d.flags & 0x4 != 0 => "uav texture",
        _ => sampled,
    }
}

fn rows() -> Vec<Row> {
    let mut rows = Vec::new();
    let pages = super::vram::mem_map_rows(&mut rows);
    let mut by_ptr: HashMap<usize, usize> = HashMap::new();
    for p in super::placements::mem_map_placements() {
        let mut row = Row { ptr: p.res, va: p.va, bytes: (p.end - p.start) as u64, desc: Some(p.desc), ..Default::default() };
        row.kind = match (p.arena, p.sampled) {
            (false, true) => "by-address texture",
            (false, false) => texture_kind(&p.desc, "by-address target"),
            (true, _) => texture_kind(&p.desc, "arena texture"),
        };
        match pages.get(&p.res) {
            Some(t) => {
                (row.card, row.host, row.shared) = (t.card, t.host, t.shared);
                let _ = write!(row.note, "{} of {} tiles", t.tiles, t.total);
            }
            // (its bytes are the arena heap's)
            None => row.alias = p.arena,
        }
        if !p.mapped {
            row.note.push_str(" superseded");
        }
        if p.released {
            row.note.push_str(" released");
        }
        by_ptr.insert(p.res, rows.len());
        rows.push(row);
    }
    for t in super::title_textures::mem_map_textures() {
        let cpu_copy = if t.cpu_backed && !t.gpu_written { t.bytes } else { 0 };
        match by_ptr.get(&t.res) {
            Some(&k) => {
                rows[k].cpu_copy = cpu_copy;
                rows[k].bytes = t.bytes;
                rows[k].va = t.va;
            }
            None => {
                let kind = if t.placed { "by-address texture" } else { texture_kind(&t.desc, "title committed texture") };
                by_ptr.insert(t.res, rows.len());
                rows.push(Row { kind, ptr: t.res, va: t.va, bytes: t.bytes, desc: Some(t.desc), card: t.committed_bytes, cpu_copy, ..Default::default() });
            }
        }
    }
    super::sparse::mem_map_rows(&mut rows);
    super::real::mem_map_rows(&mut rows);
    super::texture_upload::mem_map_rows(&mut rows);
    for r in rows.iter().filter(|r| r.ptr != 0 && !r.part) {
        by_ptr.entry(r.ptr).or_insert(0);
    }
    let mut rest: Vec<(usize, Adopted)> = Vec::new();
    ADOPTED.for_each(|ptr, a| {
        if !by_ptr.contains_key(&ptr) {
            rest.push((ptr, *a));
        }
    });
    for (ptr, a) in rest {
        let (va, console) = super::real::mem_map_address(ptr);
        let kind = match () {
            _ if a.heap => "title heap",
            _ if console => "console buffer in unified memory",
            _ if a.buffer => "title buffer",
            _ => texture_kind(&a.desc, "title texture"),
        };
        rows.push(Row { kind, ptr, va, bytes: a.bytes, desc: (!a.heap && !a.buffer).then_some(a.desc), alias: console, ..Default::default() });
    }
    rows
}

/// the next table's number, and when the last one was written
static WRITING: Mutex<(u32, Option<Instant>)> = Mutex::new((0, None));

fn write() {
    let Some(dir) = crate::state::boot().map(|b| b.logs_dir()) else { return };
    let mut g = WRITING.lock().unwrap();
    if g.1.is_some_and(|t| t.elapsed() < Duration::from_secs(1)) {
        return;
    }
    let n = &mut g.0;
    let (now, by_index) = super::texture_release::clock();
    let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let mut out = format!("# n={} t_ms={now} unix={unix} interval_s={} by_index_ms={by_index}\n", *n, seconds().unwrap_or(0));
    out.push_str("id\tkind\tptr\tpart\talias\tva\tbytes\tformat\twidth\theight\tdepth\tmips\tflags\tcard\thost\tcpu_copy\tshared\tlast_shown_ms\tused\tcpu_writes\tuploads\tupload_bytes\treadbacks\treadback_bytes\tnote\n");
    for r in rows() {
        let key = if r.key != 0 { r.key } else { r.ptr };
        let c = if key == 0 { [0; COUNTS] } else { COUNTERS.with(key, std::mem::take) };
        let d = r.desc.unwrap_or_default();
        let id = if r.part || r.ptr == 0 { format!("{}@{:x}", r.kind.replace(' ', "-"), r.va) } else { format!("{:x}", r.ptr) };
        let shown = if r.part || r.ptr == 0 { 0 } else { last_shown(r.ptr) };
        let _ = writeln!(
            out,
            "{id}\t{}\t{:#x}\t{}\t{}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{:#x}\t{}\t{}\t{}\t{}\t{shown}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.kind, r.ptr, r.part as u8, r.alias as u8, r.va, r.bytes, d.format, d.width, d.height, d.depth, d.mips, d.flags,
            r.card, r.host, r.cpu_copy, r.shared, c[0], c[1], c[2], c[3], c[4], c[5], r.note.trim()
        );
    }
    let path = dir.join(format!("mem_map_{}.tsv", *n));
    if let Err(e) = std::fs::write(&path, out) {
        crate::xlog_warn!("XCL_MEM_MAP: {}: {e}", path.display());
    }
    *n += 1;
    g.1 = Some(Instant::now());
}

/// Starts the tables (`XCL_MEM_MAP`).
pub fn start() {
    let Some(every) = seconds() else { return };
    SHOWN.get_or_init(|| (0..super::console_heap::GLOBAL_MAX).map(|_| AtomicU32::new(0)).collect());
    if let Some(dir) = crate::state::boot().map(|b| b.logs_dir()) {
        for old in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            if old.file_name().to_str().is_some_and(|f| f.starts_with("mem_map_") && f.ends_with(".tsv")) {
                let _ = std::fs::remove_file(old.path());
            }
        }
    }
    let _ = std::thread::Builder::new().name("xcl-mem-map".into()).spawn(move || {
        let mut next = Instant::now() + Duration::from_secs(every);
        loop {
            std::thread::sleep(next.saturating_duration_since(Instant::now()));
            next += Duration::from_secs(every);
            write();
        }
    });
}

/// The report is written (at the start of a run and when it ends): a table with it.
pub fn end() {
    if enabled() {
        write();
    }
}
