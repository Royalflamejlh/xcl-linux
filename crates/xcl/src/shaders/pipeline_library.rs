//! Native D3D12 pipeline-library ownership and serialization.
//!
//! D3D12 retains the pointer passed to `CreatePipelineLibrary`, so a reopened library must own
//! its serialized bytes for at least as long as the COM object.

use windows::core::{HSTRING, Interface, Result};
use windows::Win32::Graphics::Direct3D12::*;

struct Builder {
    library: NativeLibrary,
    previous: Option<std::sync::Arc<Previous>>,
    names: std::collections::HashSet<String>,
    imported: std::collections::HashSet<String>,
}

struct Previous {
    library: NativeLibrary,
    names: [std::sync::Mutex<()>; 64],
}

static BUILD: std::sync::Mutex<Option<Builder>> = std::sync::Mutex::new(None);

/// Result of looking up a named pipeline in the active libraries.
pub(crate) enum Loaded {
    /// First hand-out of this name's COM object in this process.
    Pipeline(ID3D12PipelineState),
    /// This name's COM object was already handed out; its driver blob lets the caller create a
    /// distinct COM object without recompiling in the driver.
    Blob(Vec<u8>),
}

struct Active {
    graphics: Option<NativeLibrary>,
    compute: Option<NativeLibrary>,
    runtime: Option<Runtime>,
    names: [std::sync::Mutex<()>; 64],
    /// Names whose pipeline a library handed out (or stored at runtime) in this process.
    handed: std::sync::Mutex<std::collections::HashSet<String>>,
}

#[derive(Default)]
struct FlushState {
    consecutive_failures: u32,
    disabled: bool,
    /// Bytes accumulated in `runtime.plib` per build/settings stamp, persisted in `runtime.stamp`.
    stamp_bytes: std::collections::BTreeMap<String, u64>,
}

const MAX_FLUSH_FAILURES: u32 = 3;

/// `runtime.plib`: every pipeline the title built while it ran, kept for its next runs under
/// XCL's per-title data folder. It is written again while new ones are added (`flush_runtime`),
/// and serves what no prepared library has: pipelines no recorded recipe described, and those
/// whose translation changed since the last preparation.
struct Runtime {
    library: NativeLibrary,
    path: std::path::PathBuf,
    cap: u64,
    known: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Names whose `Load*` from this runtime library failed in this run: if `StorePipeline` later
    /// returns `E_INVALIDARG`, the existing entry is unusable rather than cleanly kept.
    load_missed: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Held end-to-end across `added.swap(0)` + `serialize` + `write_atomic` so shutdown waits
    /// for any in-flight write and older snapshots cannot overwrite newer ones. Never blocks
    /// pipeline loads (`with_name`).
    flush_lock: std::sync::Mutex<FlushState>,
    /// Read-locked by `store_runtime`; write-locked near `cap` or if `Serialize` repeatedly
    /// races with concurrent `StorePipeline` calls. Never taken by `with_name` or held across
    /// disk I/O.
    store_lock: std::sync::RwLock<()>,
    added: std::sync::atomic::AtomicUsize,
    /// Bytes last read or written: a larger library is written less often (`flush_every`).
    size: std::sync::atomic::AtomicU64,
    /// Conservative running byte estimate used by `try_reserve_fast` so concurrent stores on the
    /// read-lock path cannot collectively push `library` past `cap - NEAR_CAP_MARGIN`.
    estimated_size: std::sync::atomic::AtomicU64,
    /// Latched once `runtime.plib` reaches `admit_cap(cap)`: stops further `StorePipeline`
    /// additions so the saved library stays `<= cap` and reloads cleanly on the next launch.
    full: std::sync::atomic::AtomicBool,
    /// Build/settings stamp attributed to newly added bytes in `runtime.stamp`.
    stamp: String,
}

static ACTIVE: std::sync::OnceLock<Active> = std::sync::OnceLock::new();

/// Within this distance of `admit_cap(Runtime::cap)`, `store_runtime` serializes additions under
/// `store_lock.write()` and checks each pipeline's estimated size before calling `StorePipeline`.
const NEAR_CAP_MARGIN: u64 = 16 << 20;
/// Conservative per-entry overhead above `GetCachedBlob()` + UTF-16 name to cover root signature,
/// input layout, and pipeline-desc subobjects serialized by D3D12.
const ENTRY_OVERHEAD: u64 = 64 << 10;
/// Safety buffer below `cap` where admission stops (for real caps >= 16 MiB), so minor D3D12
/// directory/metadata growth on the final admitted store cannot push `flush_runtime_on` over `cap`.
const CAP_ADMIT_HEADROOM: u64 = 2 << 20;

fn admit_cap(cap: u64) -> u64 {
    if cap >= (16 << 20) { cap.saturating_sub(CAP_ADMIT_HEADROOM) } else { cap }
}

fn runtime_stamp() -> String {
    format!(
        "{}:{:016x}:{:016x}",
        env!("XCL_PIPELINE_LAYOUT_ID"),
        crate::gpu::recomp::pso::translation_cache_identity(),
        super::warm_settings_key(),
    )
}

fn stamp_path(path: &std::path::Path) -> std::path::PathBuf {
    path.with_extension("stamp")
}

fn parse_stamp_bytes(saved_stamp: Option<&str>, existing_len: u64) -> std::collections::BTreeMap<String, u64> {
    let mut map = std::collections::BTreeMap::new();
    let Some(raw) = saved_stamp else { return map };
    let mut lines = raw.lines().map(str::trim).filter(|l| !l.is_empty()).peekable();
    let Some(first) = lines.peek().copied() else { return map };
    if !first.contains(' ') {
        // Legacy single-stamp format: attribute the existing file size to that stamp.
        if existing_len > 0 {
            map.insert(first.to_owned(), existing_len);
        }
        return map;
    }
    for line in lines {
        if let Some((stamp, bytes)) = line.rsplit_once(' ') {
            if let Ok(n) = bytes.trim().parse::<u64>() {
                if !stamp.is_empty() && n > 0 {
                    let entry = map.entry(stamp.to_owned()).or_insert(0);
                    *entry = entry.saturating_add(n);
                }
            }
        }
    }
    map
}

fn format_stamp_bytes(map: &std::collections::BTreeMap<String, u64>) -> String {
    let mut out = String::new();
    for (stamp, &bytes) in map {
        if bytes > 0 {
            out.push_str(stamp);
            out.push(' ');
            out.push_str(&bytes.to_string());
            out.push('\n');
        }
    }
    out
}

fn record_flush_stamp_bytes(
    map: &mut std::collections::BTreeMap<String, u64>,
    current_stamp: &str,
    prev_size: u64,
    new_size: u64,
) {
    let delta = new_size.saturating_sub(prev_size);
    if delta > 0 {
        let entry = map.entry(current_stamp.to_owned()).or_insert(0);
        *entry = entry.saturating_add(delta);
    }
}

fn should_reset_full_runtime(existing_len: u64, cap: u64, saved_stamp: Option<&str>, current_stamp: &str) -> bool {
    if existing_len < admit_cap(cap) {
        return false;
    }
    let current_bytes = parse_stamp_bytes(saved_stamp, existing_len)
        .get(current_stamp)
        .copied()
        .unwrap_or(0);
    // Reset a full library when less than half of its bytes came from the current build/settings.
    current_bytes.saturating_mul(2) < existing_len
}

/// `XCL_RUNTIME_LIBRARY_MB` (2048 MiB default; `0` disables `runtime.plib`): bounds
/// `runtime.plib` on both store/save and load. Once full, further runtime stores stop so the
/// saved library stays reusable across launches; lowering the cap below an existing file resets
/// it on the next launch. D3D12 retains the opened bytes in RAM and each flush temporarily
/// allocates a serialized copy, so commit overhead is roughly 1-2x the file size.
fn runtime_cap() -> u64 {
    parse_runtime_cap(std::env::var("XCL_RUNTIME_LIBRARY_MB").ok().as_deref())
}

fn parse_runtime_cap(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(2048)
        .saturating_mul(1 << 20)
}

enum ReadCapped {
    Bytes(std::sync::Arc<[u8]>),
    OverCap,
    Skip,
}

fn read_capped(reader: impl std::io::Read, expected: u64, cap: u64) -> ReadCapped {
    use std::io::Read;
    if cap == 0 { return ReadCapped::Skip; }
    let Ok(reserve) = usize::try_from(expected.min(cap).saturating_add(1)) else { return ReadCapped::Skip };
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(reserve).is_err() { return ReadCapped::Skip; }
    let limit = cap.saturating_add(1);
    if reader.take(limit).read_to_end(&mut bytes).is_err() { return ReadCapped::Skip; }
    if bytes.is_empty() { return ReadCapped::Skip; }
    if bytes.len() as u64 > cap { return ReadCapped::OverCap; }
    ReadCapped::Bytes(bytes.into())
}

pub(super) fn read_runtime_file_capped(path: &std::path::Path, cap: u64) -> Option<std::sync::Arc<[u8]>> {
    if cap == 0 { return None; }
    let file = std::fs::File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() { return None; }
    let len = meta.len();
    if len == 0 { return None; }
    if len > cap {
        crate::xlog_info!("Pipeline library: {} is over XCL_RUNTIME_LIBRARY_MB; starting it again", path.display());
        return None;
    }
    match read_capped(file, len, cap) {
        ReadCapped::Bytes(bytes) => Some(bytes),
        ReadCapped::OverCap => {
            crate::xlog_info!("Pipeline library: {} is over XCL_RUNTIME_LIBRARY_MB; starting it again", path.display());
            None
        }
        ReadCapped::Skip => None,
    }
}

pub(super) fn read_runtime_file(path: &std::path::Path) -> Option<std::sync::Arc<[u8]>> {
    read_runtime_file_capped(path, runtime_cap())
}

/// Remove orphaned `<stem>.tmp<pid>-<n>` files left behind by a killed or crashed flush.
fn cleanup_stale_runtime_temps(path: &std::path::Path, is_running: impl Fn(u32) -> bool) {
    let (Some(parent), Some(stem)) = (path.parent(), path.file_stem().and_then(|s| s.to_str())) else { return };
    let prefix = format!("{stem}.tmp");
    let Ok(entries) = std::fs::read_dir(parent) else { return };
    let my_pid = std::process::id();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(rest) = name.strip_prefix(&prefix) else { continue };
        let live_other = rest.split_once('-')
            .and_then(|(pid, _)| pid.parse::<u32>().ok())
            .is_some_and(|pid| pid != my_pid && is_running(pid));
        if !live_other {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn open_runtime(device: &ID3D12Device, path: std::path::PathBuf, bytes: Option<std::sync::Arc<[u8]>>) -> Option<Runtime> {
    cleanup_stale_runtime_temps(&path, crate::state::process_is_running);
    let cap = runtime_cap();
    if cap == 0 {
        crate::xlog_info!("Pipeline library: runtime library disabled (XCL_RUNTIME_LIBRARY_MB=0)");
        return None;
    }
    let current_stamp = runtime_stamp();
    let saved_stamp = std::fs::read_to_string(stamp_path(&path)).ok();
    let bytes = bytes.filter(|b| {
        if b.len() as u64 > cap {
            crate::xlog_info!("Pipeline library: {} is over XCL_RUNTIME_LIBRARY_MB; starting it again", path.display());
            return false;
        }
        if should_reset_full_runtime(b.len() as u64, cap, saved_stamp.as_deref(), &current_stamp) {
            crate::xlog_info!(
                "Pipeline library: {} reached XCL_RUNTIME_LIBRARY_MB and contains entries from an older build or settings; starting it fresh",
                path.display()
            );
            return false;
        }
        true
    });
    let mut started_fresh = bytes.is_none();
    let existing_len = bytes.as_ref().map_or(0, |b| b.len() as u64);
    let library = match bytes.map(|b| NativeLibrary::open_shared(device, b)) {
        Some(Ok(library)) => library,
        Some(Err(e)) => {
            // (one of another driver: D3D12 opens a library only with the driver that made it)
            crate::xlog_info!("Pipeline library: {} not reusable ({e}); starting it again", path.display());
            started_fresh = true;
            NativeLibrary::empty(device).ok()?
        }
        None => NativeLibrary::empty(device).ok()?,
    };
    let size = if started_fresh { 0 } else { existing_len };
    let stamp_bytes = if started_fresh {
        Default::default()
    } else {
        parse_stamp_bytes(saved_stamp.as_deref(), size)
    };
    let initial_size = library.serialized_size();
    let full = initial_size >= admit_cap(cap);
    Some(Runtime {
        library,
        path,
        cap,
        known: Default::default(),
        load_missed: Default::default(),
        flush_lock: std::sync::Mutex::new(FlushState { stamp_bytes, ..Default::default() }),
        store_lock: Default::default(),
        added: Default::default(),
        size: size.into(),
        estimated_size: initial_size.into(),
        full: full.into(),
        stamp: current_stamp,
    })
}

fn check_library_support(supported: bool, has_prepared: bool, cache_only: bool) -> std::result::Result<bool, String> {
    if supported {
        return Ok(true);
    }
    if cache_only && has_prepared {
        return Err("Pipeline library: the device does not support pipeline libraries".into());
    }
    crate::xlog_info!("Pipeline library: the device does not support pipeline libraries");
    Ok(false)
}

fn check_activation_driver(
    ready_driver: u64,
    runtime_driver: Option<u64>,
    has_prepared: bool,
    cache_only: bool,
) -> std::result::Result<bool, String> {
    if runtime_driver == Some(ready_driver) {
        return Ok(true);
    }
    let reason = if runtime_driver.is_none() {
        "Pipeline library: runtime driver identity is unavailable"
    } else {
        "Pipeline library: runtime adapter or driver differs from the prepared cache"
    };
    if cache_only && has_prepared {
        return Err(reason.into());
    }
    if has_prepared {
        crate::xlog_warn!("{reason}; skipping prepared pipeline libraries and continuing with runtime.plib");
    }
    Ok(false)
}

fn open_active_for_device(
    device: &ID3D12Device,
    ready: super::warm_library::Ready,
    runtime_driver: Option<u64>,
    cache_only: bool,
) -> std::result::Result<Option<Active>, String> {
    let has_prepared = ready.graphics.is_some() || ready.compute.is_some();
    let use_prepared = check_activation_driver(ready.driver, runtime_driver, has_prepared, cache_only)?;
    if !check_library_support(NativeLibrary::supported(device), has_prepared, cache_only)? {
        return Ok(None);
    }
    let open = |bytes| NativeLibrary::open_shared(device, bytes);
    let graphics = if use_prepared {
        ready.graphics.map(open).transpose()
            .map_err(|e| format!("Pipeline library: runtime graphics activation failed ({e})"))?
    } else {
        None
    };
    let compute = if use_prepared {
        ready.compute.map(open).transpose()
            .map_err(|e| format!("Pipeline library: runtime compute activation failed ({e})"))?
    } else {
        None
    };
    let runtime = open_runtime(device, ready.runtime_path, ready.runtime);
    let names = std::array::from_fn(|_| std::sync::Mutex::new(()));
    Ok(Some(Active { graphics, compute, runtime, names, handed: Default::default() }))
}

pub(crate) fn activate(device: &ID3D12Device) -> std::result::Result<(), String> {
    let ready = super::warm_library::take_ready().or_else(|| {
        // (no preparation ran: the runtime library still keeps what the title builds, in data_dir)
        let data_dir = &crate::state::boot()?.data_dir;
        let driver = crate::hle::d3d12x::real::preparation_driver_identity(device)?;
        let path = super::warm_library::runtime_directory(data_dir, super::warm_library::runtime_windows())
            .join(super::warm_library::RUNTIME);
        Some(super::warm_library::Ready {
            graphics: None,
            compute: None,
            runtime: read_runtime_file(&path),
            runtime_path: path,
            driver,
        })
    });
    let Some(ready) = ready else { return Ok(()) };
    let runtime_driver = crate::hle::d3d12x::real::preparation_driver_identity(device);
    let cache_only = std::env::var("XCL_PREPARE_CACHE_ONLY").is_ok_and(|v| v.trim() == "1");
    let Some(active) = open_active_for_device(device, ready, runtime_driver, cache_only)? else {
        return Ok(());
    };
    start_counting();
    let has_any_prepared = active.graphics.is_some() || active.compute.is_some();
    let has_runtime = active.runtime.is_some();
    if ACTIVE.set(active).is_ok() {
        if has_any_prepared {
            crate::xlog_info!("Pipeline library: activated prepared PSOs for lazy runtime loading");
        } else if has_runtime {
            crate::xlog_info!("Pipeline library: activated runtime library for lazy runtime loading");
        }
    }
    Ok(())
}

static PERIODIC_FLUSH_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static SHUTTING_DOWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The title's pipelines are counted from here on (`pipeline_stats`), and every 30 s the
/// runtime library is written when it grew, and the counts are logged when they changed.
fn start_counting() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        super::pipeline_stats::arm();
        let _ = std::thread::Builder::new().name("xcl-pipeline-library".into()).spawn(|| {
            let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            PERIODIC_FLUSH_TID.store(tid, std::sync::atomic::Ordering::Release);
            let mut since = 0;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(30));
                if SHUTTING_DOWN.load(std::sync::atomic::Ordering::Acquire) {
                    return;
                }
                since += 1;
                if since >= flush_every() {
                    if SHUTTING_DOWN.load(std::sync::atomic::Ordering::Acquire) {
                        return;
                    }
                    flush_runtime();
                    since = 0;
                }
                if let Some(line) = super::pipeline_stats::summary() { crate::xlog_info!("{line}"); }
            }
        });
    });
}

/// In 30 s periods: once more for each 256 MB of `runtime.plib`, which is serialized whole each time.
fn flush_every() -> u64 {
    let size = ACTIVE.get().and_then(|a| a.runtime.as_ref()).map_or(0, |r| r.size.load(std::sync::atomic::Ordering::Relaxed));
    1 + (size >> 28)
}

fn serialize_runtime(runtime: &Runtime) -> Result<Vec<u8>> {
    // D3D12 synchronizes Serialize with concurrent Load* calls; a concurrent StorePipeline
    // between GetSerializedSize and Serialize can return E_INVALIDARG (buffer too small).
    // Retry without blocking stores first, and only pause stores if they keep racing.
    for _ in 0..3 {
        match runtime.library.serialize() {
            Ok(bytes) => return Ok(bytes),
            Err(e) if e.code() == windows::Win32::Foundation::E_INVALIDARG => continue,
            Err(e) => return Err(e),
        }
    }
    let _pause_stores = runtime.store_lock.write().unwrap();
    runtime.library.serialize()
}

fn is_permanent_write_error(e: &std::io::Error) -> bool {
    const ERROR_WRITE_PROTECT: i32 = 19;
    e.raw_os_error() == Some(ERROR_WRITE_PROTECT)
}

fn flush_runtime_on(runtime: &Runtime, write: impl FnOnce(&std::path::Path, &[u8]) -> std::io::Result<()>) -> bool {
    use std::sync::atomic::Ordering;
    let mut state = runtime.flush_lock.lock().unwrap();
    if state.disabled { return false }
    let added = runtime.added.swap(0, Ordering::AcqRel);
    if added == 0 { return false }
    let current = runtime.library.serialized_size();
    if current > runtime.cap {
        runtime.mark_full(current);
        state.disabled = true;
        crate::xlog_warn!(
            "Pipeline library: {} would exceed XCL_RUNTIME_LIBRARY_MB ({} > {} bytes); keeping the previous on-disk library",
            runtime.path.display(), current, runtime.cap
        );
        return false;
    }
    let bytes = match serialize_runtime(runtime) {
        Ok(b) => b,
        Err(e) => {
            state.consecutive_failures += 1;
            if state.consecutive_failures >= MAX_FLUSH_FAILURES {
                state.disabled = true;
                crate::xlog_warn!("Pipeline library: stopping runtime library writes to {} after {} failed attempts: {e}",
                    runtime.path.display(), state.consecutive_failures);
            } else {
                runtime.added.fetch_add(added, Ordering::AcqRel);
                crate::xlog_warn!("Pipeline library: serializing {}: {e}", runtime.path.display());
            }
            return false;
        }
    };
    if bytes.len() as u64 > runtime.cap {
        runtime.mark_full(bytes.len() as u64);
        state.disabled = true;
        crate::xlog_warn!(
            "Pipeline library: {} would exceed XCL_RUNTIME_LIBRARY_MB ({} > {} bytes); keeping the previous on-disk library",
            runtime.path.display(), bytes.len(), runtime.cap
        );
        return false;
    }
    match write(&runtime.path, &bytes) {
        Ok(()) => {
            state.consecutive_failures = 0;
            let new_size = bytes.len() as u64;
            let prev_size = runtime.size.swap(new_size, Ordering::Relaxed);
            record_flush_stamp_bytes(&mut state.stamp_bytes, &runtime.stamp, prev_size, new_size);
            let _ = write_atomic(&stamp_path(&runtime.path), format_stamp_bytes(&state.stamp_bytes).as_bytes());
            crate::xlog_info!("Pipeline library: kept {added} more pipelines built at runtime ({} bytes in {})",
                bytes.len(), runtime.path.display());
            true
        }
        Err(e) => {
            state.consecutive_failures += 1;
            if is_permanent_write_error(&e) || state.consecutive_failures >= MAX_FLUSH_FAILURES {
                state.disabled = true;
                crate::xlog_warn!("Pipeline library: stopping runtime library writes to {} after {} failed attempt(s): {e}",
                    runtime.path.display(), state.consecutive_failures);
            } else {
                runtime.added.fetch_add(added, Ordering::AcqRel);
                crate::xlog_warn!("Pipeline library: writing {}: {e}", runtime.path.display());
            }
            false
        }
    }
}

/// Writes `runtime.plib` again when pipelines were added to it since it was last written.
pub(crate) fn flush_runtime() {
    let Some(runtime) = ACTIVE.get().and_then(|a| a.runtime.as_ref()) else { return };
    flush_runtime_on(runtime, write_atomic);
}

/// Runs `f` on a helper thread up to `timeout`. Returns `None` if it finished (or could not
/// spawn), or `Some(tid)` with the helper's OS thread ID when it is still running at timeout.
fn run_with_timeout(name: &str, timeout: std::time::Duration, f: impl FnOnce() + Send + 'static) -> Option<u32> {
    let (tid_tx, tid_rx) = std::sync::mpsc::sync_channel(1);
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
    if std::thread::Builder::new().name(name.into()).spawn(move || {
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let _ = tid_tx.send(tid);
        f();
        let _ = done_tx.send(());
    }).is_err() {
        return None;
    }
    let deadline = std::time::Instant::now() + timeout;
    let tid = tid_rx.recv_timeout(timeout).unwrap_or(0);
    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
    match done_rx.recv_timeout(remaining) {
        Ok(()) => None,
        Err(_) => Some(tid),
    }
}

/// Bounded `flush_runtime` for title shutdown (`end_title`, `WM_CLOSE`): marks shutdown so the
/// periodic flusher will not start another flush, and always returns the periodic flusher's OS
/// thread ID in slot 1 (plus the end-flush helper's thread ID in slot 0 if it timed out) so
/// `end_title` never suspends a flush thread while it may hold the process heap or D3D12 lock.
pub(crate) fn flush_runtime_timeout(timeout: std::time::Duration) -> [u32; 2] {
    SHUTTING_DOWN.store(true, std::sync::atomic::Ordering::Release);
    let periodic_tid = PERIODIC_FLUSH_TID.load(std::sync::atomic::Ordering::Acquire);
    let Some(runtime) = ACTIVE.get().and_then(|a| a.runtime.as_ref()) else { return [0, periodic_tid] };
    if let Ok(state) = runtime.flush_lock.try_lock() {
        if state.disabled || runtime.added.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return [0, periodic_tid];
        }
    }
    let Some(end_tid) = run_with_timeout("xcl-plib-end-flush", timeout, move || {
        flush_runtime_on(runtime, write_atomic);
    }) else {
        return [0, periodic_tid];
    };
    crate::xlog_warn!(
        "Pipeline library: shutdown flush of {} did not finish within {} ms; continuing shutdown",
        runtime.path.display(), timeout.as_millis()
    );
    [end_tid, periodic_tid]
}

fn cached_blob_size(pipeline: &ID3D12PipelineState) -> Option<u64> {
    unsafe { crate::hle::d3d12x::real::pso_cached_blob_size(pipeline.as_raw()) }
}

fn estimated_store_bytes(name: &str, pipeline: &ID3D12PipelineState) -> Option<u64> {
    let blob = cached_blob_size(pipeline)?;
    let name_bytes = (name.encode_utf16().count() as u64 + 1).saturating_mul(2);
    Some(blob.saturating_add(name_bytes).saturating_add(ENTRY_OVERHEAD))
}

impl Runtime {
    fn mark_full(&self, bytes: u64) {
        if !self.full.swap(true, std::sync::atomic::Ordering::AcqRel) {
            crate::xlog_info!(
                "Pipeline library: {} reached XCL_RUNTIME_LIBRARY_MB ({} / {} bytes); keeping stored pipelines and stopping further additions",
                self.path.display(), bytes, self.cap
            );
        }
    }

    /// Reserves `est` bytes on the lock-free read path only while the cumulative estimate stays at
    /// least `NEAR_CAP_MARGIN` below `admit_cap(cap)`. Large pipelines or concurrent bursts that
    /// cross that threshold fall through to `store_lock.write()` + exact `serialized_size()`.
    fn try_reserve_fast(&self, est: u64) -> bool {
        use std::sync::atomic::Ordering;
        let fast_limit = admit_cap(self.cap).saturating_sub(NEAR_CAP_MARGIN);
        if est > fast_limit { return false; }
        let mut cur = self.estimated_size.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(est) else { return false };
            if next > fast_limit { return false; }
            match self.estimated_size.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    fn can_store_locked(&self, est: u64) -> bool {
        use std::sync::atomic::Ordering;
        if self.full.load(Ordering::Acquire) { return false; }
        let admit = admit_cap(self.cap);
        let current = self.library.serialized_size();
        self.estimated_size.store(current, Ordering::Release);
        if current >= admit {
            self.mark_full(current);
            return false;
        }
        if current.saturating_add(est) > admit {
            if est <= NEAR_CAP_MARGIN {
                self.mark_full(current);
            }
            return false;
        }
        true
    }
}

enum StoreOutcome {
    /// Pipeline is present and usable in `runtime.library` (newly stored or verified existing).
    Usable,
    /// `E_INVALIDARG` on a name whose `Load*` failed in this run: existing entry is unusable
    /// and cannot be replaced in-place, so stop retrying without marking it handed out.
    UnusableExisting,
    /// Transient store error (e.g. `E_OUTOFMEMORY`): leave out of `known` so a later call can retry.
    TransientError,
}

fn record_store_result(runtime: &Runtime, name: &str, result: Result<()>) -> StoreOutcome {
    match result {
        Ok(()) => {
            runtime.added.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            runtime.load_missed.lock().unwrap().remove(name);
            StoreOutcome::Usable
        }
        Err(e) if e.code() == windows::Win32::Foundation::E_INVALIDARG => {
            if runtime.load_missed.lock().unwrap().contains(name) {
                crate::xlog_warn!(
                    "Pipeline library: {name} already exists in {} but failed to load; not marking usable",
                    runtime.path.display()
                );
                StoreOutcome::UnusableExisting
            } else {
                StoreOutcome::Usable
            }
        }
        Err(e) => {
            crate::xlog_warn!("Pipeline library: keeping {name}: {e}");
            StoreOutcome::TransientError
        }
    }
}

fn read_cached_blob(pipeline: &ID3D12PipelineState) -> Option<Vec<u8>> {
    // Use the adoption-aware helper because the first hand-out of a COM object from a pipeline
    // library may have been adopted (swapping its vtable pointer to XCL's console ext class).
    unsafe { crate::hle::d3d12x::real::read_pso_cached_blob(pipeline.as_raw()) }
}

impl Active {
    fn with_name(
        &self,
        name: &str,
        kind: super::pipeline_stats::Kind,
        f: impl Fn(&NativeLibrary) -> windows::core::Result<ID3D12PipelineState>,
        prepared: impl FnOnce(&Active) -> Option<&NativeLibrary>,
    ) -> Option<Loaded> {
        use super::pipeline_stats::{library, Source};
        let slot = crate::gpu::shader::fnv64(name.as_bytes()) as usize % self.names.len();
        let _same_name = self.names[slot].lock().unwrap();
        let already_handed = self.handed.lock().unwrap().contains(name);
        let (found, source) = if let Some(found) = prepared(self).and_then(|lib| f(lib).ok()) {
            (found, Source::Prepared)
        } else {
            let runtime = self.runtime.as_ref()?;
            match f(&runtime.library) {
                Ok(found) => (found, Source::Runtime),
                Err(_) => {
                    runtime.load_missed.lock().unwrap().insert(name.into());
                    return None;
                }
            }
        };
        if let Some(runtime) = &self.runtime {
            runtime.load_missed.lock().unwrap().remove(name);
            runtime.known.lock().unwrap().insert(name.into());
        }
        if already_handed {
            // A library loads a name as the same COM object each time, and XCL keys what it knows
            // of a pipeline by its object (a dispatch chain by its first piece: a second chain
            // with that piece replaced the first, and the replaced one's release deadlocked on the
            // chain table). Hand out its cached blob instead so the caller creates a distinct COM
            // object without recompiling in the driver, even for small shaders below the RAM blob
            // cache threshold.
            return read_cached_blob(&found).map(Loaded::Blob);
        }
        library(kind, source);
        self.handed.lock().unwrap().insert(name.into());
        Some(Loaded::Pipeline(found))
    }

    fn apply_store_outcome(&self, runtime: &Runtime, name: &str, outcome: StoreOutcome) {
        match outcome {
            StoreOutcome::Usable => {
                runtime.known.lock().unwrap().insert(name.into());
                // (a load may give back the very object stored: this one is out already)
                self.handed.lock().unwrap().insert(name.into());
            }
            StoreOutcome::UnusableExisting => {
                runtime.known.lock().unwrap().insert(name.into());
            }
            StoreOutcome::TransientError => {}
        }
    }

    /// A pipeline built at runtime, kept in `runtime.plib` (one found in a library is not kept again).
    /// Returns `true` when the name is stored and usable in `runtime.library`.
    fn store_runtime(&self, name: &str, pipeline: &ID3D12PipelineState) -> bool {
        use std::sync::atomic::Ordering;
        let Some(runtime) = self.runtime.as_ref() else { return false };
        if name.is_empty() || runtime.full.load(Ordering::Acquire) { return false }
        let slot = crate::gpu::shader::fnv64(name.as_bytes()) as usize % self.names.len();
        let _same_name = self.names[slot].lock().unwrap();
        if runtime.known.lock().unwrap().contains(name) {
            return self.handed.lock().unwrap().contains(name);
        }
        // Skip only this pipeline if its cached blob cannot be read; do not latch `runtime.full`.
        let Some(est) = estimated_store_bytes(name, pipeline) else { return false };
        // Reserve while holding `store_lock.read()` so a concurrent `store_lock.write()` holder
        // can never reset `estimated_size` while an unstored fast-path reservation is in flight.
        let outcome = {
            let read_guard = runtime.store_lock.read().unwrap();
            if runtime.full.load(Ordering::Acquire) { return false }
            if runtime.try_reserve_fast(est) {
                record_store_result(runtime, name, runtime.library.store(name, pipeline))
            } else {
                drop(read_guard);
                let _write_guard = runtime.store_lock.write().unwrap();
                if !runtime.can_store_locked(est) { return false }
                let outcome = record_store_result(runtime, name, runtime.library.store(name, pipeline));
                let after = runtime.library.serialized_size();
                runtime.estimated_size.store(after, Ordering::Release);
                if matches!(outcome, StoreOutcome::Usable) && after >= admit_cap(runtime.cap) {
                    runtime.mark_full(after);
                }
                outcome
            }
        };
        let usable = matches!(outcome, StoreOutcome::Usable);
        self.apply_store_outcome(runtime, name, outcome);
        usable
    }
}

fn with_name(
    name: &str,
    kind: super::pipeline_stats::Kind,
    f: impl Fn(&NativeLibrary) -> windows::core::Result<ID3D12PipelineState>,
    prepared: impl FnOnce(&Active) -> Option<&NativeLibrary>,
) -> Option<Loaded> {
    let loaded = ACTIVE.get()?.with_name(name, kind, f, prepared)?;
    FLIGHTS.mark_stored(name);
    Some(loaded)
}

fn store_runtime(name: &str, pipeline: &ID3D12PipelineState) {
    let Some(active) = ACTIVE.get() else { return };
    if active.store_runtime(name, pipeline) {
        FLIGHTS.mark_stored(name);
    } else if !name.is_empty() {
        FLIGHTS.mark_not_stored(name);
    }
}

struct OneBuildEntry {
    tid: std::thread::ThreadId,
    id: u64,
    low_priority: bool,
    stored: bool,
}

const MAX_UNSTORABLE_NAMES: usize = 4096;
const MAX_UNSHARED_FLIGHTS: usize = 256;

#[derive(Default)]
struct OneBuildState {
    building: std::collections::HashMap<String, OneBuildEntry>,
    /// Names whose build could not be stored in `runtime.plib` (e.g. `dropped_rect_gs`, `hr < 0`,
    /// unreadable blob, `UnusableExisting`, `TransientError`, or over-cap): waiters return
    /// immediately to build in parallel instead of serializing on a miss. Cleared if a later load
    /// or store succeeds.
    unstorable: std::collections::HashSet<String>,
    /// Recent flight IDs that ended without storing a reusable entry, guaranteeing waiters already
    /// sleeping on that flight always wake to build in parallel even if `unstorable` is at cap.
    unshared_flights: std::collections::VecDeque<u64>,
}

impl OneBuildState {
    fn note_unshared(&mut self, name: &str, flight_id: Option<u64>) {
        if self.unstorable.len() < MAX_UNSTORABLE_NAMES {
            self.unstorable.insert(name.to_owned());
        }
        if let Some(id) = flight_id {
            if self.unshared_flights.len() >= MAX_UNSHARED_FLIGHTS {
                self.unshared_flights.pop_front();
            }
            self.unshared_flights.push_back(id);
        }
    }
}

/// One build of a pipeline at a time while the title runs (`one_build`).
struct OneBuildFlights {
    state: std::sync::Mutex<Option<OneBuildState>>,
    next_id: std::sync::atomic::AtomicU64,
    built: std::sync::Condvar,
}

impl OneBuildFlights {
    const fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(None),
            next_id: std::sync::atomic::AtomicU64::new(0),
            built: std::sync::Condvar::new(),
        }
    }

    #[cfg(test)]
    fn enter(&self, name: &str, wait: std::time::Duration) -> OneBuildGuard<'_> {
        self.enter_with_priority(name, wait, false)
    }

    /// Waits for an active holder of `name` unless this caller runs at normal priority and the
    /// current holder is a low-priority background preload worker (`low_priority == true`), or the
    /// previous holder ended without storing a reusable entry in `runtime.plib` (in which case all
    /// waiters wake immediately and build in parallel).
    fn enter_with_priority(&self, name: &str, wait: std::time::Duration, low_priority: bool) -> OneBuildGuard<'_> {
        let until = std::time::Instant::now() + wait;
        let mut guard = self.state.lock().unwrap();
        let mut waited_on: Option<u64> = None;
        loop {
            let state = guard.get_or_insert_with(OneBuildState::default);
            if state.unstorable.contains(name)
                || waited_on.is_some_and(|id| state.unshared_flights.contains(&id))
            {
                return OneBuildGuard { flights: self, flight: None };
            }
            let Some(holder) = state.building.get(name) else { break };
            if !low_priority && holder.low_priority {
                break;
            }
            waited_on = Some(holder.id);
            let left = until.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                crate::xlog_info!("Pipeline library: still waiting for another build of {name} after {} s; building it here too", wait.as_secs());
                return OneBuildGuard { flights: self, flight: None };
            }
            guard = self.built.wait_timeout(guard, left).unwrap().0;
        }
        let state = guard.get_or_insert_with(OneBuildState::default);
        let id = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        state.building.insert(name.to_owned(), OneBuildEntry {
            tid: std::thread::current().id(),
            id,
            low_priority,
            stored: false,
        });
        OneBuildGuard { flights: self, flight: Some((name.to_owned(), id)) }
    }

    /// Records that `name` is now stored/loaded in the library, so dropping the active flight
    /// wakes waiters to reuse it (and clears any prior unstorable marker from a transient error).
    fn mark_stored(&self, name: &str) {
        let me = std::thread::current().id();
        let mut guard = self.state.lock().unwrap();
        let Some(state) = guard.as_mut() else { return };
        state.unstorable.remove(name);
        if let Some(entry) = state.building.get_mut(name) {
            if entry.tid == me {
                entry.stored = true;
            }
        }
    }

    /// Records that `name` could not be stored in `runtime.plib` and wakes waiters immediately so
    /// they build in parallel instead of serializing on a miss.
    fn mark_not_stored(&self, name: &str) {
        let me = std::thread::current().id();
        let mut notify = false;
        {
            let mut guard = self.state.lock().unwrap();
            let state = guard.get_or_insert_with(OneBuildState::default);
            let flight_id = if state.building.get(name).is_some_and(|e| e.tid == me) {
                notify = true;
                state.building.remove(name).map(|e| e.id)
            } else {
                None
            };
            state.note_unshared(name, flight_id);
        }
        if notify {
            self.built.notify_all();
        }
    }

    /// Releases any in-flight build(s) owned by the current thread so a worker parked at the
    /// compile gate does not stall an ungated title thread waiting on the same pipeline name.
    fn release_current_thread(&self) {
        let me = std::thread::current().id();
        let mut guard = self.state.lock().unwrap();
        let Some(state) = guard.as_mut() else { return };
        let before = state.building.len();
        state.building.retain(|_, e| e.tid != me);
        if state.building.len() != before {
            self.built.notify_all();
        }
    }
}

static FLIGHTS: OneBuildFlights = OneBuildFlights::new();

/// While held, no other thread builds the pipeline of this name.
pub(crate) struct OneBuildGuard<'a> {
    flights: &'a OneBuildFlights,
    flight: Option<(String, u64)>,
}

pub(crate) type OneBuild = OneBuildGuard<'static>;

impl OneBuildGuard<'_> {
    /// Releases the flight early without marking the name unstorable (used by two-pass pipelines
    /// after the mesh pass finishes and populates `GRAPHICS_BLOBS`, while deferring the library
    /// store until the compute pass also succeeds).
    pub(crate) fn release_deferred(mut self) {
        let Some((name, id)) = self.flight.take() else { return };
        let mut removed = false;
        if let Some(state) = self.flights.state.lock().unwrap().as_mut() {
            if state.building.get(&name).is_some_and(|e| e.id == id) {
                state.building.remove(&name);
                removed = true;
            }
        }
        if removed {
            self.flights.built.notify_all();
        }
    }
}

impl Drop for OneBuildGuard<'_> {
    fn drop(&mut self) {
        let Some((name, id)) = self.flight.take() else { return };
        let mut removed = false;
        if let Some(state) = self.flights.state.lock().unwrap().as_mut() {
            if state.building.get(&name).is_some_and(|e| e.id == id) {
                if let Some(entry) = state.building.remove(&name) {
                    if !entry.stored {
                        state.note_unshared(&name, Some(entry.id));
                    }
                    removed = true;
                }
            }
        }
        if removed {
            self.flights.built.notify_all();
        }
    }
}

/// Releases any `one_build` flight owned by the current thread when it parks in the compile gate.
pub(crate) fn release_one_build_on_park() {
    FLIGHTS.release_current_thread();
}

fn should_use_one_build(name: &str, has_runtime: bool, runtime_full: bool) -> bool {
    !name.is_empty() && has_runtime && !runtime_full
}

fn is_low_priority_thread() -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_NORMAL};
    // `THREAD_PRIORITY_ERROR_RETURN` is `i32::MAX` (> `THREAD_PRIORITY_NORMAL` == 0), so errors return `false`.
    unsafe { GetThreadPriority(GetCurrentThread()) < THREAD_PRIORITY_NORMAL }
}

/// Up to `XCL_ONE_BUILD_WAIT_S` (60) for another thread's build of this name to end: that one is
/// then in the runtime library, so the waiter loads its cached blob instead of recompiling.
/// Several threads of a title asked for one mesh pipeline at once and each built it, 4 - 6 s
/// apiece. Only while a non-full runtime library can store the result.
pub(crate) fn one_build(name: &str) -> OneBuild {
    let runtime = ACTIVE.get().and_then(|a| a.runtime.as_ref());
    let has_runtime = runtime.is_some();
    let runtime_full = runtime.is_some_and(|r| r.full.load(std::sync::atomic::Ordering::Acquire));
    if !should_use_one_build(name, has_runtime, runtime_full) {
        return OneBuild { flights: &FLIGHTS, flight: None };
    }
    static WAIT: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    let wait = *WAIT.get_or_init(|| std::time::Duration::from_secs(
        std::env::var("XCL_ONE_BUILD_WAIT_S").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(60)));
    FLIGHTS.enter_with_priority(name, wait, is_low_priority_thread())
}

fn from_previous<T>(name: &str, f: impl FnOnce(&NativeLibrary) -> windows::core::Result<T>) -> Option<T> {
    let previous = BUILD.lock().unwrap().as_ref()?.previous.clone()?;
    let slot = crate::gpu::shader::fnv64(name.as_bytes()) as usize % previous.names.len();
    let _same_name = previous.names[slot].lock().unwrap();
    let result = f(&previous.library).ok()?;
    if let Some(builder) = BUILD.lock().unwrap().as_mut() {
        builder.imported.insert(name.into());
    }
    Some(result)
}

pub(crate) fn load_compute(name: &str, desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC) -> Option<Loaded> {
    traced("compute", name, from_previous(name, |library| library.load_compute(name, desc)).map(Loaded::Pipeline)
        .or_else(|| with_name(name, super::pipeline_stats::Kind::Compute,
            |library| library.load_compute(name, desc), |active| active.compute.as_ref())))
}

pub(crate) fn load_graphics(name: &str, desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> Option<Loaded> {
    traced("graphics", name, from_previous(name, |library| library.load_graphics(name, desc)).map(Loaded::Pipeline)
        .or_else(|| with_name(name, super::pipeline_stats::Kind::Graphics,
            |library| library.load_graphics(name, desc), |active| active.graphics.as_ref())))
}

pub(crate) fn load_stream(name: &str, desc: &D3D12_PIPELINE_STATE_STREAM_DESC) -> Option<Loaded> {
    traced("graphics", name, from_previous(name, |library| library.load_stream(name, desc)).map(Loaded::Pipeline)
        .or_else(|| with_name(name, super::pipeline_stats::Kind::Stream,
            |library| library.load_stream(name, desc), |active| active.graphics.as_ref())))
}

/// `found`, with a line for it under `XCL_PSO_TRACE=1`.
fn traced(kind: &str, name: &str, found: Option<Loaded>) -> Option<Loaded> {
    if found.is_some() && crate::hle::d3d12x::real::pso_trace() {
        crate::xlog_info!("pipeline library had {kind} PSO {name}");
    }
    found
}

pub(crate) fn building() -> bool { BUILD.lock().unwrap().is_some() }

pub(crate) fn begin(device: &ID3D12Device, previous: Option<&std::path::Path>) -> std::result::Result<bool, String> {
    if !NativeLibrary::supported(device) { return Ok(false) }
    let library = NativeLibrary::empty(device).map_err(|e| format!("Creating pipeline library: {e}"))?;
    let previous = previous
        .and_then(|path| std::fs::read(path).ok())
        .and_then(|bytes| NativeLibrary::open(device, bytes).ok())
        .map(|library| std::sync::Arc::new(Previous {
            library,
            names: std::array::from_fn(|_| std::sync::Mutex::new(())),
        }));
    let mut active = BUILD.lock().unwrap();
    if active.is_some() { return Err("A pipeline library build is already active".into()); }
    *active = Some(Builder { library, previous, names: Default::default(), imported: Default::default() });
    Ok(true)
}

/// Keeps a pipeline in the library being prepared, or (while the title runs) in `runtime.plib`.
pub(crate) fn store(name: String, pipeline: &ID3D12PipelineState) -> std::result::Result<(), String> {
    let mut active = BUILD.lock().unwrap();
    let Some(builder) = active.as_mut() else {
        drop(active);
        store_runtime(&name, pipeline);
        return Ok(())
    };
    if !builder.names.insert(name.clone()) { return Ok(()) }
    if let Err(e) = builder.library.store(&name, pipeline) {
        builder.names.remove(&name);
        return Err(format!("Storing pipeline {name}: {e}"));
    }
    Ok(())
}

pub(crate) fn abort() { *BUILD.lock().unwrap() = None; }

pub(crate) fn finish(path: &std::path::Path) -> std::result::Result<usize, String> {
    let builder = BUILD.lock().unwrap().take().ok_or("No pipeline library build is active")?;
    let count = builder.names.len();
    let imported = builder.imported.intersection(&builder.names).count();
    let bytes = builder.library.serialize().map_err(|e| format!("Serializing pipeline library: {e}"))?;
    write_atomic(path, &bytes).map_err(|e| format!("Publishing {}: {e}", path.display()))?;
    if imported != 0 { eprintln!("pipeline library: imported {imported} exact entries from the previous library"); }
    Ok(count)
}

pub(crate) fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::atomic::{AtomicU64, Ordering};
    use windows_sys::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() { std::fs::create_dir_all(parent)?; }
    let (temporary, mut file) = loop {
        let candidate = path.with_extension(format!("tmp{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(file) => break (candidate, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let result = (|| {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        let from: Vec<u16> = temporary.as_os_str().encode_wide().chain([0]).collect();
        let to: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    })();
    if result.is_err() { let _ = std::fs::remove_file(temporary); }
    result
}

#[cfg(test)]
pub(crate) static BUILD_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) struct NativeLibrary {
    library: ID3D12PipelineLibrary1,
    _serialized: std::sync::Arc<[u8]>,
}

impl NativeLibrary {
    pub(crate) fn supported(device: &ID3D12Device) -> bool {
        let mut feature = D3D12_FEATURE_DATA_SHADER_CACHE::default();
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_SHADER_CACHE,
                (&mut feature as *mut D3D12_FEATURE_DATA_SHADER_CACHE).cast(),
                std::mem::size_of_val(&feature) as u32,
            )
        }
        .is_ok()
            && feature.SupportFlags.0 & D3D12_SHADER_CACHE_SUPPORT_LIBRARY.0 != 0
    }

    pub(crate) fn empty(device: &ID3D12Device) -> Result<Self> {
        Self::open_shared(device, std::sync::Arc::from([]))
    }

    pub(crate) fn open(device: &ID3D12Device, serialized: Vec<u8>) -> Result<Self> {
        Self::open_shared(device, serialized.into())
    }

    pub(crate) fn open_shared(device: &ID3D12Device, serialized: std::sync::Arc<[u8]>) -> Result<Self> {
        let device: ID3D12Device1 = device.cast()?;
        let library = if serialized.is_empty() {
            let mut library = std::ptr::null_mut();
            unsafe {
                (Interface::vtable(&device).CreatePipelineLibrary)(
                    Interface::as_raw(&device),
                    std::ptr::null(),
                    0,
                    &ID3D12PipelineLibrary1::IID,
                    &mut library,
                ).ok()?;
                ID3D12PipelineLibrary1::from_raw(library)
            }
        } else {
            unsafe { device.CreatePipelineLibrary::<ID3D12PipelineLibrary1>(&serialized)? }
        };
        Ok(Self { library, _serialized: serialized })
    }

    pub(crate) fn store(&self, name: &str, pipeline: &ID3D12PipelineState) -> Result<()> {
        unsafe { self.library.StorePipeline(&HSTRING::from(name), pipeline) }
    }

    pub(crate) fn load_compute(
        &self,
        name: &str,
        desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    ) -> Result<ID3D12PipelineState> {
        unsafe { self.library.LoadComputePipeline(&HSTRING::from(name), desc) }
    }

    pub(crate) fn load_graphics(
        &self,
        name: &str,
        desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    ) -> Result<ID3D12PipelineState> {
        unsafe { self.library.LoadGraphicsPipeline(&HSTRING::from(name), desc) }
    }

    pub(crate) fn load_stream(
        &self,
        name: &str,
        desc: &D3D12_PIPELINE_STATE_STREAM_DESC,
    ) -> Result<ID3D12PipelineState> {
        unsafe { self.library.LoadPipeline(&HSTRING::from(name), desc) }
    }

    pub(crate) fn serialized_size(&self) -> u64 {
        unsafe { self.library.GetSerializedSize() as u64 }
    }

    pub(crate) fn serialize(&self) -> Result<Vec<u8>> {
        let mut bytes = try_alloc_zeroed(unsafe { self.library.GetSerializedSize() })?;
        unsafe { self.library.Serialize(&mut bytes)? };
        Ok(bytes)
    }
}

fn try_alloc_zeroed(size: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(size).is_err() {
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_OUTOFMEMORY));
    }
    bytes.resize(size, 0);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::{abort, begin, finish, store, NativeLibrary, BUILD_TEST};
    use crate::gpu::recomp;
    use crate::shaders::Pipelines;
    use std::mem::ManuallyDrop;
    use std::time::Instant;
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Direct3D12::*;

    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup { fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); } }

    fn fixture() -> Option<(Pipelines, Vec<u8>, ID3D12RootSignature)> {
        if let Err(reason) = recomp::dxc::location() {
            recomp::runner::skip_test(&format!("no DXC: {reason}"));
            return None;
        }
        let pipelines = match Pipelines::new() {
            Ok(pipelines) => pipelines,
            Err(reason) => {
                recomp::runner::skip_test(&format!("no D3D12 device: {reason}"));
                return None;
            }
        };
        if !NativeLibrary::supported(&pipelines.dev) {
            recomp::runner::skip_test("adapter does not support D3D12 pipeline libraries");
            return None;
        }
        let source = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() { output.Store(0, 42); }
"#;
        let dxil = recomp::dxc::compile(source, "main", "cs_6_6", &[]).expect("DXC compile");
        let root = unsafe { pipelines.dev.CreateRootSignature(0, &dxil) }.expect("root signature");
        Some((pipelines, dxil, root))
    }

    fn compute_desc(dxil: &[u8], root: &ID3D12RootSignature) -> D3D12_COMPUTE_PIPELINE_STATE_DESC {
        D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr().cast(),
                BytecodeLength: dxil.len(),
            },
            ..Default::default()
        }
    }

    fn drop_desc(desc: D3D12_COMPUTE_PIPELINE_STATE_DESC) {
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
    }

    #[test]
    fn compute_pipeline_round_trips_through_serialized_library() {
        let Some((pipelines, dxil, root)) = fixture() else { return };
        let desc = compute_desc(&dxil, &root);
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
            .expect("compute pipeline");
        let library = NativeLibrary::empty(&pipelines.dev).expect("empty pipeline library");
        for n in 1..=256 {
            library.store(&format!("compute-{n:04}"), &pso).expect("store pipeline alias");
        }
        assert!(library.store("compute-0001", &pso).is_err(), "duplicate names must be rejected");

        let serialize_at = Instant::now();
        let bytes = library.serialize().expect("serialize pipeline library");
        let serialize_time = serialize_at.elapsed();
        assert!(!bytes.is_empty());

        let open_at = Instant::now();
        let reopened = NativeLibrary::open(&pipelines.dev, bytes.clone()).expect("reopen pipeline library");
        let open_time = open_at.elapsed();
        let loaded = reopened.load_compute("compute-0001", &desc).expect("load compute pipeline");
        assert!(unsafe { loaded.GetCachedBlob() }.is_ok());
        println!(
            "pipeline library: aliases=256 serialized_bytes={} serialize_us={} open_us={}",
            bytes.len(),
            serialize_time.as_micros(),
            open_time.as_micros()
        );
        drop_desc(desc);
    }

    #[test]
    fn a_reopened_library_takes_more_pipelines_and_keeps_its_own() {
        // what the runtime library does each run: open last run's, add, write all of it again
        let Some((pipelines, dxil, root)) = fixture() else { return };
        let desc = compute_desc(&dxil, &root);
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
            .expect("compute pipeline");
        let first = NativeLibrary::empty(&pipelines.dev).expect("empty pipeline library");
        first.store("earlier-run", &pso).expect("store");
        let reopened = NativeLibrary::open(&pipelines.dev, first.serialize().expect("serialize")).expect("reopen");
        reopened.store("this-run", &pso).expect("store into a reopened library");
        let again = reopened.store("earlier-run", &pso).expect_err("a name kept by an earlier run");
        assert_eq!(again.code(), windows::Win32::Foundation::E_INVALIDARG, "store_runtime takes this code as kept already");
        let next = NativeLibrary::open(&pipelines.dev, reopened.serialize().expect("serialize")).expect("reopen");
        assert!(next.load_compute("earlier-run", &desc).is_ok());
        assert!(next.load_compute("this-run", &desc).is_ok());
        assert!(next.load_compute("never-stored", &desc).is_err());
        drop_desc(desc);
    }

    /// Why `with_name` hands a name's object out once.
    #[test]
    fn a_library_loads_a_name_as_one_object() {
        let Some((pipelines, dxil, root)) = fixture() else { return };
        let desc = compute_desc(&dxil, &root);
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }.unwrap();
        let first = NativeLibrary::empty(&pipelines.dev).unwrap();
        first.store("x", &pso).unwrap();
        let lib = NativeLibrary::open(&pipelines.dev, first.serialize().unwrap()).unwrap();
        let a = lib.load_compute("x", &desc).unwrap();
        let b = lib.load_compute("x", &desc).unwrap();
        assert_eq!(a.as_raw(), b.as_raw());
        drop_desc(desc);
    }

    #[test]
    fn distinct_compute_pipelines_scale_and_remain_individually_loadable() {
        const COUNT: usize = 32;
        let Some((pipelines, _, root)) = fixture() else { return };
        let library = NativeLibrary::empty(&pipelines.dev).expect("empty pipeline library");
        let mut programs = Vec::with_capacity(COUNT);
        let build_at = Instant::now();
        for n in 0..COUNT {
            let source = format!(r#"
#define RS "UAV(u0)"
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {{ output.Store(0, {n}); }}
"#);
            let dxil = recomp::dxc::compile(&source, "main", "cs_6_6", &[]).expect("DXC compile");
            let desc = compute_desc(&dxil, &root);
            let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
                .expect("distinct compute pipeline");
            library.store(&format!("unique-{n:04}"), &pso).expect("store distinct pipeline");
            drop_desc(desc);
            programs.push(dxil);
        }
        let build_time = build_at.elapsed();
        let bytes = library.serialize().expect("serialize distinct pipelines");
        let open_at = Instant::now();
        let reopened = NativeLibrary::open(&pipelines.dev, bytes.clone()).expect("reopen distinct pipelines");
        let open_time = open_at.elapsed();
        let load_at = Instant::now();
        for (n, dxil) in programs.iter().enumerate() {
            let desc = compute_desc(dxil, &root);
            reopened.load_compute(&format!("unique-{n:04}"), &desc).expect("load distinct pipeline");
            drop_desc(desc);
        }
        let load_time = load_at.elapsed();
        println!(
            "pipeline library: unique={COUNT} serialized_bytes={} cold_ms={} open_us={} load_all_us={}",
            bytes.len(), build_time.as_millis(), open_time.as_micros(), load_time.as_micros()
        );
    }

    #[test]
    fn truncated_pipeline_library_is_rejected() {
        let Some((pipelines, dxil, root)) = fixture() else { return };
        let desc = compute_desc(&dxil, &root);
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
            .expect("compute pipeline");
        let library = NativeLibrary::empty(&pipelines.dev).expect("empty pipeline library");
        library.store("compute-0001", &pso).expect("store pipeline");
        let mut bytes = library.serialize().expect("serialize pipeline library");
        bytes.truncate(bytes.len() / 2);
        assert!(NativeLibrary::open(&pipelines.dev, bytes).is_err());
        drop_desc(desc);
    }

    #[test]
    fn builder_deduplicates_names_and_atomically_replaces_output() {
        let _serial = BUILD_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let Some((pipelines, dxil, root)) = fixture() else { return };
        let desc = compute_desc(&dxil, &root);
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
            .expect("compute pipeline");
        let path = std::env::temp_dir().join(format!("xcl-pipeline-library-{}.bin", std::process::id()));
        let _cleanup = Cleanup(path.clone());
        abort();
        assert!(begin(&pipelines.dev, None).expect("begin library"));
        store("one".into(), &pso).expect("store one");
        store("one".into(), &pso).expect("deduplicate one");
        assert_eq!(finish(&path).expect("publish library"), 1);
        let first = std::fs::read(&path).expect("published bytes");
        NativeLibrary::open(&pipelines.dev, first).expect("published library");

        assert!(begin(&pipelines.dev, Some(&path)).expect("begin replacement"));
        let changed = recomp::dxc::compile(
            "[RootSignature(\"UAV(u0)\")][numthreads(1,1,1)] void main() {}",
            "main", "cs_6_6", &[],
        ).expect("compile changed compute shader");
        let changed_desc = compute_desc(&changed, &root);
        assert!(super::load_compute("one", &changed_desc).is_none());
        drop_desc(changed_desc);
        let Some(super::Loaded::Pipeline(imported)) = super::load_compute("one", &desc) else {
            panic!("import previous pipeline");
        };
        assert!(super::load_compute("missing", &desc).is_none());
        store("one".into(), &imported).expect("store imported pipeline");
        store("two".into(), &pso).expect("store replacement");
        assert_eq!(finish(&path).expect("replace library"), 2);
        let replacement = std::fs::read(&path).expect("replacement bytes");
        let library = NativeLibrary::open(&pipelines.dev, replacement).expect("replacement library");
        library.load_compute("one", &desc).expect("load imported pipeline");
        library.load_compute("two", &desc).expect("load replacement");

        std::fs::write(&path, b"not a pipeline library").expect("write corrupt previous library");
        assert!(begin(&pipelines.dev, Some(&path)).expect("ignore corrupt previous library"));
        assert!(super::load_compute("one", &desc).is_none());
        abort();
        drop_desc(desc);
    }

    #[test]
    fn graphics_pipeline_round_trips_through_serialized_library() {
        let _serial = BUILD_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let Some((pipelines, _, _)) = fixture() else { return };
        let source = r#"
#define RS ""
struct V { float4 p : SV_Position; };
[RootSignature(RS)] V vs(uint id : SV_VertexID) {
    V v; v.p = float4(id == 1 ? 1.0 : -1.0, id == 2 ? 1.0 : -1.0, 0.0, 1.0); return v;
}
[RootSignature(RS)] float4 ps() : SV_Target { return float4(1, 0, 1, 1); }
"#;
        let vs = recomp::dxc::compile(source, "vs", "vs_6_6", &[]).expect("compile VS");
        let ps = recomp::dxc::compile(source, "ps", "ps_6_6", &[]).expect("compile PS");
        let root = unsafe { pipelines.dev.CreateRootSignature(0, &vs) }.expect("graphics root signature");
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root)),
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
            BlendState: blend,
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let pso = unsafe { pipelines.dev.CreateGraphicsPipelineState::<ID3D12PipelineState>(&desc) }
            .expect("graphics pipeline");
        let library = NativeLibrary::empty(&pipelines.dev).expect("empty pipeline library");
        library.store("graphics-0001", &pso).expect("store graphics pipeline");
        let path = std::env::temp_dir().join(format!("xcl-graphics-library-{}.bin", std::process::id()));
        let _cleanup = Cleanup(path.clone());
        std::fs::write(&path, library.serialize().expect("serialize graphics library")).expect("write graphics library");
        assert!(begin(&pipelines.dev, Some(&path)).expect("begin graphics replacement"));
        let Some(super::Loaded::Pipeline(imported)) = super::load_graphics("graphics-0001", &desc) else {
            panic!("import graphics pipeline");
        };
        store("graphics-0001".into(), &imported).expect("store imported graphics pipeline");
        assert_eq!(finish(&path).expect("publish graphics replacement"), 1);
        let reopened = NativeLibrary::open(&pipelines.dev, std::fs::read(&path).unwrap()).expect("reopen graphics library");
        reopened.load_graphics("graphics-0001", &desc).expect("load graphics pipeline");
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
    }

    #[repr(C, align(8))]
    struct Sub<T> {
        ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE,
        value: T,
    }

    #[repr(C)]
    struct MeshStream {
        root: Sub<*mut std::ffi::c_void>,
        mesh: Sub<D3D12_SHADER_BYTECODE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }

    #[test]
    fn mesh_pipeline_round_trips_through_serialized_library() {
        let _serial = BUILD_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let Some((pipelines, _, _)) = fixture() else { return };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        if unsafe {
            pipelines.dev.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&mut options as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS7).cast(),
                std::mem::size_of_val(&options) as u32,
            )
        }
        .is_err()
            || options.MeshShaderTier.0 < D3D12_MESH_SHADER_TIER_1.0
        {
            recomp::runner::skip_test("adapter does not support mesh shaders");
            return;
        }
        let source = r#"
#define RS ""
struct V { float4 p : SV_Position; };
[RootSignature(RS)]
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(out vertices V vertices[3], out indices uint3 triangles[1]) {
    SetMeshOutputCounts(3, 1);
    vertices[0].p = float4(-1, -1, 0, 1);
    vertices[1].p = float4( 0,  1, 0, 1);
    vertices[2].p = float4( 1, -1, 0, 1);
    triangles[0] = uint3(0, 1, 2);
}
"#;
        let mesh = recomp::dxc::compile(source, "main", "ms_6_6", &[]).expect("compile MS");
        let root: ID3D12RootSignature = unsafe { pipelines.dev.CreateRootSignature(0, &mesh) }
            .expect("mesh root signature");
        let mut stream = MeshStream {
            root: Sub { ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, value: root.as_raw() },
            mesh: Sub {
                ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS,
                value: D3D12_SHADER_BYTECODE { pShaderBytecode: mesh.as_ptr().cast(), BytecodeLength: mesh.len() },
            },
            topology: Sub {
                ty: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                value: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            },
        };
        let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
            SizeInBytes: std::mem::size_of::<MeshStream>(),
            pPipelineStateSubobjectStream: (&mut stream as *mut MeshStream).cast(),
        };
        let device: ID3D12Device2 = pipelines.dev.cast().expect("ID3D12Device2");
        let pso = unsafe { device.CreatePipelineState::<ID3D12PipelineState>(&desc) }.expect("mesh pipeline");
        let library = NativeLibrary::empty(&pipelines.dev).expect("empty pipeline library");
        library.store("mesh-0001", &pso).expect("store mesh pipeline");
        let path = std::env::temp_dir().join(format!("xcl-mesh-library-{}.bin", std::process::id()));
        let _cleanup = Cleanup(path.clone());
        std::fs::write(&path, library.serialize().expect("serialize mesh library")).expect("write mesh library");
        assert!(begin(&pipelines.dev, Some(&path)).expect("begin mesh replacement"));
        let Some(super::Loaded::Pipeline(imported)) = super::load_stream("mesh-0001", &desc) else {
            panic!("import mesh pipeline");
        };
        store("mesh-0001".into(), &imported).expect("store imported mesh pipeline");
        assert_eq!(finish(&path).expect("publish mesh replacement"), 1);
        let reopened = NativeLibrary::open(&pipelines.dev, std::fs::read(&path).unwrap()).expect("reopen mesh library");
        reopened.load_stream("mesh-0001", &desc).expect("load mesh pipeline");
    }

    #[test]
    fn parse_runtime_cap_handles_defaults_zero_and_overflow() {
        assert_eq!(super::parse_runtime_cap(None), 2048 << 20);
        assert_eq!(super::parse_runtime_cap(Some("bad")), 2048 << 20);
        assert_eq!(super::parse_runtime_cap(Some("0")), 0);
        assert_eq!(super::parse_runtime_cap(Some(" 256 ")), 256 << 20);
        assert_eq!(super::parse_runtime_cap(Some("18446744073709551615")), u64::MAX);
    }

    #[test]
    fn read_runtime_file_enforces_zero_cap_exact_cap_over_cap_and_growth() {
        let dir = std::env::temp_dir().join(format!("xcl-rt-cap-read-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("runtime.plib");
        let payload = b"0123456789abcdef";
        std::fs::write(&path, payload).unwrap();

        // Zero cap skips reading entirely.
        assert!(super::read_runtime_file_capped(&path, 0).is_none());
        // Exact cap succeeds with the full payload.
        assert_eq!(super::read_runtime_file_capped(&path, payload.len() as u64).as_deref(), Some(payload.as_slice()));
        // One byte over cap is rejected via handle metadata.
        assert!(super::read_runtime_file_capped(&path, (payload.len() - 1) as u64).is_none());
        // Empty file returns None.
        std::fs::write(&path, b"").unwrap();
        assert!(super::read_runtime_file_capped(&path, 16).is_none());

        // If a file grows past the cap after metadata(), the read stops at cap + 1 bytes.
        let mut growing = std::io::Cursor::new(vec![b'x'; 64]);
        assert!(matches!(super::read_capped(&mut growing, 16, 16), super::ReadCapped::OverCap));
        assert_eq!(growing.position(), 17);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cleanup_stale_runtime_temps_removes_dead_pid_temps_only() {
        let dir = std::env::temp_dir().join(format!("xcl-rt-tmp-clean-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rt = dir.join("runtime.plib");
        let dead = dir.join("runtime.tmp111-0");
        let live = dir.join("runtime.tmp222-1");
        let mine = dir.join(format!("runtime.tmp{}-2", std::process::id()));
        let other = dir.join("other.tmp111-0");
        for p in [&rt, &dead, &live, &mine, &other] { std::fs::write(p, b"x").unwrap(); }
        super::cleanup_stale_runtime_temps(&rt, |pid| pid == 222);
        assert!(rt.exists(), "runtime.plib itself must remain");
        assert!(!dead.exists(), "dead-PID runtime.tmp* must be removed");
        assert!(live.exists(), "live other-PID runtime.tmp* must remain");
        assert!(!mine.exists(), "stale own-PID runtime.tmp* from startup must be removed");
        assert!(other.exists(), "unrelated temp files must remain");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn one_build_serializes_same_name_and_times_out_cleanly() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::time::Duration;

        let flights = Arc::new(super::OneBuildFlights::new());
        let first = flights.enter("same", Duration::from_secs(5));
        assert_eq!(first.flight.as_ref().map(|(n, _)| n.as_str()), Some("same"));

        // Different name proceeds immediately without waiting.
        let other = flights.enter("other", Duration::from_millis(50));
        assert_eq!(other.flight.as_ref().map(|(n, _)| n.as_str()), Some("other"));
        drop(other);

        // Short timeout returns an unowned guard and does not disturb the active owner.
        let timed_out = flights.enter("same", Duration::from_millis(20));
        assert!(timed_out.flight.is_none());
        drop(timed_out);

        // Waiter blocks until first guard drops, then acquires ownership.
        let acquired = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let f2 = flights.clone();
        let a2 = acquired.clone();
        let waiter = std::thread::spawn(move || {
            tx.send(()).unwrap();
            let guard = f2.enter("same", Duration::from_secs(5));
            a2.store(guard.flight.as_ref().map(|(n, _)| n.as_str()) == Some("same"), Ordering::Release);
        });
        rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(25));
        assert!(!acquired.load(Ordering::Acquire), "waiter must wait while first builder holds the name");
        flights.mark_stored("same");
        drop(first);
        waiter.join().unwrap();
        assert!(acquired.load(Ordering::Acquire), "waiter must acquire once first builder finishes");
    }

    fn test_runtime_with_cap(device: &ID3D12Device, path: std::path::PathBuf, cap: u64) -> super::Runtime {
        let library = NativeLibrary::empty(device).expect("empty runtime library");
        let initial_size = library.serialized_size();
        let full = initial_size >= super::admit_cap(cap);
        super::Runtime {
            library,
            path,
            cap,
            known: Default::default(),
            load_missed: Default::default(),
            flush_lock: Default::default(),
            store_lock: Default::default(),
            added: Default::default(),
            size: 0.into(),
            estimated_size: initial_size.into(),
            full: full.into(),
            stamp: super::runtime_stamp(),
        }
    }

    #[test]
    fn activation_driver_mismatch_warns_and_continues_unless_cache_only() {
        assert_eq!(super::check_activation_driver(1, Some(1), true, true), Ok(true));
        assert_eq!(super::check_activation_driver(1, Some(2), false, false), Ok(false));
        assert_eq!(super::check_activation_driver(1, Some(2), true, false), Ok(false));
        assert_eq!(super::check_activation_driver(1, None, true, false), Ok(false));
        assert_eq!(super::check_activation_driver(1, Some(2), false, true), Ok(false));
        assert!(super::check_activation_driver(1, Some(2), true, true).is_err());
        assert!(super::check_activation_driver(1, None, true, true).is_err());

        // On prepared-cache driver mismatch (not cache-only), prepared libraries are skipped but
        // runtime.plib is still opened so runtime builds are kept and reused.
        let Some((pipelines, _dxil, _root)) = fixture() else { return };
        let dir = std::env::temp_dir().join(format!("xcl-rt-mismatch-{}", std::process::id()));
        let ready = super::super::warm_library::Ready {
            graphics: Some(vec![0u8; 16].into()),
            compute: Some(vec![0u8; 16].into()),
            runtime: None,
            runtime_path: dir.join("runtime.plib"),
            driver: 1,
        };
        let active = super::open_active_for_device(&pipelines.dev, ready, Some(2), false)
            .expect("mismatch without cache_only must succeed")
            .expect("active library must still be created");
        assert!(active.graphics.is_none() && active.compute.is_none(), "mismatched prepared libraries must be skipped");
        assert!(active.runtime.is_some(), "runtime.plib must still be opened on prepared driver mismatch");
    }

    #[test]
    fn store_runtime_retries_after_transient_error_and_does_not_mark_failed_load_handed() {
        use std::sync::atomic::Ordering;
        use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};

        let Some((pipelines, dxil, root)) = fixture() else { return };
        let desc = compute_desc(&dxil, &root);
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
            .expect("compute pipeline");

        let dir = std::env::temp_dir().join(format!("xcl-rt-err-test-{}", std::process::id()));
        let active = super::Active {
            graphics: None,
            compute: None,
            runtime: Some(test_runtime(&pipelines.dev, dir.join("runtime.plib"))),
            names: std::array::from_fn(|_| std::sync::Mutex::new(())),
            handed: Default::default(),
        };
        let rt = active.runtime.as_ref().unwrap();

        // 1. Transient error (E_OUTOFMEMORY) must NOT insert into known or handed, so a retry stores cleanly.
        let transient = super::record_store_result(rt, "retry-me", Err(windows::core::Error::from(E_OUTOFMEMORY)));
        active.apply_store_outcome(rt, "retry-me", transient);
        assert!(!rt.known.lock().unwrap().contains("retry-me"));
        assert!(!active.handed.lock().unwrap().contains("retry-me"));
        assert_eq!(rt.added.load(Ordering::Acquire), 0);
        active.store_runtime("retry-me", &pso);
        assert!(rt.known.lock().unwrap().contains("retry-me"));
        assert!(active.handed.lock().unwrap().contains("retry-me"));
        assert_eq!(rt.added.load(Ordering::Acquire), 1);

        // 2. E_INVALIDARG after a failed with_name load must NOT mark the name handed out.
        assert!(active.with_name("bad-entry", super::super::pipeline_stats::Kind::Compute,
            |l| l.load_compute("bad-entry", &desc), |a| a.compute.as_ref()).is_none());
        assert!(rt.load_missed.lock().unwrap().contains("bad-entry"));
        let invalid = super::record_store_result(rt, "bad-entry", Err(windows::core::Error::from(E_INVALIDARG)));
        active.apply_store_outcome(rt, "bad-entry", invalid);
        assert!(rt.known.lock().unwrap().contains("bad-entry"));
        assert!(!active.handed.lock().unwrap().contains("bad-entry"),
            "failed-load E_INVALIDARG must not be marked handed out");

        drop_desc(desc);
    }

    fn test_runtime(device: &ID3D12Device, path: std::path::PathBuf) -> super::Runtime {
        test_runtime_with_cap(device, path, 2048 << 20)
    }

    #[test]
    fn store_and_flush_enforce_cap_and_preserve_reloadable_library() {
        use std::sync::atomic::Ordering;

        let Some((pipelines, dxil, root)) = fixture() else { return };
        let desc = compute_desc(&dxil, &root);
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
            .expect("compute pipeline");

        let dir = std::env::temp_dir().join(format!("xcl-rt-store-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("runtime.plib");

        let probe = NativeLibrary::empty(&pipelines.dev).unwrap();
        probe.store("p-000", &pso).unwrap();
        let one_size = probe.serialized_size();
        let est = super::estimated_store_bytes("p-000", &pso).expect("estimated store bytes");
        // Cap allows storing at least p-000 and p-001, then stops as soon as current + est > cap.
        let cap = one_size + est;
        let active = super::Active {
            graphics: None,
            compute: None,
            runtime: Some(test_runtime_with_cap(&pipelines.dev, path.clone(), cap)),
            names: std::array::from_fn(|_| std::sync::Mutex::new(())),
            handed: Default::default(),
        };

        for i in 0..20 {
            active.store_runtime(&format!("p-{i:03}"), &pso);
        }
        let rt = active.runtime.as_ref().unwrap();
        let added = rt.added.load(Ordering::Acquire);
        assert!(added >= 1 && added < 20, "expected store_runtime to stop at cap (added={added})");
        assert!(rt.full.load(Ordering::Acquire), "runtime full flag must latch at cap");
        assert!(rt.library.serialized_size() <= cap, "in-memory library must stay <= cap");

        assert!(super::flush_runtime_on(rt, super::write_atomic), "capped runtime library must flush cleanly");
        let on_disk_len = std::fs::metadata(&path).unwrap().len();
        assert!(on_disk_len <= cap, "flushed runtime.plib ({on_disk_len}) must not exceed cap ({cap})");

        // Additional stores after full are no-ops and do not re-trigger flush.
        active.store_runtime("p-after", &pso);
        assert_eq!(rt.added.load(Ordering::Acquire), 0);
        assert!(!super::flush_runtime_on(rt, super::write_atomic));

        // Next startup with the same cap reloads cleanly and serves stored pipelines.
        let reloaded_bytes = super::read_runtime_file_capped(&path, cap)
            .expect("saved runtime.plib <= cap must reload on next launch");
        let reopened = NativeLibrary::open_shared(&pipelines.dev, reloaded_bytes).unwrap();
        reopened.load_compute("p-000", &desc).expect("reloaded library contains p-000");

        // Lowering the cap below the existing on-disk file still rejects it on load.
        assert!(super::read_runtime_file_capped(&path, on_disk_len - 1).is_none(),
            "lowering cap below existing file size must reject on load");

        // Flush-time hard guard: never overwrite an existing <= cap file with an over-cap library.
        let before_bytes = std::fs::read(&path).unwrap();
        let over_rt = test_runtime_with_cap(&pipelines.dev, path.clone(), on_disk_len);
        for i in 0..20 {
            over_rt.library.store(&format!("over-{i:03}"), &pso).unwrap();
        }
        over_rt.added.store(20, Ordering::Release);
        assert!(over_rt.library.serialized_size() > over_rt.cap);
        assert!(!super::flush_runtime_on(&over_rt, super::write_atomic),
            "flush must refuse to write an over-cap library");
        assert!(over_rt.full.load(Ordering::Acquire));
        assert_eq!(std::fs::read(&path).unwrap(), before_bytes,
            "previous valid <= cap runtime.plib on disk must remain untouched");

        let _ = std::fs::remove_dir_all(&dir);
        drop_desc(desc);
    }

    #[test]
    fn with_name_and_store_runtime_hand_out_pipeline_once_then_cached_blob() {
        let Some((pipelines, dxil, root)) = fixture() else { return };
        let desc = compute_desc(&dxil, &root);
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
            .expect("compute pipeline");

        // Prepared library containing "prep-1"
        let prep_builder = NativeLibrary::empty(&pipelines.dev).unwrap();
        prep_builder.store("prep-1", &pso).unwrap();
        let prep = NativeLibrary::open(&pipelines.dev, prep_builder.serialize().unwrap()).unwrap();

        let dir = std::env::temp_dir().join(format!("xcl-active-test-{}", std::process::id()));
        let active = super::Active {
            graphics: None,
            compute: Some(prep),
            runtime: Some(test_runtime(&pipelines.dev, dir.join("runtime.plib"))),
            names: std::array::from_fn(|_| std::sync::Mutex::new(())),
            handed: Default::default(),
        };

        // 1. Prepared hit: first call hands out COM pipeline, adopt it (swapping its vtable to
        // XCL's ext class as title-facing create paths do), then verify the second call still reads
        // its cached blob safely via the adoption-aware helper.
        let p1 = match active.with_name("prep-1", super::super::pipeline_stats::Kind::Compute,
            |l| l.load_compute("prep-1", &desc), |a| a.compute.as_ref()) {
            Some(super::Loaded::Pipeline(p)) => p,
            _ => panic!("expected first prepared load to hand out Pipeline"),
        };
        unsafe { crate::hle::d3d12x::real::adopt(p1.as_raw(), crate::hle::d3d12x::real::Kind::PipelineState); }
        let blob1 = match active.with_name("prep-1", super::super::pipeline_stats::Kind::Compute,
            |l| l.load_compute("prep-1", &desc), |a| a.compute.as_ref()) {
            Some(super::Loaded::Blob(b)) => b,
            _ => panic!("expected second prepared load to hand out Blob"),
        };
        assert!(!blob1.is_empty());
        let mut from_blob = compute_desc(&dxil, &root);
        from_blob.CachedPSO = D3D12_CACHED_PIPELINE_STATE {
            pCachedBlob: blob1.as_ptr().cast(),
            CachedBlobSizeInBytes: blob1.len(),
        };
        let p2 = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&from_blob) }
            .expect("create distinct PSO from cached blob");
        assert_ne!(p1.as_raw(), p2.as_raw(), "blob-built PSO must be a distinct COM object");
        drop_desc(from_blob);

        // 2. Runtime store + woken one_build waiter: even a tiny (<16 KiB) shader yields Blob, not None.
        assert!(dxil.len() < 16384, "fixture shader is smaller than COMPUTE_BLOB_MIN_DXIL");
        active.store_runtime("rt-small", &pso);
        assert_eq!(active.runtime.as_ref().unwrap().added.load(std::sync::atomic::Ordering::Acquire), 1);
        active.store_runtime("rt-small", &pso);
        assert_eq!(active.runtime.as_ref().unwrap().added.load(std::sync::atomic::Ordering::Acquire), 1,
            "duplicate store_runtime must not double-count");
        let blob2 = match active.with_name("rt-small", super::super::pipeline_stats::Kind::Compute,
            |l| l.load_compute("rt-small", &desc), |a| a.compute.as_ref()) {
            Some(super::Loaded::Blob(b)) => b,
            _ => panic!("expected woken waiter after store_runtime to get cached Blob instead of recompiling"),
        };
        assert!(!blob2.is_empty());
        let mut from_rt_blob = compute_desc(&dxil, &root);
        from_rt_blob.CachedPSO = D3D12_CACHED_PIPELINE_STATE {
            pCachedBlob: blob2.as_ptr().cast(),
            CachedBlobSizeInBytes: blob2.len(),
        };
        let p3 = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&from_rt_blob) }
            .expect("create distinct PSO from runtime-stored cached blob");
        assert_ne!(pso.as_raw(), p3.as_raw());
        drop_desc(from_rt_blob);
        drop_desc(desc);
    }

    #[test]
    fn flush_runtime_orders_concurrent_flushes_does_not_block_loads_and_stops_on_errors() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Duration;

        let Some((pipelines, dxil, root)) = fixture() else { return };
        let desc = compute_desc(&dxil, &root);
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
            .expect("compute pipeline");

        let dir = std::env::temp_dir().join(format!("xcl-flush-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("runtime.plib");
        let active = Arc::new(super::Active {
            graphics: None,
            compute: None,
            runtime: Some(test_runtime(&pipelines.dev, path.clone())),
            names: std::array::from_fn(|_| std::sync::Mutex::new(())),
            handed: Default::default(),
        });

        // Basic store + flush writes a valid reopenable library.
        active.store_runtime("a", &pso);
        assert!(super::flush_runtime_on(active.runtime.as_ref().unwrap(), super::write_atomic));
        assert!(!super::flush_runtime_on(active.runtime.as_ref().unwrap(), super::write_atomic),
            "second flush with no new pipelines is a no-op");
        let reopened = NativeLibrary::open(&pipelines.dev, std::fs::read(&path).unwrap()).unwrap();
        reopened.load_compute("a", &desc).expect("flushed library contains 'a'");

        // Concurrent flush ordering (shutdown waits for in-flight write) AND loads do not block during write.
        active.store_runtime("b", &pso);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let first_done = Arc::new(AtomicBool::new(false));
        let order = Arc::new(std::sync::Mutex::new(Vec::<&'static str>::new()));

        let a1 = active.clone();
        let fd1 = first_done.clone();
        let o1 = order.clone();
        let t1 = std::thread::spawn(move || {
            let ok = super::flush_runtime_on(a1.runtime.as_ref().unwrap(), |p, bytes| {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                let res = super::write_atomic(p, bytes);
                o1.lock().unwrap().push("first");
                fd1.store(true, Ordering::Release);
                res
            });
            assert!(ok);
        });
        entered_rx.recv().unwrap();

        // While flush #1 is blocked in disk I/O, a pipeline load from the runtime library must not block.
        let loaded_during_flush = active.with_name("a", super::super::pipeline_stats::Kind::Compute,
            |l| l.load_compute("a", &desc), |a| a.compute.as_ref());
        assert!(matches!(loaded_during_flush, Some(super::Loaded::Blob(_))),
            "runtime library load must not block while flush_runtime writes to disk");

        // Flush #2 (simulating shutdown while #1 is in flight) must wait until #1 finishes, and publish after #1.
        active.store_runtime("c", &pso);
        let a2 = active.clone();
        let fd2 = first_done.clone();
        let o2 = order.clone();
        let t2 = std::thread::spawn(move || {
            let ok = super::flush_runtime_on(a2.runtime.as_ref().unwrap(), |p, bytes| {
                assert!(fd2.load(Ordering::Acquire), "second flush must not run before first finishes");
                let res = super::write_atomic(p, bytes);
                o2.lock().unwrap().push("second");
                res
            });
            assert!(ok);
        });
        std::thread::sleep(Duration::from_millis(25));
        assert!(!first_done.load(Ordering::Acquire));
        release_tx.send(()).unwrap();
        t1.join().unwrap();
        t2.join().unwrap();
        assert_eq!(*order.lock().unwrap(), vec!["first", "second"]);
        let reopened2 = NativeLibrary::open(&pipelines.dev, std::fs::read(&path).unwrap()).unwrap();
        reopened2.load_compute("b", &desc).expect("contains 'b'");
        reopened2.load_compute("c", &desc).expect("contains 'c'");

        // Persistent write errors stop retrying after MAX_FLUSH_FAILURES instead of re-serializing forever.
        active.store_runtime("d", &pso);
        let attempts = AtomicUsize::new(0);
        for _ in 0..(super::MAX_FLUSH_FAILURES + 2) {
            let ok = super::flush_runtime_on(active.runtime.as_ref().unwrap(), |_, _| {
                attempts.fetch_add(1, Ordering::Relaxed);
                Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "read-only"))
            });
            assert!(!ok);
        }
        assert_eq!(attempts.load(Ordering::Relaxed), super::MAX_FLUSH_FAILURES as usize,
            "flush must stop retrying after persistent write failures");

        // Write-protected media error disables immediately on the first failure.
        let rt_wp = test_runtime(&pipelines.dev, dir.join("wp.plib"));
        rt_wp.library.store("e", &pso).unwrap();
        rt_wp.added.fetch_add(1, Ordering::AcqRel);
        let wp_attempts = AtomicUsize::new(0);
        for _ in 0..3 {
            super::flush_runtime_on(&rt_wp, |_, _| {
                wp_attempts.fetch_add(1, Ordering::Relaxed);
                Err(std::io::Error::from_raw_os_error(19))
            });
        }
        assert_eq!(wp_attempts.load(Ordering::Relaxed), 1, "ERROR_WRITE_PROTECT disables writes immediately");

        let _ = std::fs::remove_dir_all(&dir);
        drop_desc(desc);
    }

    #[test]
    fn store_pipeline_does_not_hold_public_refcount_and_adopted_release_reloads_blob() {
        use windows::core::Interface;
        let Some((pipelines, dxil, root)) = fixture() else { return };
        let desc = compute_desc(&dxil, &root);
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
            .expect("compute pipeline");
        let raw = pso.as_raw();
        let refcount = |p: *mut std::ffi::c_void| -> u32 {
            unsafe {
                let vt = *(p as *const *const usize);
                let add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 = std::mem::transmute(*vt.add(1));
                let release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 = std::mem::transmute(*vt.add(2));
                let a = add_ref(p);
                let r = release(p);
                assert_eq!(a, r + 1);
                r
            }
        };
        assert_eq!(refcount(raw), 1);
        let lib = NativeLibrary::empty(&pipelines.dev).expect("empty library");
        lib.store("ref-test", &pso).expect("store");
        assert_eq!(refcount(raw), 1, "StorePipeline must not add a public COM reference");
        let raw_take = pso.into_raw();
        let release_ret = unsafe {
            let vt = *(raw_take as *const *const usize);
            let release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 = std::mem::transmute(*vt.add(2));
            release(raw_take)
        };
        assert_eq!(release_ret, 0, "final Release while stored in library must return 0 for pso_release cleanup");

        // Same for a pipeline loaded from a serialized/reopened library.
        let bytes = lib.serialize().expect("serialize");
        drop(lib);
        let reopened = NativeLibrary::open(&pipelines.dev, bytes).expect("reopen");
        let from_disk = reopened.load_compute("ref-test", &desc).expect("load from reopened");
        assert_eq!(refcount(from_disk.as_raw()), 1);
        let disk_take = from_disk.into_raw();
        let disk_release_ret = unsafe {
            let vt = *(disk_take as *const *const usize);
            let release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 = std::mem::transmute(*vt.add(2));
            release(disk_take)
        };
        assert_eq!(disk_release_ret, 0);
        drop(reopened);

        // Adopt -> store_runtime -> final Release returns 0 -> later with_name still reads cached blob.
        let dir = std::env::temp_dir().join(format!("xcl-rt-ref-adopted-{}", std::process::id()));
        let active = super::Active {
            graphics: None,
            compute: None,
            runtime: Some(test_runtime(&pipelines.dev, dir.join("runtime.plib"))),
            names: std::array::from_fn(|_| std::sync::Mutex::new(())),
            handed: Default::default(),
        };
        let p2 = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
            .expect("second compute pipeline");
        unsafe { crate::hle::d3d12x::real::adopt(p2.as_raw(), crate::hle::d3d12x::real::Kind::PipelineState); }
        active.store_runtime("adopted-ref", &p2);
        let p2_raw = p2.into_raw();
        let adopted_release_ret = unsafe {
            let vt = *(p2_raw as *const *const usize);
            let release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 = std::mem::transmute(*vt.add(2));
            release(p2_raw)
        };
        assert_eq!(adopted_release_ret, 0, "adopted PSO Release must reach 0 after store_runtime");
        match active.with_name("adopted-ref", super::super::pipeline_stats::Kind::Compute,
            |l| l.load_compute("adopted-ref", &desc), |a| a.compute.as_ref()) {
            Some(super::Loaded::Blob(blob)) => assert!(!blob.is_empty()),
            other => panic!("expected cached blob after release, got {:?}", other.is_some()),
        }
        drop_desc(desc);
    }

    #[test]
    fn one_build_releases_when_holder_parks_and_does_not_clobber_new_holder() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        use std::time::{Duration, Instant};

        let flights = Arc::new(super::OneBuildFlights::new());
        let first = flights.enter("parked-pso", Duration::from_secs(5));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (hold_tx, hold_rx) = std::sync::mpsc::channel();
        let acquired = Arc::new(AtomicBool::new(false));
        let (f2, a2) = (flights.clone(), acquired.clone());
        let title_thread = std::thread::spawn(move || {
            let _ = entered_tx.send(());
            let _guard = f2.enter("parked-pso", Duration::from_secs(5));
            a2.store(true, Ordering::Release);
            let _ = hold_rx.recv();
        });
        entered_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        assert!(!acquired.load(Ordering::Acquire));

        let started = Instant::now();
        flights.release_current_thread();
        while !acquired.load(Ordering::Acquire) {
            assert!(started.elapsed() < Duration::from_secs(1), "waiter must unblock promptly on park");
            std::thread::sleep(Duration::from_millis(5));
        }
        // Dropping the parked worker's guard later must NOT remove the title thread's active flight.
        drop(first);
        let third_blocked = Arc::new(AtomicBool::new(false));
        let (f3, b3) = (flights.clone(), third_blocked.clone());
        let third = std::thread::spawn(move || {
            let _g = f3.enter("parked-pso", Duration::from_secs(5));
            b3.store(true, Ordering::Release);
        });
        std::thread::sleep(Duration::from_millis(25));
        assert!(!third_blocked.load(Ordering::Acquire), "parked guard drop must not clobber title thread's flight");
        hold_tx.send(()).unwrap();
        title_thread.join().unwrap();
        third.join().unwrap();
        assert!(third_blocked.load(Ordering::Acquire));
    }

    #[test]
    fn flush_runtime_timeout_returns_within_budget_when_blocked() {
        use std::time::{Duration, Instant};
        assert_eq!(super::run_with_timeout("xcl-test-fast", Duration::from_secs(1), || {}), None);
        let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let started = Instant::now();
        let live_tid = super::run_with_timeout("xcl-test-slow", Duration::from_millis(60), move || {
            let _ = rx.recv_timeout(Duration::from_secs(5));
        });
        let live_tid = live_tid.expect("blocked flush must time out and return its live thread id");
        assert!(live_tid != 0 && live_tid != me, "returned thread id must identify the live helper thread");
        assert!(started.elapsed() < Duration::from_millis(500), "timeout must return promptly");
        let _ = tx.send(());
    }

    #[test]
    fn cap_reservation_prevents_concurrent_overflow_and_oversized_entry_does_not_latch_full() {
        use std::sync::{Arc, atomic::Ordering};

        let Some((pipelines, dxil, root)) = fixture() else { return };
        let dir = std::env::temp_dir().join(format!("xcl-rt-reserve-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // Cap = 40 MiB -> admit_cap = 38 MiB (cap - 2 MiB headroom), fast_limit = 22 MiB (admit_cap - 16 MiB).
        let cap = 40u64 << 20;
        let rt = test_runtime_with_cap(&pipelines.dev, dir.join("runtime.plib"), cap);
        rt.estimated_size.store(18 << 20, Ordering::Release);
        // First 3 MiB fits in fast_limit (21 <= 22), second 3 MiB must fall through to write lock (24 > 22).
        assert!(rt.try_reserve_fast(3 << 20));
        assert!(!rt.try_reserve_fast(3 << 20), "concurrent burst crossing admit_cap - NEAR_CAP_MARGIN must serialize");
        // Oversized single entry (> NEAR_CAP_MARGIN and > cap) is skipped without latching `full`.
        assert!(!rt.can_store_locked(cap + 1));
        assert!(!rt.full.load(Ordering::Acquire), "oversized single entry must not latch runtime.full");
        // Normal entry that fits is still allowed.
        assert!(rt.can_store_locked(1 << 20));
        assert!(!rt.full.load(Ordering::Acquire));

        // Concurrent stores racing near a tight cap must never overshoot `cap` or disable flushing.
        let desc = compute_desc(&dxil, &root);
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }
            .expect("compute pipeline");
        let probe = NativeLibrary::empty(&pipelines.dev).unwrap();
        probe.store("p0", &pso).unwrap();
        let tight_cap = probe.serialized_size() + super::estimated_store_bytes("p1", &pso).unwrap() * 2;
        drop(probe);
        let path = dir.join("concurrent-cap.plib");
        let active = Arc::new(super::Active {
            graphics: None,
            compute: None,
            runtime: Some(test_runtime_with_cap(&pipelines.dev, path.clone(), tight_cap)),
            names: std::array::from_fn(|_| std::sync::Mutex::new(())),
            handed: Default::default(),
        });
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let mut threads = Vec::new();
        for t in 0..4 {
            let (a, b, p) = (active.clone(), barrier.clone(), pso.clone());
            threads.push(std::thread::spawn(move || {
                b.wait();
                for i in 0..8 {
                    a.store_runtime(&format!("c-{t}-{i}"), &p);
                }
            }));
        }
        for th in threads { th.join().unwrap(); }
        let rt2 = active.runtime.as_ref().unwrap();
        assert!(rt2.library.serialized_size() <= tight_cap, "concurrent stores must stay <= cap");
        assert!(super::flush_runtime_on(rt2, super::write_atomic), "flush must succeed without tripping disabled");
        assert!(!rt2.flush_lock.lock().unwrap().disabled);
        let _ = std::fs::remove_dir_all(&dir);
        drop_desc(desc);
    }

    #[test]
    fn cache_only_fails_without_library_support_and_one_build_skips_when_full() {
        assert_eq!(super::check_library_support(true, true, true), Ok(true));
        assert_eq!(super::check_library_support(false, true, false), Ok(false));
        assert_eq!(super::check_library_support(false, false, true), Ok(false));
        assert!(super::check_library_support(false, true, true).is_err());

        assert!(super::should_use_one_build("pso", true, false));
        assert!(!super::should_use_one_build("pso", true, true));
        assert!(!super::should_use_one_build("pso", false, false));
        assert!(!super::should_use_one_build("", true, false));
    }

    #[test]
    fn full_runtime_library_resets_only_when_build_stamp_changed() {
        let cap = 2048u64 << 20;
        let admit = super::admit_cap(cap);
        assert_eq!(admit, cap - super::CAP_ADMIT_HEADROOM);
        // Under-cap library is kept even after translator/settings changes.
        assert!(!super::should_reset_full_runtime(admit - 1, cap, Some("old"), "new"));
        assert!(!super::should_reset_full_runtime(admit - 1, cap, None, "new"));
        // Legacy single-stamp format still works: kept on same build, reset on new build.
        assert!(!super::should_reset_full_runtime(admit, cap, Some("same"), "same"));
        assert!(super::should_reset_full_runtime(admit, cap, Some("old"), "new"));
        assert!(super::should_reset_full_runtime(admit, cap, None, "new"));

        // Per-build byte accounting:
        // Case 1: v1 filled 1.95 GiB, v2 added 50 MiB to fill -> v2 owns <50%, so v2 resets fresh.
        let mut mostly_old = std::collections::BTreeMap::new();
        super::record_flush_stamp_bytes(&mut mostly_old, "v1", 0, 1996 << 20);
        super::record_flush_stamp_bytes(&mut mostly_old, "v2", 1996 << 20, admit);
        let mostly_old_stamp = super::format_stamp_bytes(&mostly_old);
        assert!(super::should_reset_full_runtime(admit, cap, Some(&mostly_old_stamp), "v2"));

        // Case 2: v1 created 10 MiB, v2 added the rest up to admit -> v2 owns >99%, so v2 keeps it.
        let mut mostly_new = std::collections::BTreeMap::new();
        super::record_flush_stamp_bytes(&mut mostly_new, "v1", 0, 10 << 20);
        super::record_flush_stamp_bytes(&mut mostly_new, "v2", 10 << 20, admit);
        let mostly_new_stamp = super::format_stamp_bytes(&mostly_new);
        assert!(!super::should_reset_full_runtime(admit, cap, Some(&mostly_new_stamp), "v2"));
        // Upgrading again to v3 resets because v3 owns 0 bytes.
        assert!(super::should_reset_full_runtime(admit, cap, Some(&mostly_new_stamp), "v3"));
    }

    #[test]
    fn try_alloc_zeroed_returns_oom_instead_of_aborting() {
        assert_eq!(super::try_alloc_zeroed(64).expect("small alloc"), vec![0u8; 64]);
        let err = super::try_alloc_zeroed(usize::MAX / 2).expect_err("huge alloc must fail cleanly");
        assert_eq!(err.code(), windows::Win32::Foundation::E_OUTOFMEMORY);
    }

    #[test]
    fn one_build_wakes_waiters_in_parallel_when_holder_does_not_store() {
        use std::sync::{Arc, Barrier};
        use std::time::{Duration, Instant};

        // 1. Holder drops without storing (e.g. dropped_rect_gs or hr < 0): both waiters wake in
        //    parallel with `flight == None` instead of serializing behind each other.
        let flights = Arc::new(super::OneBuildFlights::new());
        let first = flights.enter("unstored-pso", Duration::from_secs(5));
        let ready = Arc::new(Barrier::new(3));
        let mut waiters = Vec::new();
        for _ in 0..2 {
            let (f, b) = (flights.clone(), ready.clone());
            waiters.push(std::thread::spawn(move || {
                b.wait();
                let g = f.enter("unstored-pso", Duration::from_secs(5));
                assert!(g.flight.is_none(), "waiters must build in parallel after unstored holder");
                // Holding `g` here would serialize the other waiter if it had claimed ownership.
                std::thread::sleep(Duration::from_millis(80));
            }));
        }
        ready.wait();
        std::thread::sleep(Duration::from_millis(20));
        let started = Instant::now();
        drop(first);
        for w in waiters { w.join().unwrap(); }
        assert!(started.elapsed() < Duration::from_millis(140), "waiters must run concurrently, not serially");

        // 2. A later successful store clears the unstorable mark so callers deduplicate again.
        flights.mark_stored("unstored-pso");
        let recovered = flights.enter("unstored-pso", Duration::from_secs(5));
        assert!(recovered.flight.is_some());
        flights.mark_stored("unstored-pso");
        drop(recovered);

        // 3. `mark_not_stored` (e.g. store_runtime failure) wakes sleeping waiters immediately.
        let second = flights.enter("transient-pso", Duration::from_secs(5));
        let f2 = flights.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let w2 = std::thread::spawn(move || {
            tx.send(()).unwrap();
            f2.enter("transient-pso", Duration::from_secs(5)).flight.is_none()
        });
        rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(20));
        flights.mark_not_stored("transient-pso");
        assert!(w2.join().unwrap(), "waiter must wake immediately without owning on mark_not_stored");
        drop(second);

        // 4. `release_deferred` wakes waiters WITHOUT marking unstorable (used by two-pass mesh).
        let mesh = flights.enter("two-pass-mesh", Duration::from_secs(5));
        mesh.release_deferred();
        let next = flights.enter("two-pass-mesh", Duration::from_secs(5));
        assert!(next.flight.is_some(), "release_deferred must not mark name unstorable");
        flights.mark_stored("two-pass-mesh");
        drop(next);
    }

    #[test]
    fn one_build_normal_priority_does_not_wait_on_low_priority_holder() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        use std::time::{Duration, Instant};

        let flights = Arc::new(super::OneBuildFlights::new());
        let low = flights.enter_with_priority("preload-pso", Duration::from_secs(5), true);
        let started = Instant::now();
        let title = flights.enter_with_priority("preload-pso", Duration::from_secs(5), false);
        assert!(started.elapsed() < Duration::from_millis(200), "normal-priority thread must not wait on low-priority holder");
        assert_eq!(title.flight.as_ref().map(|(n, _)| n.as_str()), Some("preload-pso"));

        // Dropping the superseded low-priority guard must NOT disturb the normal-priority flight.
        drop(low);
        let blocked = Arc::new(AtomicBool::new(false));
        let (f2, b2) = (flights.clone(), blocked.clone());
        let other = std::thread::spawn(move || {
            let _g = f2.enter_with_priority("preload-pso", Duration::from_secs(5), false);
            b2.store(true, Ordering::Release);
        });
        std::thread::sleep(Duration::from_millis(25));
        assert!(!blocked.load(Ordering::Acquire), "second normal-priority thread must still wait on active title holder");
        drop(title);
        other.join().unwrap();
        assert!(blocked.load(Ordering::Acquire));
    }
}
