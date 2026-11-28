//! Opt-in Bink 2 movie skipping (`XCL_SKIP_BINK`).
//!
//! Titles that ship `Bink2Scarlett.dll` (or another `bink2*.dll`) play splash/intro movies at
//! real-time frame cadence through `BinkOpen*` / `BinkWait` / `BinkNextFrame` / `BinkDoFrame*`.
//! When `XCL_SKIP_BINK=1` is set, XCL still loads the title's own Bink DLL so memory hooks,
//! buffer sizing (`BinkGetFrameBuffersInfo`), buffer registration (`BinkRegisterFrameBuffers`),
//! and `BinkClose` behave identically, while wrapping the playback-advancement exports to
//! fast-advance non-looping movies straight to their final frame without decoding frames.
//!
//! Modes:
//! - unset / `0` / `off` / `false`: disabled (zero overhead; imports are not wrapped)
//! - `1` / `on` / `true` / `intro`: skip non-looping movies (intro/logo/cutscenes); looping
//!   movies (`BINKWILLLOOP`, bit 7 of `OpenFlags`) still forward to the real Bink DLL
//! - `all`: skip all Bink movies, including looping ones

#![allow(non_snake_case)]

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, Once, OnceLock};

/// Public header of RAD Bink 2's `BINK` struct (`bink.h` / verified against `Bink2Scarlett.dll`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BinkHeader {
    pub width: u32,          // +0x00
    pub height: u32,         // +0x04
    pub frames: u32,         // +0x08
    pub frame_num: u32,      // +0x0C
    pub last_frame_num: u32, // +0x10
    pub frame_rate: u32,     // +0x14
    pub frame_rate_div: u32, // +0x18
    pub read_error: u32,     // +0x1C
    pub open_flags: u32,     // +0x20
}

/// `BINKWILLLOOP` flag in `BinkHeader::open_flags` (set by `BinkSetWillLoop`).
pub const BINK_WILL_LOOP: u32 = 0x0000_0080;

/// Single plane descriptor in RAD Bink 2's `BINKFRAMEPLANESET` (verified against `Bink2Scarlett.dll`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BinkPlane {
    pub buffer: *mut u8,    // +0x00
    pub allocate: i32,      // +0x08
    pub buffer_pitch: u32,  // +0x0C
}

impl Default for BinkPlane {
    fn default() -> Self {
        Self { buffer: std::ptr::null_mut(), allocate: 0, buffer_pitch: 0 }
    }
}

/// 5-plane set (Y, cR, cB, A, H) for one frame buffer in `BINKFRAMEBUFFERS` (`0x50` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BinkFramePlaneSet {
    pub y_plane: BinkPlane,  // +0x00
    pub cr_plane: BinkPlane, // +0x10
    pub cb_plane: BinkPlane, // +0x20
    pub a_plane: BinkPlane,  // +0x30
    pub h_plane: BinkPlane,  // +0x40
}

/// RAD Bink 2 `BINKFRAMEBUFFERS` struct passed to `BinkRegisterFrameBuffers` (verified against `Bink2Scarlett.dll`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct BinkFrameBuffers {
    pub total_frames: i32,             // +0x00
    pub ya_buffer_width: u32,          // +0x04
    pub ya_buffer_height: u32,         // +0x08
    pub crcb_buffer_width: u32,        // +0x0C
    pub crcb_buffer_height: u32,       // +0x10
    pub frame_num: u32,                // +0x14
    pub frames: [BinkFramePlaneSet; 2], // +0x18
}

const MAX_BINK_PLANE_BYTES: usize = 64 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Off,
    NonLooping,
    All,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::NonLooping => "non-looping",
            Mode::All => "all",
        }
    }
}

pub fn parse_mode(val: Option<&str>) -> Mode {
    let Some(raw) = val else { return Mode::Off };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" | "no" => Mode::Off,
        "all" => Mode::All,
        _ => Mode::NonLooping,
    }
}

pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("XCL_SKIP_BINK").ok().as_deref()))
}

pub fn enabled() -> bool {
    mode() != Mode::Off
}

/// True for lowercase DLL keys belonging to Bink 2 (`bink2scarlett.dll`, `bink2w64.dll`, etc.).
pub fn is_bink_dll(key: &str) -> bool {
    key.starts_with("bink2") && key.ends_with(".dll")
}

// Saved addresses of the real DLL's exports so looping movies and open/close forward cleanly.
static REAL_OPEN: AtomicUsize = AtomicUsize::new(0);
static REAL_OPEN_WITH_OPTIONS: AtomicUsize = AtomicUsize::new(0);
static REAL_CLOSE: AtomicUsize = AtomicUsize::new(0);
static REAL_WAIT: AtomicUsize = AtomicUsize::new(0);
static REAL_SHOULD_SKIP: AtomicUsize = AtomicUsize::new(0);
static REAL_NEXT_FRAME: AtomicUsize = AtomicUsize::new(0);
static REAL_DO_FRAME: AtomicUsize = AtomicUsize::new(0);
static REAL_DO_FRAME_ASYNC: AtomicUsize = AtomicUsize::new(0);
static REAL_DO_FRAME_ASYNC_MULTI: AtomicUsize = AtomicUsize::new(0);
static REAL_DO_FRAME_ASYNC_WAIT: AtomicUsize = AtomicUsize::new(0);
static REAL_GOTO: AtomicUsize = AtomicUsize::new(0);
static REAL_REGISTER_FRAME_BUFFERS: AtomicUsize = AtomicUsize::new(0);
static REAL_ALLOCATE_FRAME_BUFFERS: AtomicUsize = AtomicUsize::new(0);

static LOGGED_HANDLES: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static OPENED_HANDLES: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static REGISTERED_BUFFERS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);
static NEUTRALIZED_HANDLES: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static SKIPPED_MOVIES: AtomicU64 = AtomicU64::new(0);

/// If `XCL_SKIP_BINK` is enabled and `function` is a wrapped Bink 2 export, store `real_addr`
/// and return the wrapper address; otherwise return `real_addr` unchanged.
pub fn wrap(function: &str, real_addr: usize) -> usize {
    if !enabled() || real_addr == 0 {
        return real_addr;
    }
    wrap_with_mode(mode(), function, real_addr)
}

fn wrap_with_mode(m: Mode, function: &str, real_addr: usize) -> usize {
    if m == Mode::Off || real_addr == 0 {
        return real_addr;
    }
    let wrapped = match function {
        "BinkOpen" => {
            REAL_OPEN.store(real_addr, Ordering::Release);
            BinkOpen_hook as usize
        }
        "BinkOpenWithOptions" => {
            REAL_OPEN_WITH_OPTIONS.store(real_addr, Ordering::Release);
            BinkOpenWithOptions_hook as usize
        }
        "BinkClose" => {
            REAL_CLOSE.store(real_addr, Ordering::Release);
            BinkClose_hook as usize
        }
        "BinkWait" => {
            REAL_WAIT.store(real_addr, Ordering::Release);
            BinkWait_hook as usize
        }
        "BinkShouldSkip" => {
            REAL_SHOULD_SKIP.store(real_addr, Ordering::Release);
            BinkShouldSkip_hook as usize
        }
        "BinkNextFrame" => {
            REAL_NEXT_FRAME.store(real_addr, Ordering::Release);
            BinkNextFrame_hook as usize
        }
        "BinkDoFrame" => {
            REAL_DO_FRAME.store(real_addr, Ordering::Release);
            BinkDoFrame_hook as usize
        }
        "BinkDoFrameAsync" => {
            REAL_DO_FRAME_ASYNC.store(real_addr, Ordering::Release);
            BinkDoFrameAsync_hook as usize
        }
        "BinkDoFrameAsyncMulti" => {
            REAL_DO_FRAME_ASYNC_MULTI.store(real_addr, Ordering::Release);
            BinkDoFrameAsyncMulti_hook as usize
        }
        "BinkDoFrameAsyncWait" => {
            REAL_DO_FRAME_ASYNC_WAIT.store(real_addr, Ordering::Release);
            BinkDoFrameAsyncWait_hook as usize
        }
        "BinkGoto" => {
            REAL_GOTO.store(real_addr, Ordering::Release);
            BinkGoto_hook as usize
        }
        "BinkRegisterFrameBuffers" => {
            REAL_REGISTER_FRAME_BUFFERS.store(real_addr, Ordering::Release);
            BinkRegisterFrameBuffers_hook as usize
        }
        "BinkAllocateFrameBuffers" => {
            REAL_ALLOCATE_FRAME_BUFFERS.store(real_addr, Ordering::Release);
            BinkAllocateFrameBuffers_hook as usize
        }
        _ => return real_addr,
    };
    static BANNER: Once = Once::new();
    BANNER.call_once(|| {
        crate::xlog_info!("Bink: XCL_SKIP_BINK={} – fast-advancing Bink 2 movies", m.as_str());
    });
    wrapped
}

#[inline]
unsafe fn should_skip_handle(bink: *mut BinkHeader, m: Mode) -> bool {
    if bink.is_null() || m == Mode::Off {
        return false;
    }
    let h = &*bink;
    if h.frames == 0 {
        return false;
    }
    match m {
        Mode::Off => false,
        Mode::All => true,
        Mode::NonLooping => (h.open_flags & BINK_WILL_LOOP) == 0,
    }
}

/// Fast-advance `FrameNum` and `LastFrameNum` to `Frames` so titles polling either field
/// observe the movie as finished on its first playback tick.
#[inline]
pub unsafe fn fast_advance(bink: *mut BinkHeader, m: Mode) -> bool {
    if !should_skip_handle(bink, m) {
        return false;
    }
    let h = &mut *bink;
    let first_time = {
        let mut g = LOGGED_HANDLES.lock().unwrap();
        g.get_or_insert_with(HashSet::new).insert(bink as usize)
    };
    if first_time {
        let n = SKIPPED_MOVIES.fetch_add(1, Ordering::Relaxed) + 1;
        let fps = if h.frame_rate_div != 0 {
            h.frame_rate as f64 / h.frame_rate_div as f64
        } else {
            0.0
        };
        let dur_s = if fps > 0.0 { h.frames as f64 / fps } else { 0.0 };
        crate::xlog_info!(
            "Bink: skipping movie #{n} ({}x{}, {} frames, {:.2} fps, ~{:.1} s, flags {:#x})",
            h.width,
            h.height,
            h.frames,
            fps,
            dur_s,
            h.open_flags
        );
    }
    h.frame_num = h.frames;
    h.last_frame_num = h.frames;
    neutralize_registered_for(bink);
    true
}

/// True when `[addr, addr + len)` is committed and writable in the current process.
#[cfg(windows)]
unsafe fn range_writable(addr: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
        PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
    };
    if addr == 0 || len == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(len) else { return false };
    let mut cur = addr;
    while cur < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(cur as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
            return false;
        }
        if mbi.State != MEM_COMMIT || mbi.RegionSize == 0 {
            return false;
        }
        let prot = mbi.Protect;
        if (prot & (PAGE_GUARD | PAGE_NOACCESS)) != 0 {
            return false;
        }
        let writable = (prot & (PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)) != 0;
        if !writable {
            return false;
        }
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if region_end <= cur {
            return false;
        }
        cur = region_end;
    }
    true
}

#[cfg(not(windows))]
unsafe fn range_writable(addr: usize, len: usize) -> bool {
    addr != 0 && len > 0 && addr.checked_add(len).is_some()
}

/// Fill one Bink plane buffer with `value` if its pointer and dimensions are valid and writable.
unsafe fn fill_bink_plane(plane: &BinkPlane, height: u32, value: u8) -> usize {
    if plane.buffer.is_null() || plane.buffer_pitch == 0 || height == 0 || height > 8192 || plane.buffer_pitch > 65536 {
        return 0;
    }
    let Some(bytes) = (plane.buffer_pitch as usize).checked_mul(height as usize) else {
        return 0;
    };
    if bytes == 0 || bytes > MAX_BINK_PLANE_BYTES {
        return 0;
    }
    if !range_writable(plane.buffer as usize, bytes) {
        return 0;
    }
    std::ptr::write_bytes(plane.buffer, value, bytes);
    bytes
}

/// Neutralize all planes in `fb` to pure YUV black (`Y=0x00`, `cR=0x80`, `cB=0x80`, `A=0xFF`,
/// `H=0x00`) so skipped Bink movies render clean black instead of flat YUV-zero green (`0xff008700`).
pub unsafe fn neutralize_frame_buffers(fb: *const BinkFrameBuffers) -> usize {
    if fb.is_null() || !crate::gpu::shader::readable(fb as usize, std::mem::size_of::<BinkFrameBuffers>()) {
        return 0;
    }
    let set = &*fb;
    let count = set.total_frames.clamp(0, 2) as usize;
    let mut written = 0usize;
    for frame in &set.frames[..count] {
        written += fill_bink_plane(&frame.y_plane, set.ya_buffer_height, 0x00);
        written += fill_bink_plane(&frame.cr_plane, set.crcb_buffer_height, 0x80);
        written += fill_bink_plane(&frame.cb_plane, set.crcb_buffer_height, 0x80);
        written += fill_bink_plane(&frame.a_plane, set.ya_buffer_height, 0xFF);
        written += fill_bink_plane(&frame.h_plane, set.ya_buffer_height, 0x00);
    }
    written
}

const BINK_FRAME_BUFFERS_OFFSET: usize = 0xB0;

unsafe fn neutralize_registered_for(bink: *mut BinkHeader) {
    if bink.is_null() {
        return;
    }
    let key = bink as usize;
    if NEUTRALIZED_HANDLES.lock().unwrap().as_ref().is_some_and(|s| s.contains(&key)) {
        return;
    }
    let fb_ptr = {
        let g = REGISTERED_BUFFERS.lock().unwrap();
        g.as_ref().and_then(|m| m.get(&key).copied())
    }
    .unwrap_or_else(|| {
        let opened = OPENED_HANDLES.lock().unwrap().as_ref().is_some_and(|s| s.contains(&key));
        if !opened {
            return 0;
        }
        let slot = key.wrapping_add(BINK_FRAME_BUFFERS_OFFSET);
        if crate::gpu::shader::readable(slot, std::mem::size_of::<usize>()) {
            std::ptr::read_unaligned(slot as *const usize)
        } else {
            0
        }
    });
    if fb_ptr == 0 {
        return;
    }
    let bytes = neutralize_frame_buffers(fb_ptr as *const BinkFrameBuffers);
    if bytes > 0 {
        NEUTRALIZED_HANDLES.lock().unwrap().get_or_insert_with(HashSet::new).insert(key);
        crate::xlog_info!(
            "Bink: neutralized skipped movie frame buffers at {fb_ptr:#x} to YUV black ({} KiB)",
            bytes >> 10
        );
    }
}

type OpenFn = unsafe extern "system" fn(*const u8, u32) -> *mut BinkHeader;
type OpenWithOptionsFn = unsafe extern "system" fn(*const u8, *const c_void, u32) -> *mut BinkHeader;
type CloseFn = unsafe extern "system" fn(*mut BinkHeader);
type WaitFn = unsafe extern "system" fn(*mut BinkHeader) -> i32;
type ShouldSkipFn = unsafe extern "system" fn(*mut BinkHeader) -> i32;
type NextFrameFn = unsafe extern "system" fn(*mut BinkHeader);
type DoFrameFn = unsafe extern "system" fn(*mut BinkHeader) -> i32;
type DoFrameAsyncFn = unsafe extern "system" fn(*mut BinkHeader, u32, u32) -> i32;
type DoFrameAsyncMultiFn = unsafe extern "system" fn(*mut BinkHeader, *const u32, i32) -> i32;
type DoFrameAsyncWaitFn = unsafe extern "system" fn(*mut BinkHeader, i32) -> i32;
type GotoFn = unsafe extern "system" fn(*mut BinkHeader, u32, u32);
type RegisterFrameBuffersFn = unsafe extern "system" fn(*mut BinkHeader, *mut BinkFrameBuffers);
type AllocateFrameBuffersFn = unsafe extern "system" fn(*mut BinkHeader, *mut BinkFrameBuffers, u32) -> i32;

unsafe extern "system" fn BinkOpen_hook(name: *const u8, flags: u32) -> *mut BinkHeader {
    let real = REAL_OPEN.load(Ordering::Acquire);
    if real == 0 {
        return std::ptr::null_mut();
    }
    let f: OpenFn = std::mem::transmute(real);
    let bink = f(name, flags);
    if !bink.is_null() {
        OPENED_HANDLES.lock().unwrap().get_or_insert_with(HashSet::new).insert(bink as usize);
        let h = &*bink;
        crate::xlog_debug!(
            "Bink: BinkOpen -> {:p} ({}x{}, {} frames, flags {:#x})",
            bink,
            h.width,
            h.height,
            h.frames,
            h.open_flags
        );
    }
    bink
}

unsafe extern "system" fn BinkOpenWithOptions_hook(name: *const u8, opts: *const c_void, flags: u32) -> *mut BinkHeader {
    let real = REAL_OPEN_WITH_OPTIONS.load(Ordering::Acquire);
    if real == 0 {
        return std::ptr::null_mut();
    }
    let f: OpenWithOptionsFn = std::mem::transmute(real);
    let bink = f(name, opts, flags);
    if !bink.is_null() {
        OPENED_HANDLES.lock().unwrap().get_or_insert_with(HashSet::new).insert(bink as usize);
        let h = &*bink;
        crate::xlog_debug!(
            "Bink: BinkOpenWithOptions -> {:p} ({}x{}, {} frames, flags {:#x})",
            bink,
            h.width,
            h.height,
            h.frames,
            h.open_flags
        );
    }
    bink
}

unsafe extern "system" fn BinkClose_hook(bink: *mut BinkHeader) {
    if !bink.is_null() {
        let key = bink as usize;
        if let Some(set) = LOGGED_HANDLES.lock().unwrap().as_mut() {
            set.remove(&key);
        }
        if let Some(set) = OPENED_HANDLES.lock().unwrap().as_mut() {
            set.remove(&key);
        }
        if let Some(m) = REGISTERED_BUFFERS.lock().unwrap().as_mut() {
            m.remove(&key);
        }
        if let Some(set) = NEUTRALIZED_HANDLES.lock().unwrap().as_mut() {
            set.remove(&key);
        }
    }
    let real = REAL_CLOSE.load(Ordering::Acquire);
    if real != 0 {
        let f: CloseFn = std::mem::transmute(real);
        f(bink);
    }
}

unsafe extern "system" fn BinkWait_hook(bink: *mut BinkHeader) -> i32 {
    if should_skip_handle(bink, mode()) {
        // Ready immediately: do not pace the skipped movie against wall-clock time.
        return 0;
    }
    let real = REAL_WAIT.load(Ordering::Acquire);
    if real != 0 {
        let f: WaitFn = std::mem::transmute(real);
        return f(bink);
    }
    0
}

unsafe extern "system" fn BinkShouldSkip_hook(bink: *mut BinkHeader) -> i32 {
    if should_skip_handle(bink, mode()) {
        return 0;
    }
    let real = REAL_SHOULD_SKIP.load(Ordering::Acquire);
    if real != 0 {
        let f: ShouldSkipFn = std::mem::transmute(real);
        return f(bink);
    }
    0
}

unsafe extern "system" fn BinkNextFrame_hook(bink: *mut BinkHeader) {
    if fast_advance(bink, mode()) {
        return;
    }
    let real = REAL_NEXT_FRAME.load(Ordering::Acquire);
    if real != 0 {
        let f: NextFrameFn = std::mem::transmute(real);
        f(bink);
    }
}

unsafe extern "system" fn BinkDoFrame_hook(bink: *mut BinkHeader) -> i32 {
    if fast_advance(bink, mode()) {
        return 0;
    }
    let real = REAL_DO_FRAME.load(Ordering::Acquire);
    if real != 0 {
        let f: DoFrameFn = std::mem::transmute(real);
        return f(bink);
    }
    0
}

unsafe extern "system" fn BinkDoFrameAsync_hook(bink: *mut BinkHeader, thread1: u32, thread2: u32) -> i32 {
    if fast_advance(bink, mode()) {
        return 1;
    }
    let real = REAL_DO_FRAME_ASYNC.load(Ordering::Acquire);
    if real != 0 {
        let f: DoFrameAsyncFn = std::mem::transmute(real);
        return f(bink, thread1, thread2);
    }
    1
}

unsafe extern "system" fn BinkDoFrameAsyncMulti_hook(bink: *mut BinkHeader, threads: *const u32, thread_count: i32) -> i32 {
    if fast_advance(bink, mode()) {
        return 1;
    }
    let real = REAL_DO_FRAME_ASYNC_MULTI.load(Ordering::Acquire);
    if real != 0 {
        let f: DoFrameAsyncMultiFn = std::mem::transmute(real);
        return f(bink, threads, thread_count);
    }
    1
}

unsafe extern "system" fn BinkDoFrameAsyncWait_hook(bink: *mut BinkHeader, us: i32) -> i32 {
    if fast_advance(bink, mode()) {
        return 1;
    }
    let real = REAL_DO_FRAME_ASYNC_WAIT.load(Ordering::Acquire);
    if real != 0 {
        let f: DoFrameAsyncWaitFn = std::mem::transmute(real);
        return f(bink, us);
    }
    1
}

unsafe extern "system" fn BinkRegisterFrameBuffers_hook(bink: *mut BinkHeader, set: *mut BinkFrameBuffers) {
    let real = REAL_REGISTER_FRAME_BUFFERS.load(Ordering::Acquire);
    if real != 0 {
        let f: RegisterFrameBuffersFn = std::mem::transmute(real);
        f(bink, set);
    }
    if !bink.is_null() && !set.is_null() {
        {
            let mut g = REGISTERED_BUFFERS.lock().unwrap();
            g.get_or_insert_with(HashMap::new).insert(bink as usize, set as usize);
        }
        if let Some(n) = NEUTRALIZED_HANDLES.lock().unwrap().as_mut() {
            n.remove(&(bink as usize));
        }
        if should_skip_handle(bink, mode()) {
            neutralize_registered_for(bink);
        }
    }
}

unsafe extern "system" fn BinkAllocateFrameBuffers_hook(bink: *mut BinkHeader, set: *mut BinkFrameBuffers, flags: u32) -> i32 {
    let real = REAL_ALLOCATE_FRAME_BUFFERS.load(Ordering::Acquire);
    let r = if real != 0 {
        let f: AllocateFrameBuffersFn = std::mem::transmute(real);
        f(bink, set, flags)
    } else {
        0
    };
    if !bink.is_null() && !set.is_null() {
        {
            let mut g = REGISTERED_BUFFERS.lock().unwrap();
            g.get_or_insert_with(HashMap::new).insert(bink as usize, set as usize);
        }
        if let Some(n) = NEUTRALIZED_HANDLES.lock().unwrap().as_mut() {
            n.remove(&(bink as usize));
        }
        if should_skip_handle(bink, mode()) {
            neutralize_registered_for(bink);
        }
    }
    r
}

unsafe extern "system" fn BinkGoto_hook(bink: *mut BinkHeader, frame: u32, flags: u32) {
    if fast_advance(bink, mode()) {
        return;
    }
    let real = REAL_GOTO.load(Ordering::Acquire);
    if real != 0 {
        let f: GotoFn = std::mem::transmute(real);
        f(bink, frame, flags);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bink_header_abi_offsets() {
        assert_eq!(std::mem::offset_of!(BinkHeader, width), 0x00);
        assert_eq!(std::mem::offset_of!(BinkHeader, height), 0x04);
        assert_eq!(std::mem::offset_of!(BinkHeader, frames), 0x08);
        assert_eq!(std::mem::offset_of!(BinkHeader, frame_num), 0x0C);
        assert_eq!(std::mem::offset_of!(BinkHeader, last_frame_num), 0x10);
        assert_eq!(std::mem::offset_of!(BinkHeader, frame_rate), 0x14);
        assert_eq!(std::mem::offset_of!(BinkHeader, frame_rate_div), 0x18);
        assert_eq!(std::mem::offset_of!(BinkHeader, read_error), 0x1C);
        assert_eq!(std::mem::offset_of!(BinkHeader, open_flags), 0x20);
    }

    #[test]
    fn mode_and_dll_matching() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("")), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("off")), Mode::Off);
        assert_eq!(parse_mode(Some("false")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::NonLooping);
        assert_eq!(parse_mode(Some("intro")), Mode::NonLooping);
        assert_eq!(parse_mode(Some("ALL")), Mode::All);

        assert!(is_bink_dll("bink2scarlett.dll"));
        assert!(is_bink_dll("bink2w64.dll"));
        assert!(!is_bink_dll("kernelx.dll"));
        assert!(!is_bink_dll("bink2scarlett.exe"));
    }

    #[test]
    fn fast_advance_respects_loop_flag_and_mode() {
        let mut intro = BinkHeader {
            width: 1920,
            height: 1080,
            frames: 600,
            frame_num: 1,
            last_frame_num: 0,
            frame_rate: 30000,
            frame_rate_div: 1001,
            read_error: 0,
            open_flags: 0,
        };
        unsafe {
            assert!(!fast_advance(&mut intro, Mode::Off));
            assert_eq!((intro.frame_num, intro.last_frame_num), (1, 0));

            assert!(fast_advance(&mut intro, Mode::NonLooping));
            assert_eq!((intro.frame_num, intro.last_frame_num), (600, 600));
        }

        let mut looping = BinkHeader {
            frames: 300,
            frame_num: 1,
            last_frame_num: 0,
            open_flags: BINK_WILL_LOOP,
            ..Default::default()
        };
        unsafe {
            assert!(!fast_advance(&mut looping, Mode::NonLooping));
            assert_eq!((looping.frame_num, looping.last_frame_num), (1, 0));

            assert!(fast_advance(&mut looping, Mode::All));
            assert_eq!((looping.frame_num, looping.last_frame_num), (300, 300));
        }
    }

    #[test]
    fn wrap_only_intercepts_known_exports_when_enabled() {
        let dummy = 0x1234_5678usize;
        assert_eq!(wrap_with_mode(Mode::Off, "BinkNextFrame", dummy), dummy);
        assert_eq!(wrap_with_mode(Mode::NonLooping, "BinkSetMemory", dummy), dummy);
        let hooked = wrap_with_mode(Mode::NonLooping, "BinkNextFrame", dummy);
        assert_eq!(hooked, BinkNextFrame_hook as usize);
        assert_eq!(REAL_NEXT_FRAME.load(Ordering::Acquire), dummy);
        let hooked_reg = wrap_with_mode(Mode::NonLooping, "BinkRegisterFrameBuffers", dummy);
        assert_eq!(hooked_reg, BinkRegisterFrameBuffers_hook as usize);
        assert_eq!(REAL_REGISTER_FRAME_BUFFERS.load(Ordering::Acquire), dummy);
    }

    #[test]
    fn bink_frame_buffers_abi_offsets() {
        assert_eq!(std::mem::size_of::<BinkPlane>(), 0x10);
        assert_eq!(std::mem::offset_of!(BinkPlane, buffer), 0x00);
        assert_eq!(std::mem::offset_of!(BinkPlane, allocate), 0x08);
        assert_eq!(std::mem::offset_of!(BinkPlane, buffer_pitch), 0x0C);
        assert_eq!(std::mem::size_of::<BinkFramePlaneSet>(), 0x50);
        assert_eq!(std::mem::offset_of!(BinkFrameBuffers, total_frames), 0x00);
        assert_eq!(std::mem::offset_of!(BinkFrameBuffers, ya_buffer_width), 0x04);
        assert_eq!(std::mem::offset_of!(BinkFrameBuffers, ya_buffer_height), 0x08);
        assert_eq!(std::mem::offset_of!(BinkFrameBuffers, crcb_buffer_width), 0x0C);
        assert_eq!(std::mem::offset_of!(BinkFrameBuffers, crcb_buffer_height), 0x10);
        assert_eq!(std::mem::offset_of!(BinkFrameBuffers, frame_num), 0x14);
        assert_eq!(std::mem::offset_of!(BinkFrameBuffers, frames), 0x18);
    }

    #[test]
    fn neutralize_frame_buffers_fills_yuv_black_and_skips_null_planes() {
        let mut y0 = vec![0xAAu8; 64 * 8];
        let mut cr0 = vec![0x00u8; 32 * 4];
        let mut cb0 = vec![0x00u8; 32 * 4];
        let mut a0 = vec![0x00u8; 64 * 8];
        let mut h0 = vec![0x55u8; 64 * 8];
        let mut y1 = vec![0xBBu8; 64 * 8];
        let mut cr1 = vec![0x00u8; 32 * 4];
        let mut cb1 = vec![0x00u8; 32 * 4];
        let fb = BinkFrameBuffers {
            total_frames: 2,
            ya_buffer_width: 64,
            ya_buffer_height: 8,
            crcb_buffer_width: 32,
            crcb_buffer_height: 4,
            frame_num: 0,
            frames: [
                BinkFramePlaneSet {
                    y_plane: BinkPlane { buffer: y0.as_mut_ptr(), allocate: 1, buffer_pitch: 64 },
                    cr_plane: BinkPlane { buffer: cr0.as_mut_ptr(), allocate: 1, buffer_pitch: 32 },
                    cb_plane: BinkPlane { buffer: cb0.as_mut_ptr(), allocate: 1, buffer_pitch: 32 },
                    a_plane: BinkPlane { buffer: a0.as_mut_ptr(), allocate: 1, buffer_pitch: 64 },
                    h_plane: BinkPlane { buffer: h0.as_mut_ptr(), allocate: 1, buffer_pitch: 64 },
                },
                BinkFramePlaneSet {
                    y_plane: BinkPlane { buffer: y1.as_mut_ptr(), allocate: 1, buffer_pitch: 64 },
                    cr_plane: BinkPlane { buffer: cr1.as_mut_ptr(), allocate: 1, buffer_pitch: 32 },
                    cb_plane: BinkPlane { buffer: cb1.as_mut_ptr(), allocate: 1, buffer_pitch: 32 },
                    a_plane: BinkPlane::default(),
                    h_plane: BinkPlane::default(),
                },
            ],
        };
        let written = unsafe { neutralize_frame_buffers(&fb) };
        assert_eq!(written, 512 + 128 + 128 + 512 + 512 + 512 + 128 + 128);
        assert!(y0.iter().all(|&b| b == 0x00));
        assert!(cr0.iter().all(|&b| b == 0x80));
        assert!(cb0.iter().all(|&b| b == 0x80));
        assert!(a0.iter().all(|&b| b == 0xFF));
        assert!(h0.iter().all(|&b| b == 0x00));
        assert!(y1.iter().all(|&b| b == 0x00));
        assert!(cr1.iter().all(|&b| b == 0x80));
        assert!(cb1.iter().all(|&b| b == 0x80));
        assert_eq!(unsafe { neutralize_frame_buffers(std::ptr::null()) }, 0);
    }
}
