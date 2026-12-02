//! One memory, two formats, by relaxed format casting.
//!
//! A retail title packs light as R9G9B9E5 into R32_UINT textures (its compute programs cannot
//! store R9G9B9E5) and samples the same memory through an R9G9B9E5 texture it places at the same
//! address. On the console the two are one memory; here they are two PC textures,
//! and what is read through the sampled one is not what the GPU wrote.
//!
//! Where the device has relaxed format casting (OPTIONS12) and ID3D12Device10, a GPU-written
//! R32_UINT 2D texture or volume is made with [R32_UINT, R9G9B9E5_SHAREDEXP] as its cast list (and a
//! texture the title gives a cast list of its own, console device #127, with that list too).
//! A view the title makes of a sampled texture at the same address, of the same shape, in a
//! format of that list, is made on the written texture: one PC texture under both descriptions.
//!
//! The written texture's read-only legacy states also take the shader-resource states
//! (`widen`), so the views made on it are read in a state they may be read in. COMMON stays as it
//! is (a read promotes it). The title's views on it go with it (`console_heap::resource_gone`).
//!
//! Behind `XCL_CAST_LIST=1` (off by default); with it off nothing is kept and every hook stops
//! at one atomic load or a `OnceLock` read.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// The pair the title packs light in: written as the first, read as the second.
const LIGHT: [DXGI_FORMAT; 2] = [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP];
const NPS: u32 = 0x40;
const PS: u32 = 0x80;
/// RENDER_TARGET, UNORDERED_ACCESS, DEPTH_WRITE, STREAM_OUT, COPY_DEST, RESOLVE_DEST, the video
/// encode / decode / process writes
const WRITES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2_0000 | 0x8_0000 | 0x80_0000;

/// `XCL_CAST_LIST=1` (read once).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_CAST_LIST").is_ok_and(|v| v.trim() == "1"))
}

/// What a writer's views and barriers need.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
struct Shape {
    dimension: i32,
    width: u64,
    height: u32,
    depth: u16,
    mips: u16,
}

impl Shape {
    fn of(d: &D3D12_RESOURCE_DESC) -> Self {
        Shape { dimension: d.Dimension.0, width: d.Width, height: d.Height, depth: d.DepthOrArraySize.max(1), mips: d.MipLevels.max(1) }
    }
}

struct Writer {
    res: usize,
    shape: Shape,
    format: i32,
    casts: Vec<i32>,
}

#[derive(Default)]
struct Table {
    /// by (device, canonical address)
    writers: HashMap<(usize, usize), Writer>,
    /// the cast-made textures: their barriers are widened
    made: HashSet<usize>,
    /// the title's other textures, by resource: (device, canonical address, shape, format)
    readers: HashMap<usize, (usize, usize, Shape, i32)>,
}

static TABLE: Mutex<Option<Table>> = Mutex::new(None);
/// Cast-made textures alive: the gate of every hook.
static MADE: AtomicUsize = AtomicUsize::new(0);
static VIEWS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The cast list of the title's create on this thread (#127), while it runs.
    static TITLE: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

/// The title's create (#127) with `n` castable formats at `formats`: they are its texture's cast
/// list while the guard lives.
pub(super) struct TitleList;

impl Drop for TitleList {
    fn drop(&mut self) {
        TITLE.with(|t| t.borrow_mut().clear());
    }
}

pub(super) unsafe fn title_list(n: u32, formats: usize) -> Option<TitleList> {
    if !on() || n == 0 || n > 16 || formats == 0 || !crate::gpu::shader::readable(formats, n as usize * 4) {
        return None;
    }
    let list: Vec<i32> = (0..n as usize).map(|k| super::device_x::pc_view_format(((formats + 4 * k) as *const u32).read_unaligned()) as i32).filter(|&f| f != 0).collect();
    TITLE.with(|t| *t.borrow_mut() = list);
    Some(TitleList)
}

/// The barrier layout a writer is made in for the initial state `state`: only states `widen`
/// leaves as they are (None: made without a cast list).
fn layout_of(state: u32) -> Option<D3D12_BARRIER_LAYOUT> {
    Some(match state {
        0 => D3D12_BARRIER_LAYOUT_COMMON,
        0x4 => D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        0x8 => D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        0x400 => D3D12_BARRIER_LAYOUT_COPY_DEST,
        _ => return None,
    })
}

/// A state of a cast-made texture in a transition on a list of type `ty`: read-only ones (not
/// COMMON) take the shader-resource states that list type has (DIRECT both, COMPUTE the
/// non-pixel one). A COPY list has neither: its states are left as they are.
pub(super) fn widen_state(s: u32, ty: D3D12_COMMAND_LIST_TYPE) -> u32 {
    let read = match ty {
        D3D12_COMMAND_LIST_TYPE_DIRECT => NPS | PS,
        D3D12_COMMAND_LIST_TYPE_COMPUTE => NPS,
        _ => 0,
    };
    if s != 0 && s & WRITES == 0 { s | read } else { s }
}

/// A cast-made texture moved on a list that is not DIRECT: its widened states there leave out
/// what that list type cannot name, so a DIRECT list's state for it may be wider (logged).
pub(super) fn note_other_list(ty: D3D12_COMMAND_LIST_TYPE) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: cast lists: a written texture moved on a list of type {} ({n} so far): its read states there have no PIXEL_SHADER_RESOURCE", ty.0);
    }
}

/// Whether `dev` casts a texture's formats and samples R9G9B9E5 (asked once per device).
unsafe fn device_can(dev: &ID3D12Device) -> bool {
    static CAN: Mutex<Option<HashMap<usize, bool>>> = Mutex::new(None);
    let key = dev.as_raw() as usize;
    if let Some(&c) = CAN.lock().unwrap().as_ref().and_then(|m| m.get(&key)) {
        return c;
    }
    let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    let relaxed = dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &mut o12 as *mut _ as *mut c_void, std::mem::size_of_val(&o12) as u32).is_ok() && o12.RelaxedFormatCastingSupported.as_bool();
    let mut fs = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP, ..Default::default() };
    let sample = dev.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &mut fs as *mut _ as *mut c_void, std::mem::size_of_val(&fs) as u32).is_ok()
        && (fs.Support1.0 & (D3D12_FORMAT_SUPPORT1_TEXTURE2D.0 | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0)) == (D3D12_FORMAT_SUPPORT1_TEXTURE2D.0 | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0);
    let device10 = dev.cast::<ID3D12Device10>().is_ok();
    let can = relaxed && sample && device10;
    crate::xlog_info!(
        "D3D12.X: cast lists {}: relaxed format casting {relaxed}, R9G9B9E5 sampled {sample}, ID3D12Device10 {device10}{}",
        if can { "on" } else { "off" },
        if can { " (XCL_CAST_LIST=1: a GPU-written R32_UINT texture is made with R9G9B9E5 in its cast list)" } else { "" }
    );
    CAN.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, can);
    can
}

/// Whether `dev` samples R9G9B9E5 volumes (cached per device).
unsafe fn samples_volumes(dev: &ID3D12Device) -> bool {
    let luid = dev.GetAdapterLuid();
    cached_volume_support((luid.HighPart, luid.LowPart), || {
        let mut fs = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP, ..Default::default() };
        let required = D3D12_FORMAT_SUPPORT1_TEXTURE3D.0 | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0;
        dev.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &mut fs as *mut _ as *mut c_void, std::mem::size_of_val(&fs) as u32).is_ok()
            && fs.Support1.0 & required == required
    })
}

/// Cache the volume-format query per device, including a negative result.
fn cached_volume_support(key: (i32, u32), query: impl FnOnce() -> bool) -> bool {
    static CACHE: Mutex<Option<HashMap<(i32, u32), bool>>> = Mutex::new(None);
    let mut cache = CACHE.lock().unwrap();
    *cache.get_or_insert_with(HashMap::new).entry(key).or_insert_with(query)
}

fn light_writer(desc: &D3D12_RESOURCE_DESC, samples_volumes: impl FnOnce() -> bool) -> bool {
    desc.Format == LIGHT[0]
        && desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
        && match desc.Dimension {
            D3D12_RESOURCE_DIMENSION_TEXTURE2D => true,
            D3D12_RESOURCE_DIMENSION_TEXTURE3D => samples_volumes(),
            _ => false,
        }
}

/// The layout and cast list to make the GPU-owned texture `desc` with, in `state` (None: made
/// as before). The light pair's written texture, and the title's own list (#127).
pub(super) unsafe fn for_writer(dev: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, state: u32) -> Option<(D3D12_BARRIER_LAYOUT, Vec<i32>)> {
    if !on() || desc.SampleDesc.Count > 1 {
        return None;
    }
    let mut casts = TITLE.with(|t| t.borrow().clone());
    // (a volume too: the title's 128x128x8 one of bounced light, #505, where R9G9B9E5 is
    // sampled as one)
    let light = light_writer(desc, || samples_volumes(dev));
    if light {
        casts.extend(LIGHT.iter().map(|f| f.0));
    }
    if casts.is_empty() {
        return None;
    }
    let layout = layout_of(state)?;
    if !device_can(dev) {
        return None;
    }
    if !casts.contains(&desc.Format.0) {
        casts.push(desc.Format.0);
    }
    casts.sort_unstable();
    casts.dedup();
    // (one format is no cast list: the texture is made as before)
    (casts.len() >= 2).then_some((layout, casts))
}

/// `res` was made at the canonical address `va` with the cast list `casts` (`vram`).
pub(super) fn made(dev: usize, res: usize, va: usize, desc: &D3D12_RESOURCE_DESC, casts: Vec<i32>) {
    let mut g = TABLE.lock().unwrap();
    let t = g.get_or_insert_with(Table::default);
    if t.made.insert(res) {
        MADE.fetch_add(1, Ordering::Relaxed);
    }
    t.writers.insert((dev, va), Writer { res, shape: Shape::of(desc), format: desc.Format.0, casts });
}

/// The title placed `res` (PC description `desc`) at `va` (`device_x::create_placed_resource_x`).
pub(super) fn note_created(dev: usize, res: usize, va: usize, desc: &D3D12_RESOURCE_DESC) {
    if on() {
        keep_reader(dev, res, super::vram::canonical_va(va), desc);
    }
}

/// `note_created` without the switch (`va` canonical). Kept before any writer is made: a view is
/// put on its writer when it is made, in either order.
fn keep_reader(dev: usize, res: usize, va: usize, desc: &D3D12_RESOURCE_DESC) {
    let dimension = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    if res == 0 || va == 0 || !dimension || desc.SampleDesc.Count > 1 {
        return;
    }
    let mut g = TABLE.lock().unwrap();
    let t = g.get_or_insert_with(Table::default);
    if !t.made.contains(&res) {
        t.readers.insert(res, (dev, va, Shape::of(desc), desc.Format.0));
    }
}

/// Whether `res` was made with a cast list.
pub(super) fn is_writer(res: usize) -> bool {
    MADE.load(Ordering::Relaxed) != 0 && TABLE.lock().unwrap().as_ref().is_some_and(|t| t.made.contains(&res))
}

/// The written texture to make the title's view `view` of `res` on, and the view (None: `res`'s
/// own): `res` is at a writer's address with its shape, in another format of its cast list.
pub(super) fn view_on_writer(res: usize, view: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> Option<(usize, D3D12_SHADER_RESOURCE_VIEW_DESC)> {
    if MADE.load(Ordering::Relaxed) == 0 || res == 0 {
        return None;
    }
    let (writer, v) = {
        let g = TABLE.lock().unwrap();
        let t = g.as_ref()?;
        let &(dev, va, shape, format) = t.readers.get(&res)?;
        let w = t.writers.get(&(dev, va)).filter(|w| w.res != res && w.shape == shape && w.format != format)?;
        let v = match view {
            Some(v) => D3D12_SHADER_RESOURCE_VIEW_DESC { Format: if v.Format == DXGI_FORMAT_UNKNOWN { DXGI_FORMAT(format) } else { v.Format }, ..*v },
            None => whole_view(shape, format),
        };
        if !w.casts.contains(&v.Format.0) || v.Format.0 == w.format {
            return None;
        }
        (w.res, v)
    };
    let n = VIEWS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: cast lists: a format {} view of the texture {res:#x} is made on the written texture {writer:#x} at its address ({n} so far)", v.Format.0);
    }
    Some((writer, v))
}

/// The view of all of a texture of `shape` in `format` (a null description's).
fn whole_view(shape: Shape, format: i32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut v = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT(format), Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default() };
    if shape.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 {
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        v.Anonymous.Texture3D = D3D12_TEX3D_SRV { MipLevels: shape.mips as u32, ..Default::default() };
    } else if shape.depth > 1 {
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        v.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: shape.mips as u32, ArraySize: shape.depth as u32, ..Default::default() };
    } else {
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        v.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: shape.mips as u32, ..Default::default() };
    }
    v
}

/// The title's last reference to `res` went (before the object may be recycled: #2436).
pub(super) fn forget(res: usize) {
    if on() {
        drop_res(res);
    }
}

/// `forget` without the switch.
fn drop_res(res: usize) {
    let mut g = TABLE.lock().unwrap();
    let Some(t) = g.as_mut() else { return };
    t.readers.remove(&res);
    if t.made.remove(&res) {
        MADE.fetch_sub(1, Ordering::Relaxed);
        t.writers.retain(|_, w| w.res != res);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widen_gives_read_only_states_the_shader_resource_states() {
        let d = D3D12_COMMAND_LIST_TYPE_DIRECT;
        assert_eq!(widen_state(0, d), 0, "COMMON: a read promotes it");
        assert_eq!(widen_state(0x8, d), 0x8);
        assert_eq!(widen_state(0x4, d), 0x4);
        assert_eq!(widen_state(0x400, d), 0x400);
        assert_eq!(widen_state(0x800, d), 0x8C0);
        assert_eq!(widen_state(0x40, d), 0xC0);
        assert_eq!(widen_state(0xC0, d), 0xC0);
        // every state a writer is made in is its own widened state
        for s in [0, 0x4, 0x8, 0x400] {
            assert!(layout_of(s).is_some());
            for ty in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY] {
                assert_eq!(widen_state(s, ty), s);
            }
        }
        assert!(layout_of(0x800).is_none());
    }

    /// A COMPUTE list cannot name PIXEL_SHADER_RESOURCE, a COPY list neither shader-resource state:
    /// each gets only what its type has.
    #[test]
    fn widen_gives_each_list_type_only_the_states_it_has() {
        let (c, k) = (D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY);
        assert_eq!(widen_state(0x800, c), 0x840);
        assert_eq!(widen_state(0x40, c), 0x40);
        assert_eq!(widen_state(0x8, c), 0x8);
        assert_eq!(widen_state(0x800, k), 0x800, "a copy list's states stay");
        assert_eq!(widen_state(0x400, k), 0x400);
        assert_eq!(widen_state(0x800, D3D12_COMMAND_LIST_TYPE_BUNDLE), 0x800);
        for ty in [c, k] {
            assert_eq!(widen_state(0x800, ty) & 0x80, 0, "no PIXEL_SHADER_RESOURCE on list type {}", ty.0);
        }
    }

    #[test]
    fn volume_format_support_is_queried_once_per_device_including_failure() {
        static NEXT_KEY: AtomicUsize = AtomicUsize::new(1);
        let key = (i32::MIN, NEXT_KEY.fetch_add(1, Ordering::Relaxed) as u32);
        let calls = AtomicUsize::new(0);
        assert!(!cached_volume_support(key, || { calls.fetch_add(1, Ordering::Relaxed); false }));
        assert!(!cached_volume_support(key, || { calls.fetch_add(1, Ordering::Relaxed); true }));
        assert_eq!(calls.load(Ordering::Relaxed), 1, "negative feature results are cached too");
        let other_key = (i32::MIN, NEXT_KEY.fetch_add(1, Ordering::Relaxed) as u32);
        assert!(cached_volume_support(other_key, || { calls.fetch_add(1, Ordering::Relaxed); true }));
        assert_eq!(calls.load(Ordering::Relaxed), 2, "another device is queried independently");
    }

    #[test]
    fn volume_support_is_only_queried_for_r32_uav_volume_writers() {
        let calls = AtomicUsize::new(0);
        let tex = |dimension, format, flags| D3D12_RESOURCE_DESC { Dimension: dimension, Format: format, Flags: flags, ..Default::default() };
        let uav = D3D12_RESOURCE_FLAGS(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0);
        let query = || { calls.fetch_add(1, Ordering::Relaxed); true };

        assert!(!light_writer(&tex(D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R16_UINT, uav), query));
        assert!(!light_writer(&tex(D3D12_RESOURCE_DIMENSION_TEXTURE3D, LIGHT[0], D3D12_RESOURCE_FLAG_NONE), query));
        assert!(light_writer(&tex(D3D12_RESOURCE_DIMENSION_TEXTURE2D, LIGHT[0], uav), query));
        assert_eq!(calls.load(Ordering::Relaxed), 0, "2D writers do not need the volume feature query");
        assert!(light_writer(&tex(D3D12_RESOURCE_DIMENSION_TEXTURE3D, LIGHT[0], uav), query));
        assert_eq!(calls.load(Ordering::Relaxed), 1, "only a compatible 3D writer queries volume support");
    }

    /// A sampled R9G9B9E5 texture at a writer's address and shape is viewed on the writer; one
    /// at another address, of another shape, in a format not in the list, or gone, is not.
    #[test]
    fn a_reader_at_a_writers_address_is_viewed_on_it() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tex = |w: u64, f: DXGI_FORMAT| D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: w, Height: 720, DepthOrArraySize: 1, MipLevels: 1, Format: f, ..Default::default() };
        let (dev, va) = (0xD0, 0x12_3a00_0000usize);
        let (writer, reader, other, wide) = (0x7E57_C000_0010usize, 0x7E57_C000_0020usize, 0x7E57_C000_0030usize, 0x7E57_C000_0040usize);
        made(dev, writer, va, &tex(1280, DXGI_FORMAT_R32_UINT), LIGHT.iter().map(|f| f.0).collect());
        keep_reader(dev, reader, va, &tex(1280, DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
        keep_reader(dev, other, va + 0x40_0000, &tex(1280, DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
        keep_reader(dev, wide, va, &tex(1920, DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
        assert!(is_writer(writer) && !is_writer(reader));
        let (w, v) = view_on_writer(reader, None).expect("on the writer");
        assert_eq!((w, v.Format, v.ViewDimension), (writer, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, D3D12_SRV_DIMENSION_TEXTURE2D));
        assert_eq!(unsafe { v.Anonymous.Texture2D.MipLevels }, 1);
        let r32 = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R16G16_FLOAT, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D, ..Default::default() };
        assert!(view_on_writer(reader, Some(&r32)).is_none(), "not in the cast list");
        assert!(view_on_writer(other, None).is_none() && view_on_writer(wide, None).is_none());
        drop_res(reader);
        assert!(view_on_writer(reader, None).is_none(), "a recycled reader is resolved again");
        drop_res(writer);
        keep_reader(dev, reader, va, &tex(1280, DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
        assert!(!is_writer(writer) && view_on_writer(reader, None).is_none());
        drop_res(other);
        drop_res(wide);

        // a volume (the title's 128x128x8 one): its reader gets a whole-volume view; a 2D array
        // of the same size at that address is another shape
        let vol = |dim: D3D12_RESOURCE_DIMENSION, f: DXGI_FORMAT| D3D12_RESOURCE_DESC { Dimension: dim, Width: 128, Height: 128, DepthOrArraySize: 8, MipLevels: 1, Format: f, ..Default::default() };
        let (writer, reader, array) = (0x7E57_C000_0050usize, 0x7E57_C000_0060usize, 0x7E57_C000_0070usize);
        let at = va + 0x80_0000;
        made(dev, writer, at, &vol(D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R32_UINT), LIGHT.iter().map(|f| f.0).collect());
        keep_reader(dev, reader, at, &vol(D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
        keep_reader(dev, array, at, &vol(D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R9G9B9E5_SHAREDEXP));
        let (w, v) = view_on_writer(reader, None).expect("the volume on its writer");
        assert_eq!((w, v.Format, v.ViewDimension), (writer, DXGI_FORMAT_R9G9B9E5_SHAREDEXP, D3D12_SRV_DIMENSION_TEXTURE3D));
        assert_eq!(unsafe { v.Anonymous.Texture3D.MipLevels }, 1);
        assert!(view_on_writer(array, None).is_none(), "a 2D array is not the volume");
        drop_res(writer);
        drop_res(reader);
        drop_res(array);
    }

    static TEST_LOCK: Mutex<()> = Mutex::new(());
}
