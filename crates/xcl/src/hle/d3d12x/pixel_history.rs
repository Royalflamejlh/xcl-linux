//! `XCL_PIXEL_HISTORY=<x>,<y>[,<s>[,<frames>]]` (diagnostic): which draw writes a pixel.
//!
//! PIX and Nsight frame captures do not replay a title under XCL, so this answers "which draw
//! wrote this pixel" in the process. `x`, `y` are pixels of the presented picture
//! (`XCL_PIXEL_HISTORY_SPACE=<w>x<h>`, default 3840x2160). `frames` frames (default 1, 8 at
//! most) are followed, from the first present `s` seconds (default 0) or more after the first one.
//! `XCL_PIXEL_HISTORY_ALSO=<x>,<y>[;<x>,<y>]` adds up to 3 more points.
//!
//! In those frames every draw (direct and indirect) on a direct list copies, before and after
//! itself, the texel at each point of each bound render target into a readback buffer (1×1
//! CopyTextureRegion between a RENDER_TARGET → COPY_SOURCE transition and its way back). A
//! target is followed when it has the present's shape (within 1 %, an eighth of its width at
//! least): the point is mapped by the target's own size (its RTV's mip). `GAP` presents later
//! the values are read back and one line is logged per draw that CHANGED a texel – frame, event,
//! console VS / PS, the target, the value before and after decoded, the pipeline's blend state
//! for that slot – and one line per change between two draws of a list (a dispatch, a clear or
//! a copy in between: the dispatches' CS are named).
//!
//! Formats followed: R8G8B8A8 and B8G8R8A8 (all three types), R16G16B16A16 (float or
//! typeless read as float), R11G11B10_FLOAT, R10G10B10A2, R32 (float or typeless read as float).
//! Other targets, multisampled ones, and depth buffers (a copy of a depth buffer must take its
//! whole subresource) are not followed and counted as such. UAV writes are seen only as a change
//! between two draws.
//!
//! `XCL_PIXEL_HISTORY_CROP=<w>,<h>[,<per frame>]`: a second round of as many frames follows the
//! first, in which the draws whose pipeline changed a point in the first round also copy a
//! `w`×`h` crop of the target around it after themselves; the crops of draws that changed the
//! point are written (`pixel-history/<frame>_<event>_<ps>_p<point>rt<slot>.bmp` in the logs
//! folder, decoded as the target dump does: NaN and infinities white), `per frame` of them at
//! most (default 200).
//!
//! The readback buffers (`XCL_PIXEL_HISTORY_SLOTS` slots of 512 bytes, default 131072: 64 MiB of
//! system memory a round, plus the crops' at most 256 MiB) are kept to the end of the process (a
//! list recorded in a round may run after its readout).
//!
//! Cost: unset, a draw's hooks load one atomic and return, and the hooks at pipeline and view
//! creation check one cached value; nothing is created. Set, outside the followed frames, the same
//! for draws, and each translated graphics pipeline and render target view is noted in a map. In
//! the followed frames, each draw on a direct list records two barriers and one 1×1 copy per
//! followed target and point before itself, and the same after (plus a crop copy in round 2).

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// a copy's place in a readback buffer (D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)
const SLOT: u64 = 512;
/// what a slot holds before a copy reached it
const SENTINEL: u8 = 0xA5;
/// presents between a round's last frame and its readout
const GAP: u64 = 6;
/// frames a round follows, at most
const FRAMES_MOST: u64 = 8;
/// points followed, at most (`XCL_PIXEL_HISTORY` and `_ALSO`)
const POINTS_MOST: usize = 4;
/// crop buffer of a round, at most
const CROP_BYTES_MOST: u64 = 256 << 20;

/// The switches, read once (`config`).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Config {
    /// in the present's pixels
    points: Vec<(u32, u32)>,
    /// seconds after the first present the first round starts
    after: f64,
    /// frames a round follows
    frames: u64,
    /// the present's size the points are given in
    space: (u32, u32),
    /// (width, height, crops written a frame)
    crop: Option<(u32, u32, usize)>,
    /// readback slots of a round
    slots: u32,
}

/// `<a><sep><b>` as two numbers.
fn pair(s: &str, sep: char) -> Option<(u32, u32)> {
    let (a, b) = s.split_once(sep)?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

/// The switches' values (`v`: `XCL_PIXEL_HISTORY`, then `_ALSO`, `_SPACE`, `_CROP`, `_SLOTS`).
fn parse(v: &str, also: Option<&str>, space: Option<&str>, crop: Option<&str>, slots: Option<&str>) -> Result<Config, String> {
    let f: Vec<&str> = v.split(',').map(str::trim).collect();
    if f.len() < 2 || f.len() > 4 {
        return Err("not <x>,<y>[,<s>[,<frames>]]".into());
    }
    let mut points = vec![(f[0].parse().map_err(|_| format!("x {:?} is not a number", f[0]))?, f[1].parse().map_err(|_| format!("y {:?} is not a number", f[1]))?)];
    let after = match f.get(2) {
        None | Some(&"") => 0.0,
        Some(s) => s.parse::<f64>().ok().filter(|s| s.is_finite() && *s >= 0.0).ok_or_else(|| format!("{s:?} is not seconds"))?,
    };
    let frames = match f.get(3) {
        None => 1,
        Some(s) => s.parse::<u64>().map_err(|_| format!("frames {s:?} is not a number"))?.clamp(1, FRAMES_MOST),
    };
    for p in also.unwrap_or("").split(';').map(str::trim).filter(|p| !p.is_empty()) {
        points.push(pair(p, ',').ok_or_else(|| format!("XCL_PIXEL_HISTORY_ALSO point {p:?} is not <x>,<y>"))?);
    }
    points.truncate(POINTS_MOST);
    let space = match space {
        Some(s) => pair(s, 'x').filter(|&(w, h)| w > 0 && h > 0).ok_or_else(|| format!("XCL_PIXEL_HISTORY_SPACE={s:?} is not <w>x<h>"))?,
        None => (3840, 2160),
    };
    if let Some(&(x, y)) = points.iter().find(|&&(x, y)| x >= space.0 || y >= space.1) {
        return Err(format!("point ({x}, {y}) is outside the {}x{} present (XCL_PIXEL_HISTORY_SPACE)", space.0, space.1));
    }
    let crop = match crop {
        None => None,
        Some(c) => {
            let p: Vec<&str> = c.split(',').map(str::trim).collect();
            let n = |s: &str| s.parse::<u32>().ok().filter(|&n| (1..=256).contains(&n));
            match (p.len(), p.first().and_then(|s| n(s)), p.get(1).and_then(|s| n(s))) {
                (2 | 3, Some(w), Some(h)) => Some((w, h, p.get(2).map_or(Some(200), |s| s.parse().ok()).ok_or_else(|| format!("XCL_PIXEL_HISTORY_CROP={c:?}: crops a frame not a number"))?)),
                _ => return Err(format!("XCL_PIXEL_HISTORY_CROP={c:?} is not <w>,<h>[,<per frame>] (1..256)")),
            }
        }
    };
    let slots = match slots {
        Some(s) => s.parse::<u32>().ok().filter(|n| (1024..=1 << 20).contains(n)).ok_or_else(|| format!("XCL_PIXEL_HISTORY_SLOTS={s:?} is not 1024..1048576"))?,
        None => 131072,
    };
    Ok(Config { points, after, frames, space, crop, slots })
}

/// The switches, read and logged once; None when `XCL_PIXEL_HISTORY` is unset or not valid.
pub(super) fn config() -> Option<&'static Config> {
    static C: OnceLock<Option<Config>> = OnceLock::new();
    C.get_or_init(|| {
        let v = std::env::var("XCL_PIXEL_HISTORY").ok()?;
        let e = |k: &str| std::env::var(k).ok();
        match parse(&v, e("XCL_PIXEL_HISTORY_ALSO").as_deref(), e("XCL_PIXEL_HISTORY_SPACE").as_deref(), e("XCL_PIXEL_HISTORY_CROP").as_deref(), e("XCL_PIXEL_HISTORY_SLOTS").as_deref()) {
            Ok(c) => {
                crate::xlog_info!(
                    "D3D12.X: XCL_PIXEL_HISTORY: points {:?} of a {}x{} present, {} frames from {:.1} s after the first present, {} readback slots{}",
                    c.points, c.space.0, c.space.1, c.frames, c.after, c.slots, c.crop.map_or(String::new(), |(w, h, n)| format!(", then {w}x{h} crops ({n} a frame at most)"))
                );
                Some(c)
            }
            Err(e) => {
                crate::xlog_warn!("D3D12.X: XCL_PIXEL_HISTORY={v:?}: {e}: no pixel history");
                None
            }
        }
    })
    .as_ref()
}

/// Whether `XCL_PIXEL_HISTORY` is set (and valid).
pub(super) fn on() -> bool {
    config().is_some()
}

/// Whether translated graphics pipelines keep their console VS / PS hashes (`real::pso_shaders`).
pub(super) fn keeps_shaders() -> bool {
    on() || super::real::skip_ps_on()
}

/// Bytes of a texel of a followed format; None: not followed.
fn texel_bytes(fmt: i32) -> Option<usize> {
    match fmt {
        9 | 10 => Some(8),
        23 | 24 | 26 | 27 | 28 | 29 | 39 | 41 | 87 | 90 | 91 => Some(4),
        _ => None,
    }
}

/// A texel of a followed format as its channels (R, G, B[, A]).
pub(super) fn decode(fmt: i32, t: &[u8]) -> Option<Vec<f32>> {
    if t.len() < texel_bytes(fmt)? {
        return None;
    }
    let w = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
    let half = |i: usize| super::present::half_float(u16::from_le_bytes([t[i], t[i + 1]]));
    let u8s = |i: usize| t[i] as f32 / 255.0;
    Some(match fmt {
        9 | 10 => vec![half(0), half(2), half(4), half(6)],
        23 | 24 => vec![(w & 1023) as f32 / 1023.0, (w >> 10 & 1023) as f32 / 1023.0, (w >> 20 & 1023) as f32 / 1023.0, (w >> 30) as f32 / 3.0],
        26 => vec![super::present::small_float(w & 0x7FF, 6), super::present::small_float(w >> 11 & 0x7FF, 6), super::present::small_float(w >> 22, 5)],
        27..=29 => vec![u8s(0), u8s(1), u8s(2), u8s(3)],
        87 | 90 | 91 => vec![u8s(2), u8s(1), u8s(0), u8s(3)],
        39 | 41 => vec![f32::from_bits(w)],
        _ => return None,
    })
}

/// A texel for the log: its channels decoded, then its raw bytes (high byte first).
fn decoded_text(fmt: i32, t: &[u8]) -> String {
    let raw: String = t.iter().rev().map(|b| format!("{b:02x}")).collect();
    match decode(fmt, t) {
        Some(c) => format!("({}) [{raw}]", c.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(", ")),
        None => format!("[{raw}]"),
    }
}

/// Point `p` of a `space` present in a target of `size`: None when the target has not the
/// present's shape (within 1 %) or is narrower than an eighth of it.
pub(super) fn map_point(p: (u32, u32), space: (u32, u32), size: (u32, u32)) -> Option<(u32, u32)> {
    let ((pw, ph), (tw, th)) = (space, size);
    if pw == 0 || ph == 0 || tw == 0 || th == 0 || p.0 >= pw || p.1 >= ph {
        return None;
    }
    let (a, b) = (tw as u64 * ph as u64, th as u64 * pw as u64);
    if a.abs_diff(b) * 100 > b || tw as u64 * 8 < pw as u64 {
        return None;
    }
    let m = |v: u32, from: u32, to: u32| (((v as u64 * 2 + 1) * to as u64 / (2 * from as u64)) as u32).min(to - 1);
    Some((m(p.0, pw, tw), m(p.1, ph, th)))
}

/// The top-left corner of a `c` crop of a `size` target around `at` (inside the target).
fn crop_origin(at: (u32, u32), c: (u32, u32), size: (u32, u32)) -> ((u32, u32), (u32, u32)) {
    let (w, h) = (c.0.min(size.0), c.1.min(size.1));
    ((at.0.saturating_sub(w / 2).min(size.0 - w), at.1.saturating_sub(h / 2).min(size.1 - h)), (w, h))
}

/// RTV handle → (mip, first array slice) its view names
static RTV_VIEWS: Mutex<Option<HashMap<usize, (u32, u32)>>> = Mutex::new(None);

/// A render target view was made (`real::dev_create_rtv`).
pub(super) unsafe fn note_rtv(handle: usize, desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>) {
    if !on() {
        return;
    }
    let v = desc.map_or((0, 0), |d| match d.ViewDimension {
        D3D12_RTV_DIMENSION_TEXTURE2D => (d.Anonymous.Texture2D.MipSlice, 0),
        D3D12_RTV_DIMENSION_TEXTURE2DARRAY => (d.Anonymous.Texture2DArray.MipSlice, d.Anonymous.Texture2DArray.FirstArraySlice),
        _ => (u32::MAX, 0),
    });
    RTV_VIEWS.lock().unwrap().get_or_insert_with(HashMap::new).insert(handle, v);
}

/// translated graphics pipeline → blend state of each render target slot
static BLENDS: Mutex<Option<HashMap<usize, Vec<String>>>> = Mutex::new(None);

/// A translated graphics pipeline was made (`real::translated_graphics_pso_once`): its blend
/// state, for the change lines.
pub(super) fn note_pipeline(pso: usize, blend: &D3D12_BLEND_DESC) {
    if !on() {
        return;
    }
    let v = (0..8).map(|k| super::targets::blend_text(&blend.RenderTarget[if blend.IndependentBlendEnable.as_bool() { k } else { 0 }])).collect();
    BLENDS.lock().unwrap().get_or_insert_with(HashMap::new).insert(pso, v);
}

/// A readback buffer.
struct Rb(ID3D12Resource);
// (the device's objects are free-threaded)
unsafe impl Send for Rb {}

/// Where a crop copy lands in the crop buffer, and what of the target it holds.
#[derive(Clone, Copy)]
struct Crop {
    offset: u64,
    origin: (u32, u32),
    size: (u32, u32),
    pitch: u32,
}

/// One point in one target of a draw: the slots of its texel before and after the draw.
struct Entry {
    point: u8,
    rt: u8,
    res: usize,
    fmt: i32,
    size: (u32, u32),
    at: (u32, u32),
    sub: u32,
    before: u32,
    after: u32,
    crop: Option<Crop>,
}

/// A draw or dispatch recorded during a round, in its list's order (`index`).
struct Event {
    seq: u64,
    frame: u64,
    list: usize,
    index: u32,
    /// a dispatch (no copies), else a draw
    dispatch: bool,
    indirect: bool,
    pso: usize,
    shaders: (u64, u64),
    entries: Vec<Entry>,
}

/// Targets and copies left out during a round, for its summary line.
#[derive(Default)]
struct Skipped {
    shape: u64,
    format: u64,
    multisampled: u64,
    other: u64,
    slots_full: u64,
    crops_full: u64,
}

/// A round's buffers and events, from its first draw to its readout.
struct Session {
    round: u32,
    rb: Rb,
    /// (buffer, bytes a crop, crops it holds)
    crops: Option<(Rb, u64, u32)>,
    next: u32,
    next_crop: u32,
    events: Vec<Event>,
    index: HashMap<usize, u32>,
    skipped: Skipped,
}

/// the round being recorded (0: none)
static ROUND: AtomicU32 = AtomicU32::new(0);
/// the frame being recorded (PresentX count)
static FRAME: AtomicU64 = AtomicU64::new(0);
static SEQ: AtomicU64 = AtomicU64::new(0);
static SESSION: Mutex<Option<Session>> = Mutex::new(None);
/// the pipelines whose draws take crops in round 2
static CROP_PSOS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
/// readback buffers of past rounds: kept, a list of theirs may still run
static RETIRED: Mutex<Vec<Rb>> = Mutex::new(Vec::new());

/// A readback buffer of `bytes`, in COPY_DEST; `fill`: every byte `SENTINEL`.
unsafe fn readback(dev: &ID3D12Device, bytes: u64, fill: bool) -> Option<Rb> {
    let mut rb: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
        &mut rb,
    )
    .ok()?;
    let rb = rb?;
    if fill {
        let mut p: *mut c_void = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).ok()?;
        if p.is_null() {
            return None;
        }
        std::ptr::write_bytes(p as *mut u8, SENTINEL, bytes as usize);
        rb.Unmap(0, None);
    }
    Some(Rb(rb))
}

/// Round `round`'s session, its buffers made on `list`'s device.
unsafe fn new_session(c: &Config, round: u32, list: &ID3D12GraphicsCommandList) -> Option<Session> {
    let mut dev: Option<ID3D12Device> = None;
    list.GetDevice(&mut dev).ok()?;
    let dev = dev?;
    let rb = readback(&dev, c.slots as u64 * SLOT, true)?;
    let crops = match (round, c.crop) {
        (2, Some((w, h, per_frame))) => {
            let each = ((w as u64 * 8).next_multiple_of(256) * h as u64).next_multiple_of(SLOT);
            let n = ((per_frame as u64 * 4).max(64) * c.frames * c.points.len() as u64).min(CROP_BYTES_MOST / each).max(1);
            readback(&dev, n * each, false).map(|b| (b, each, n as u32))
        }
        _ => None,
    };
    crate::xlog_info!("D3D12.X: pixel history: round {round} records from frame {} ({} slots{})", FRAME.load(Ordering::Relaxed), c.slots,
        crops.as_ref().map_or(String::new(), |(_, each, n)| format!(", {n} crops of {each} bytes")));
    Some(Session { round, rb, crops, next: 0, next_crop: 0, events: Vec::new(), index: HashMap::new(), skipped: Skipped::default() })
}

/// A legacy transition of one subresource (the resource not AddRef'd).
unsafe fn transition(res: &ID3D12Resource, sub: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(res), Subresource: sub, StateBefore: before, StateAfter: after }),
        },
    }
}

/// A target followed by a draw: the resource (AddRef'd) and where its point is.
pub(super) struct Target {
    res: ID3D12Resource,
    point: u8,
    rt: u8,
    fmt: i32,
    size: (u32, u32),
    at: (u32, u32),
    sub: u32,
}

/// Copies of `at` (1×1, or a `crop`) of each target into `rb`, at `offsets`, all inside one
/// RENDER_TARGET → COPY_SOURCE → RENDER_TARGET pair of barriers.
unsafe fn copy_texels(list: &ID3D12GraphicsCommandList, rb: &ID3D12Resource, targets: &[(&Target, u64, Option<Crop>)]) {
    if targets.is_empty() {
        return;
    }
    let to: Vec<_> = targets.iter().map(|(t, _, _)| transition(&t.res, t.sub, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)).collect();
    list.ResourceBarrier(&to);
    for (t, offset, crop) in targets {
        let ((x, y), (w, h), pitch) = match crop {
            Some(c) => (c.origin, c.size, c.pitch),
            None => (t.at, (1, 1), 256),
        };
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(rb),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: *offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(t.fmt), Width: w, Height: h, Depth: 1, RowPitch: pitch },
                },
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&t.res), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: t.sub } };
        let b = D3D12_BOX { left: x, top: y, front: 0, right: x + w, bottom: y + h, back: 1 };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, Some(&b));
    }
    let back: Vec<_> = targets.iter().map(|(t, _, _)| transition(&t.res, t.sub, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)).collect();
    list.ResourceBarrier(&back);
}

/// The targets bound on `this` that `c`'s points fall in, and counts of those left out.
unsafe fn bound_targets(this: *mut c_void, c: &Config, skipped: &mut Skipped) -> Vec<Target> {
    let mut out = Vec::new();
    let views = RTV_VIEWS.lock().unwrap().as_ref().map(|m| super::list_x::bound_render_targets(this).into_iter().map(|h| (h, m.get(&h).copied().unwrap_or((0, 0)))).collect::<Vec<_>>()).unwrap_or_default();
    for (k, (h, (mip, slice))) in views.into_iter().enumerate() {
        let Some(r) = super::present::rtv_resource(h) else { continue };
        let Some(res) = ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).cloned() else { continue };
        let d = res.GetDesc();
        if d.SampleDesc.Count > 1 {
            skipped.multisampled += 1;
            continue;
        }
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || mip == u32::MAX || mip >= d.MipLevels as u32 || slice >= d.DepthOrArraySize as u32 {
            skipped.other += 1;
            continue;
        }
        if texel_bytes(d.Format.0).is_none() {
            skipped.format += 1;
            continue;
        }
        let size = (((d.Width >> mip) as u32).max(1), (d.Height >> mip).max(1));
        for (p, &pt) in c.points.iter().enumerate() {
            match map_point(pt, c.space, size) {
                Some(at) => out.push(Target { res: res.clone(), point: p as u8, rt: k as u8, fmt: d.Format.0, size, at, sub: mip + slice * d.MipLevels as u32 }),
                None => skipped.shape += 1,
            }
        }
    }
    out
}

/// What `before` copied, for `after`.
pub(super) struct Pending {
    round: u32,
    pso: usize,
    indirect: bool,
    targets: Vec<(Target, u32)>,
}

/// The next event's place in `list` (1, 2, …).
fn next_index(s: &mut Session, list: usize) -> u32 {
    let i = s.index.entry(list).or_default();
    *i += 1;
    *i
}

/// Before a draw on `this` with pipeline `pso` (the title's or the one it resolves to): the
/// texels of its targets, while a round records. None (nothing done) otherwise.
pub(super) unsafe fn before(this: *mut c_void, list: &ID3D12GraphicsCommandList, pso: usize, indirect: bool) -> Option<Pending> {
    let round = ROUND.load(Ordering::Relaxed);
    if round == 0 {
        return None;
    }
    let c = config()?;
    if list.GetType() != D3D12_COMMAND_LIST_TYPE_DIRECT {
        return None;
    }
    let mut g = SESSION.lock().unwrap();
    if g.as_ref().is_none_or(|s| s.round != round) {
        if let Some(old) = g.take() {
            RETIRED.lock().unwrap().push(old.rb);
        }
        *g = Some(new_session(c, round, list).or_else(|| {
            crate::xlog_warn!("D3D12.X: pixel history: no readback buffer – off");
            ROUND.store(0, Ordering::Relaxed);
            None
        })?);
    }
    let s = g.as_mut()?;
    let targets = bound_targets(this, c, &mut s.skipped);
    if targets.is_empty() {
        return Some(Pending { round, pso, indirect, targets: Vec::new() });
    }
    if s.next as usize + 2 * targets.len() > c.slots as usize {
        s.skipped.slots_full += targets.len() as u64;
        return Some(Pending { round, pso, indirect, targets: Vec::new() });
    }
    let first = s.next;
    s.next += targets.len() as u32;
    let copies: Vec<_> = targets.iter().enumerate().map(|(k, t)| (t, (first + k as u32) as u64 * SLOT, None)).collect();
    copy_texels(list, &s.rb.0, &copies);
    drop(copies);
    Some(Pending { round, pso, indirect, targets: targets.into_iter().enumerate().map(|(k, t)| (t, first + k as u32)).collect() })
}

/// After the draw `before` saw: its targets' texels again (and crops in round 2), noted as an event.
pub(super) unsafe fn after(this: *mut c_void, list: &ID3D12GraphicsCommandList, p: Option<Pending>) {
    let Some(p) = p else { return };
    let Some(c) = config() else { return };
    let mut g = SESSION.lock().unwrap();
    let Some(s) = g.as_mut().filter(|s| s.round == p.round) else { return };
    let key = super::pso_async::resolve(p.pso);
    let shaders = super::real::pso_shaders(key).or_else(|| super::real::pso_shaders(p.pso)).unwrap_or((0, 0));
    let crop_this = s.crops.is_some() && CROP_PSOS.lock().unwrap().as_ref().is_some_and(|m| m.contains(&key));
    let mut entries = Vec::new();
    if !p.targets.is_empty() && s.next as usize + p.targets.len() <= c.slots as usize {
        let first = s.next;
        s.next += p.targets.len() as u32;
        let mut copies = Vec::new();
        let mut crops = Vec::new();
        for (k, (t, b)) in p.targets.iter().enumerate() {
            let after = first + k as u32;
            copies.push((t, after as u64 * SLOT, None));
            let mut crop = None;
            if let (true, Some((w, h, _)), Some((_, each, n))) = (crop_this, c.crop, s.crops.as_ref()) {
                if s.next_crop < *n {
                    let (origin, size) = crop_origin(t.at, (w, h), t.size);
                    let pitch = (size.0 as u64 * texel_bytes(t.fmt).unwrap_or(8) as u64).next_multiple_of(256) as u32;
                    crop = Some(Crop { offset: s.next_crop as u64 * each, origin, size, pitch });
                    s.next_crop += 1;
                    crops.push((t, crop.unwrap().offset, crop));
                } else {
                    s.skipped.crops_full += 1;
                }
            }
            entries.push(Entry { point: t.point, rt: t.rt, res: t.res.as_raw() as usize, fmt: t.fmt, size: t.size, at: t.at, sub: t.sub, before: *b, after, crop });
        }
        copy_texels(list, &s.rb.0, &copies);
        if let Some((crb, _, _)) = s.crops.as_ref() {
            copy_texels(list, &crb.0, &crops);
        }
    } else if !p.targets.is_empty() {
        s.skipped.slots_full += p.targets.len() as u64;
    }
    let index = next_index(s, this as usize);
    s.events.push(Event { seq: SEQ.fetch_add(1, Ordering::Relaxed), frame: FRAME.load(Ordering::Relaxed), list: this as usize, index, dispatch: false, indirect: p.indirect, pso: key, shaders, entries });
}

/// A dispatch on `this` with pipeline `pso`: an event of the list (no copies).
pub(super) fn note_dispatch(this: *mut c_void, pso: usize) {
    let round = ROUND.load(Ordering::Relaxed);
    if round == 0 {
        return;
    }
    let mut g = SESSION.lock().unwrap();
    let Some(s) = g.as_mut().filter(|s| s.round == round) else { return };
    let shaders = super::real::pso_shaders(pso).unwrap_or((0, 0));
    let index = next_index(s, this as usize);
    s.events.push(Event { seq: SEQ.fetch_add(1, Ordering::Relaxed), frame: FRAME.load(Ordering::Relaxed), list: this as usize, index, dispatch: true, indirect: false, pso, shaders, entries: Vec::new() });
}

/// Where the history is, moved on at each present.
#[derive(Debug, PartialEq)]
enum Phase {
    /// before the first round
    Wait,
    /// a round records draws until that present
    Record { round: u32, until: u64 },
    /// a round's lists run; read out at that present
    Drain { round: u32, at: u64 },
    Done,
}

/// The presents' clock: the first present and where the history is.
struct Clock {
    t0: Instant,
    phase: Phase,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);

/// The title presented (`present::present_x_frame`; `frames` presents so far).
pub(super) fn frame_end(frames: u64) {
    let Some(c) = config() else { return };
    FRAME.store(frames, Ordering::Relaxed);
    let mut g = CLOCK.lock().unwrap();
    let k = g.get_or_insert_with(|| Clock { t0: Instant::now(), phase: Phase::Wait });
    let since = k.t0.elapsed().as_secs_f64();
    match k.phase {
        Phase::Wait => {
            if since >= c.after {
                crate::xlog_info!("D3D12.X: pixel history: frames {frames}..{} at {since:.1} s after the first present, points {:?} of a {}x{} present", frames + c.frames - 1, c.points, c.space.0, c.space.1);
                k.phase = Phase::Record { round: 1, until: frames + c.frames };
                ROUND.store(1, Ordering::Relaxed);
            }
        }
        Phase::Record { round, until } if frames >= until => {
            ROUND.store(0, Ordering::Relaxed);
            k.phase = Phase::Drain { round, at: frames + GAP };
        }
        Phase::Drain { round, at } if frames >= at => {
            let session = SESSION.lock().unwrap().take();
            let changed = session.map(|s| unsafe { read_out(c, s) }).unwrap_or_default();
            if round == 1 && c.crop.is_some() && !changed.is_empty() {
                *CROP_PSOS.lock().unwrap() = Some(changed);
                k.phase = Phase::Record { round: 2, until: frames + c.frames };
                ROUND.store(2, Ordering::Relaxed);
            } else {
                k.phase = Phase::Done;
            }
        }
        _ => {}
    }
}

/// Whether no copy reached these bytes (their list had not run at the readout).
fn is_sentinel(b: &[u8]) -> bool {
    b.iter().all(|&x| x == SENTINEL)
}

/// Logs a round's changes, `GAP` presents after its last frame (copies whose list had not run
/// yet are counted, not read); returns the pipelines that changed a point.
unsafe fn read_out(c: &Config, mut s: Session) -> HashSet<usize> {
    let mut changed_psos = HashSet::new();
    let mut p: *mut c_void = std::ptr::null_mut();
    if s.rb.0.Map(0, None, Some(&mut p)).is_err() || p.is_null() {
        crate::xlog_warn!("D3D12.X: pixel history: round {} not read (Map failed)", s.round);
        RETIRED.lock().unwrap().push(s.rb);
        return changed_psos;
    }
    let mut cp: *mut c_void = std::ptr::null_mut();
    let crop_mem = s.crops.as_ref().and_then(|(b, _, _)| (b.0.Map(0, None, Some(&mut cp)).is_ok() && !cp.is_null()).then_some(cp as *const u8));
    let texel = |slot: u32, n: usize| std::slice::from_raw_parts((p as *const u8).add(slot as usize * SLOT as usize), n);
    s.events.sort_by_key(|e| (e.frame, e.list, e.index));
    let blends = BLENDS.lock().unwrap();
    let dir = crate::state::boot().map(|b| b.logs_dir().join("pixel-history"));
    let (mut changes, mut between, mut unwritten, mut written) = (0u64, 0u64, 0u64, 0u64);
    let mut crops_in_frame: HashMap<u64, usize> = HashMap::new();
    let mut mapped: HashSet<(u8, usize, u32)> = HashSet::new();
    // per list: dispatches (index, cs); per (list, point, target, subresource): the last value after a draw
    let mut dispatches: HashMap<usize, Vec<(u32, u64)>> = HashMap::new();
    let mut last: HashMap<(usize, u8, usize, u32), (u32, u64, Vec<u8>)> = HashMap::new();
    let r = s.round;
    for e in &s.events {
        if e.dispatch {
            dispatches.entry(e.list).or_default().push((e.index, e.shaders.0));
            continue;
        }
        for t in &e.entries {
            let n = texel_bytes(t.fmt).unwrap_or(4);
            if mapped.insert((t.point, t.res, t.sub)) {
                crate::xlog_info!("D3D12.X: pixel history r{r}: point {} {:?} -> target {:#x} sub {} {}x{} format {} at ({}, {})", t.point, c.points[t.point as usize], t.res, t.sub, t.size.0, t.size.1, t.fmt, t.at.0, t.at.1);
            }
            let (b, a) = (texel(t.before, n), texel(t.after, n));
            if is_sentinel(b) || is_sentinel(a) {
                unwritten += 1;
                continue;
            }
            let key = (e.list, t.point, t.res, t.sub);
            if let Some((li, lseq, lv)) = last.get(&key) {
                if lv.as_slice() != b {
                    between += 1;
                    let cs: Vec<String> = dispatches.get(&e.list).map(|d| d.iter().filter(|(i, _)| i > li && *i < e.index).take(8).map(|(i, cs)| format!("#{i} cs {cs:016x}")).collect()).unwrap_or_default();
                    crate::xlog_info!(
                        "D3D12.X: pixel history r{r}: f{} list {:#x} p{} rt{} {}x{} fmt {}: changed BETWEEN draws #{li} (ev {lseq}) and #{} (ev {}): {} -> {}; dispatches between: {}",
                        e.frame, e.list, t.point, t.rt, t.size.0, t.size.1, t.fmt, e.index, e.seq, decoded_text(t.fmt, lv), decoded_text(t.fmt, b), if cs.is_empty() { "none (a clear, a copy or a resolve)".into() } else { cs.join(", ") }
                    );
                }
            }
            last.insert(key, (e.index, e.seq, a.to_vec()));
            if a == b {
                continue;
            }
            changes += 1;
            changed_psos.insert(e.pso);
            let blend = blends.as_ref().and_then(|m| m.get(&e.pso)).and_then(|v| v.get(t.rt as usize)).map_or("blend not known", |s| s.as_str());
            crate::xlog_info!(
                "D3D12.X: pixel history r{r}: f{} ev {} list {:#x} #{} {}draw vs {:016x} ps {:016x} pso {:#x} p{} rt{} {}x{} fmt {} at ({}, {}): {} -> {}; {blend}",
                e.frame, e.seq, e.list, e.index, if e.indirect { "indirect " } else { "" }, e.shaders.0, e.shaders.1, e.pso, t.point, t.rt, t.size.0, t.size.1, t.fmt, t.at.0, t.at.1, decoded_text(t.fmt, b), decoded_text(t.fmt, a)
            );
            if let (Some(cr), Some(mem), Some(dir), Some((_, _, per_frame))) = (t.crop, crop_mem, dir.as_ref(), c.crop) {
                let k = crops_in_frame.entry(e.frame).or_default();
                if *k < per_frame {
                    *k += 1;
                    let _ = std::fs::create_dir_all(dir);
                    let path = dir.join(format!("{}_{}_{:016x}_p{}rt{}.bmp", e.frame, e.seq, e.shaders.1, t.point, t.rt));
                    if std::fs::write(&path, crop_bmp(mem.add(cr.offset as usize), cr, t.fmt)).is_ok() {
                        written += 1;
                    }
                } else if *k == per_frame {
                    *k += 1;
                    crate::xlog_warn!("D3D12.X: pixel history r{r}: {per_frame} crops written for frame {}: no more for it", e.frame);
                }
            }
        }
    }
    drop(blends);
    if crop_mem.is_some() {
        if let Some((b, _, _)) = s.crops.as_ref() {
            b.0.Unmap(0, None);
        }
    }
    s.rb.0.Unmap(0, None);
    let k = &s.skipped;
    crate::xlog_info!(
        "D3D12.X: pixel history r{r} done: {} events ({} draws), {} slots used; {changes} changes by draws, {between} between draws, {unwritten} copies not done (list not run yet); targets not followed: {} by shape, {} by format, {} multisampled, {} other; {} slots full, {} crops full; {written} crops written{}",
        s.events.len(), s.events.iter().filter(|e| !e.dispatch).count(), s.next, k.shape, k.format, k.multisampled, k.other, k.slots_full, k.crops_full, dir.map_or(String::new(), |d| format!(" to {}", d.display()))
    );
    RETIRED.lock().unwrap().push(s.rb);
    if let Some((b, _, _)) = s.crops {
        RETIRED.lock().unwrap().push(b);
    }
    changed_psos
}

/// A crop as a 24-bit BMP (rows bottom up), decoded as the target dump does.
unsafe fn crop_bmp(mem: *const u8, c: Crop, fmt: i32) -> Vec<u8> {
    let (w, h) = (c.size.0 as usize, c.size.1 as usize);
    let n = texel_bytes(fmt).unwrap_or(4);
    let row = (w * 3).div_ceil(4) * 4;
    let mut bmp = Vec::with_capacity(54 + row * h);
    bmp.extend_from_slice(b"BM");
    for v in [(54 + row * h) as u32, 0, 54, 40, w as u32, h as u32] {
        bmp.extend_from_slice(&v.to_le_bytes());
    }
    bmp.extend_from_slice(&1u16.to_le_bytes());
    bmp.extend_from_slice(&24u16.to_le_bytes());
    bmp.extend_from_slice(&[0; 24]);
    for y in (0..h).rev() {
        let start = bmp.len();
        for x in 0..w {
            let t = std::slice::from_raw_parts(mem.add(y * c.pitch as usize + x * n), n);
            let rgb = super::present::texel_rgb(DXGI_FORMAT(fmt), t).unwrap_or([0; 3]);
            bmp.extend_from_slice(&[rgb[2], rgb[1], rgb[0]]);
        }
        bmp.resize(start + row, 0);
    }
    bmp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_history_settings_parse() {
        let c = parse("1900,700,125.5,2", Some("2000,500; 10,20"), None, Some("64,64"), None).unwrap();
        assert_eq!(c.points, vec![(1900, 700), (2000, 500), (10, 20)]);
        assert_eq!((c.after, c.frames, c.space, c.crop, c.slots), (125.5, 2, (3840, 2160), Some((64, 64, 200)), 131072));
        let c = parse("5,6,265", None, Some("2560x1440"), None, Some("4096")).unwrap();
        assert_eq!((c.after, c.frames, c.space, c.crop, c.slots), (265.0, 1, (2560, 1440), None, 4096));
        assert_eq!(parse("1,2", None, None, None, None).unwrap().after, 0.0);
        assert_eq!(parse("1,2,0,99", None, None, None, None).unwrap().frames, FRAMES_MOST);
        for bad in ["", "1", "a,2", "1,2,x", "1,2,w125", "1,2,-1", "1,2,inf", "1,2,3,4,5", "4000,10"] {
            assert!(parse(bad, None, None, None, None).is_err(), "{bad:?}");
        }
        assert!(parse("1,2", None, None, Some("0,64"), None).is_err());
        assert!(parse("1,2", None, Some("3840"), None, None).is_err());
    }

    #[test]
    fn unset_pixel_history_changes_nothing() {
        // (the tests run without XCL_PIXEL_HISTORY: no round, no session, and a draw's hooks do
        // nothing – not even look at the list, a dangling pointer here)
        assert!(std::env::var_os("XCL_PIXEL_HISTORY").is_none() && std::env::var_os("XCL_SKIP_PS").is_none());
        assert!(!on() && !keeps_shaders());
        frame_end(1);
        assert_eq!(ROUND.load(Ordering::Relaxed), 0);
        note_dispatch(8 as *mut c_void, 0);
        unsafe {
            let bogus = std::mem::ManuallyDrop::new(ID3D12GraphicsCommandList::from_raw(8 as *mut c_void));
            assert!(before(8 as *mut c_void, &bogus, 0, false).is_none());
            after(8 as *mut c_void, &bogus, None);
            note_rtv(1, None);
        }
        note_pipeline(1, &D3D12_BLEND_DESC::default());
        assert!(SESSION.lock().unwrap().is_none() && RTV_VIEWS.lock().unwrap().is_none() && BLENDS.lock().unwrap().is_none());
        assert!(CLOCK.lock().unwrap().is_none());
    }

    #[test]
    fn points_map_by_each_targets_own_size() {
        let s = (3840, 2160);
        assert_eq!(map_point((1900, 700), s, (3840, 2160)), Some((1900, 700)));
        assert_eq!(map_point((1900, 700), s, (1920, 1080)), Some((950, 350)));
        assert_eq!(map_point((3839, 2159), s, (960, 540)), Some((959, 539)));
        assert_eq!(map_point((1900, 700), s, (2560, 1440)), Some((1267, 467)));
        // another shape (a shadow map, a cube face) or a tiny target: not followed
        assert_eq!(map_point((1900, 700), s, (2048, 2048)), None);
        assert_eq!(map_point((1900, 700), s, (240, 135)), None);
        assert_eq!(map_point((1900, 700), s, (480, 270)), Some((237, 87)));
        assert_eq!(crop_origin((2, 1000), (64, 64), (3840, 2160)), ((0, 968), (64, 64)));
        assert_eq!(crop_origin((3839, 2159), (64, 64), (3840, 2160)), ((3776, 2096), (64, 64)));
        assert_eq!(crop_origin((10, 10), (64, 64), (32, 16)), ((0, 0), (32, 16)));
    }

    #[test]
    fn followed_formats_decode_and_others_fail_closed() {
        assert_eq!(decode(28, &[255, 0, 51, 255]), Some(vec![1.0, 0.0, 0.2, 1.0]));
        assert_eq!(decode(87, &[255, 0, 51, 0]), Some(vec![0.2, 0.0, 1.0, 0.0]));
        // RGBA16F: 1.0, -2.0, 0.5, NaN
        let t: Vec<u8> = [0x3C00u16, 0xC000, 0x3800, 0x7E00].iter().flat_map(|h| h.to_le_bytes()).collect();
        let v = decode(10, &t).unwrap();
        assert_eq!(&v[..3], &[1.0, -2.0, 0.5]);
        assert!(v[3].is_nan());
        assert_eq!(decode(41, &1.5f32.to_le_bytes()), Some(vec![1.5]));
        assert_eq!(decode(24, &(1023u32 | 3 << 30).to_le_bytes()), Some(vec![1.0, 0.0, 0.0, 1.0]));
        // R11G11B10: 1.0 in R (exponent 15, mantissa 0)
        assert_eq!(decode(26, &(15u32 << 6).to_le_bytes()).unwrap()[0], 1.0);
        for f in [0, 2, 16, 40, 45, 49, 61] {
            assert_eq!(decode(f, &[0; 16]), None, "format {f}");
            assert_eq!(texel_bytes(f), None);
        }
        assert!(decoded_text(10, &t).contains("NaN"));
    }

    /// The default adapter's device, else WARP's; None (skipped) where there is neither.
    unsafe fn test_device() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        let warp_only = crate::gpu::adapter::Selector::from_env_or("auto") == crate::gpu::adapter::Selector::Warp;
        let mut dev: Option<ID3D12Device> = None;
        if warp_only || D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            dev = None;
            if let Ok(warp) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) {
                let _ = D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev);
            }
        }
        if dev.is_none() {
            crate::gpu::recomp::runner::skip_test("no D3D12 device");
        }
        dev
    }

    /// A target texel copied before and after a "draw" (a clear) between the barriers the
    /// history records reads back as both values; a crop around it holds the new value.
    #[test]
    fn gpu_a_targets_texel_is_read_before_and_after_a_draw() {
        unsafe {
            let Some(dev) = test_device() else { return };
            let fmt = 10;
            let (w, h) = (480u32, 270u32);
            let mut rt: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: w as u64,
                    Height: h,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT(fmt),
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut rt,
            )
            .unwrap();
            let rt = rt.unwrap();
            let heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() }).unwrap();
            let rtv = heap.GetCPUDescriptorHandleForHeapStart();
            dev.CreateRenderTargetView(&rt, None, rtv);
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let rb = readback(&dev, 4 * SLOT + 64 * 1024, true).unwrap();
            let at = map_point((1900, 700), (3840, 2160), (w, h)).unwrap();
            let t = Target { res: rt.clone(), point: 0, rt: 0, fmt, size: (w, h), at, sub: 0 };
            list.ClearRenderTargetView(rtv, &[0.25, 0.5, 0.75, 1.0], None);
            copy_texels(&list, &rb.0, &[(&t, 0, None)]);
            list.ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 0.5], None);
            let (origin, size) = crop_origin(at, (16, 8), (w, h));
            let crop = Crop { offset: 4 * SLOT, origin, size, pitch: 256 };
            copy_texels(&list, &rb.0, &[(&t, SLOT, None), (&t, crop.offset, Some(crop))]);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            let mut p: *mut c_void = std::ptr::null_mut();
            rb.0.Map(0, None, Some(&mut p)).unwrap();
            let read = |off: usize| std::slice::from_raw_parts((p as *const u8).add(off), 8).to_vec();
            assert_eq!(decode(fmt, &read(0)), Some(vec![0.25, 0.5, 0.75, 1.0]));
            assert_eq!(decode(fmt, &read(SLOT as usize)), Some(vec![0.0, 0.0, 0.0, 0.5]));
            // a slot no copy reached is still the sentinel
            assert!(is_sentinel(&read(2 * SLOT as usize)));
            let corner = (size.1 as usize - 1) * 256 + (size.0 as usize - 1) * 8;
            assert_eq!(decode(fmt, &read(crop.offset as usize + corner)), Some(vec![0.0, 0.0, 0.0, 0.5]));
            let bmp = crop_bmp((p as *const u8).add(crop.offset as usize), crop, fmt);
            assert_eq!(bmp.len(), 54 + (16 * 3) * 8);
            rb.0.Unmap(0, None);
        }
    }
}
