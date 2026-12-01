//! What a ray traversal of the title's acceleration structures reads, asked of the GPU views.
//!
//! The title's shaders walk a top level from its root, jump through each instance node into a
//! bottom level by address and read parent pointers on the way back (`bvh`); only the view of
//! the top level is ever made. So the structures are walked on the CPU side of the views
//! (`bvh::walk_scene`) and every tile reached is asked for (`view_want::want`): when the view is
//! made, and again – once a frame at most – after the CPU wrote a tile a walk read.

use super::view_want::{self, Path};
use crate::gpu::bvh;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

/// top levels kept (the one walked least lately goes)
const TOPS: usize = 64;
/// bottom levels kept: past it all are forgotten (walked again with the next top level)
const BOTTOMS: usize = 1 << 16;
/// top levels walked again a frame
const A_FRAME: usize = 2;
const TILE: u64 = bvh::WALK_TILE;

struct Top {
    va: u64,
    /// tiles of its own walk, and the CPU tiles they show
    tiles: Vec<(u64, u64)>,
    cpu: Vec<u64>,
    referenced: Vec<u64>,
    stale: bool,
    walking: bool,
    /// the frame of its last walk, and `view_want::generation` then
    frame: u64,
    gen: (u64, u64),
}

struct Bottom {
    tiles: Vec<(u64, u64)>,
    cpu: Vec<u64>,
    nodes: u64,
    stale: bool,
}

#[derive(Default)]
struct Reg {
    tops: Vec<Top>,
    bottoms: HashMap<u64, Bottom>,
    /// CPU tile (index) → the structures walked there (top level: address, bottom level: | 1)
    watch: HashMap<u64, Vec<u64>>,
    frame: u64,
    bottoms_stale: bool,
    /// writes found where a walk read (`mark_written`), so far
    writes: u64,
}

static REG: LazyLock<Mutex<Reg>> = LazyLock::new(Default::default);
/// whether `Reg::watch` has a tile
static WATCHING: AtomicBool = AtomicBool::new(false);

fn with<R>(f: impl FnOnce(&mut Reg) -> R) -> R {
    f(&mut REG.lock().unwrap_or_else(|e| e.into_inner()))
}

/// `XCL_BVH_WALK=0`: no walk, only the 64 KiB at a structure's address (as before)
fn on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        let on = std::env::var("XCL_BVH_WALK").map_or(true, |v| v.trim() != "0");
        if !on {
            crate::xlog_info!("D3D12.X: XCL_BVH_WALK=0: acceleration structures are asked for 64 KiB from their address only");
        }
        on
    });
    *ON && super::bind::view_span().1 != 0
}

/// The title's bytes behind GPU address `va` (its CPU view), false when any cannot be read (a
/// page not committed, or decommitted while read: the kernel's copy fails, nothing faults).
fn read_title(va: u64, out: &mut [u8]) -> bool {
    let Some(c) = view_want::cpu_run(va, out.len() as u64) else { return false };
    unsafe { crate::hle::dstorage::read_own(c as usize, out.as_mut_ptr(), out.len()) }
}

/// XboxBvhBuilder's DecompressHeader, the first program of a rehydration (19 constants, then UAV
/// u0 the compressed structure, u1 its destination)
const DECOMPRESS_HEADER: u64 = 0x999c_5fa5_f4f5_d83c;
/// the most a rehydration is asked for (the game's largest streamed bottom level: 3.75 MiB)
const REHYDRATED_MOST: u64 = 64 << 20;

/// A dispatch of pipeline `pso` with root arguments `args` on its way to the GPU: when it is a
/// rehydration's DecompressHeader with its destination in a GPU view, the destination's tiles
/// up to its root node are asked for. A retail title rehydrates the bottom levels it streams in
/// place there (a retail title: destination = source), and the passes after DecompressHeader (Leaf,
/// Box16, Box32Rehydration) write all of the structure. Their root views name only its address,
/// which asks for 64 KiB (`bind::ROOT_VIEW_BYTES`): the rest had no video memory when they ran,
/// their writes there were lost, and those tiles showed the streamed bytes once something asked
/// for them – the structure's own nodes, as a top level's build and a ray read them, were not
/// the rehydration. The root node is laid out last, so its tile ends the structure. The size
/// is read from the streamed (compressed) header, at its CPU view.
///
/// Returns the range, which the caller has come back to the CPU view after the list (the
/// rehydration is the GPU's only: the CPU view kept the streamed bytes, and every later fill of
/// a tile from it – one given back and asked for again, linked again by a page mapping – put
/// them back over the rehydrated structure, as an upload of a chunk found changed did).
pub fn rehydration(pso: usize, args: &[u8]) -> Option<(u64, u64)> {
    let dest = args.get(84..92).map(|b| u64::from_le_bytes(b.try_into().unwrap()))?;
    if !view_want::is_view(dest) {
        return None;
    }
    if super::real::pso_shaders(pso).map(|s| s.0) != Some(DECOMPRESS_HEADER) {
        return None;
    }
    let source = args.get(76..84).map_or(dest, |b| u64::from_le_bytes(b.try_into().unwrap()));
    let mut h = [0u8; 64];
    if !read_title(source, &mut h) {
        return None;
    }
    let word = |at: usize| u32::from_le_bytes(h[at..at + 4].try_into().unwrap());
    // (a compressed structure: word 0 bit 24, which DecompressHeader clears)
    if word(0) & 0x0100_0000 == 0 {
        return None;
    }
    let len = ((u64::from(word(0x30) & 0x3FFF_FFFF) & !7) << 3) + 128;
    if len > REHYDRATED_MOST {
        return None;
    }
    view_want::want(Path::Bvh, dest, len);
    Some((dest, len))
}

/// XboxBvhBuilder's LeafRehydration, the pass that writes a rehydration's triangles: it reads
/// them through per-geometry records at the 64-bit pointer at byte 92 of its arguments
const LEAF_REHYDRATION: u64 = 0x44d8_32b4_bdbd_5ef8;
/// one of those records: a D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC (transform, index and
/// vertex formats, counts, index buffer, vertex buffer and stride), as the program reads it
/// (+0 / +8 / +12 / +24 / +32 / +40, a V# of stride 48)
const RECORD: usize = 48;
/// records looked at for a dispatch, at most
const RECORDS_MOST: usize = 1024;
/// the most of one vertex or index buffer asked for
const INPUT_MOST: u64 = 64 << 20;

/// The GPU memory one of LeafRehydration's records names: (address, bytes) of its transform,
/// index buffer and vertex buffer (no address: 0). None: not a geometry's record (the records end
/// before it: no vertex buffer, stride or vertices).
fn record_inputs(r: &[u8]) -> Option<[(u64, u64); 3]> {
    let word = |at: usize| u32::from_le_bytes(r[at..at + 4].try_into().unwrap());
    let quad = |at: usize| u64::from_le_bytes(r[at..at + 8].try_into().unwrap());
    let (index_format, index_count, vertex_count) = (word(8), u64::from(word(16)), u64::from(word(20)));
    let (vertices, stride) = (quad(32), u64::from(word(40) & 0x7fff));
    if vertices == 0 || stride == 0 || vertex_count == 0 {
        return None;
    }
    // (R16_UINT 2 bytes an index, R32_UINT 4; another format – the packed one, 53 – takes less
    // than 4 an index)
    let index_bytes = if quad(24) == 0 || index_format == 0 { 0 } else if index_format == 57 { 2 * index_count } else { 4 * index_count };
    let transform = quad(0);
    Some([(transform, if transform == 0 { 0 } else { 48 }), (quad(24), index_bytes.min(INPUT_MOST)), (vertices, (stride * vertex_count).min(INPUT_MOST))])
}

/// A dispatch of pipeline `pso` with root arguments `args` on its way to the GPU: when it is a
/// rehydration's LeafRehydration, the vertex buffers, index buffers and transforms its
/// per-geometry records name in a GPU view are asked for. The console builder's rehydration takes
/// a structure's triangles from its geometries' vertex buffers (the streamed bottom level holds
/// their indices only): a streamed mesh's buffers lie in a GPU view, and no path asked for their
/// tiles when they are named only there – LeafRehydration read zeros (no video memory) or the
/// part another ask had covered, and wrote triangles with corners at the mesh's origin, which rays
/// hit centimetres from where they start. The records are the builder's copy of the geometries in
/// its own upload memory, read on the CPU; they end at the first that names no vertices.
/// Returns how many ranges were asked for.
pub fn rehydration_inputs(pso: usize, args: &[u8]) -> usize {
    let Some(at) = args.get(92..100).map(|b| u64::from_le_bytes(b.try_into().unwrap())) else { return 0 };
    if at == 0 || super::real::pso_shaders(pso).map(|s| s.0) != Some(LEAF_REHYDRATION) {
        return 0;
    }
    // (the builder's upload memory: not a GPU view, its address its CPU one)
    let cpu = if view_want::is_view(at) {
        let Some(c) = view_want::cpu_run(at, (RECORDS_MOST * RECORD) as u64) else { return 0 };
        c
    } else {
        at
    };
    let mut asked = 0;
    let mut r = [0u8; RECORD];
    for k in 0..RECORDS_MOST as u64 {
        if !unsafe { crate::hle::dstorage::read_own((cpu + k * RECORD as u64) as usize, r.as_mut_ptr(), RECORD) } {
            break;
        }
        let Some(inputs) = record_inputs(&r) else { break };
        for (va, len) in inputs {
            if len != 0 && view_want::is_view(va) {
                view_want::want(Path::Bvh, va, len);
                asked += 1;
            }
        }
    }
    asked
}

fn ask(tiles: &[(u64, u64)]) {
    for &(at, len) in tiles {
        view_want::want(Path::Bvh, at, len);
    }
}

/// The CPU tiles (indices) the GPU tiles a walk of the structure at `base` reached show (its
/// header's when it reached none: a write there makes it worth another walk)
fn cpu_tiles(base: u64, tiles: &[(u64, u64)]) -> Vec<u64> {
    let header = [(base & !(TILE - 1), TILE)];
    let tiles = if tiles.is_empty() { &header[..] } else { tiles };
    let mut out: Vec<u64> = tiles
        .iter()
        .flat_map(|&(at, len)| (0..len / TILE).map(move |k| at + k * TILE))
        .flat_map(|t| {
            let c = view_want::cpu(t);
            [c / TILE, (c + TILE - 1) / TILE]
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn watch(w: &mut HashMap<u64, Vec<u64>>, cpu: &[u64], key: u64, on: bool) {
    for t in cpu {
        let keys = w.entry(*t).or_default();
        keys.retain(|&k| k != key);
        if on {
            keys.push(key);
        } else if keys.is_empty() {
            w.remove(t);
        }
    }
}

/// An acceleration-structure view of the top level at `va` was made: what rays can read of it
/// and of its bottom levels is asked for; walked again only when the CPU wrote there since.
pub fn view_made(va: u64) {
    if !on() {
        return;
    }
    let gen = view_want::generation();
    let known = with(|r| {
        let frame = r.frame;
        let t = r.tops.iter_mut().find(|t| t.va == va)?;
        if t.walking || (t.stale && t.frame == frame) {
            return Some(Vec::new());
        }
        if t.stale {
            return None;
        }
        // asked for again only when asks were forgotten since
        if t.gen == gen {
            return Some(Vec::new());
        }
        t.gen = gen;
        let mut tiles = t.tiles.clone();
        let Reg { tops, bottoms, .. } = r;
        let t = tops.iter().find(|t| t.va == va)?;
        tiles.extend(t.referenced.iter().filter_map(|a| bottoms.get(a)).flat_map(|b| b.tiles.iter().copied()));
        Some(tiles)
    });
    match known {
        Some(tiles) => ask(&tiles),
        None => walk(va),
    }
}

/// Once a frame: the top levels the CPU wrote (or whose bottom levels it wrote) since their
/// walk are walked again, `A_FRAME` at most, the least lately walked first.
pub fn frame() {
    if !on() {
        return;
    }
    for va in with(due) {
        walk(va);
    }
    static F: AtomicU64 = AtomicU64::new(0);
    if std::env::var_os("XCL_BVH_LOG").is_some() && F.fetch_add(1, Ordering::Relaxed) % 300 == 299 {
        for va in super::bvh_builder::diag_tops().into_iter().rev().take(6) {
            audit(va);
        }
    }
}

fn read_span(base: u64, end: u64) -> Option<Vec<u8>> {
    let mut b = vec![0u8; (end - base + 4096).min(64 << 20) as usize];
    read_title(base, &mut b).then_some(b)
}

fn audit(va: u64) {
    let s = bvh::walk_scene(&mut read_title, va, &bvh::Limits::default(), &mut |_| true);
    let Some(top) = read_span(va, s.top.span.1) else {
        crate::xlog_info!("XCL_BVH_LOG audit {va:#x}: top unreadable");
        return;
    };
    let mut blas: HashMap<u64, Vec<u8>> = HashMap::new();
    let mut empty = 0;
    let u = crate::gpu::uma::get();
    let mut kinds = [0u32; 4];
    for &a in &s.referenced {
        kinds[u.map_or(3, |u| if u.is_view(a as usize) { 0 } else if u.is_sparse(a as usize) { 1 } else if u.is_committed(a as usize) { 2 } else { 3 })] += 1;
    }
    for b in &s.bottoms {
        empty += (b.nodes == 0) as u32;
        if let Some(d) = read_span(b.base, b.span.1) {
            blas.insert(b.base, d);
        }
    }
    let word = |d: &[u8], at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap());
    let t = bvh::Bvh { root: word(&top, bvh::ROOT_AT), data: top.clone() };
    let (mn, mx) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| t.bounds())).unwrap_or(([0.0; 3], [0.0; 3]));
    let c = [0, 1, 2].map(|a| (mn[a] + mx[a]) / 2.0);
    let mut seed = 99u64;
    let mut r = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    };
    let lookup = |a: u64| blas.get(&a).map(|v| v.as_slice());
    let hits = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut hits = 0;
        for _ in 0..256 {
            let d = [r(), r(), r()];
            hits += t.trace_scene(&lookup, c, d, 1e6).is_some() as u32;
        }
        hits as i64
    }))
    .unwrap_or(-1);
    let hdr = |d: &[u8]| (0..16).map(|k| format!("{:x}", word(d, 4 * k))).collect::<Vec<_>>().join(" ");
    let b0 = s.bottoms.first().and_then(|b| blas.get(&b.base)).map_or(String::new(), |d| hdr(d));
    crate::xlog_info!(
        "XCL_BVH_LOG audit {va:#x}: top {} nodes, {} bottoms referenced (view/sparse/coherent/outside {kinds:?}), {} walked ({} with no node, {} B), cut {:?}; bounds {mn:?}..{mx:?}; 256 rays from the centre: {hits} hits; top header {}; first bottom {:#x} header {b0}",
        s.top.nodes,
        s.referenced.len(),
        s.bottoms.len(),
        empty,
        blas.values().map(|v| v.len()).sum::<usize>(),
        s.cut,
        hdr(&top),
        s.bottoms.first().map_or(0, |b| b.base)
    );
}

/// `frame` with the registry locked: the top levels to walk again
fn due(r: &mut Reg) -> Vec<u64> {
    r.frame += 1;
    if std::mem::take(&mut r.bottoms_stale) {
        let Reg { tops, bottoms, .. } = r;
        for t in tops.iter_mut() {
            t.stale |= t.referenced.iter().any(|a| bottoms.get(a).is_some_and(|b| b.stale));
        }
    }
    let mut due: Vec<(u64, u64)> = r.tops.iter().filter(|t| t.stale && !t.walking).map(|t| (t.frame, t.va)).collect();
    due.sort_unstable();
    due.into_iter().take(A_FRAME).map(|d| d.1).collect()
}

/// Before a submit, the CPU pages written (`page` bytes each): the structures walked there are
/// walked again (`frame`).
pub fn written(dirty: &[usize], page: usize) {
    if !WATCHING.load(Ordering::Relaxed) || dirty.is_empty() {
        return;
    }
    with(|r| mark_written(r, dirty, page as u64));
}

fn mark_written(r: &mut Reg, dirty: &[usize], page: u64) {
    let mut keys = Vec::new();
    let mut last = u64::MAX;
    for &a in dirty {
        for t in a as u64 / TILE..=(a as u64 + page.max(1) - 1) / TILE {
            if t != last {
                last = t;
                keys.extend(r.watch.get(&t).into_iter().flatten().copied());
            }
        }
    }
    keys.sort_unstable();
    keys.dedup();
    r.writes += !keys.is_empty() as u64;
    for k in keys {
        if k & 1 != 0 {
            if let Some(b) = r.bottoms.get_mut(&(k & !1)) {
                b.stale = true;
                r.bottoms_stale = true;
            }
        } else if let Some(t) = r.tops.iter_mut().find(|t| t.va == k) {
            t.stale = true;
        }
    }
}

fn walk(va: u64) {
    let frame = with(|r| {
        if r.tops.iter().any(|t| t.va == va && t.walking) {
            return None;
        }
        if !r.tops.iter().any(|t| t.va == va) {
            if r.tops.len() >= TOPS {
                if let Some(i) = (0..r.tops.len()).filter(|&i| !r.tops[i].walking).min_by_key(|&i| r.tops[i].frame) {
                    let t = r.tops.swap_remove(i);
                    watch(&mut r.watch, &t.cpu, t.va, false);
                }
            }
            r.tops.push(Top { va, tiles: Vec::new(), cpu: Vec::new(), referenced: Vec::new(), stale: true, walking: false, frame: 0, gen: (0, 0) });
        }
        r.tops.iter_mut().find(|t| t.va == va)?.walking = true;
        Some((r.frame, r.writes))
    });
    let Some((frame, writes)) = frame else { return };
    let t0 = std::time::Instant::now();
    let s = bvh::walk_scene(&mut read_title, va, &bvh::Limits::default(), &mut |b| with(|r| r.bottoms.get(&b).is_none_or(|x| x.stale)));
    let us = t0.elapsed().as_micros();
    let gen = view_want::generation();
    let mut tiles: Vec<(u64, u64)> = s.top.tiles.iter().chain(s.bottoms.iter().flat_map(|b| &b.tiles)).copied().collect();
    let top_cpu = cpu_tiles(va, &s.top.tiles);
    let bottoms_cpu: Vec<Vec<u64>> = s.bottoms.iter().map(|b| cpu_tiles(b.base, &b.tiles)).collect();
    let (nodes, bottom_bytes) = with(|r| {
        if r.bottoms.len() + s.bottoms.len() > BOTTOMS {
            r.bottoms.clear();
            r.watch.retain(|_, keys| {
                keys.retain(|k| k & 1 == 0);
                !keys.is_empty()
            });
        }
        // (a write the walk may have missed: all of it again next frame)
        let missed = r.writes != writes;
        for (b, cpu) in s.bottoms.iter().zip(bottoms_cpu) {
            if let Some(old) = r.bottoms.remove(&b.base) {
                watch(&mut r.watch, &old.cpu, b.base | 1, false);
            }
            watch(&mut r.watch, &cpu, b.base | 1, true);
            // (one with no node yet is walked again with its top level)
            r.bottoms.insert(b.base, Bottom { tiles: b.tiles.clone(), cpu, nodes: b.nodes, stale: b.nodes == 0 || missed });
        }
        let Reg { tops, bottoms, watch: w, .. } = r;
        let Some(t) = tops.iter_mut().find(|t| t.va == va) else { return (0, 0) };
        watch(w, &t.cpu, va, false);
        watch(w, &top_cpu, va, true);
        let known: Vec<&Bottom> = s.referenced.iter().filter_map(|a| bottoms.get(a)).collect();
        // (the bottom levels known already: their tiles again once asks were forgotten since)
        if t.gen != gen {
            let walked: std::collections::HashSet<u64> = s.bottoms.iter().map(|b| b.base).collect();
            tiles.extend(s.referenced.iter().filter(|a| !walked.contains(a)).filter_map(|a| bottoms.get(a)).flat_map(|b| b.tiles.iter().copied()));
        }
        // a top level with no node yet (not written, or written by the GPU only) is walked again
        *t = Top { va, tiles: s.top.tiles.clone(), cpu: top_cpu, referenced: s.referenced.clone(), stale: s.top.nodes == 0 || missed, walking: false, frame, gen };
        WATCHING.store(!w.is_empty(), Ordering::Relaxed);
        (s.top.nodes + known.iter().map(|b| b.nodes).sum::<u64>(), known.iter().flat_map(|b| &b.tiles).map(|x| x.1).sum::<u64>())
    });
    ask(&tiles);
    static WALKS: AtomicU64 = AtomicU64::new(0);
    let n = WALKS.fetch_add(1, Ordering::Relaxed) + 1;
    if std::env::var_os("XCL_BVH_LOG").is_some() && s.top.nodes == 0 && (n < 64 || n.is_power_of_two()) {
        crate::xlog_info!("XCL_BVH_LOG walk {n} of {} (a build's/copy's top level: {}): header {}", super::bvh_builder::diag_where(va), super::bvh_builder::diag_top(va), super::bvh_builder::diag_peek(va, 64));
    }
    if n.is_power_of_two() {
        let top_kib = s.top.tiles.iter().map(|x| x.1).sum::<u64>() >> 10;
        let cut = s.cut.map_or(String::new(), |c| format!(", truncated: {c}"));
        let parents = if s.top.nodes != 0 && s.top.parents.is_none() { ", no parent array" } else { "" };
        crate::xlog_info!(
            "D3D12.X: acceleration structure at {va:#x}: {nodes} nodes, {top_kib} KiB of top level, {} bottom levels ({} KiB) asked for; walk {us} µs{cut}{parents} (walk {n})",
            s.referenced.len(),
            bottom_bytes >> 10
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC as LeafRehydration's records hold it.
    fn record(transform: u64, index_format: u32, vertex_format: u32, index_count: u32, vertex_count: u32, ib: u64, vb: u64, stride: u64) -> [u8; RECORD] {
        let mut r = [0u8; RECORD];
        r[0..8].copy_from_slice(&transform.to_le_bytes());
        r[8..12].copy_from_slice(&index_format.to_le_bytes());
        r[12..16].copy_from_slice(&vertex_format.to_le_bytes());
        r[16..20].copy_from_slice(&index_count.to_le_bytes());
        r[20..24].copy_from_slice(&vertex_count.to_le_bytes());
        r[24..32].copy_from_slice(&ib.to_le_bytes());
        r[32..40].copy_from_slice(&vb.to_le_bytes());
        r[40..48].copy_from_slice(&stride.to_le_bytes());
        r
    }

    /// A record names its vertex buffer for `stride · vertex count` bytes, its index buffer for
    /// 2 bytes an index (R16_UINT) or 4 (R32_UINT, and the packed format's most), its transform
    /// for 48; the records end at one with no vertex buffer, stride or vertices.
    #[test]
    fn a_leaf_rehydration_record_names_its_vertex_and_index_buffers_and_transform() {
        const VB: u64 = 0x15_0000_0000;
        const IB: u64 = 0x16_0000_0040;
        assert_eq!(record_inputs(&record(0, 57, 6, 300, 100, IB, VB, 12)), Some([(0, 0), (IB, 600), (VB, 1200)]));
        assert_eq!(record_inputs(&record(0x13_0000_0100, 42, 10, 300, 100, IB, VB, 8)), Some([(0x13_0000_0100, 48), (IB, 1200), (VB, 800)]));
        assert_eq!(record_inputs(&record(0, 53, 6, 300, 100, IB, VB, 12)), Some([(0, 0), (IB, 1200), (VB, 1200)]));
        // not indexed: no index buffer asked for
        assert_eq!(record_inputs(&record(0, 0, 6, 0, 99, 0, VB, 12)), Some([(0, 0), (0, 0), (VB, 1188)]));
        // (the program reads the stride's low 15 bits)
        assert_eq!(record_inputs(&record(0, 0, 6, 0, 10, 0, VB, 0x8000 | 16)), Some([(0, 0), (0, 0), (VB, 160)]));
        // capped
        assert_eq!(record_inputs(&record(0, 0, 6, 0, u32::MAX, 0, VB, 0x7fff)).unwrap()[2], (VB, INPUT_MOST));
        // where the records end
        assert_eq!(record_inputs(&record(0, 57, 6, 300, 100, IB, 0, 12)), None);
        assert_eq!(record_inputs(&record(0, 57, 6, 300, 100, IB, VB, 0)), None);
        assert_eq!(record_inputs(&record(0, 57, 6, 300, 0, IB, VB, 12)), None);
        assert_eq!(record_inputs(&[0u8; RECORD]), None);
    }

    fn top(va: u64, cpu: Vec<u64>, referenced: Vec<u64>, frame: u64) -> Top {
        Top { va, tiles: Vec::new(), cpu, referenced, stale: false, walking: false, frame, gen: (0, 0) }
    }

    /// A CPU write in a tile a walk read makes that structure stale – a bottom level's makes the
    /// top levels reaching it walked again – and a write elsewhere does nothing; a frame walks
    /// `A_FRAME` of them at most, the least lately walked first.
    #[test]
    fn a_write_where_a_walk_read_walks_it_again_once_a_frame() {
        const T: u64 = 0x10_0000;
        const B: u64 = 0x20_0000;
        let mut r = Reg::default();
        for (k, f) in [(0u64, 5u64), (1, 3), (2, 4)] {
            r.tops.push(top(T + k * 0x100, vec![T / TILE + k], vec![B], f));
            watch(&mut r.watch, &[T / TILE + k], T + k * 0x100, true);
        }
        r.bottoms.insert(B, Bottom { tiles: Vec::new(), cpu: vec![B / TILE, B / TILE + 1], nodes: 9, stale: false });
        watch(&mut r.watch, &[B / TILE, B / TILE + 1], B | 1, true);
        mark_written(&mut r, &[(T + 3 * TILE) as usize, (B + 5 * TILE) as usize], 0x1000);
        assert!(r.tops.iter().all(|t| !t.stale) && !r.bottoms[&B].stale, "written elsewhere");
        assert!(due(&mut r).is_empty());
        mark_written(&mut r, &[(T + TILE + 0x3000) as usize], 0x1000);
        assert!(r.tops[1].stale && !r.tops[0].stale && !r.tops[2].stale);
        assert_eq!(due(&mut r), [T + 0x100]);
        r.tops[1].stale = false;
        // a page reaching into the bottom level's second tile
        mark_written(&mut r, &[(B + TILE - 0x1000) as usize], 0x2000);
        assert!(r.bottoms[&B].stale);
        assert_eq!(due(&mut r), [T + 0x100, T + 0x200], "all three reach it: two a frame, least lately walked first");
        // a structure walked again where it is no more
        watch(&mut r.watch, &[T / TILE], T, false);
        r.tops[0].stale = false;
        mark_written(&mut r, &[T as usize], 0x1000);
        assert!(!r.tops[0].stale);
        assert!(!r.watch.contains_key(&(T / TILE)));
    }
}
