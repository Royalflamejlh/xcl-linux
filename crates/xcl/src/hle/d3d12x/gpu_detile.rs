//! Staged GPU compute detiling of swizzled 2D console textures (opt-in: `XCL_GPU_DETILE=1`).
//!
//! For 2D swizzled non-tail pieces of at least `XCL_GPU_DETILE_MIN_BYTES` (default 256 KiB), CPU
//! workers copy raw tiled blocks into the upload buffer and hash pages (matching CPU detiling's
//! read timing and `known`-page deduplication); a `cs_5_0` shader then detiles them via `gpu::tiling`
//! GF(2) tables into a 256-byte-pitched DEFAULT-heap scratch buffer before `CopyTextureRegion`.
//!
//! Shader compilation (`D3DCompile`) and D3D12 PSO creation run off the submitting thread; uploads
//! fall back to CPU detiling until ready. Each queue owns its own `Slot` (`QueueUploads`), dropped
//! on `title_textures::forget_queue`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::transmute_copy;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, OnceLock};

use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

use crate::gpu::tiling::{Chain, Rect};

/// Minimum raw tiled bytes of one piece to detile on the GPU by default (4 × 64 KiB).
pub(super) const DEFAULT_MIN_BYTES: u64 = 256 << 10;
const ROOT_DWORDS: usize = 18;
const ELEM_SIZES: [u32; 5] = [1, 2, 4, 8, 16];

const HLSL_HEADER: &str = r#"
cbuffer Params : register(b0) {
    uint width, height, x0, y0, bx0, by0, cols, log2_bw, log2_bh, log2_blk;
    uint hx_mask, hy_mask, ox_off, oy_off, hx_off, hy_off, dst_pitch, fixed_xor;
};
ByteAddressBuffer tables : register(t0);
ByteAddressBuffer src : register(t1);
RWByteAddressBuffer dst : register(u0);
"#;

fn threads_x(width: u32, elem_bytes: u32) -> u32 {
    if elem_bytes >= 4 { width } else { (width * elem_bytes).div_ceil(4) }
}

fn hlsl(elem_bytes: u32) -> String {
    if elem_bytes < 4 {
        // 1- and 2-byte elements: gather `4 / E` elements into one dword (rows are 256 B pitched).
        let (n, mask) = (4 / elem_bytes, if elem_bytes == 1 { "0xFFu" } else { "0xFFFFu" });
        return format!(
            r#"{HLSL_HEADER}
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    uint first = id.x * {n}u;
    if (first >= width || id.y >= height) return;
    uint gy = y0 + id.y, by = gy >> log2_bh, row = (by - by0) * cols, v = 0u;
    uint row_xor = tables.Load(oy_off + ((gy & ((1u << log2_bh) - 1u)) << 2))
                 ^ tables.Load(hy_off + ((by & hy_mask) << 2)) ^ fixed_xor;
    [unroll] for (uint j = 0u; j < {n}u; j++) {{
        uint x = first + j;
        if (x < width) {{
            uint gx = x0 + x, bx = gx >> log2_bw;
            uint inblk = tables.Load(ox_off + ((gx & ((1u << log2_bw) - 1u)) << 2))
                       ^ tables.Load(hx_off + ((bx & hx_mask) << 2)) ^ row_xor;
            uint s = ((row + (bx - bx0)) << log2_blk) + inblk;
            v |= ((src.Load(s & ~3u) >> ((s & 3u) * 8u)) & {mask}) << (j * {elem_bytes}u * 8u);
        }}
    }}
    dst.Store(id.y * dst_pitch + id.x * 4u, v);
}}"#
        );
    }
    let copy = match elem_bytes {
        16 => "dst.Store4(d, src.Load4(s));",
        8 => "dst.Store2(d, src.Load2(s));",
        4 => "dst.Store(d, src.Load(s));",
        _ => unreachable!("unsupported GPU detile element size {elem_bytes}"),
    };
    format!(
        r#"{HLSL_HEADER}
[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    if (id.x >= width || id.y >= height) return;
    uint gx = x0 + id.x, gy = y0 + id.y, bx = gx >> log2_bw, by = gy >> log2_bh;
    uint inblk = tables.Load(ox_off + ((gx & ((1u << log2_bw) - 1u)) << 2))
               ^ tables.Load(oy_off + ((gy & ((1u << log2_bh) - 1u)) << 2))
               ^ tables.Load(hx_off + ((bx & hx_mask) << 2))
               ^ tables.Load(hy_off + ((by & hy_mask) << 2)) ^ fixed_xor;
    uint s = (((by - by0) * cols + (bx - bx0)) << log2_blk) + inblk;
    uint d = id.y * dst_pitch + id.x * {elem_bytes}u;
    {copy}
}}"#
    )
}

pub(super) fn parse_enabled(v: Option<&str>) -> bool {
    v.is_some_and(|v| v.trim() == "1")
}

pub(super) fn parse_min_bytes(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(DEFAULT_MIN_BYTES)
}

/// `XCL_GPU_DETILE=1` (opt-in, default off): detile eligible 2D swizzled textures on the GPU.
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("XCL_GPU_DETILE").ok().as_deref()))
}

/// `XCL_GPU_DETILE_MIN_BYTES`: smallest piece (raw tiled bytes) sent to the GPU detile pass.
pub(super) fn min_bytes() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| parse_min_bytes(std::env::var("XCL_GPU_DETILE_MIN_BYTES").ok().as_deref()))
}

pub(super) static DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// Whether one 2D non-tail piece can be detiled by the compute pass.
pub(super) fn eligible(c: &Chain, level: usize, rect: Rect, raw_bytes: u64, linear_bytes: u64, min_bytes: u64) -> bool {
    let (t, l) = (&c.layout, &c.levels[level]);
    let e = 1usize << t.elem_log2;
    if raw_bytes < min_bytes || raw_bytes == 0 || raw_bytes > u32::MAX as u64 || linear_bytes == 0 || linear_bytes > u32::MAX as u64 {
        return false;
    }
    if t.mode == 0 || t.block_d != 1 || l.tail.is_some() || l.origin != (0, 0) || !matches!(e, 1 | 2 | 4 | 8 | 16) || (t.base_xor & (e - 1)) != 0 {
        return false;
    }
    if !t.block_w.is_power_of_two() || !t.block_h.is_power_of_two() || !t.block_bytes.is_power_of_two() {
        return false;
    }
    let (_, _, hx, hy, _) = t.gpu_detile_tables(0);
    hx.len().is_power_of_two() && hy.len().is_power_of_two() && rect.x1 > rect.x0 && rect.y1 > rect.y0
}

/// Packed GF(2) lookup tables (`ox`, `oy`, `hx`, `hy`) deduplicated across one upload batch.
#[derive(Default)]
pub(super) struct TablePack {
    words: Vec<u32>,
    seen: HashMap<(usize, usize, usize, usize), (u32, u32, u32, u32)>,
}

impl TablePack {
    pub(super) fn add(&mut self, ox: &'static [u32], oy: &'static [u32], hx: &'static [u32], hy: &'static [u32]) -> (u32, u32, u32, u32) {
        let key = (ox.as_ptr() as usize, oy.as_ptr() as usize, hx.as_ptr() as usize, hy.as_ptr() as usize);
        if let Some(&offs) = self.seen.get(&key) {
            return offs;
        }
        let mut push = |v: &[u32]| {
            let at = (self.words.len() * 4) as u32;
            self.words.extend_from_slice(v);
            at
        };
        let offs = (push(ox), push(oy), push(hx), push(hy));
        self.seen.insert(key, offs);
        offs
    }

    pub(super) fn bytes(&self) -> u64 { (self.words.len() * 4) as u64 }
    pub(super) fn words(&self) -> &[u32] { &self.words }
}

/// Parameters for one compute detile dispatch.
#[derive(Clone, Copy)]
pub(super) struct Dispatch {
    pub elem_bytes: u32,
    pub params: [u32; ROOT_DWORDS],
    pub raw_at: u64,
    pub dst_at: u64,
    pub groups: [u32; 2],
}

impl Dispatch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        c: &Chain, level: usize, slice: usize, rect: Rect, bx0: usize, by0: usize, cols: usize,
        raw_at: u64, dst_at: u64, dst_pitch: u32, tables: &mut TablePack,
    ) -> Self {
        let t = &c.layout;
        let elem_bytes = 1u32 << t.elem_log2;
        let (ox, oy, hx, hy, fixed_xor) = t.gpu_detile_tables(slice);
        let (ox_off, oy_off, hx_off, hy_off) = tables.add(ox, oy, hx, hy);
        let (width, height, origin) = ((rect.x1 - rect.x0) as u32, (rect.y1 - rect.y0) as u32, c.levels[level].origin);
        let params = [
            width, height, (rect.x0 + origin.0) as u32, (rect.y0 + origin.1) as u32, bx0 as u32, by0 as u32, cols as u32,
            t.block_w.trailing_zeros(), t.block_h.trailing_zeros(), t.block_bytes.trailing_zeros(),
            hx.len() as u32 - 1, hy.len() as u32 - 1, ox_off, oy_off, hx_off, hy_off, dst_pitch, fixed_xor,
        ];
        Dispatch { elem_bytes, params, raw_at, dst_at, groups: [threads_x(width, elem_bytes).div_ceil(16), height.div_ceil(16)] }
    }
}

/// Device-independent serialized root signature and compiled `cs_5_0` DXBC bytecodes.
struct Shaders {
    rs: Vec<u8>,
    cs: [Vec<u8>; 5],
}

static SHADERS: OnceLock<Result<Shaders, String>> = OnceLock::new();

fn shaders() -> Result<&'static Shaders, String> {
    SHADERS.get_or_init(compile_shaders).as_ref().map_err(Clone::clone)
}

fn compile_shaders() -> Result<Shaders, String> {
    let root = |ty, anonymous| D3D12_ROOT_PARAMETER { ParameterType: ty, Anonymous: anonymous, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL };
    let view = |ty, k| root(ty, D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: k, RegisterSpace: 0 } });
    let params = [
        root(D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS, D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: ROOT_DWORDS as u32 } }),
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), ..Default::default() };
    let mut blob: Option<ID3DBlob> = None;
    unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).map_err(|e| format!("root signature: {e}"))? };
    let blob = blob.ok_or("root signature")?;
    let rs = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()) }.to_vec();
    let mut cs: [Vec<u8>; 5] = Default::default();
    for (slot, &e) in cs.iter_mut().zip(&ELEM_SIZES) {
        let code = super::real::compile(&hlsl(e), "cs_5_0");
        if code.is_empty() {
            return Err(format!("GPU detile cs_5_0 shader (E={e}) failed to compile"));
        }
        *slot = code;
    }
    Ok(Shaders { rs, cs })
}

struct SendDevice(ID3D12Device);

// SAFETY: ID3D12Device creation methods (`CreateRootSignature`, `CreateComputePipelineState`) are
// free-threaded; the cloned handle holds its own COM reference until the init thread exits.
unsafe impl Send for SendDevice {}

pub(super) struct GpuDetile {
    rs: ID3D12RootSignature,
    psos: [ID3D12PipelineState; 5],
}

// SAFETY: D3D12 root signatures and pipeline states are immutable and free-threaded.
unsafe impl Send for GpuDetile {}
unsafe impl Sync for GpuDetile {}

/// Per-queue owner of `GpuDetile` pipelines (`QueueUploads`), dropped when the queue is retired.
#[derive(Default)]
pub(super) enum Slot<T = GpuDetile> {
    #[default]
    Pending,
    Building(mpsc::Receiver<Result<T, String>>),
    Ready(T),
    Failed,
}

impl<T> Slot<T> {
    fn poll(&mut self, start: impl FnOnce() -> Result<mpsc::Receiver<Result<T, String>>, String>, on_ready: impl FnOnce(), on_err: impl FnOnce(&str)) -> Option<&T> {
        match self {
            Slot::Pending => match start() {
                Ok(rx) => *self = Slot::Building(rx),
                Err(e) => {
                    on_err(&e);
                    *self = Slot::Failed;
                }
            },
            Slot::Building(rx) => match rx.try_recv() {
                Err(mpsc::TryRecvError::Empty) => {}
                Ok(Ok(d)) => {
                    on_ready();
                    *self = Slot::Ready(d);
                }
                Ok(Err(e)) => {
                    on_err(&e);
                    *self = Slot::Failed;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    on_err("init thread exited");
                    *self = Slot::Failed;
                }
            },
            Slot::Ready(_) | Slot::Failed => {}
        }
        self.ready()
    }

    pub(super) fn ready(&self) -> Option<&T> {
        match self {
            Slot::Ready(d) => Some(d),
            _ => None,
        }
    }
}

impl Slot<GpuDetile> {
    /// Return ready pipelines for `dev`, kicking off off-thread `D3DCompile` + PSO creation on the
    /// first call. Never blocks the submitting thread; returns `None` (CPU fallback) until ready.
    pub(super) unsafe fn get_or_init(&mut self, dev: &ID3D12Device) -> Option<&GpuDetile> {
        self.poll(
            || {
                let (tx, rx) = mpsc::channel();
                let dev = SendDevice(dev.clone());
                std::thread::Builder::new()
                    .name("xcl-gpu-detile-init".into())
                    .spawn(move || {
                        let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                            let s = shaders()?;
                            unsafe { super::title_textures::own_work(|| GpuDetile::from_shaders(&dev.0, s)) }
                        }))
                        .unwrap_or_else(|_| Err("GPU detile init thread panicked".into()));
                        let _ = tx.send(built);
                    })
                    .map_err(|e| format!("spawn init thread: {e}"))?;
                Ok(rx)
            },
            || crate::xlog_info!("texture upload: GPU compute detiling active (min_bytes={})", min_bytes()),
            |e| crate::xlog_warn!("texture upload: GPU compute detiling unavailable, falling back to CPU ({e})"),
        )
    }

    #[cfg(test)]
    pub(super) unsafe fn ready_for_test(dev: &ID3D12Device) -> Result<Self, String> {
        Ok(Slot::Ready(GpuDetile::from_shaders(dev, shaders()?)?))
    }
}

impl GpuDetile {
    unsafe fn from_shaders(dev: &ID3D12Device, shaders: &Shaders) -> Result<Self, String> {
        let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &shaders.rs).map_err(|e| format!("CreateRootSignature: {e}"))?;
        let mut psos = Vec::with_capacity(5);
        for (idx, cs) in shaders.cs.iter().enumerate() {
            let code = D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const c_void, BytecodeLength: cs.len() };
            let pso = dev
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: transmute_copy(&rs), CS: code, ..Default::default() })
                .map_err(|err| format!("CreateComputePipelineState (E={}): {err}", ELEM_SIZES[idx]))?;
            psos.push(pso);
        }
        Ok(GpuDetile { rs, psos: psos.try_into().unwrap() })
    }

    /// Record compute detile dispatches from `job_va` (tables at 0, packed raw blocks at `d.raw_at`)
    /// into `detile_va` (linear rows at `d.dst_at`). Caller handles buffer barriers.
    pub(super) unsafe fn record(&self, list: &ID3D12GraphicsCommandList, job_va: u64, detile_va: u64, dispatches: &[Dispatch]) {
        if dispatches.is_empty() {
            return;
        }
        list.SetComputeRootSignature(&self.rs);
        list.SetComputeRootShaderResourceView(1, job_va);
        let mut bound_elem = 0u32;
        for d in dispatches {
            if d.elem_bytes != bound_elem {
                list.SetPipelineState(&self.psos[d.elem_bytes.trailing_zeros() as usize]);
                bound_elem = d.elem_bytes;
            }
            list.SetComputeRoot32BitConstants(0, ROOT_DWORDS as u32, d.params.as_ptr() as *const c_void, 0);
            list.SetComputeRootShaderResourceView(2, job_va + d.raw_at);
            list.SetComputeRootUnorderedAccessView(3, detile_va + d.dst_at);
            list.Dispatch(d.groups[0], d.groups[1], 1);
        }
        DISPATCHES.fetch_add(dispatches.len() as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_poll_is_non_blocking_until_background_init_finishes() {
        let (tx, rx) = mpsc::channel();
        let mut rx = Some(rx);
        let (mut spawns, mut ready_logs, mut err_logs) = (0, 0, 0);
        let mut slot: Slot<u32> = Slot::Pending;
        assert_eq!(slot.poll(|| { spawns += 1; Ok(rx.take().unwrap()) }, || ready_logs += 1, |_| err_logs += 1), None);
        assert_eq!((spawns, ready_logs, err_logs), (1, 0, 0));
        assert_eq!(slot.poll(|| { spawns += 1; unreachable!() }, || ready_logs += 1, |_| err_logs += 1), None);
        assert_eq!((spawns, ready_logs, err_logs), (1, 0, 0));
        tx.send(Ok(42)).unwrap();
        assert_eq!(slot.poll(|| unreachable!(), || ready_logs += 1, |_| err_logs += 1), Some(&42));
        assert_eq!((spawns, ready_logs, err_logs), (1, 1, 0));

        let (tx, rx) = mpsc::channel::<Result<u32, String>>();
        let mut rx = Some(rx);
        let mut failed: Slot<u32> = Slot::Pending;
        assert_eq!(failed.poll(|| Ok(rx.take().unwrap()), || {}, |_| err_logs += 1), None);
        tx.send(Err("boom".into())).unwrap();
        assert_eq!(failed.poll(|| unreachable!(), || {}, |_| err_logs += 1), None);
        assert_eq!(err_logs, 1);
        assert!(matches!(failed, Slot::Failed));
    }

    #[test]
    fn env_parsing_defaults_and_overrides() {
        assert!(!parse_enabled(None) && !parse_enabled(Some("0")) && !parse_enabled(Some("")) && !parse_enabled(Some("true")));
        assert!(parse_enabled(Some("1")) && parse_enabled(Some(" 1 ")));
        assert_eq!(parse_min_bytes(None), DEFAULT_MIN_BYTES);
        assert_eq!(parse_min_bytes(Some("0")), 0);
        assert_eq!(parse_min_bytes(Some("65536")), 65536);
        assert_eq!(parse_min_bytes(Some("invalid")), DEFAULT_MIN_BYTES);
    }

    #[test]
    fn table_pack_deduplicates_identical_layouts() {
        let l1 = crate::gpu::tiling::Layout::new(25, 2, crate::gpu::texture::CONSOLE_PIPES).unwrap();
        let l2 = crate::gpu::tiling::Layout::new(25, 2, crate::gpu::texture::CONSOLE_PIPES).unwrap();
        let l3 = crate::gpu::tiling::Layout::new(27, 4, crate::gpu::texture::CONSOLE_PIPES).unwrap();
        let mut pack = TablePack::default();
        let (ox1, oy1, hx1, hy1, _) = l1.gpu_detile_tables(0);
        let (ox2, oy2, hx2, hy2, _) = l2.gpu_detile_tables(1);
        let (ox3, oy3, hx3, hy3, _) = l3.gpu_detile_tables(0);
        let a = pack.add(ox1, oy1, hx1, hy1);
        assert_eq!(a, pack.add(ox2, oy2, hx2, hy2), "same layout shares one table copy");
        let after_first = pack.bytes();
        assert_ne!(a, pack.add(ox3, oy3, hx3, hy3));
        assert!(pack.bytes() > after_first);
    }

    #[test]
    fn eligible_checks_modes_element_sizes_and_tails() {
        use crate::gpu::texture::CONSOLE_PIPES;
        use crate::gpu::tiling::Layout;
        let full = |c: &Chain, level: usize| Rect { x0: 0, y0: 0, x1: c.levels[level].width, y1: c.levels[level].height };
        for e in 0..=4 {
            let c = Chain::new(Layout::new(9, e, CONSOLE_PIPES).unwrap(), 512, 512, 1, 10);
            assert!(eligible(&c, 0, full(&c, 0), 65536, 65536, 0), "E={} mip 0 eligible", 1 << e);
            let tail = c.levels.iter().position(|l| l.tail.is_some()).unwrap();
            assert!(!eligible(&c, tail, full(&c, tail), 65536, 256, 0), "tail rejected");
        }
        let lin = Chain::new(Layout::new(0, 2, CONSOLE_PIPES).unwrap(), 512, 512, 1, 1);
        assert!(!eligible(&lin, 0, full(&lin, 0), 1 << 20, 1 << 20, 0));
        let thick = Chain::new_3d(Layout::new(5, 2, CONSOLE_PIPES).unwrap(), 64, 64, 16, 1, 1);
        if thick.layout.block_d > 1 {
            assert!(!eligible(&thick, 0, full(&thick, 0), 65536, 65536, 0));
        }
    }
}
