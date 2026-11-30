//! The title's own pipeline cache: an entry of its shader pack whose bytes start `PS 00 09`. It
//! describes every graphics and compute pipeline the title ships with: the shader of each stage,
//! the render-target and depth formats, the vertex input layout, and the blend, depth-stencil and
//! rasterizer state as hardware register values. Shader preparation reads it to build those
//! pipelines before any run has recorded them (`XCL_PREPARE_TITLE_PSO_CACHE=1`).
//!
//! ```text
//! cache    = header (0x80), graphics*, compute*, metadata index, shader index, metadata area,
//!            code area
//! header   = "PS" 00 09, .. +0x50 graphics count u32, compute count u32, metadata entries u32,
//!            shaders u32, metadata bytes u32, code bytes u32
//! graphics = (0x70) +0x08 state entry u32, +0x0C targets entry u32, +0x38 seven slots of
//!            shader i32, metadata entry i32 (-1: empty): pixel, vertex, mesh, three unused, and
//!            the driver's fetch shader
//! compute  = (0x18) +0x10 shader u32
//! index    = (offset in its area u32, size u32)*
//! state    = version u32, kind u32 (4: vertex, 6: mesh, whose registers from +0x58 on are 0x54
//!            further), then context registers (`Registers`)
//! targets  = +0x10 RTVFormats [u8; 8], +0x1C SampleMask u32, +0x24 DSVFormat u8,
//!            +0x25 NumRenderTargets u8, +0x26 PrimitiveTopologyType u8, +0x28 SampleDesc.Count u8,
//!            +0x4C input element count u32, then each element's semantic name (length with its
//!            NUL u32, bytes), index, format, slot, offset, class, step rate (u32 each)
//! ```
//!
//! A shader's code starts with the 24 bytes the code of its program in the title's shader files
//! starts with (`CODE_PREFIX`): that is how a slot is matched to a shader of the pack. In the pack
//! the cache is a run of chunks of 64 KiB, each a zlib stream on a 16-byte boundary or stored.
//!
//! Port of five-star-recomp's reader (`src/FiveStar.Shaders/Cache/`, `ChunkRunReader.cs`,
//! `CachedStateMapping.cs`; C#), https://github.com/ThatRecompDev/five-star-recomp, GPL-3.0;
//! ported to Rust and changed for XCL's graphics history on 2026-11-30. Not ported: the root
//! bindings of each shader, the compute state and the format guess from the registers.

use std::collections::{BTreeMap, HashMap};
use std::ffi::CString;

use miniz_oxide::inflate::core::{decompress, inflate_flags, DecompressorOxide};
use miniz_oxide::inflate::TINFLStatus;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

use crate::hle::d3d12x::{gfx_records, real};

pub(crate) const MAGIC: [u8; 4] = [b'P', b'S', 0x00, 0x09];
pub(crate) const CODE_PREFIX: usize = 24;
const HEADER: usize = 0x80;
const GRAPHICS: usize = 0x70;
const COMPUTE: usize = 0x18;
const SLOTS: usize = 7;
const VERTEX_STATE: usize = 380;
const MESH_SHIFT: usize = 0x54;
const TARGETS: usize = 0x50;
const MAX_INPUTS: u32 = 64;
const CHUNK: usize = 64 << 10;
const MAX_CACHE: u64 = 1 << 30;
/// The most sets of pack shaders one pipeline may be matched to (identical programs under
/// several names).
const MAX_SHADER_SETS: usize = 8;
/// The subobjects of the title's mesh pipeline streams, in its order.
const MESH_LAYOUT: [u32; 15] = [0, 24, 2, 3, 4, 5, 8, 9, 10, 21, 17, 12, 14, 15, 16];

/// D3D12_BLEND of the hardware's blend factors, D3D12_BLEND_OP of its combine functions and
/// D3D12_STENCIL_OP of its stencil ops (0: none).
const BLEND: [i32; 21] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 0, 14, 15, 16, 17, 18, 19, 20, 21];
const BLEND_OP: [i32; 5] = [1, 2, 4, 5, 3];
const STENCIL_OP: [i32; 10] = [1, 2, 0, 3, 0, 4, 5, 6, 7, 8];

fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at.checked_add(4)?).map(|x| u32::from_le_bytes(x.try_into().unwrap()))
}

fn field(v: u32, shift: u32, mask: u32) -> u32 {
    (v >> shift) & mask
}

fn lookup(table: &[i32], hardware: u32) -> i32 {
    table.get(hardware as usize).copied().unwrap_or(0)
}

/// Where the sections of the cache whose header is `head` start: compute records, metadata
/// index, shader index, metadata area, code area, end.
fn sections(head: &[u8]) -> Result<[u64; 6], String> {
    if head.len() < HEADER || head[..4] != MAGIC {
        return Err("not a pipeline cache (magic PS 00 09)".into());
    }
    let n = |at| u64::from(u32_at(head, at).unwrap_or(0));
    let compute = HEADER as u64 + n(0x50) * GRAPHICS as u64;
    let meta_index = compute + n(0x54) * COMPUTE as u64;
    let shader_index = meta_index + n(0x58) * 8;
    let meta = shader_index + n(0x5C) * 8;
    let code = meta + n(0x60);
    Ok([compute, meta_index, shader_index, meta, code, code + n(0x64)])
}

pub(crate) struct Graphics {
    state: u32,
    targets: u32,
    /// the shader (index) of the pixel, vertex and mesh stage, three unused slots and the fetch
    /// shader
    pub shaders: [Option<u32>; SLOTS],
}

pub(crate) struct Compute {
    pub shader: u32,
}

/// A graphics pipeline's fixed-function state: hardware context registers (AMD's names).
pub(crate) struct Registers {
    pub mesh: bool,
    /// PA_CL_CLIP_CNTL
    clip_control: u32,
    /// PA_SU_SC_MODE_CNTL
    mode_control: u32,
    /// PA_SU_POLY_OFFSET_CLAMP, FRONT_SCALE, FRONT_OFFSET
    poly_offset: [f32; 3],
    /// DB_DEPTH_CONTROL
    depth_control: u32,
    /// DB_STENCIL_CONTROL
    stencil_control: u32,
    /// DB_STENCILREFMASK
    stencil_ref_mask: u32,
    /// CB_TARGET_MASK
    target_mask: u32,
    /// CB_BLEND0..7_CONTROL
    blend_control: [u32; 8],
    /// DB_EQAA
    eqaa: u32,
}

pub(crate) struct InputElement {
    pub semantic: CString,
    /// index, format, slot, byte offset, class, step rate
    pub fields: [u32; 6],
}

/// A graphics pipeline's outputs and vertex inputs, as the title gave them to D3D12.
pub(crate) struct Targets {
    /// DXGI_FORMAT of each render target (0 past `count`)
    pub formats: [u8; 8],
    pub count: u8,
    pub depth_format: u8,
    topology: u8,
    samples: u8,
    sample_mask: u32,
    pub inputs: Vec<InputElement>,
}

pub(crate) struct Cache<'a> {
    blob: &'a [u8],
    meta_index: usize,
    meta_count: usize,
    shader_index: usize,
    pub shader_count: usize,
    meta: usize,
    code: usize,
    pub graphics: Vec<Graphics>,
    pub compute: Vec<Compute>,
}

/// The cache in `blob`, which may end inside its code area.
pub(crate) fn parse(blob: &[u8]) -> Result<Cache<'_>, String> {
    let [compute, meta_index, shader_index, meta, code, _] = sections(blob)?;
    if code > blob.len() as u64 {
        return Err("pipeline cache ends before its metadata area does".into());
    }
    let [compute, meta_index, shader_index, meta, code] = [compute, meta_index, shader_index, meta, code].map(|at| at as usize);
    let graphics = blob[HEADER..compute]
        .chunks_exact(GRAPHICS)
        .map(|r| Graphics {
            state: u32_at(r, 0x08).unwrap_or(u32::MAX),
            targets: u32_at(r, 0x0C).unwrap_or(u32::MAX),
            shaders: std::array::from_fn(|slot| u32_at(r, 0x38 + slot * 8).filter(|&shader| shader as i32 >= 0)),
        })
        .collect();
    let compute = blob[compute..meta_index].chunks_exact(COMPUTE).map(|r| Compute { shader: u32_at(r, 0x10).unwrap_or(u32::MAX) }).collect();
    Ok(Cache {
        blob,
        meta_index,
        meta_count: (shader_index - meta_index) / 8,
        shader_index,
        shader_count: (meta - shader_index) / 8,
        meta,
        code,
        graphics,
        compute,
    })
}

impl<'a> Cache<'a> {
    fn entry(&self, table: usize, count: usize, index: u32) -> Result<(usize, usize), String> {
        let at = table + (index as usize).min(count) * 8;
        match (u32_at(self.blob, at), u32_at(self.blob, at + 4)) {
            (Some(offset), Some(size)) if (index as usize) < count => Ok((offset as usize, size as usize)),
            _ => Err(format!("pipeline cache index entry {index} of {count}")),
        }
    }

    fn meta(&self, index: u32) -> Result<&'a [u8], String> {
        let (offset, size) = self.entry(self.meta_index, self.meta_count, index)?;
        self.blob[self.meta..self.code]
            .get(offset..offset.saturating_add(size))
            .ok_or_else(|| format!("metadata entry {index} runs past the metadata area"))
    }

    /// The first bytes of a shader's code (None: shorter, or past the end of a cache cut short).
    pub(crate) fn code_prefix(&self, shader: u32) -> Result<Option<&'a [u8]>, String> {
        let (offset, size) = self.entry(self.shader_index, self.shader_count, shader)?;
        let at = self.code.saturating_add(offset);
        Ok(self.blob.get(at..at.saturating_add(CODE_PREFIX)).filter(|_| size >= CODE_PREFIX))
    }

    /// None: a state entry of a version or kind this reader does not know.
    pub(crate) fn registers(&self, g: &Graphics) -> Result<Option<Registers>, String> {
        let state = self.meta(g.state)?;
        let shift = match u32_at(state, 4) {
            Some(4) => 0,
            Some(6) => MESH_SHIFT,
            _ => return Ok(None),
        };
        if !matches!(u32_at(state, 0), Some(0x4005_D800 | 0x4005_D808 | 0x4005_D810)) || state.len() < VERTEX_STATE + shift {
            return Ok(None);
        }
        let u = |at: usize| u32_at(state, at + shift).unwrap_or(0);
        Ok(Some(Registers {
            mesh: shift != 0,
            clip_control: u(0x9C),
            mode_control: u(0xA0),
            poly_offset: [0xAC, 0xB0, 0xB4].map(|at| f32::from_bits(u(at))),
            depth_control: u(0xB8),
            stencil_control: u(0xBC),
            stencil_ref_mask: u(0xC0),
            target_mask: u(0xCC),
            blend_control: std::array::from_fn(|target| u(0xD0 + target * 4)),
            eqaa: u(0x120),
        }))
    }

    pub(crate) fn targets(&self, g: &Graphics) -> Result<Targets, String> {
        let t = self.meta(g.targets)?;
        if t.len() < TARGETS {
            return Err("pipeline targets entry is shorter than its header".into());
        }
        let count = t[0x25];
        if count > 8 {
            return Err(format!("render-target count {count} is out of range"));
        }
        let elements = u32_at(t, 0x4C).unwrap_or(u32::MAX);
        if elements > MAX_INPUTS {
            return Err(format!("input layout element count {elements} is out of range"));
        }
        let past = || "input layout element runs past its entry".to_string();
        let mut inputs = Vec::new();
        let mut at = TARGETS;
        for _ in 0..elements {
            let name = u32_at(t, at).ok_or_else(past)? as usize;
            let fields = (at + 4).checked_add(name).filter(|_| name >= 1).ok_or_else(past)?;
            let semantic = CString::new(t.get(at + 4..fields - 1).ok_or_else(past)?).map_err(|_| "input layout semantic holds a NUL")?;
            let mut values = [0u32; 6];
            for (i, v) in values.iter_mut().enumerate() {
                *v = u32_at(t, fields.saturating_add(i * 4)).ok_or_else(past)?;
            }
            inputs.push(InputElement { semantic, fields: values });
            at = fields + 24;
        }
        let mut formats = [0u8; 8];
        formats[..count as usize].copy_from_slice(&t[0x10..0x10 + count as usize]);
        Ok(Targets {
            formats,
            count,
            depth_format: t[0x24],
            topology: t[0x26],
            samples: t[0x28],
            sample_mask: u32_at(t, 0x1C).unwrap_or(0),
            inputs,
        })
    }
}

/// The description the title gives D3D12 for a pipeline of state `r` and outputs `t`, but its
/// shaders and input layout. None: the state has depth bounds on, or a blend factor or
/// function D3D12 has no value for.
fn desc(r: &Registers, t: &Targets) -> Option<D3D12_GRAPHICS_PIPELINE_STATE_DESC> {
    let (depth, stencil, mode) = (r.depth_control, r.stencil_control, r.mode_control);
    if depth & 8 != 0 {
        return None;
    }
    let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    // one control for all eight: taken as a title that left IndependentBlendEnable off
    let independent = r.blend_control.iter().any(|&c| c != r.blend_control[0]);
    d.BlendState.IndependentBlendEnable = independent.into();
    for (i, rt) in d.BlendState.RenderTarget.iter_mut().enumerate() {
        *rt = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: 15,
            ..Default::default()
        };
        if i != 0 && !independent {
            continue;
        }
        rt.RenderTargetWriteMask = field(r.target_mask, 4 * i as u32, 15) as u8;
        let color = r.blend_control[i];
        if color & 1 << 30 == 0 {
            continue;
        }
        let alpha = if color & 1 << 29 != 0 { color >> 16 } else { color };
        let alpha_factor = |hardware| match lookup(&BLEND, hardware) {
            3 => 5,
            4 => 6,
            9 => 7,
            10 => 8,
            16 => 18,
            17 => 19,
            factor => factor,
        };
        let v = [
            lookup(&BLEND, field(color, 0, 31)),
            lookup(&BLEND, field(color, 8, 31)),
            lookup(&BLEND_OP, field(color, 5, 7)),
            alpha_factor(field(alpha, 0, 31)),
            alpha_factor(field(alpha, 8, 31)),
            lookup(&BLEND_OP, field(alpha, 5, 7)),
        ];
        if v.contains(&0) {
            return None;
        }
        rt.BlendEnable = true.into();
        (rt.SrcBlend, rt.DestBlend, rt.BlendOp) = (D3D12_BLEND(v[0]), D3D12_BLEND(v[1]), D3D12_BLEND_OP(v[2]));
        (rt.SrcBlendAlpha, rt.DestBlendAlpha, rt.BlendOpAlpha) = (D3D12_BLEND(v[3]), D3D12_BLEND(v[4]), D3D12_BLEND_OP(v[5]));
    }
    d.SampleMask = t.sample_mask;
    d.RasterizerState = D3D12_RASTERIZER_DESC {
        FillMode: if field(mode, 3, 3) != 0 && field(mode, 5, 7) == 1 { D3D12_FILL_MODE_WIREFRAME } else { D3D12_FILL_MODE_SOLID },
        CullMode: match (mode & 1 != 0, mode & 2 != 0) {
            (true, false) => D3D12_CULL_MODE_FRONT,
            (false, true) => D3D12_CULL_MODE_BACK,
            _ => D3D12_CULL_MODE_NONE,
        },
        FrontCounterClockwise: (mode & 4 == 0).into(),
        DepthBias: r.poly_offset[2] as i32,
        DepthBiasClamp: r.poly_offset[0],
        SlopeScaledDepthBias: r.poly_offset[1] / 16.0,
        DepthClipEnable: (r.clip_control & 0x0C00_0000 == 0).into(),
        ForcedSampleCount: match 1 << field(r.eqaa, 8, 7) {
            1 => 0,
            forced => forced,
        },
        ..Default::default()
    };
    let op = |hardware| D3D12_STENCIL_OP(match lookup(&STENCIL_OP, hardware) {
        0 => D3D12_STENCIL_OP_KEEP.0,
        op => op,
    });
    let face = |ops: u32, func: u32| D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: op(field(ops, 0, 15)),
        StencilDepthFailOp: op(field(ops, 8, 15)),
        StencilPassOp: op(field(ops, 4, 15)),
        StencilFunc: D3D12_COMPARISON_FUNC(func as i32 + 1),
    };
    let front = face(stencil, field(depth, 8, 7));
    d.DepthStencilState = D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: (depth & 2 != 0).into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK(field(depth, 2, 1) as i32),
        DepthFunc: D3D12_COMPARISON_FUNC(field(depth, 4, 7) as i32 + 1),
        StencilEnable: (depth & 1 != 0).into(),
        StencilReadMask: field(r.stencil_ref_mask, 8, 255) as u8,
        StencilWriteMask: field(r.stencil_ref_mask, 16, 255) as u8,
        FrontFace: front,
        BackFace: if depth & 0x80 != 0 { face(stencil >> 12, field(depth, 20, 7)) } else { front },
    };
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE(t.topology.into());
    d.NumRenderTargets = t.count.into();
    d.RTVFormats = t.formats.map(|format| DXGI_FORMAT(format.into()));
    d.DSVFormat = DXGI_FORMAT(t.depth_format.into());
    d.SampleDesc = DXGI_SAMPLE_DESC { Count: t.samples.max(1).into(), Quality: 0 };
    Some(d)
}

/// The graphics history entries (`gfx_records`) of pipeline `g`: one for each set of pack
/// shaders its slots are matched to. `shaders`: the `fnv64` of the pack's shaders by the first
/// `CODE_PREFIX` bytes of their code. Err: why it gives none.
fn history_entries(cache: &Cache, g: &Graphics, shaders: &HashMap<[u8; CODE_PREFIX], Vec<u64>>) -> Result<Vec<Vec<u8>>, &'static str> {
    let [pixel, vertex, mesh, unused @ .., _fetch] = g.shaders;
    let (Some(first), false) = (vertex.xor(mesh), unused.iter().any(Option::is_some)) else { return Err("stages") };
    let registers = cache.registers(g).map_err(|_| "damaged entry")?.ok_or("state layout")?;
    if registers.mesh != mesh.is_some() {
        return Err("stages");
    }
    let targets = cache.targets(g).map_err(|_| "damaged entry")?;
    let mut d = desc(&registers, &targets).ok_or("state without a D3D12 value")?;
    let matched = |shader| {
        let prefix = cache.code_prefix(shader).map_err(|_| "damaged entry")?;
        prefix.and_then(|prefix| shaders.get(prefix)).filter(|hashes| !hashes.is_empty()).ok_or("shaders not in the pack")
    };
    let first = matched(first)?;
    let second: Vec<Option<u64>> = match pixel {
        Some(pixel) => matched(pixel)?.iter().copied().map(Some).collect(),
        None => vec![None],
    };
    if first.len() * second.len() > MAX_SHADER_SETS {
        return Err("too many shader sets");
    }
    let inputs: Vec<D3D12_INPUT_ELEMENT_DESC> = targets
        .inputs
        .iter()
        .map(|e| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: windows::core::PCSTR(e.semantic.as_ptr().cast()),
            SemanticIndex: e.fields[0],
            Format: DXGI_FORMAT(e.fields[1] as i32),
            InputSlot: e.fields[2],
            AlignedByteOffset: e.fields[3],
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(e.fields[4] as i32),
            InstanceDataStepRate: e.fields[5],
        })
        .collect();
    if !registers.mesh {
        d.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: inputs.as_ptr(), NumElements: inputs.len() as u32 };
    }
    let mut entries = Vec::new();
    for &a in first {
        for &b in &second {
            let key = real::shader_set_key_of_hashes(std::iter::once(a).chain(b));
            let (a, b) = (real::shader_key_of_hash(a), b.map_or(0, real::shader_key_of_hash));
            entries.push(if registers.mesh {
                gfx_records::encode_mesh(key, [a, b], &MESH_LAYOUT, &d, false).ok_or("stages")?
            } else {
                unsafe { gfx_records::encode(key, [a, b, 0, 0, 0], &d) }
            });
        }
    }
    Ok(entries)
}

/// The graphics history entries of every pipeline of `cache` (`history_entries`), how many
/// pipelines gave some, and how many gave none, by reason.
pub(crate) fn history(cache: &Cache, shaders: &HashMap<[u8; CODE_PREFIX], Vec<u64>>) -> (Vec<Vec<u8>>, usize, BTreeMap<&'static str, usize>) {
    let (mut entries, mut converted, mut skipped) = (Vec::new(), 0, BTreeMap::new());
    for g in &cache.graphics {
        match history_entries(cache, g, shaders) {
            Ok(of_pipeline) => {
                converted += 1;
                entries.extend(of_pipeline);
            }
            Err(why) => *skipped.entry(why).or_default() += 1,
        }
    }
    (entries, converted, skipped)
}

/// The whole zlib stream at `at` of `d` inflated into `out`: the bytes it took and gave.
fn inflate_chunk(d: &[u8], at: usize, out: &mut [u8]) -> Option<(usize, usize)> {
    let input = d.get(at..)?;
    if input.len() < 2 || input[0] != 0x78 || !matches!(input[1], 0x01 | 0x5E | 0x9C | 0xDA) {
        return None;
    }
    let input = &input[..input.len().min(4 * CHUNK)];
    let flags = inflate_flags::TINFL_FLAG_PARSE_ZLIB_HEADER | inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF;
    match decompress(&mut DecompressorOxide::new(), input, out, 0, flags) {
        (TINFLStatus::Done, taken, given) if given > 0 => Some((taken, given)),
        _ => None,
    }
}

/// Where the title's pipeline cache starts in its shader pack `d`: the first zlib stream on a
/// 16-byte boundary whose output starts with `MAGIC`.
fn find(d: &[u8]) -> Option<usize> {
    let flags = inflate_flags::TINFL_FLAG_PARSE_ZLIB_HEADER
        | inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF
        | inflate_flags::TINFL_FLAG_HAS_MORE_INPUT;
    (0..d.len().saturating_sub(1)).step_by(16).find(|&at| {
        if d[at] != 0x78 || !matches!(d[at + 1], 0x01 | 0x5E | 0x9C | 0xDA) {
            return false;
        }
        let mut head = [0u8; 64];
        let (status, _, given) = decompress(&mut DecompressorOxide::new(), &d[at..d.len().min(at + 256)], &mut head, 0, flags);
        status as i8 >= 0 && given >= MAGIC.len() && head[..MAGIC.len()] == MAGIC
    })
}

/// The title's pipeline cache in its shader pack `d` (None: the pack has none), as far as its
/// chunks can be read.
pub(crate) fn extract(d: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let Some(start) = find(d) else { return Ok(None) };
    let mut chunk = vec![0u8; CHUNK];
    let (_, given) = inflate_chunk(d, start, &mut chunk).ok_or("the pipeline cache's first chunk does not inflate")?;
    let size = sections(&chunk[..given])?[5];
    if size > MAX_CACHE {
        return Err(format!("the pipeline cache's header gives it {size} bytes"));
    }
    let size = size as usize;
    let mut out = Vec::new();
    let mut at = start;
    while out.len() < size {
        let want = CHUNK.min(size - out.len());
        if let Some((taken, _)) = inflate_chunk(d, at, &mut chunk).filter(|&(_, given)| given >= want) {
            out.extend_from_slice(&chunk[..want]);
            at = (at + taken).next_multiple_of(16);
            continue;
        }
        // a stored chunk is known by the zlib chunk 64 KiB after it
        let Some(stored) = at.checked_add(CHUNK).and_then(|end| d.get(at..end)) else { break };
        if want < CHUNK || inflate_chunk(d, at + CHUNK, &mut chunk).is_none() {
            break;
        }
        out.extend_from_slice(stored);
        at += CHUNK;
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIXEL_CODE: [u8; CODE_PREFIX] = [0xA1; CODE_PREFIX];
    const FIRST_CODE: [u8; CODE_PREFIX] = [0xB2; CODE_PREFIX];

    fn put(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn state(mesh: bool) -> Vec<u8> {
        let shift = if mesh { MESH_SHIFT } else { 0 };
        let mut s = vec![0u8; VERTEX_STATE + shift];
        put(&mut s, 0, 0x4005_D800);
        put(&mut s, 4, if mesh { 6 } else { 4 });
        put(&mut s, 0xA0 + shift, 2);
        put(&mut s, 0xB0 + shift, 32f32.to_bits());
        put(&mut s, 0xB8 + shift, 2 | 4 | 6 << 4);
        put(&mut s, 0xCC + shift, 0x0F);
        put(&mut s, 0xD0 + shift, 1 << 30 | 4 | 5 << 8);
        put(&mut s, 0x120 + shift, 0x0010_0000);
        s
    }

    fn targets(mesh: bool) -> Vec<u8> {
        let mut t = vec![0u8; TARGETS];
        t[0x10] = 28;
        put(&mut t, 0x1C, u32::MAX);
        (t[0x24], t[0x25], t[0x26], t[0x28]) = (20, 1, 3, 1);
        if !mesh {
            put(&mut t, 0x4C, 1);
            t.extend(9u32.to_le_bytes());
            t.extend(b"POSITION\0");
            for v in [0u32, 6, 0, 12, 0, 0] {
                t.extend(v.to_le_bytes());
            }
        }
        t
    }

    /// A cache of one graphics pipeline (pixel shader 0; vertex or mesh shader 1) and one
    /// compute pipeline of shader 0, with `code` bytes of code area.
    fn sample(mesh: bool, code: usize) -> Vec<u8> {
        let metas = [state(mesh), targets(mesh)];
        let mut out = vec![0u8; HEADER];
        out[..4].copy_from_slice(&MAGIC);
        for (at, v) in [(0x50, 1), (0x54, 1), (0x58, 2), (0x5C, 2), (0x60, metas[0].len() + metas[1].len()), (0x64, code)] {
            put(&mut out, at, v as u32);
        }
        let mut graphics = vec![0xFFu8; GRAPHICS];
        put(&mut graphics, 0x08, 0);
        put(&mut graphics, 0x0C, 1);
        put(&mut graphics, 0x38, 0);
        put(&mut graphics, if mesh { 0x48 } else { 0x40 }, 1);
        out.extend(graphics);
        let mut compute = vec![0u8; COMPUTE];
        put(&mut compute, 0x10, 0);
        out.extend(compute);
        for v in [0, metas[0].len(), metas[0].len(), metas[1].len(), 0, 32, 256, CODE_PREFIX] {
            out.extend((v as u32).to_le_bytes());
        }
        out.extend(metas.concat());
        let mut area = vec![0x33u8; code];
        area[..CODE_PREFIX].copy_from_slice(&PIXEL_CODE);
        area[256..256 + CODE_PREFIX].copy_from_slice(&FIRST_CODE);
        out.extend(area);
        out
    }

    fn code_area(blob: &[u8]) -> usize {
        sections(blob).unwrap()[4] as usize
    }

    #[test]
    fn reads_a_minimal_cache() {
        let blob = sample(false, 280);
        let cache = parse(&blob).unwrap();
        assert_eq!((cache.graphics.len(), cache.compute.len(), cache.shader_count), (1, 1, 2));
        let g = &cache.graphics[0];
        assert_eq!(g.shaders, [Some(0), Some(1), None, None, None, None, None]);
        assert_eq!(cache.compute[0].shader, 0);
        assert_eq!(cache.code_prefix(0).unwrap(), Some(&PIXEL_CODE[..]));
        assert_eq!(cache.code_prefix(1).unwrap(), Some(&FIRST_CODE[..]));
        let t = cache.targets(g).unwrap();
        assert_eq!((t.formats, t.count, t.depth_format), ([28, 0, 0, 0, 0, 0, 0, 0], 1, 20));
        assert_eq!(t.inputs.len(), 1);
        assert_eq!((t.inputs[0].semantic.as_bytes(), t.inputs[0].fields), (&b"POSITION"[..], [0, 6, 0, 12, 0, 0]));
        let r = cache.registers(g).unwrap().unwrap();
        assert!(!r.mesh);
        let d = desc(&r, &t).unwrap();
        let rt = &d.BlendState.RenderTarget;
        assert!(d.BlendState.IndependentBlendEnable.as_bool() && rt[0].BlendEnable.as_bool() && !rt[1].BlendEnable.as_bool());
        assert_eq!((rt[0].SrcBlend, rt[0].DestBlend, rt[0].BlendOp), (D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_OP_ADD));
        assert_eq!((rt[0].SrcBlendAlpha, rt[0].DestBlendAlpha), (D3D12_BLEND_SRC_ALPHA, D3D12_BLEND_INV_SRC_ALPHA));
        assert_eq!((rt[0].RenderTargetWriteMask, rt[1].RenderTargetWriteMask), (15, 0));
        assert_eq!((d.RasterizerState.CullMode, d.RasterizerState.FillMode), (D3D12_CULL_MODE_BACK, D3D12_FILL_MODE_SOLID));
        assert!(d.RasterizerState.FrontCounterClockwise.as_bool() && d.RasterizerState.DepthClipEnable.as_bool());
        assert_eq!((d.RasterizerState.SlopeScaledDepthBias, d.RasterizerState.ForcedSampleCount), (2.0, 0));
        let z = &d.DepthStencilState;
        assert!(z.DepthEnable.as_bool() && !z.StencilEnable.as_bool());
        assert_eq!((z.DepthWriteMask, z.DepthFunc), (D3D12_DEPTH_WRITE_MASK_ALL, D3D12_COMPARISON_FUNC_GREATER_EQUAL));
        assert_eq!((z.FrontFace.StencilFailOp, z.BackFace.StencilFunc), (D3D12_STENCIL_OP_KEEP, D3D12_COMPARISON_FUNC_NEVER));
        assert_eq!((d.NumRenderTargets, d.RTVFormats[0].0, d.DSVFormat.0, d.SampleDesc.Count, d.SampleMask), (1, 28, 20, 1, u32::MAX));
        assert_eq!(d.PrimitiveTopologyType, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
    }

    #[test]
    fn one_blend_control_for_all_targets_is_not_independent_blend() {
        let mut blob = sample(false, 280);
        let state = code_area(&blob) - targets(false).len() - VERTEX_STATE;
        for target in 1..8 {
            put(&mut blob, state + 0xD0 + target * 4, 1 << 30 | 4 | 5 << 8);
        }
        let cache = parse(&blob).unwrap();
        let g = &cache.graphics[0];
        let d = desc(&cache.registers(g).unwrap().unwrap(), &cache.targets(g).unwrap()).unwrap();
        let rt = &d.BlendState.RenderTarget;
        assert!(!d.BlendState.IndependentBlendEnable.as_bool() && rt[0].BlendEnable.as_bool() && !rt[7].BlendEnable.as_bool());
        assert_eq!((rt[7].SrcBlend, rt[7].DestBlend, rt[7].RenderTargetWriteMask), (D3D12_BLEND_ONE, D3D12_BLEND_ZERO, 15));
    }

    #[test]
    fn a_cache_cut_short_is_refused_or_read_to_its_end() {
        let blob = sample(false, 280);
        let code = code_area(&blob);
        for end in 0..blob.len() {
            let Ok(cache) = parse(&blob[..end]) else {
                assert!(end < code, "{end}");
                continue;
            };
            assert!(end >= code, "{end}");
            let g = &cache.graphics[0];
            assert!(cache.registers(g).unwrap().is_some() && cache.targets(g).is_ok());
            assert_eq!(cache.code_prefix(0).unwrap().is_some(), end >= code + CODE_PREFIX);
            assert_eq!(cache.code_prefix(1).unwrap(), None);
        }
    }

    #[test]
    fn other_bytes_are_not_a_cache() {
        let mut blob = sample(false, 280);
        blob[3] = 8;
        assert!(parse(&blob).is_err());
        assert!(parse(&[]).is_err());
        assert_eq!(extract(&blob).unwrap(), None);
    }

    #[test]
    fn counts_lengths_and_offsets_past_their_area_are_errors() {
        let blob = sample(false, 280);
        for count in [0x50, 0x54, 0x58, 0x5C, 0x60] {
            let mut huge = blob.clone();
            put(&mut huge, count, u32::MAX);
            assert!(parse(&huge).is_err(), "{count:#x}");
        }
        let code = code_area(&blob);
        let targets_at = code - targets(false).len();
        let meta_index = HEADER + GRAPHICS + COMPUTE;
        let damaged = |at: usize, v: u32, check: &dyn Fn(&Cache)| {
            let mut bytes = blob.clone();
            put(&mut bytes, at, v);
            check(&parse(&bytes).unwrap());
        };
        // an entry index past the index, an entry past the metadata area, one that wraps
        damaged(HEADER + 0x08, 2, &|c| assert!(c.registers(&c.graphics[0]).is_err()));
        damaged(HEADER + 0x0C, u32::MAX, &|c| assert!(c.targets(&c.graphics[0]).is_err()));
        damaged(meta_index + 12, u32::MAX, &|c| assert!(c.targets(&c.graphics[0]).is_err()));
        damaged(meta_index + 8, u32::MAX, &|c| assert!(c.targets(&c.graphics[0]).is_err()));
        damaged(meta_index + 4, VERTEX_STATE as u32 - 1, &|c| assert!(c.registers(&c.graphics[0]).unwrap().is_none()));
        // a state of another version or kind
        damaged(targets_at - VERTEX_STATE, 0x4005_D900, &|c| assert!(c.registers(&c.graphics[0]).unwrap().is_none()));
        damaged(targets_at - VERTEX_STATE + 4, 5, &|c| assert!(c.registers(&c.graphics[0]).unwrap().is_none()));
        // too many render targets or elements, a name longer than the entry, a name of no bytes
        damaged(targets_at + 0x24, 9 << 8, &|c| assert!(c.targets(&c.graphics[0]).is_err()));
        damaged(targets_at + 0x4C, MAX_INPUTS + 1, &|c| assert!(c.targets(&c.graphics[0]).is_err()));
        damaged(targets_at + 0x4C, 2, &|c| assert!(c.targets(&c.graphics[0]).is_err()));
        damaged(targets_at + TARGETS, u32::MAX, &|c| assert!(c.targets(&c.graphics[0]).is_err()));
        damaged(targets_at + TARGETS, 0x7FFF_FFFF, &|c| assert!(c.targets(&c.graphics[0]).is_err()));
        damaged(targets_at + TARGETS, 0, &|c| assert!(c.targets(&c.graphics[0]).is_err()));
        // a shader past the index, code past the cache
        damaged(HEADER + GRAPHICS + 0x10, 2, &|c| assert!(c.code_prefix(c.compute[0].shader).is_err()));
        damaged(meta_index + 16, u32::MAX, &|c| assert_eq!(c.code_prefix(0).unwrap(), None));
        damaged(meta_index + 20, CODE_PREFIX as u32 - 1, &|c| assert_eq!(c.code_prefix(0).unwrap(), None));
    }

    fn pack_of(blob: &[u8], stored: Option<usize>) -> (Vec<u8>, usize) {
        let mut pack = vec![0x11u8; 0x47];
        pack.resize(0x50, 0);
        let start = pack.len();
        for (i, chunk) in blob.chunks(CHUNK).enumerate() {
            if stored == Some(i) {
                pack.extend_from_slice(chunk);
            } else {
                pack.extend(miniz_oxide::deflate::compress_to_vec_zlib(chunk, 6));
            }
            pack.resize(pack.len().next_multiple_of(16), 0);
        }
        (pack, start)
    }

    #[test]
    fn finds_and_reads_the_cache_in_a_pack() {
        let blob = sample(false, 2 * CHUNK + 4000);
        let (pack, start) = pack_of(&blob, None);
        assert_eq!(find(&pack), Some(start));
        assert_eq!(extract(&pack).unwrap().as_deref(), Some(&blob[..]));
        assert_eq!(extract(&pack_of(&blob, Some(1)).0).unwrap().as_deref(), Some(&blob[..]));
        // without its last chunk it is read as far as it goes
        let (whole, _) = pack_of(&blob[..2 * CHUNK], None);
        let cut = extract(&pack[..whole.len()]).unwrap().unwrap();
        assert_eq!(cut, blob[..2 * CHUNK]);
        assert!(parse(&cut).is_ok());
        assert_eq!(extract(&[0x11; 4096]).unwrap(), None);
        assert_eq!(extract(&[]).unwrap(), None);
    }

    #[test]
    fn a_header_that_gives_too_many_bytes_is_refused() {
        let mut blob = sample(false, 280);
        put(&mut blob, 0x60, u32::MAX);
        assert!(extract(&pack_of(&blob, None).0).is_err());
    }

    #[test]
    fn a_pipeline_becomes_a_history_entry_for_each_set_of_its_pack_shaders() {
        let shaders = HashMap::from([(PIXEL_CODE, vec![7u64]), (FIRST_CODE, vec![8, 9])]);
        for mesh in [false, true] {
            let blob = sample(mesh, 280);
            let cache = parse(&blob).unwrap();
            let (entries, converted, skipped) = history(&cache, &shaders);
            assert_eq!((entries.len(), converted, skipped.len()), (2, 1, 0));
            for (entry, first) in entries.iter().zip([8u64, 9]) {
                let keys = [real::shader_key_of_hash(first), real::shader_key_of_hash(7)];
                let key = real::shader_set_key_of_hashes([first, 7]);
                match gfx_records::decode(entry).unwrap() {
                    gfx_records::Entry::Pipeline(record) if !mesh => {
                        assert_eq!((record.key, record.shaders, record.depth_bounds), (key, [keys[0], keys[1], 0, 0, 0], false));
                        let d = record.desc([None; 5]);
                        assert_eq!((d.NumRenderTargets, d.InputLayout.NumElements, d.DSVFormat.0), (1, 1, 20));
                    }
                    gfx_records::Entry::MeshPipeline(record) if mesh => {
                        assert_eq!((record.key, record.shaders, record.layout.as_slice()), (key, keys, &MESH_LAYOUT[..]));
                        assert_eq!((record.state().NumRenderTargets, record.state().RasterizerState.CullMode), (1, D3D12_CULL_MODE_BACK));
                    }
                    _ => panic!("entry of the other kind"),
                }
            }
            let (entries, converted, skipped) = history(&cache, &HashMap::from([(PIXEL_CODE, vec![7u64])]));
            assert_eq!((entries.len(), converted, skipped), (0, 0, BTreeMap::from([("shaders not in the pack", 1)])));
        }
    }

    #[test]
    fn pipelines_this_reader_cannot_describe_are_counted() {
        let shaders = HashMap::from([(PIXEL_CODE, vec![7u64]), (FIRST_CODE, (0..9).collect())]);
        let blob = sample(false, 280);
        let skipped = |change: &dyn Fn(&mut Vec<u8>)| {
            let mut bytes = blob.clone();
            change(&mut bytes);
            history(&parse(&bytes).unwrap(), &shaders).2.into_keys().collect::<Vec<_>>()
        };
        let state = code_area(&blob) - targets(false).len() - VERTEX_STATE;
        assert_eq!(skipped(&|_| ()), ["too many shader sets"]);
        assert_eq!(skipped(&|b| put(b, HEADER + 0x48, 1)), ["stages"]);
        assert_eq!(skipped(&|b| put(b, HEADER + 0x50, 1)), ["stages"]);
        assert_eq!(skipped(&|b| put(b, HEADER + 0x40, u32::MAX)), ["stages"]);
        assert_eq!(skipped(&|b| put(b, state, 0)), ["state layout"]);
        assert_eq!(skipped(&|b| put(b, state + 0xB8, 8)), ["state without a D3D12 value"]);
        assert_eq!(skipped(&|b| put(b, state + 0xD0, 1 << 30 | 11)), ["state without a D3D12 value"]);
        assert_eq!(skipped(&|b| put(b, HEADER + 0x0C, 7)), ["damaged entry"]);
    }
}
