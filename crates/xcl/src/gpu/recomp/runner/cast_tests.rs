//! Can ONE texture be written as R32_UINT through a UAV and
//! read as R9G9B9E5_SHAREDEXP through an SRV, by relaxed format casting (OPTIONS12, a cast list
//! at creation on ID3D12Device10)? The retail title packs light that way and gives its own cast
//! list at creation. Two routes, as XCL creates textures: committed (CreateCommittedResource3)
//! and reserved (CreateReservedResource2, 64KB_UNDEFINED_SWIZZLE, its tiles mapped by a second
//! queue that the work waits for, as XCL's tile queue does). Every texel is compared bit for bit
//! with a CPU decode, and the debug layer (where it exists) must report no error. The texture's
//! transitions go through `cast_list::read_state` as XCL sends a title's. The title makes it in
//! UNORDERED_ACCESS and writes it with no barrier first; it is made in layout COMMON and moved to
//! UNORDERED_ACCESS on the second queue, which the work's queue waits for (`vram::Pages::settle`;
//! made in the UNORDERED_ACCESS layout, the first legacy barrier is error 1350). Later submissions
//! read it with no barrier, as a title does once it has moved it to a read state (the texture is
//! made with a barrier layout, so the debug layer checks the layout each submission starts in:
//! error 1334 otherwise). It runs in a
//! child process, so the debug layer stays out of the other tests. This is the route
//! `hle::d3d12x::cast_list` takes.

use super::*;

const CHILD: &str = "XCL_TEST_CAST_CHILD";
const W: u32 = 256;
const H: u32 = 256;

const SRC: &str = r#"
#define RS "DescriptorTable(UAV(u0), SRV(t0, flags = DATA_VOLATILE)), UAV(u1)"
RWTexture2D<uint> words : register(u0);
Texture2D<float4> light : register(t0);
RWByteAddressBuffer res : register(u1);
uint word(uint2 p) { return ((p.x * 2u + 1u) & 511u) | (((p.y * 2u + 3u) & 511u) << 9) | ((((p.x ^ p.y) * 5u) & 511u) << 18) | (((p.x + p.y) % 32u) << 27); }
[RootSignature(RS)] [numthreads(8, 8, 1)] void write(uint3 id : SV_DispatchThreadID) { words[id.xy] = word(id.xy); }
[RootSignature(RS)] [numthreads(8, 8, 1)] void read(uint3 id : SV_DispatchThreadID) { res.Store3((id.y * 256u + id.x) * 12u, asuint(light.Load(int3(id.xy, 0)).rgb)); }
"#;

/// The packed word of texel (x, y), as the shader's `word`.
fn word(x: u32, y: u32) -> u32 {
    ((x * 2 + 1) & 511) | (((y * 2 + 3) & 511) << 9) | ((((x ^ y) * 5) & 511) << 18) | (((x + y) % 32) << 27)
}

/// R9G9B9E5_SHAREDEXP decoded: each 9-bit mantissa · 2^(exponent − 15 − 9), exact in f32.
fn decode(w: u32) -> [f32; 3] {
    let scale = 2f32.powi((w >> 27) as i32 - 24);
    [(w & 511) as f32 * scale, ((w >> 9) & 511) as f32 * scale, ((w >> 18) & 511) as f32 * scale]
}

#[test]
fn decode_matches_the_format() {
    assert_eq!(decode(1 | (15 + 9) << 27), [1.0, 0.0, 0.0]);
    assert_eq!(decode(128 << 9 | 16 << 27), [0.0, 0.5, 0.0]);
}

#[test]
fn gpu_one_texture_written_r32_uint_reads_as_r9g9b9e5_by_its_cast_list() {
    if std::env::var_os(CHILD).is_some() {
        return unsafe { child() };
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "gpu::recomp::runner::cast_tests::gpu_one_texture_written_r32_uint_reads_as_r9g9b9e5_by_its_cast_list", "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    for l in text.lines().filter(|l| l.contains("CAST") || l.contains("SKIPPED") || l.contains("panicked")) {
        println!("{l}");
    }
    if let Some(l) = text.lines().find(|l| l.contains("SKIPPED")) {
        return skip_test(l.split("SKIPPED").nth(1).unwrap_or("").trim_start_matches(|c: char| !c.is_alphanumeric()));
    }
    assert!(out.status.success(), "the child failed:\n{text}");
}

unsafe fn child() {
    let debug = crate::gpu::agility::enable_debug_layer().is_ok();
    let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory6>() else { return skip_test("no DXGI factory") };
    let Ok(adapter) = factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE) else { return skip_test("no GPU") };
    let Ok(dev) = crate::gpu::agility::create_device(&adapter, D3D_FEATURE_LEVEL_12_0) else { return skip_test("no GPU") };
    let name = adapter.GetDesc1().map(|d| String::from_utf16_lossy(&d.Description).trim_end_matches('\0').to_string()).unwrap_or_default();
    let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    let queried = dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &mut o12 as *mut _ as *mut std::ffi::c_void, std::mem::size_of_val(&o12) as u32).is_ok();
    println!(
        "CAST adapter {name}, Agility {:?}, debug layer {}, OPTIONS12 {}: RelaxedFormatCastingSupported {}, EnhancedBarriersSupported {}",
        crate::gpu::agility::loaded().map(|(v, _)| v),
        if debug { "on" } else { "not available" },
        if queried { "answered" } else { "NOT answered" },
        o12.RelaxedFormatCastingSupported.as_bool(),
        o12.EnhancedBarriersSupported.as_bool()
    );
    let Ok(dev10) = dev.cast::<ID3D12Device10>() else { return skip_test("no ID3D12Device10") };
    if !o12.RelaxedFormatCastingSupported.as_bool() {
        return skip_test("no relaxed format casting (OPTIONS12)");
    }
    if let Err(why) = super::super::dxc::location() {
        return skip_test(&format!("no DXC: {why}"));
    }
    for reserved in [false, true] {
        let route = if reserved { "reserved (CreateReservedResource2, 64KB_UNDEFINED_SWIZZLE, tiles on a second queue)" } else { "committed (CreateCommittedResource3)" };
        match run(&dev, &dev10, reserved) {
            Ok(()) => println!("CAST {route}: all {} texels bit-exact", W * H),
            Err(why) => panic!("CAST {route}: {why} (device: {:?})", dev.GetDeviceRemovedReason()),
        }
    }
    if debug {
        let errors = debug_errors(&dev);
        println!("CAST debug layer: {} error/corruption message(s){}", errors.len(), errors.iter().map(|m| format!("\n  CAST   {m}")).collect::<String>());
        assert!(errors.is_empty(), "the debug layer reported errors");
    }
    assert!(dev.GetDeviceRemovedReason().is_ok(), "the device was removed");
    println!("CAST no device removal");
}

/// The debug layer's error and corruption messages so far.
unsafe fn debug_errors(dev: &ID3D12Device) -> Vec<String> {
    let Ok(q) = dev.cast::<ID3D12InfoQueue>() else { return Vec::new() };
    let mut out = Vec::new();
    for i in 0..q.GetNumStoredMessages() {
        let mut len = 0usize;
        if q.GetMessage(i, None, &mut len).is_err() || len == 0 {
            continue;
        }
        let mut buf = vec![0u64; len.div_ceil(8)];
        let m = buf.as_mut_ptr() as *mut D3D12_MESSAGE;
        if q.GetMessage(i, Some(m), &mut len).is_ok() && matches!((*m).Severity, D3D12_MESSAGE_SEVERITY_ERROR | D3D12_MESSAGE_SEVERITY_CORRUPTION) {
            let text = (*m).pDescription;
            out.push(if text.is_null() { String::new() } else { std::ffi::CStr::from_ptr(text as *const std::ffi::c_char).to_string_lossy().into_owned() });
        }
    }
    out
}

unsafe fn transition(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: transmute_copy(r), Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, StateBefore: before, StateAfter: after }),
        },
    }
}

/// The title's transition of the cast texture as XCL sends it: both states through
/// `cast_list::read_state`, and no barrier where they meet (`list_x`).
unsafe fn move_tex(list: &ID3D12GraphicsCommandList, tex: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    let pc = |s: D3D12_RESOURCE_STATES| D3D12_RESOURCE_STATES(crate::hle::d3d12x::cast_list::read_state(s.0 as u32) as i32);
    if pc(before) != pc(after) {
        list.ResourceBarrier(&[transition(tex, pc(before), pc(after))]);
    }
}

/// Every texel read back as RGB9E5 against the CPU decode of the word written there.
unsafe fn check(readback: &ID3D12Resource, when: &str) -> Result<(), String> {
    let mut p = std::ptr::null_mut();
    readback.Map(0, None, Some(&mut p)).map_err(|x| x.to_string())?;
    let got = std::slice::from_raw_parts(p as *const u32, (W * H * 3) as usize).to_vec();
    readback.Unmap(0, None);
    let mut bad = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let want = decode(word(x, y)).map(f32::to_bits);
            let at = ((y * W + x) * 3) as usize;
            if got[at..at + 3] != want {
                bad.push(format!("({x}, {y}) word {:#010x}: got {:08x?}, want {want:08x?}", word(x, y), &got[at..at + 3]));
            }
        }
    }
    if !bad.is_empty() {
        return Err(format!("{when}: {} of {} texels differ; first: {}", bad.len(), W * H, bad.iter().take(3).cloned().collect::<Vec<_>>().join("; ")));
    }
    Ok(())
}

unsafe fn buffer(dev: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, flags: D3D12_RESOURCE_FLAGS) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default() };
    let mut r: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r).map_err(|e| e.to_string())?;
    r.ok_or_else(|| "buffer".into())
}

/// One route: the texture made with its cast list, written as words, read as RGB9E5, compared.
unsafe fn run(dev: &ID3D12Device, dev10: &ID3D12Device10, reserved: bool) -> Result<(), String> {
    let e = |x: windows::core::Error| x.to_string();
    let casts = [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP];
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: W as u64,
        Height: H,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: if reserved { D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE } else { D3D12_TEXTURE_LAYOUT_UNKNOWN },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).map_err(e)?;
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(e)?;
    let mut tex: Option<ID3D12Resource> = None;
    // (the layout it is made in, as `vram` makes a cast-list writer)
    let made_in = D3D12_BARRIER_LAYOUT_COMMON;
    // (kept alive with the texture: its tiles' memory; the second queue, as XCL's tile queue,
    // maps them and moves the texture to the title's state: the work's queue waits for it)
    let mut _heap: Option<ID3D12Heap> = None;
    let tq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).map_err(e)?;
    if reserved {
        dev10.CreateReservedResource2(&desc, made_in, None, None::<&ID3D12ProtectedResourceSession>, Some(&casts[..]), &mut tex).map_err(|x| format!("CreateReservedResource2: {x}"))?;
        let tex = tex.as_ref().ok_or("no texture")?;
        let mut tiles = 0u32;
        dev.GetResourceTiling(tex, Some(&mut tiles), None, None, None, 0, std::ptr::null_mut());
        let hdesc = D3D12_HEAP_DESC { SizeInBytes: tiles as u64 * 65536, Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, Alignment: 0, Flags: D3D12_HEAP_FLAG_DENY_BUFFERS | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES };
        dev.CreateHeap(&hdesc, &mut _heap).map_err(|x| format!("CreateHeap: {x}"))?;
        let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
        let region = D3D12_TILE_REGION_SIZE { NumTiles: tiles, UseBox: false.into(), ..Default::default() };
        let (flag, offset) = (D3D12_TILE_RANGE_FLAG_NONE, 0u32);
        tq.UpdateTileMappings(tex, 1, Some(&coord), Some(&region), _heap.as_ref(), 1, Some(&flag), Some(&offset), Some(&tiles), D3D12_TILE_MAPPING_FLAG_NONE);
        println!("CAST reserved texture: {tiles} tiles mapped on the tile queue");
    } else {
        let desc1 = D3D12_RESOURCE_DESC1 {
            Dimension: desc.Dimension,
            Alignment: 0,
            Width: desc.Width,
            Height: desc.Height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: desc.Format,
            SampleDesc: desc.SampleDesc,
            Layout: desc.Layout,
            Flags: desc.Flags,
            SamplerFeedbackMipRegion: Default::default(),
        };
        dev10
            .CreateCommittedResource3(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc1, made_in, None, None::<&ID3D12ProtectedResourceSession>, Some(&casts[..]), &mut tex)
            .map_err(|x| format!("CreateCommittedResource3: {x}"))?;
    }
    let tex = tex.ok_or("no texture")?;
    // the title made it in UNORDERED_ACCESS: there on the second queue before the work
    let settle_alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
    let settle: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &settle_alloc, None).map_err(e)?;
    let made = crate::hle::d3d12x::cast_list::read_state(D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32);
    if made_in == D3D12_BARRIER_LAYOUT_COMMON && made != 0 {
        settle.ResourceBarrier(&[transition(&tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATES(made as i32))]);
    }
    settle.Close().map_err(e)?;
    tq.ExecuteCommandLists(&[Some(settle.cast().map_err(e)?)]);
    tq.Signal(&fence, 1).map_err(e)?;
    queue.Wait(&fence, 1).map_err(e)?;
    let bytes = (W * H * 12) as u64;
    let res = buffer(dev, bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
    let readback = buffer(dev, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE)?;

    let heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default() }).map_err(e)?;
    let step = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
    let cpu = heap.GetCPUDescriptorHandleForHeapStart();
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: DXGI_FORMAT_R32_UINT, ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D, Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } } };
    dev.CreateUnorderedAccessView(&tex, None::<&ID3D12Resource>, Some(&uav), cpu);
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 } },
    };
    dev.CreateShaderResourceView(&tex, Some(&srv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + step });

    let write = super::super::dxc::compile(SRC, "write", "cs_6_6", &[])?;
    let read = super::super::dxc::compile(SRC, "read", "cs_6_6", &[])?;
    let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &write).map_err(|x| format!("root signature: {x}"))?;
    let pso = |cs: &[u8]| -> Result<ID3D12PipelineState, String> {
        dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: transmute_copy(&rs), CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as _, BytecodeLength: cs.len() }, ..Default::default() }).map_err(|x| x.to_string())
    };
    let (pw, pr) = (pso(&write)?, pso(&read)?);

    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(e)?;
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(e)?;
    // (the SRV range is DATA_VOLATILE: the table is bound while the texture is still written)
    let bind = || {
        list.SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
        list.SetComputeRootUnorderedAccessView(1, res.GetGPUVirtualAddress());
    };
    list.SetDescriptorHeaps(&[Some(heap.clone())]);
    list.SetComputeRootSignature(&rs);
    // (no barrier: the title has it in UNORDERED_ACCESS since it made it)
    bind();
    list.SetPipelineState(&pw);
    list.Dispatch(W / 8, H / 8, 1);
    move_tex(&list, &tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    bind();
    list.SetPipelineState(&pr);
    list.Dispatch(W / 8, H / 8, 1);
    list.ResourceBarrier(&[transition(&res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
    list.CopyResource(&readback, &res);
    list.Close().map_err(e)?;
    queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
    queue.Signal(&fence, 2).map_err(e)?;
    crate::gpu::fence::wait(&fence, 2, dev, None, 10_000).map_err(|x| format!("{x}"))?;

    check(&readback, "the first submission")?;

    // later submissions: the texture read with no barrier in the read state the last one left it
    // in; in the first of them also written again and moved back to that state
    let (nps, ua) = (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    for round in 0..2u64 {
        alloc.Reset().map_err(e)?;
        list.Reset(&alloc, None).map_err(e)?;
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootSignature(&rs);
        // (the results buffer decayed to COMMON after the last submission)
        list.ResourceBarrier(&[transition(&res, D3D12_RESOURCE_STATE_COMMON, ua)]);
        bind();
        list.SetPipelineState(&pr);
        list.Dispatch(W / 8, H / 8, 1);
        if round == 0 {
            move_tex(&list, &tex, nps, ua);
            bind();
            list.SetPipelineState(&pw);
            list.Dispatch(W / 8, H / 8, 1);
            move_tex(&list, &tex, ua, nps);
        }
        list.ResourceBarrier(&[transition(&res, ua, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyResource(&readback, &res);
        list.Close().map_err(e)?;
        queue.ExecuteCommandLists(&[Some(list.cast().map_err(e)?)]);
        queue.Signal(&fence, 3 + round).map_err(e)?;
        crate::gpu::fence::wait(&fence, 3 + round, dev, None, 10_000).map_err(|x| format!("{x}"))?;
        check(&readback, &format!("submission {}, read with no barrier", 2 + round))?;
    }
    Ok(())
}
