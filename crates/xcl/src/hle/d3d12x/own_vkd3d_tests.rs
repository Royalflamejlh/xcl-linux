//! What the branch's own vkd3d-proton (`linux/vkd3d/`) does for XCL. Each test fails on a stock
//! vkd3d-proton; the SPIR-V one runs under Wine only, the other passes on Windows as well.

use std::ffi::c_void;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;

fn device() -> Option<ID3D12Device> {
    let mut dev: Option<ID3D12Device> = None;
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.ok()?;
    dev
}

unsafe fn buffer(dev: &ID3D12Device, heap: D3D12_HEAP_TYPE, len: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut res: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res).unwrap();
    res.unwrap()
}

unsafe fn mapped(res: &ID3D12Resource) -> *mut u32 {
    let mut p: *mut c_void = std::ptr::null_mut();
    res.Map(0, None, Some(&mut p)).unwrap();
    p as *mut u32
}

unsafe fn run(dev: &ID3D12Device, queue: &ID3D12CommandQueue, list: &ID3D12GraphicsCommandList) {
    list.Close().unwrap();
    queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
    let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
    queue.Signal(&fence, 1).unwrap();
    crate::gpu::fence::wait(&fence, 1, dev, None, 5000).unwrap();
}

/// The object's vtable pointer now points at a copy of its first `slots` entries, as an object
/// XCL adopted has; the entry before the table comes along (an adopted table's original, which
/// XCL's own methods read when an earlier test in the process had the object adopted).
unsafe fn replace_vtable(obj: *mut c_void, slots: usize) {
    let vt = *(obj as *const *const usize);
    let copy: &'static mut [usize] = Box::leak(std::slice::from_raw_parts(vt.sub(1), slots + 1).to_vec().into_boxed_slice());
    *(obj as *mut *const usize) = copy.as_ptr().add(1);
}

#[test]
fn gpu_a_list_and_allocator_with_replaced_vtables_record_and_submit() {
    let Some(dev) = device() else {
        return crate::gpu::recomp::runner::skip_test("no D3D12 device");
    };
    unsafe {
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let src = buffer(&dev, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        let dst = buffer(&dev, D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        let (from, to) = (mapped(&src), mapped(&dst));
        replace_vtable(alloc.as_raw(), 9);
        replace_vtable(list.as_raw(), 60);
        replace_vtable(src.as_raw(), 15);

        from.write_volatile(0x1234_5678);
        list.CopyBufferRegion(&dst, 0, &src, 0, 4);
        run(&dev, &queue, &list);
        assert_eq!(to.read_volatile(), 0x1234_5678, "a list with a replaced vtable was not executed");

        alloc.Reset().unwrap();
        list.Reset(&alloc, None).expect("Reset with an allocator whose vtable was replaced");
        from.write_volatile(0x9abc_def0);
        list.CopyBufferRegion(&dst, 4, &src, 0, 4);
        run(&dev, &queue, &list);
        assert_eq!(to.add(1).read_volatile(), 0x9abc_def0);
    }
}

/// `spirv` in the container the branch's vkd3d-proton takes in place of DXIL for a compute shader.
fn spirv_blob(spirv: &[u8], workgroup: [u16; 3]) -> Vec<u8> {
    let mut blob = Vec::with_capacity(32 + spirv.len());
    blob.extend_from_slice(b"XSPV");
    for word in [1u32, 32, spirv.len() as u32] {
        blob.extend_from_slice(&word.to_le_bytes());
    }
    for n in workgroup {
        blob.extend_from_slice(&n.to_le_bytes());
    }
    blob.resize(32, 0);
    blob.extend_from_slice(spirv);
    blob
}

/// `own_vkd3d/affine.hlsl` (`buf[i] = buf[i] * 3 + 7 + i`) over `input`, from shader bytes `cs`.
unsafe fn affine(dev: &ID3D12Device, queue: &ID3D12CommandQueue, cs: &[u8], input: &[u32]) -> windows::core::Result<Vec<u32>> {
    let len = 4 * input.len() as u64;
    let param = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 } },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: 1, pParameters: &param, ..Default::default() };
    let mut serialized = None;
    D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut serialized, None)?;
    let serialized = serialized.unwrap();
    let root: ID3D12RootSignature = dev.CreateRootSignature(0, std::slice::from_raw_parts(serialized.GetBufferPointer() as *const u8, serialized.GetBufferSize()))?;
    let pso: ID3D12PipelineState = dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::transmute_copy(&root),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const c_void, BytecodeLength: cs.len() },
        ..Default::default()
    })?;

    let src = buffer(dev, D3D12_HEAP_TYPE_UPLOAD, len, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    let work = buffer(dev, D3D12_HEAP_TYPE_DEFAULT, len, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    let dst = buffer(dev, D3D12_HEAP_TYPE_READBACK, len, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    std::ptr::copy_nonoverlapping(input.as_ptr(), mapped(&src), input.len());
    // one submit per step: a buffer is back in COMMON after each
    let step = |record: &dyn Fn(&ID3D12GraphicsCommandList)| {
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        record(&list);
        run(dev, queue, &list);
    };
    step(&|list| list.CopyBufferRegion(&work, 0, &src, 0, len));
    step(&|list| {
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pso);
        list.SetComputeRootUnorderedAccessView(0, work.GetGPUVirtualAddress());
        list.Dispatch(input.len() as u32 / 4, 1, 1);
    });
    step(&|list| list.CopyBufferRegion(&dst, 0, &work, 0, len));
    Ok(std::slice::from_raw_parts(mapped(&dst), input.len()).to_vec())
}

/// `own_vkd3d/affine.spv` is `affine.dxil` through the dxil-spirv of `third_party/vkd3d-proton`
/// (`dxil-spirv affine.dxil --output affine.spv --root-descriptor uav 0 0`).
#[test]
fn gpu_a_spirv_blob_runs_as_the_dxil_it_was_converted_from() {
    if !crate::util::under_wine() {
        return crate::gpu::recomp::runner::skip_test("SPIR-V blobs are vkd3d-proton's");
    }
    let Some(dev) = device() else {
        return crate::gpu::recomp::runner::skip_test("no D3D12 device");
    };
    unsafe {
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let input: Vec<u32> = (0..64).map(|i| 1000 + 17 * i).collect();
        let want: Vec<u32> = input.iter().enumerate().map(|(i, v)| v * 3 + 7 + i as u32).collect();
        let from_dxil = affine(&dev, &queue, include_bytes!("own_vkd3d/affine.dxil"), &input).expect("the DXIL pipeline");
        assert_eq!(from_dxil, want);
        let blob = spirv_blob(include_bytes!("own_vkd3d/affine.spv"), [4, 1, 1]);
        let from_spirv = affine(&dev, &queue, &blob, &input).expect("a pipeline from a SPIR-V blob");
        assert_eq!(from_spirv, from_dxil);
    }
}
