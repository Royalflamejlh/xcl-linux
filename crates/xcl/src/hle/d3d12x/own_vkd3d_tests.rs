//! What the branch's own vkd3d-proton (`linux/vkd3d/`) does for XCL. Each test passes on Windows
//! as well, and fails on a stock vkd3d-proton.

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
/// XCL adopted has.
unsafe fn replace_vtable(obj: *mut c_void, slots: usize) {
    let vt = *(obj as *const *const usize);
    let copy: &'static mut [usize] = Box::leak(std::slice::from_raw_parts(vt, slots).to_vec().into_boxed_slice());
    *(obj as *mut *const usize) = copy.as_ptr();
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
