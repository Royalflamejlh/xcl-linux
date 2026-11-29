//! The console device is also an IDXGIDevice: titles reach the display output through it
//! (device → IDXGIDevice1 → GetAdapter → EnumOutputs, the output SetFrameIntervalX takes –
//! as Microsoft's public GDK samples do). A PC D3D12 device is not, so a small object answers
//! IDXGIDevice / 1 / 2 / 3 / 4 with the device's real adapter; every other interface is the
//! device's. Console code only (`real::dev_qi_x`): DXGI asks the device the same and needs the
//! PC answer.

use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, Ordering};

use windows::core::{Interface, GUID};
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::Win32::Graphics::Dxgi::*;

use crate::util::{HRESULT, S_OK};

const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;
const E_NOTIMPL: HRESULT = 0x8000_4001u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003u32 as i32;

/// Whether `iid` is one of the DXGI interfaces this object answers.
pub fn answers(iid: &GUID) -> bool {
    [
        IDXGIObject::IID,
        IDXGIDevice::IID,
        IDXGIDevice1::IID,
        IDXGIDevice2::IID,
        IDXGIDevice3::IID,
        IDXGIDevice4::IID,
    ]
    .contains(iid)
}

#[repr(C)]
struct DxgiDevice {
    vtbl: *const [usize; 20],
    refs: AtomicU32,
    /// the D3D12 device (one reference held)
    device: *mut c_void,
    priority: AtomicI32,
    latency: AtomicU32,
}

fn vtbl() -> &'static [usize; 20] {
    static V: std::sync::OnceLock<[usize; 20]> = std::sync::OnceLock::new();
    V.get_or_init(|| [
        qi as usize,
        add_ref as usize,
        release as usize,
        set_private_data as usize,
        set_private_data_interface as usize,
        get_private_data as usize,
        get_parent as usize,
        get_adapter as usize,
        create_surface as usize,
        query_resource_residency as usize,
        set_gpu_thread_priority as usize,
        get_gpu_thread_priority as usize,
        set_maximum_frame_latency as usize,
        get_maximum_frame_latency as usize,
        offer_resources as usize,
        reclaim_resources as usize,
        enqueue_set_event as usize,
        trim as usize,
        offer_resources1 as usize,
        reclaim_resources1 as usize,
    ])
}

/// A new IDXGIDevice4 for `device` (one reference, the caller's).
pub(super) unsafe fn create(device: *mut c_void) -> *mut c_void {
    if let Some(d) = ID3D12Device::from_raw_borrowed(&device) {
        std::mem::forget(d.clone()); // the reference the object holds
    }
    let o = Box::new(DxgiDevice { vtbl: vtbl(), refs: AtomicU32::new(1), device, priority: AtomicI32::new(0), latency: AtomicU32::new(3) });
    Box::into_raw(o) as *mut c_void
}

unsafe fn this<'a>(p: *mut c_void) -> &'a DxgiDevice {
    &*(p as *const DxgiDevice)
}

unsafe fn device<'a>(p: *mut c_void) -> &'a ID3D12Device {
    ID3D12Device::from_raw_borrowed(&this(p).device).unwrap()
}

unsafe extern "system" fn qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    if riid.is_null() {
        *out = std::ptr::null_mut();
        return E_POINTER;
    }
    if answers(&*riid) {
        add_ref(p);
        *out = p;
        return S_OK;
    }
    // IUnknown and the D3D12 interfaces: the device's (one identity)
    device(p).query(&*riid, out).0
}

unsafe extern "system" fn add_ref(p: *mut c_void) -> u32 {
    this(p).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn release(p: *mut c_void) -> u32 {
    let n = this(p).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        let o = Box::from_raw(p as *mut DxgiDevice);
        drop(ID3D12Device::from_raw(o.device));
    }
    n
}

unsafe extern "system" fn set_private_data(p: *mut c_void, name: *const GUID, size: u32, data: *const c_void) -> HRESULT {
    device(p).SetPrivateData(name, size, Some(data)).map_or_else(|e| e.code().0, |_| S_OK)
}

unsafe extern "system" fn set_private_data_interface(p: *mut c_void, name: *const GUID, unknown: *mut c_void) -> HRESULT {
    let u = windows::core::IUnknown::from_raw_borrowed(&unknown);
    device(p).SetPrivateDataInterface(name, u).map_or_else(|e| e.code().0, |_| S_OK)
}

unsafe extern "system" fn get_private_data(p: *mut c_void, name: *const GUID, size: *mut u32, data: *mut c_void) -> HRESULT {
    device(p).GetPrivateData(name, size, Some(data)).map_or_else(|e| e.code().0, |_| S_OK)
}

/// the device's adapter (as on PC: the DXGI adapter with its LUID)
unsafe fn adapter(p: *mut c_void) -> Result<IDXGIAdapter, HRESULT> {
    let luid = device(p).GetAdapterLuid();
    let factory: IDXGIFactory4 = CreateDXGIFactory1().map_err(|e| e.code().0)?;
    factory.EnumAdapterByLuid(luid).map_err(|e| e.code().0)
}

unsafe extern "system" fn get_parent(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    if riid.is_null() {
        *out = std::ptr::null_mut();
        return E_POINTER;
    }
    match adapter(p) {
        Ok(a) => a.query(&*riid, out).0,
        Err(hr) => {
            *out = std::ptr::null_mut();
            hr
        }
    }
}

unsafe extern "system" fn get_adapter(p: *mut c_void, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    match adapter(p) {
        Ok(a) => {
            *out = a.into_raw();
            S_OK
        }
        Err(hr) => {
            *out = std::ptr::null_mut();
            hr
        }
    }
}

unsafe extern "system" fn create_surface(_p: *mut c_void, _desc: *const c_void, _n: u32, _usage: u32, _shared: *const c_void, out: *mut *mut c_void) -> HRESULT {
    if !out.is_null() {
        *out = std::ptr::null_mut();
    }
    E_NOTIMPL
}

/// everything is resident (DXGI_RESIDENCY_FULLY_RESIDENT)
unsafe extern "system" fn query_resource_residency(_p: *mut c_void, _resources: *const *mut c_void, status: *mut u32, n: u32) -> HRESULT {
    if status.is_null() {
        return E_POINTER;
    }
    if n > 0 {
        std::slice::from_raw_parts_mut(status, n as usize).fill(1);
    }
    S_OK
}

unsafe extern "system" fn set_gpu_thread_priority(p: *mut c_void, priority: i32) -> HRESULT {
    if !(-7..=7).contains(&priority) {
        return windows::Win32::Foundation::E_INVALIDARG.0;
    }
    this(p).priority.store(priority, Ordering::Relaxed);
    S_OK
}

unsafe extern "system" fn get_gpu_thread_priority(p: *mut c_void, out: *mut i32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = this(p).priority.load(Ordering::Relaxed);
    S_OK
}

unsafe extern "system" fn set_maximum_frame_latency(p: *mut c_void, n: u32) -> HRESULT {
    this(p).latency.store(if n == 0 { 3 } else { n.min(16) }, Ordering::Relaxed);
    S_OK
}

unsafe extern "system" fn get_maximum_frame_latency(p: *mut c_void, out: *mut u32) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = this(p).latency.load(Ordering::Relaxed);
    S_OK
}

unsafe extern "system" fn offer_resources(_p: *mut c_void, _n: u32, _resources: *const *mut c_void, _priority: i32) -> HRESULT {
    S_OK
}

unsafe extern "system" fn reclaim_resources(_p: *mut c_void, n: u32, _resources: *const *mut c_void, discarded: *mut i32) -> HRESULT {
    if !discarded.is_null() && n > 0 {
        std::slice::from_raw_parts_mut(discarded, n as usize).fill(0);
    }
    S_OK
}

/// signalling when the GPU work submitted so far is done needs the title's queues: not done
unsafe extern "system" fn enqueue_set_event(_p: *mut c_void, _event: *mut c_void) -> HRESULT {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) == 0 {
        crate::xlog_warn!("D3D12.X: IDXGIDevice2::EnqueueSetEvent – not supported");
    }
    E_NOTIMPL
}

/// IDXGIDevice3::Trim (no-op; D3D12 manages residency explicitly)
unsafe extern "system" fn trim(_p: *mut c_void) {}

/// IDXGIDevice4::OfferResources1
unsafe extern "system" fn offer_resources1(_p: *mut c_void, n: u32, resources: *const *mut c_void, _priority: i32, _flags: u32) -> HRESULT {
    if n > 0 && resources.is_null() {
        return E_INVALIDARG;
    }
    S_OK
}

/// IDXGIDevice4::ReclaimResources1: nothing was discarded (`DXGI_RECLAIM_RESOURCE_RESULT_OK = 0`)
unsafe extern "system" fn reclaim_resources1(_p: *mut c_void, n: u32, resources: *const *mut c_void, results: *mut i32) -> HRESULT {
    if n == 0 {
        return S_OK;
    }
    if resources.is_null() {
        return E_INVALIDARG;
    }
    if results.is_null() {
        return E_POINTER;
    }
    std::slice::from_raw_parts_mut(results, n as usize).fill(DXGI_RECLAIM_RESOURCE_RESULT_OK.0);
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::D3D12CreateDevice;

    #[test]
    fn answers_dxgi_device_interfaces_up_to_4() {
        assert!(answers(&IDXGIObject::IID));
        assert!(answers(&IDXGIDevice::IID));
        assert!(answers(&IDXGIDevice1::IID));
        assert!(answers(&IDXGIDevice2::IID));
        assert!(answers(&IDXGIDevice3::IID), "must answer IDXGIDevice3");
        assert!(answers(&IDXGIDevice4::IID), "must answer IDXGIDevice4");
        assert!(!answers(&ID3D12Device::IID));
    }

    #[test]
    fn warp_dxgi_device3_and_4_com_methods() {
        unsafe {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
                return crate::gpu::recomp::runner::skip_test("no WARP device");
            };
            let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
                return crate::gpu::recomp::runner::skip_test("no WARP device");
            };
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no WARP device");
            }
            let dev = dev.unwrap();
            let raw = create(dev.as_raw());
            let d2 = IDXGIDevice2::from_raw(raw);

            // QI to IDXGIDevice3 and call Trim()
            let d3: IDXGIDevice3 = d2.cast().expect("QueryInterface(IDXGIDevice3) must succeed");
            d3.Trim();

            // QI to IDXGIDevice4 and call OfferResources1 / ReclaimResources1
            let d4: IDXGIDevice4 = d3.cast().expect("QueryInterface(IDXGIDevice4) must succeed");
            let dummy: [Option<IDXGIResource>; 2] = [None, None];
            d4.OfferResources1(&dummy, DXGI_OFFER_RESOURCE_PRIORITY_NORMAL, DXGI_OFFER_RESOURCE_FLAGS(0))
                .expect("OfferResources1 must succeed");
            let mut results = [DXGI_RECLAIM_RESOURCE_RESULT_DISCARDED; 2];
            d4.ReclaimResources1(dummy.len() as u32, dummy.as_ptr(), results.as_mut_ptr())
                .expect("ReclaimResources1 must succeed");
            assert_eq!(results, [DXGI_RECLAIM_RESOURCE_RESULT_OK, DXGI_RECLAIM_RESOURCE_RESULT_OK]);

            // Zero-length OfferResources1 / ReclaimResources1
            d4.OfferResources1(&[], DXGI_OFFER_RESOURCE_PRIORITY_NORMAL, DXGI_OFFER_RESOURCE_FLAGS(0))
                .expect("empty OfferResources1 must succeed");
            d4.ReclaimResources1(0, std::ptr::null(), std::ptr::null_mut())
                .expect("empty ReclaimResources1 must succeed");

            // Invalid pointer checks on ReclaimResources1 / OfferResources1 and QueryInterface
            assert_eq!(
                d4.ReclaimResources1(1, std::ptr::null(), results.as_mut_ptr()).unwrap_err().code().0,
                E_INVALIDARG
            );
            assert_eq!(
                d4.ReclaimResources1(1, dummy.as_ptr(), std::ptr::null_mut()).unwrap_err().code().0,
                E_POINTER
            );
            let mut out = 0x1234usize as *mut c_void;
            assert_eq!(qi(d4.as_raw(), std::ptr::null(), &mut out), E_POINTER);
            assert!(out.is_null(), "qi with null riid must clear *out");

            // QI back to ID3D12Device preserves identity with underlying device
            let back: ID3D12Device = d4.cast().expect("QueryInterface(ID3D12Device) must succeed");
            assert_eq!(back.as_raw(), dev.as_raw());
        }
    }
}
