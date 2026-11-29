//! Opt-in BC3 backing for private, CPU-filled textures created for a view by address.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::gpu::block_compression::Quality;

pub(super) fn quality() -> Option<Quality> {
    static QUALITY: OnceLock<Option<Quality>> = OnceLock::new();
    *QUALITY.get_or_init(|| {
        if std::env::var("XCL_TEXTURE_COMPRESSION").as_deref() != Ok("bc3") {
            return None;
        }
        match std::env::var("XCL_TEXTURE_COMPRESSION_QUALITY").as_deref() {
            Ok("fast") => Some(Quality::Fast),
            Ok("high") => Some(Quality::High),
            Ok("balanced") | Err(_) => Some(Quality::Balanced),
            Ok(value) => {
                crate::xlog_warn!("D3D12.X: unrecognized texture compression quality {value:?}");
                None
            }
        }
    })
}

fn bc3_view(
    native: &D3D12_RESOURCE_DESC, view: &D3D12_SHADER_RESOURCE_VIEW_DESC,
) -> Option<D3D12_SHADER_RESOURCE_VIEW_DESC> {
    let format = match native.Format {
        DXGI_FORMAT_R8G8B8A8_UNORM => DXGI_FORMAT_BC3_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_BC3_UNORM_SRGB,
        _ => return None,
    };
    if !source_shape(native)
        || view.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D
    {
        return None;
    }
    let view_format = super::device_x::pc_view_format(view.Format.0 as u32);
    if view_format != native.Format.0 as u32 || unsafe { view.Anonymous.Texture2D.PlaneSlice } != 0 {
        return None;
    }
    Some(D3D12_SHADER_RESOURCE_VIEW_DESC { Format: format, ..*view })
}

fn source_shape(native: &D3D12_RESOURCE_DESC) -> bool {
    matches!(native.Format, DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
        && native.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && native.DepthOrArraySize == 1
        && native.SampleDesc.Count == 1
        && native.Flags == D3D12_RESOURCE_FLAG_NONE
        && native.Layout == D3D12_TEXTURE_LAYOUT_UNKNOWN
        && native.Width != 0 && native.Width % 4 == 0
        && native.Height != 0 && native.Height % 4 == 0
}

pub(super) unsafe fn note_object_view(raw: *mut c_void) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var("XCL_TEXTURE_COMPRESSION_OBJECTS").as_deref() == Ok("1")) {
        return;
    }
    let Some(resource) = ID3D12Resource::from_raw_borrowed(&raw) else { return };
    let desc = resource.GetDesc();
    if !source_shape(&desc) {
        return;
    }
    type Object = (usize, u64, u32, u16, i32);
    static SEEN: OnceLock<Mutex<HashSet<Object>>> = OnceLock::new();
    let key = (raw as usize, desc.Width, desc.Height, desc.MipLevels, desc.Format.0);
    if SEEN.get_or_init(|| Mutex::new(HashSet::new())).lock().unwrap().insert(key) {
        crate::xlog_info!(
            "D3D12.X: BC3 object census: resource={raw:p} {}x{} mips={} format={}",
            desc.Width, desc.Height, desc.MipLevels, desc.Format.0
        );
    }
}

type Key = (usize, u64, [u8; 0x38]);
static RESOURCES: Mutex<Option<HashMap<Key, usize>>> = Mutex::new(None);

pub(super) unsafe fn for_view(
    this: *mut c_void, desc: *const u8, va: u64, view: &D3D12_SHADER_RESOURCE_VIEW_DESC,
) -> Option<(*mut c_void, D3D12_SHADER_RESOURCE_VIEW_DESC)> {
    let quality = quality()?;
    if va == 0 || desc.is_null() || !crate::gpu::shader::readable(desc as usize, 0x38) {
        return None;
    }
    let mut console = (desc as *const [u8; 0x38]).read_unaligned();
    console[0x34..].fill(0);
    let native_bytes = super::device_x::pc_resource_desc_for_device(this, &console);
    let native = (native_bytes.as_ptr() as *const D3D12_RESOURCE_DESC).read_unaligned();
    let compressed_view = bc3_view(&native, view)?;
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    // The existing committed fallback already uses independent resources, including for
    // overlapping views. Do not replace a texture that would share pages or a small heap.
    if super::vram::sampled_texture_pages_enabled(dev) || super::small_tex::enabled() {
        return None;
    }
    let tex = crate::hle::xg::Texture::new(&console).ok()?;
    let source = tex.texels()?;
    if tex.planes.len() != 1 || source.side != 1 || source.bpe != 4
        || source.depth != 0 || source.array != 1 || source.chain.levels.len() != native.MipLevels as usize
    {
        return None;
    }
    let mut resources = RESOURCES.lock().unwrap();
    let resources = resources.get_or_insert_with(HashMap::new);
    let key = (this as usize, va, console);
    if let Some(&raw) = resources.get(&key) {
        return Some((raw as *mut c_void, compressed_view));
    }
    let compressed = D3D12_RESOURCE_DESC { Format: compressed_view.Format, ..native };
    let native_bytes = dev.GetResourceAllocationInfo(0, &[native]).SizeInBytes;
    let bc3_bytes = dev.GetResourceAllocationInfo(0, &[compressed]).SizeInBytes;
    if native_bytes == u64::MAX || bc3_bytes == 0 || bc3_bytes >= native_bytes {
        return None;
    }
    let mut resource: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        D3D12_HEAP_FLAG_NONE, &compressed, D3D12_RESOURCE_STATE_COMMON, None, &mut resource,
    ).ok()?;
    let resource = resource?;
    let raw = resource.as_raw();
    super::title_textures::register(this, raw, va as usize, &console, D3D12_RESOURCE_STATE_COMMON).ok()?;
    resources.insert(key, resource.into_raw() as usize);
    crate::xlog_info!("D3D12.X: BC3 texture at {va:#x}, {quality:?}, {bc3_bytes} vs {native_bytes} allocation bytes");
    Some((raw, compressed_view))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc3_texture_view_keeps_srgb_and_mips() {
        let native = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512, Height: 256, DepthOrArraySize: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut view = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: native.Format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 2, MipLevels: 3, ..Default::default() },
            },
            ..Default::default()
        };
        let compressed = bc3_view(&native, &view).unwrap();
        assert_eq!(compressed.Format, DXGI_FORMAT_BC3_UNORM_SRGB);
        assert_eq!(unsafe { compressed.Anonymous.Texture2D.MostDetailedMip }, 2);
        assert_eq!(unsafe { compressed.Anonymous.Texture2D.MipLevels }, 3);
        assert!(bc3_view(&D3D12_RESOURCE_DESC {
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..native
        }, &view).is_none());
        view.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        assert!(bc3_view(&native, &view).is_none());
    }
}
