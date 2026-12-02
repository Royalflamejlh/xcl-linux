//! The title's native pipeline libraries: one folder per memory layout, kept across changes.
//!
//! Prepared libraries (`graphics.plib`, `compute.plib`, `receipt.json`, built from a staged
//! `.xcl/pso-corpus`) live in `<title>/.xcl/pipeline-libraries/<windows>/`. The runtime library
//! (`runtime.plib`, every pipeline the title built while it ran, `pipeline_library`) lives in
//! XCL's per-title data folder (`<data_dir>/pipeline-libraries/<windows>/runtime.plib`), so
//! running a title never writes to the game folder. A pipeline's name in a library is the hash of
//! its translated DXIL and state (`driver_cache::graphics_name`, `name_for_root_node`), so an
//! entry is only ever found by the exact pipeline it was built from: a translator, setting or
//! corpus change makes some names miss, never a wrong hit. Nothing here is discarded for such a
//! change. The receipt records what the libraries were last prepared from, and a change makes them
//! stale: the next preparation builds only the pipelines whose names are not in the previous
//! library (`pipeline_library::begin` imports the rest). Only another driver, whose libraries
//! D3D12 refuses to open, leaves them unusable; the next preparation rebuilds them.

use super::{pipeline_library::NativeLibrary, pso_corpus::Corpus};
#[cfg(test)]
use super::Pipelines;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

const VERSION: u32 = 3;
const RECEIPT: &str = "receipt.json";
pub(crate) const GRAPHICS: &str = "graphics.plib";
pub(crate) const COMPUTE: &str = "compute.plib";
pub(crate) const RUNTIME: &str = "runtime.plib";

/// What the prepared libraries were built from. A difference makes them stale, not invalid.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Prepared {
    corpus: [u8; 32],
    layout: u64,
    translation: u64,
    settings: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Receipt {
    version: u32,
    driver: u64,
    windows: u32,
    prepared: Prepared,
    graphics: Option<u64>,
    compute: Option<u64>,
}

pub(crate) struct Ready {
    pub(crate) graphics: Option<Arc<[u8]>>,
    pub(crate) compute: Option<Arc<[u8]>>,
    pub(crate) runtime: Option<Arc<[u8]>>,
    pub(crate) runtime_path: PathBuf,
    pub(crate) driver: u64,
}

/// The state of the prepared libraries at launch.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Library {
    /// Prepared from the current corpus, translation and settings.
    Current,
    /// Usable, but prepared from something else (the reason): preparation builds what changed.
    Stale(String),
    /// None for this driver and memory layout (the reason): preparation builds them.
    Absent(String),
}

static READY: Mutex<Option<Ready>> = Mutex::new(None);

pub(crate) fn take_ready() -> Option<Ready> { READY.lock().unwrap().take() }

/// The title's memory windows as the caches encode them (`HEAP_WINDOWS` for heap windows).
pub(crate) fn runtime_windows() -> u32 {
    let mut windows = crate::gpu::uma::configured_runtime_windows() as u32;
    if windows > 1 && crate::gpu::recomp::pso::heap_windows() { windows |= crate::gpu::recomp::HEAP_WINDOWS; }
    windows
}

fn layout_name(windows: u32) -> String {
    let count = windows & !crate::gpu::recomp::HEAP_WINDOWS;
    let heap = if windows & crate::gpu::recomp::HEAP_WINDOWS != 0 { "-heap" } else { "" };
    format!("{count}{heap}")
}

/// `<title>/.xcl/pipeline-libraries/<windows>`: `4`, `8`, `16-heap`, … (4 and 16 windows coexist).
pub(crate) fn directory(root: &Path, windows: u32) -> PathBuf {
    root.join(".xcl").join("pipeline-libraries").join(layout_name(windows))
}

/// `<data_dir>/pipeline-libraries/<windows>`: where `runtime.plib` lives (outside the game folder).
pub(crate) fn runtime_directory(data_dir: &Path, windows: u32) -> PathBuf {
    data_dir.join("pipeline-libraries").join(layout_name(windows))
}

/// Previous library file to import exact name-addressed entries from during preparation: prefers
/// `<title>/.xcl/pipeline-libraries/<windows>/<file>`, and falls back once to the legacy
/// `<title>/.xcl/pso-corpus/<file>` layout so existing prepared titles do not rebuild from scratch.
pub(crate) fn previous_library(root: &Path, windows: u32, file: &str) -> Option<PathBuf> {
    let current = directory(root, windows).join(file);
    if current.is_file() { return Some(current); }
    let legacy = root.join(".xcl").join("pso-corpus").join(file);
    legacy.is_file().then_some(legacy)
}

/// Semantic identity of a staged corpus: uses its `identity` file when present, or a
/// deterministic content-derived fallback from the staged corpus files so an identity-less corpus
/// still publishes a reusable receipt while different corpora do not collide.
fn corpus_identity(corpus: &Corpus) -> [u8; 32] {
    if let Some(id) = corpus.identity() {
        return id;
    }
    let dir = corpus.directory();
    let mut data = Vec::new();
    data.extend_from_slice(b"xcl-corpus-fallback-v1\0");
    let (gfx, cmp) = corpus.counts();
    data.extend_from_slice(&(gfx as u64).to_le_bytes());
    data.extend_from_slice(&(cmp as u64).to_le_bytes());
    for file in ["windows", "graphics.bin"] {
        data.extend_from_slice(file.as_bytes());
        data.push(0);
        if let Ok(bytes) = std::fs::read(dir.join(file)) {
            data.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            data.extend_from_slice(&bytes);
        }
    }
    if let Ok(entries) = std::fs::read_dir(dir.join("compute")) {
        let mut names: Vec<String> = entries
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        names.sort_unstable();
        for name in names {
            data.extend_from_slice(name.as_bytes());
            data.push(0);
            if let Ok(bytes) = std::fs::read(dir.join("compute").join(&name)) {
                data.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
                data.extend_from_slice(&bytes);
            }
        }
    }
    let mut out = [0u8; 32];
    for (i, chunk) in out.chunks_exact_mut(8).enumerate() {
        let mut seeded = Vec::with_capacity(1 + data.len());
        seeded.push(i as u8);
        seeded.extend_from_slice(&data);
        chunk.copy_from_slice(&crate::gpu::shader::fnv64(&seeded).to_le_bytes());
    }
    out
}

fn prepared(corpus: [u8; 32]) -> Prepared {
    Prepared {
        corpus,
        layout: u64::from_str_radix(env!("XCL_PIPELINE_LAYOUT_ID"), 16).expect("pipeline layout id"),
        translation: crate::gpu::recomp::pso::translation_cache_identity(),
        settings: super::warm_settings_key(),
    }
}

fn changes(saved: &Prepared, current: &Prepared) -> Vec<&'static str> {
    let mut changed = Vec::new();
    if saved.corpus != current.corpus { changed.push("corpus"); }
    if saved.layout != current.layout { changed.push("pipeline layout"); }
    if saved.translation != current.translation { changed.push("translation"); }
    if saved.settings != current.settings { changed.push("settings"); }
    changed
}

fn read(dir: &Path) -> Option<Receipt> {
    super::warm_replay::read_receipt::<Receipt>(&dir.join(RECEIPT)).filter(|r| r.version == VERSION)
}

fn validate(path: &Path, expected: u64) -> Option<Arc<[u8]>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() as u64 != expected { return None }
    Some(bytes.into())
}

fn file_len(path: &Path) -> Option<u64> {
    let meta = std::fs::metadata(path).ok()?;
    (meta.is_file() && meta.len() > 0).then_some(meta.len())
}

fn validate_len(path: &Path, expected: u64) -> Option<u64> {
    let meta = std::fs::metadata(path).ok()?;
    (meta.is_file() && meta.len() == expected).then_some(expected)
}

fn prepared_state<T>(
    dir: &Path,
    corpus: Option<&Corpus>,
    driver: u64,
    mut load: impl FnMut(&Path, u64) -> Option<T>,
) -> (Library, Option<T>, Option<T>) {
    let Some(receipt) = read(dir) else {
        return (Library::Absent("no prepared libraries".into()), None, None);
    };
    if receipt.driver != driver {
        return (Library::Absent(format!("prepared for driver {:016x}, this one is {driver:016x}", receipt.driver)), None, None);
    }
    let files = (|| Some((
        match receipt.graphics { Some(n) => Some(load(&dir.join(GRAPHICS), n)?), None => None },
        match receipt.compute { Some(n) => Some(load(&dir.join(COMPUTE), n)?), None => None },
    )))();
    let Some((graphics, compute)) = files else {
        return (Library::Absent("a prepared library is missing or has another size than its receipt".into()), None, None);
    };
    let state = match corpus {
        Some(corpus) => {
            let changed = changes(&receipt.prepared, &prepared(corpus_identity(corpus)));
            if changed.is_empty() { Library::Current } else { Library::Stale(format!("{} changed", changed.join(", "))) }
        }
        None => Library::Stale("no staged corpus".into()),
    };
    (state, graphics, compute)
}

fn inspect(root: &Path, data_dir: &Path, corpus: Option<&Corpus>, driver: u64) -> (Library, Ready) {
    let windows = runtime_windows();
    let dir = directory(root, windows);
    let runtime_path = runtime_directory(data_dir, windows).join(RUNTIME);
    let runtime = super::pipeline_library::read_runtime_file(&runtime_path);
    let (state, graphics, compute) = prepared_state(&dir, corpus, driver, validate);
    (state, Ready { graphics, compute, runtime, runtime_path, driver })
}

/// The libraries for this adapter and memory layout, kept for `pipeline_library::activate`
/// whatever their state (a stale library still serves every pipeline that did not change).
pub(crate) fn reuse(root: &Path, data_dir: &Path, corpus: Option<&Corpus>, adapter: &str) -> Library {
    let Some(driver) = crate::hle::d3d12x::real::preparation_driver_identity_for_adapter(adapter) else {
        return Library::Absent("the adapter has no driver identity".into());
    };
    let (state, ready) = inspect(root, data_dir, corpus, driver);
    *READY.lock().unwrap() = Some(ready);
    state
}

fn status_for(root: &Path, data_dir: &Path, corpus: Option<&Corpus>, driver: u64) -> Vec<String> {
    let windows = runtime_windows();
    let dir = directory(root, windows);
    let runtime_path = runtime_directory(data_dir, windows).join(RUNTIME);
    let (state, graphics, compute) = prepared_state(&dir, corpus, driver, validate_len);
    let runtime = file_len(&runtime_path);
    let size = |n: Option<u64>| n.map_or("none".to_owned(), |n| format!("{n} bytes"));
    vec![
        format!("pipeline libraries: {}", dir.display()),
        format!("state: {}", match state {
            Library::Current => "current".to_owned(),
            Library::Stale(why) => format!("stale ({why}): the next preparation builds only what changed"),
            Library::Absent(why) => format!("absent ({why}): the next preparation builds them"),
        }),
        format!("graphics library: {}", size(graphics)),
        format!("compute library: {}", size(compute)),
        format!("runtime library: {} ({})", size(runtime), runtime_path.display()),
    ]
}

pub(crate) fn status(root: &Path, data_dir: &Path, corpus: Option<&Corpus>, adapter: &str) -> Result<Vec<String>, String> {
    let driver = crate::hle::d3d12x::real::preparation_driver_identity_for_adapter(adapter).ok_or("the adapter has no driver identity")?;
    Ok(status_for(root, data_dir, corpus, driver))
}

fn pending(path: &Path) -> PathBuf { path.with_extension("plib.pending") }

/// Publishes the libraries `Corpus::prepare` built in `<directory>/*.plib.pending`.
pub(crate) fn publish(root: &Path, data_dir: &Path, corpus: &Corpus, device: &ID3D12Device) -> Result<(), String> {
    let Some(driver) = crate::hle::d3d12x::real::preparation_driver_identity(device) else { return Ok(()) };
    if !NativeLibrary::supported(device) { return Ok(()) }
    let windows = runtime_windows();
    let dir = directory(root, windows);
    let (graphics, compute) = (dir.join(GRAPHICS), dir.join(COMPUTE));
    let counts = corpus.counts();
    let graphics_pending = pending(&graphics);
    let compute_pending = pending(&compute);
    let graphics_ready: Option<Arc<[u8]>> = (counts.0 != 0).then(|| std::fs::read(&graphics_pending)).transpose()
        .map_err(|e| format!("Reading prepared graphics library: {e}"))?.map(Into::into);
    let compute_ready: Option<Arc<[u8]>> = (counts.1 != 0).then(|| std::fs::read(&compute_pending)).transpose()
        .map_err(|e| format!("Reading prepared compute library: {e}"))?.map(Into::into);
    let open = |bytes: &Arc<[u8]>| NativeLibrary::open_shared(device, bytes.clone());
    graphics_ready.as_ref().map(open).transpose()
        .map_err(|e| format!("Validating prepared graphics library: {e}"))?;
    compute_ready.as_ref().map(open).transpose()
        .map_err(|e| format!("Validating prepared compute library: {e}"))?;
    if let Some(bytes) = &graphics_ready {
        super::pipeline_library::write_atomic(&graphics, bytes).map_err(|e| e.to_string())?;
    }
    if let Some(bytes) = &compute_ready {
        super::pipeline_library::write_atomic(&compute, bytes).map_err(|e| e.to_string())?;
    }
    let receipt = Receipt {
        version: VERSION,
        driver,
        windows,
        prepared: prepared(corpus_identity(corpus)),
        graphics: graphics_ready.as_ref().map(|b| b.len() as u64),
        compute: compute_ready.as_ref().map(|b| b.len() as u64),
    };
    let encoded = super::warm_replay::receipt_bytes(&receipt).ok_or("Encoding pipeline library receipt")?;
    super::pipeline_library::write_atomic(&dir.join(RECEIPT), &encoded).map_err(|e| e.to_string())?;
    if graphics_ready.is_some() { let _ = std::fs::remove_file(graphics_pending); }
    if compute_ready.is_some() { let _ = std::fs::remove_file(compute_pending); }
    let runtime_path = runtime_directory(data_dir, windows).join(RUNTIME);
    *READY.lock().unwrap() = Some(Ready {
        graphics: graphics_ready,
        compute: compute_ready,
        runtime: super::pipeline_library::read_runtime_file(&runtime_path),
        runtime_path,
        driver,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::recomp;
    use std::mem::ManuallyDrop;
    use windows::Win32::Graphics::Direct3D12::*;

    #[test]
    fn each_preparation_input_is_named_when_it_changes() {
        let base = prepared([1; 32]);
        assert!(changes(&base, &base).is_empty());
        let mut changed = base.clone();
        changed.corpus[0] ^= 1;
        changed.layout ^= 1;
        changed.translation ^= 1;
        changed.settings ^= 1;
        assert_eq!(changes(&base, &changed), ["corpus", "pipeline layout", "translation", "settings"]);
    }

    #[test]
    fn previous_library_prefers_layout_folder_and_falls_back_to_legacy_corpus() {
        let root = std::env::temp_dir().join(format!("xcl-prev-lib-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let legacy_dir = root.join(".xcl/pso-corpus");
        let layout_dir = directory(&root, 4);
        std::fs::create_dir_all(&legacy_dir).unwrap();
        std::fs::create_dir_all(&layout_dir).unwrap();

        assert_eq!(previous_library(&root, 4, COMPUTE), None);
        let legacy = legacy_dir.join(COMPUTE);
        std::fs::write(&legacy, b"legacy").unwrap();
        assert_eq!(previous_library(&root, 4, COMPUTE), Some(legacy));

        let current = layout_dir.join(COMPUTE);
        std::fs::write(&current, b"current").unwrap();
        assert_eq!(previous_library(&root, 4, COMPUTE), Some(current));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn identityless_corpus_uses_content_fallback_identity_and_detects_changes() {
        let root = std::env::temp_dir().join(format!("xcl-no-id-corpus-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let corpus_dir = root.join(".xcl/pso-corpus");
        std::fs::create_dir_all(corpus_dir.join("compute")).unwrap();
        std::fs::write(corpus_dir.join("complete"), "0 1\n").unwrap();
        std::fs::write(corpus_dir.join("windows"), "1\n").unwrap();
        std::fs::write(corpus_dir.join("compute/0000000000000001.dxbc"), b"fixture").unwrap();
        let no_id = super::super::pso_corpus::summary(&root).unwrap().unwrap();
        assert!(no_id.identity().is_none());
        assert_ne!(corpus_identity(&no_id), [0; 32], "fallback identity must not be all zeros");

        // A zero-corpus receipt on disk must NOT match an identity-less corpus.
        let windows = runtime_windows();
        let dir = directory(&root, windows);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(COMPUTE), b"comp1").unwrap();
        let zero_receipt = Receipt {
            version: VERSION,
            driver: 0x1234,
            windows,
            prepared: prepared([0; 32]),
            graphics: None,
            compute: Some(5),
        };
        std::fs::write(dir.join(RECEIPT), super::super::warm_replay::receipt_bytes(&zero_receipt).unwrap()).unwrap();
        let (state, _, _) = prepared_state(&dir, Some(&no_id), 0x1234, validate_len);
        assert_eq!(state, Library::Stale("corpus changed".into()));

        // Publishing an identity-less corpus writes a reusable receipt keyed on its content
        // fallback identity, so the same corpus is Current and a changed corpus is Stale.
        if let Ok(pipelines) = Pipelines::new() {
            if NativeLibrary::supported(&pipelines.dev) && recomp::dxc::location().is_ok() {
                let source = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b:register(u0);\n[RootSignature(RS)][numthreads(1,1,1)] void main(){b.Store(0,1);}";
                let dxil = recomp::dxc::compile(source, "main", "cs_6_6", &[]).unwrap();
                let signature: ID3D12RootSignature = unsafe { pipelines.dev.CreateRootSignature(0, &dxil) }.unwrap();
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: ManuallyDrop::new(Some(signature)),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
                    ..Default::default()
                };
                let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }.unwrap();
                let _serial = super::super::pipeline_library::BUILD_TEST.lock().unwrap_or_else(|e| e.into_inner());
                super::super::pipeline_library::abort();
                assert!(super::super::pipeline_library::begin(&pipelines.dev, None).unwrap());
                super::super::pipeline_library::store("fixture.pso".into(), &pso).unwrap();
                super::super::pipeline_library::finish(&dir.join("compute.plib.pending")).unwrap();
                let data = root.join("data");
                publish(&root, &data, &no_id, &pipelines.dev).unwrap();
                assert!(dir.join(RECEIPT).is_file(), "identity-less corpus must publish a reusable receipt");
                let ready = take_ready().unwrap();
                assert!(ready.compute.is_some());
                let (state_same, _, _) = prepared_state(&dir, Some(&no_id), ready.driver, validate_len);
                assert_eq!(state_same, Library::Current, "unchanged identity-less corpus must be Current");

                std::fs::write(corpus_dir.join("compute/0000000000000001.dxbc"), b"changed").unwrap();
                let changed_no_id = super::super::pso_corpus::summary(&root).unwrap().unwrap();
                let (state_changed, _, _) = prepared_state(&dir, Some(&changed_no_id), ready.driver, validate_len);
                assert_eq!(state_changed, Library::Stale("corpus changed".into()), "changed identity-less corpus must be Stale");
                drop(ManuallyDrop::into_inner(desc.pRootSignature));
            }
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn each_memory_layout_has_its_own_folder() {
        let root = Path::new("title");
        let data = Path::new("xcldata/title");
        let heap = recomp::HEAP_WINDOWS;
        assert_eq!(directory(root, 4), root.join(".xcl/pipeline-libraries/4"));
        assert_eq!(directory(root, 16 | heap), root.join(".xcl/pipeline-libraries/16-heap"));
        assert_ne!(directory(root, 8), directory(root, 8 | heap));
        assert_eq!(runtime_directory(data, 4), data.join("pipeline-libraries/4"));
        assert_eq!(runtime_directory(data, 16 | heap), data.join("pipeline-libraries/16-heap"));
        assert!(!runtime_directory(data, 4).starts_with(root), "runtime.plib stays out of the game folder");
    }

    #[test]
    fn status_reports_sizes_from_metadata() {
        use std::os::windows::fs::OpenOptionsExt;

        let root = std::env::temp_dir().join(format!("xcl-library-status-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let data = root.join("data");
        let windows = runtime_windows();
        let dir = directory(&root, windows);
        let rt_dir = runtime_directory(&data, windows);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&rt_dir).unwrap();

        let driver = 0x1234_5678;
        let corpus_dir = root.join(".xcl/pso-corpus");
        std::fs::create_dir_all(&corpus_dir).unwrap();
        std::fs::write(corpus_dir.join("complete"), "1 1\n").unwrap();
        std::fs::write(corpus_dir.join("windows"), "1\n").unwrap();
        std::fs::write(corpus_dir.join("identity"), "01".repeat(32)).unwrap();
        let corpus = super::super::pso_corpus::summary(&root).unwrap().unwrap();
        std::fs::write(dir.join(GRAPHICS), b"gfx").unwrap();
        std::fs::write(dir.join(COMPUTE), b"comp1").unwrap();
        std::fs::write(rt_dir.join(RUNTIME), b"rt12345").unwrap();
        let receipt = Receipt {
            version: VERSION,
            driver,
            windows,
            prepared: prepared(corpus.identity().unwrap()),
            graphics: Some(3),
            compute: Some(5),
        };
        std::fs::write(dir.join(RECEIPT), super::super::warm_replay::receipt_bytes(&receipt).unwrap()).unwrap();

        // Hold exclusive locks on the three library payloads so any file open/read fails.
        let lock = |p| std::fs::OpenOptions::new().read(true).share_mode(0).open(p).unwrap();
        let locks = (lock(dir.join(GRAPHICS)), lock(dir.join(COMPUTE)), lock(rt_dir.join(RUNTIME)));
        assert!(std::fs::File::open(rt_dir.join(RUNTIME)).is_err());

        let lines = status_for(&root, &data, Some(&corpus), driver);
        assert_eq!(lines[1], "state: current");
        assert_eq!(lines[2], "graphics library: 3 bytes");
        assert_eq!(lines[3], "compute library: 5 bytes");
        assert_eq!(lines[4], format!("runtime library: 7 bytes ({})", rt_dir.join(RUNTIME).display()));
        drop(locks);

        // Empty runtime file reports none, and mismatched prepared size reports absent.
        std::fs::write(rt_dir.join(RUNTIME), b"").unwrap();
        std::fs::write(dir.join(COMPUTE), b"wrong-len").unwrap();
        let lines = status_for(&root, &data, Some(&corpus), driver);
        assert!(lines[1].starts_with("state: absent ("));
        assert_eq!(lines[2], "graphics library: none");
        assert_eq!(lines[3], "compute library: none");
        assert_eq!(lines[4], format!("runtime library: none ({})", rt_dir.join(RUNTIME).display()));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn corrupt_and_older_receipts_do_not_parse() {
        let dir = std::env::temp_dir().join(format!("xcl-library-receipt-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join(RECEIPT), b"{").unwrap();
        assert!(read(&dir).is_none());
        let mut receipt = Receipt { version: VERSION - 1, driver: 1, windows: 4, prepared: prepared([1; 32]), graphics: None, compute: Some(1) };
        std::fs::write(dir.join(RECEIPT), super::super::warm_replay::receipt_bytes(&receipt).unwrap()).unwrap();
        assert!(read(&dir).is_none());
        receipt.version = VERSION;
        std::fs::write(dir.join(RECEIPT), super::super::warm_replay::receipt_bytes(&receipt).unwrap()).unwrap();
        assert_eq!(read(&dir), Some(receipt));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn adapter_identity_matches_the_device_identity() {
        let pipelines = match Pipelines::new() {
            Ok(pipelines) => pipelines,
            Err(reason) => { recomp::runner::skip_test(&reason); return; }
        };
        let from_device = crate::hle::d3d12x::real::preparation_driver_identity(&pipelines.dev);
        let from_adapter = crate::hle::d3d12x::real::preparation_driver_identity_for_adapter("auto");
        assert!(from_device.is_some());
        assert_eq!(from_device, from_adapter);
    }

    #[test]
    fn incomplete_preparation_never_publishes_a_receipt() {
        let pipelines = match Pipelines::new() {
            Ok(pipelines) => pipelines,
            Err(reason) => { recomp::runner::skip_test(&reason); return; }
        };
        if !NativeLibrary::supported(&pipelines.dev) {
            recomp::runner::skip_test("adapter does not support pipeline libraries");
            return;
        }
        let root = std::env::temp_dir().join(format!("xcl-incomplete-library-{}", std::process::id()));
        struct Cleanup(PathBuf);
        impl Drop for Cleanup { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
        let _cleanup = Cleanup(root.clone());
        let dir = root.join(".xcl/pso-corpus");
        std::fs::create_dir_all(dir.join("compute")).unwrap();
        std::fs::write(dir.join("complete"), "0 1\n").unwrap();
        std::fs::write(dir.join("windows"), "1\n").unwrap();
        std::fs::write(dir.join("identity"), "01".repeat(32)).unwrap();
        std::fs::write(dir.join("compute/0000000000000001.dxbc"), b"fixture").unwrap();
        let corpus = super::super::pso_corpus::discover(&root).unwrap().unwrap();
        let data = root.join("data");
        assert!(publish(&root, &data, &corpus, &pipelines.dev).is_err());
        assert!(!directory(&root, runtime_windows()).join(RECEIPT).exists());
    }

    #[test]
    fn a_changed_corpus_keeps_its_library_and_only_marks_it_stale() {
        if let Err(reason) = recomp::dxc::location() {
            recomp::runner::skip_test(&format!("no DXC: {reason}"));
            return;
        }
        let pipelines = match Pipelines::new() {
            Ok(pipelines) => pipelines,
            Err(reason) => { recomp::runner::skip_test(&reason); return; }
        };
        if !NativeLibrary::supported(&pipelines.dev) {
            recomp::runner::skip_test("adapter does not support pipeline libraries");
            return;
        }
        let root = std::env::temp_dir().join(format!("xcl-warm-library-{}", std::process::id()));
        struct Cleanup(PathBuf);
        impl Drop for Cleanup { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
        let _cleanup = Cleanup(root.clone());
        let dir = root.join(".xcl/pso-corpus");
        std::fs::create_dir_all(dir.join("compute")).unwrap();
        std::fs::write(dir.join("complete"), "0 1\n").unwrap();
        std::fs::write(dir.join("windows"), "1\n").unwrap();
        std::fs::write(dir.join("identity"), "01".repeat(32)).unwrap();
        std::fs::write(dir.join("compute/0000000000000001.dxbc"), b"fixture").unwrap();
        let corpus = super::super::pso_corpus::discover(&root).unwrap().unwrap();
        let libraries = directory(&root, runtime_windows());

        let source = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b:register(u0);\n[RootSignature(RS)][numthreads(1,1,1)] void main(){b.Store(0,1);}";
        let dxil = recomp::dxc::compile(source, "main", "cs_6_6", &[]).unwrap();
        let signature: ID3D12RootSignature = unsafe { pipelines.dev.CreateRootSignature(0, &dxil) }.unwrap();
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(signature)),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
            ..Default::default()
        };
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }.unwrap();
        let _serial = super::super::pipeline_library::BUILD_TEST.lock().unwrap_or_else(|e| e.into_inner());
        super::super::pipeline_library::abort();
        assert!(super::super::pipeline_library::begin(&pipelines.dev, None).unwrap());
        super::super::pipeline_library::store("fixture.pso".into(), &pso).unwrap();
        super::super::pipeline_library::finish(&libraries.join("compute.plib.pending")).unwrap();
        let data = root.join("data");
        publish(&root, &data, &corpus, &pipelines.dev).unwrap();
        assert!(libraries.join(RECEIPT).is_file() && libraries.join(COMPUTE).is_file());
        assert!(!libraries.join("compute.plib.pending").exists());
        let published = take_ready().unwrap();
        assert!(published.compute.is_some());
        assert_eq!(published.runtime_path, runtime_directory(&data, runtime_windows()).join(RUNTIME));
        assert_eq!(reuse(&root, &data, Some(&corpus), "auto"), Library::Current);
        assert!(take_ready().unwrap().compute.is_some());

        // a corpus restaged with more recipes: the library stays and serves what it has
        std::fs::write(dir.join("identity"), "02".repeat(32)).unwrap();
        let changed = super::super::pso_corpus::summary(&root).unwrap().unwrap();
        assert_eq!(reuse(&root, &data, Some(&changed), "auto"), Library::Stale("corpus changed".into()));
        let ready = take_ready().unwrap();
        let library = NativeLibrary::open_shared(&pipelines.dev, ready.compute.unwrap()).unwrap();
        assert!(library.load_compute("fixture.pso", &desc).is_ok());

        // a damaged library is not used, and says why
        let final_path = libraries.join(COMPUTE);
        std::fs::write(&final_path, b"corrupt").unwrap();
        assert!(matches!(reuse(&root, &data, Some(&changed), "auto"), Library::Absent(_)));
        assert!(take_ready().unwrap().compute.is_none());
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
    }
}
