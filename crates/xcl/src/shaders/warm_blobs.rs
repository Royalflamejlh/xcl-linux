//! Successful temporary-device validations. Live PSO creation on the render device
//! still supplies the driver blob and retries normally if the driver refuses it.
use std::collections::{hash_map::DefaultHasher, HashSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

pub(super) fn digest(value: &impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

pub(super) fn stamp(path: &Path, layout: u64, blob: &[u8]) -> [u64; 3] {
    [digest(&path.file_name()), layout, digest(&blob)]
}

pub(super) struct Verified {
    path: PathBuf,
    keys: Mutex<Entries>,
}

#[derive(Default)]
struct Entries {
    known: HashSet<[u64; 3]>,
    unsaved: usize,
    failed_at: usize,
}

fn read_keys(path: &Path) -> Option<HashSet<[u64; 3]>> {
    let bytes = std::fs::read(path).ok()?;
    let (checksum, body) = bytes.split_at_checked(8)?;
    if body.len() % 24 != 0 || checksum != digest(&body).to_le_bytes() { return None; }
    Some(body.chunks_exact(24).map(|row| {
        std::array::from_fn(|i| u64::from_le_bytes(row[i*8..i*8+8].try_into().unwrap()))
    }).collect())
}

fn legacy_path(dir: &Path, native: u64, slice: &str) -> PathBuf {
    let key = digest(&(native, slice));
    dir.join(format!("verified-compute-v1-{key:016x}.bin"))
}

/// The v1 receipts in `dir`, from one listing: under Wine every open of a name that is not
/// there lists the whole cache folder. Lower-case, as that open matches; None when the listing fails.
fn legacy_names(dir: &Path) -> Option<HashSet<std::ffi::OsString>> {
    let entries = std::fs::read_dir(dir).ok()?.collect::<std::io::Result<Vec<_>>>().ok()?;
    Some(entries.iter().map(|entry| entry.file_name().to_ascii_lowercase()).filter(|name| name.to_string_lossy().starts_with("verified-compute-v1-")).collect())
}

impl Verified {
    pub(super) fn for_device(dev: &ID3D12Device) -> Option<Self> {
        let native = super::warm_replay::native_key(dev)?;
        Some(Self::open(&crate::gpu::recomp::dxc::cache_dir(), native))
    }

    fn open(dir: &Path, native: u64) -> Self {
        let path = dir.join(format!("verified-compute-v2-{native:016x}.bin"));
        let mut entries = Entries::default();
        if let Some(keys) = read_keys(&path) {
            entries.known = keys;
        } else {
            // v1 hashed the worker slice into the filename. Only import this native identity.
            let present = crate::util::under_wine().then(|| legacy_names(dir)).flatten();
            let slices = (1..=32).flat_map(|count| (0..count).map(move |i| format!("{i}/{count}"))).chain([String::new()]);
            for old in slices.map(|slice| legacy_path(dir, native, &slice)) {
                if present.as_ref().is_some_and(|present| !present.contains(old.file_name().unwrap())) { continue; }
                if let Some(keys) = read_keys(&old) { entries.known.extend(keys); }
            }
            entries.unsaved = entries.known.len();
        }
        Self { path, keys: Mutex::new(entries) }
    }

    pub(super) fn contains(&self, stamp: &[u64; 3]) -> bool {
        self.keys.lock().unwrap().known.contains(stamp)
    }

    pub(super) fn record(&self, stamp: [u64; 3]) {
        let mut entries = self.keys.lock().unwrap();
        if entries.known.insert(stamp) {
            entries.unsaved += 1;
            if entries.unsaved >= entries.failed_at + 64 { self.flush(&mut entries); }
        }
    }

    pub(super) fn save(&self) {
        let mut entries = self.keys.lock().unwrap();
        if entries.unsaved > 0 { self.flush(&mut entries); }
    }

    fn flush(&self, entries: &mut Entries) {
        if let Err(e) = self.merge_and_save(entries) {
            entries.failed_at = entries.unsaved;
            crate::xlog_warn!("Shader preparation: could not save verified compute blob list: {e}");
        }
    }

    fn merge_and_save(&self, entries: &mut Entries) -> std::io::Result<()> {
        // Lock a separate file: atomic replacement changes the receipt's file identity.
        std::fs::create_dir_all(self.path.parent().unwrap())?;
        let lock = std::fs::OpenOptions::new().create(true).truncate(false).read(true).write(true)
            .open(self.path.with_extension("lock"))?;
        lock.lock()?;
        if let Some(saved) = read_keys(&self.path) { entries.known.extend(saved); }
        let mut data = vec![0; 8];
        data.reserve(24 * entries.known.len());
        for row in &entries.known {
            for v in row { data.extend_from_slice(&v.to_le_bytes()); }
        }
        let sum = digest(&&data[8..]).to_le_bytes();
        data[..8].copy_from_slice(&sum);
        if !crate::hle::d3d12x::real::driver_cache::write(&self.path, &data) {
            return Err(std::io::Error::other("could not replace receipt"));
        }
        entries.unsaved = 0;
        entries.failed_at = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn warm_receipt_matches_only_the_validated_blob_and_layout() {
        let dir = std::env::temp_dir().join(format!("xcl-warm-receipt-{}", std::process::id()));
        let book = Verified::open(&dir, 1);
        let path = book.path.clone();
        let file = Path::new("123.chain.pso");
        let key = stamp(file, 1, &[3, 4]);
        book.record(key);
        book.save();
        let book = Verified::open(&dir, 1);
        assert!(book.contains(&key));
        assert!(!book.contains(&stamp(file, 2, &[3, 4])));
        assert!(!book.contains(&stamp(file, 1, &[3, 5])));
        assert!(!book.contains(&stamp(Path::new("123.pso"), 1, &[3, 4])));
        let mut contents = std::fs::read(&path).unwrap();
        contents[8] ^= 1;
        std::fs::write(&path, contents).unwrap();
        assert!(!Verified::open(&dir, 1).contains(&key));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn workers_reuse_previous_slices_and_merge_concurrent_checkpoints() {
        let dir = std::env::temp_dir().join(format!("xcl-warm-workers-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let native = 41;
        let first = [1, 2, 3];
        let body: Vec<_> = first.iter().flat_map(|v: &u64| v.to_le_bytes()).collect();
        let legacy = [digest(&body.as_slice()).to_le_bytes().as_slice(), &body].concat();
        std::fs::write(legacy_path(&dir, native, "27/28"), legacy).unwrap();
        let a = Verified::open(&dir, native);
        let b = Verified::open(&dir, native);
        assert!(a.contains(&first));
        std::thread::scope(|scope| {
            for (worker, group) in [(a, 2), (b, 3)] {
                scope.spawn(move || {
                    // Opening both workers before either writes exercises stale snapshots.
                    for i in 0..64 { worker.record([group, i, 0]); }
                    worker.save();
                });
            }
        });
        let merged = Verified::open(&dir, native);
        assert!(merged.contains(&first));
        for i in 0..64 {
            assert!(merged.contains(&[2, i, 0]) && merged.contains(&[3, i, 0]));
        }
        let other_device = Verified::open(&dir, native + 1);
        assert!(!other_device.contains(&first) && !other_device.contains(&[2, 0, 0]));
        // An interrupted worker leaves its last complete checkpoint for a later launch.
        for i in 0..64 { merged.record([4, i, 0]); }
        drop(merged);
        assert!(Verified::open(&dir, native).contains(&[4, 63, 0]));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_legacy_import_takes_its_names_from_one_listing() {
        let dir = std::env::temp_dir().join(format!("xcl-warm-legacy-names-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(legacy_names(&dir.join("missing")).is_none());
        let (old, renamed) = (legacy_path(&dir, 3, "0/2"), legacy_path(&dir, 3, "1/2"));
        let upper = dir.join(renamed.file_name().unwrap().to_ascii_uppercase());
        for path in [old.clone(), upper, dir.join("verified-compute-v2-0000000000000003.bin"), dir.join("0123456789abcdef.dxil")] {
            std::fs::write(path, []).unwrap();
        }
        let names = [&old, &renamed].map(|path| path.file_name().unwrap().to_os_string());
        assert_eq!(legacy_names(&dir), Some(HashSet::from(names)));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_failed_checkpoint_is_tried_again_after_64_more_entries() {
        let dir = std::env::temp_dir().join(format!("xcl-warm-failed-{}", std::process::id()));
        let book = Verified::open(&dir, 7);
        std::fs::create_dir_all(&book.path).unwrap();
        for i in 0..100 { book.record([5, i, 0]); }
        assert_eq!(book.keys.lock().unwrap().failed_at, 64);
        std::fs::remove_dir(&book.path).unwrap();
        for i in 100..128 { book.record([5, i, 0]); }
        let reopened = Verified::open(&dir, 7);
        assert!(reopened.contains(&[5, 0, 0]) && reopened.contains(&[5, 127, 0]));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
