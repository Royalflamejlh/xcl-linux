//! The form each console compute program got (how its wave64 code runs on the device's waves,
//! and the path that translated it), kept beside its translated cache entry so a run from a warm
//! cache can say it too.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CENSUS_EVERY: Duration = Duration::from_secs(30);
pub const UNKNOWN: &str = "form unknown (cached before the form was kept)";
const MIXED: &str = "forms differ between its entries";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Form {
    pub wave64: bool,
    /// how the waves run and the path, e.g. "split, direct DXIL"
    pub name: String,
    /// what kept the program from the better forms
    pub why: String,
}

impl Form {
    pub fn text(&self) -> String {
        let wave = if self.wave64 { "wave64" } else { "wave32" };
        if self.why.is_empty() { format!("{wave}, {}", self.name) } else { format!("{wave}, {}; {}", self.name, self.why) }
    }

    /// The form as the GPU-times table names a program's wave.
    pub fn label(&self) -> &'static str {
        match (self.wave64, self.name.split(", ").next().unwrap_or("")) {
            (false, _) => "wave32",
            (true, "whole waves") => "wave64",
            (true, "split") => "wave64 split in halves",
            _ => "wave64 in another form",
        }
    }
}

fn name(wave64: bool, split: bool, path: &str) -> String {
    match (wave64, split) {
        (false, _) => path.to_string(),
        (true, false) => format!("whole waves, {path}"),
        (true, true) => format!("split, {path}"),
    }
}

static FORMS: Mutex<Option<HashMap<u64, Arc<Form>>>> = Mutex::new(None);

thread_local! {
    /// the last program translated on this thread and the form it got: its entry's (`made_here`)
    static HERE: RefCell<Option<(u64, Arc<Form>)>> = const { RefCell::new(None) };
}

pub(super) fn note(record: u64, form: Form) -> Arc<Form> {
    let form = Arc::new(form);
    FORMS.lock().unwrap().get_or_insert_with(HashMap::new).insert(record, form.clone());
    form
}

/// The form of `record` is not known (a hit on an entry kept without one).
pub(super) fn forget(record: u64) {
    if let Some(m) = FORMS.lock().unwrap().as_mut() {
        m.remove(&record);
    }
}

/// The form this thread's last translation gave compute program `record`, taken (None: it
/// translated another since, or none).
pub(super) fn made_here(record: u64) -> Option<Arc<Form>> {
    HERE.take().filter(|h| h.0 == record).map(|h| h.1)
}

/// The form of console compute program `record`, translated or loaded in this process.
pub fn of(record: u64) -> Option<Arc<Form>> {
    FORMS.lock().unwrap().as_ref()?.get(&record).cloned()
}

/// Notes the form compute program `blob` got from `path` (`split_wave64`: its wave64 code was
/// split; `refused`: why a better path did not take it).
pub(super) fn translated(blob: &[u8], split_wave64: bool, path: &str, refused: Option<String>) {
    let Some((threads, wave64, _)) = super::compute_shape(blob) else { return };
    let split = wave64 && split_wave64;
    let mut why = Vec::new();
    if split {
        why.push(format!("split for {}, {threads:?} threads a group", super::WAVE_MODE_WHY.get().map_or("the caller's split flag", String::as_str)));
    }
    why.extend(refused);
    let record = crate::gpu::shader::fnv64(blob);
    let form = note(record, Form { wave64, name: name(wave64, split, path), why: why.join("; ") });
    HERE.set(Some((record, form)));
}

/// `form` as the file beside a translated cache entry.
pub(super) fn encode(form: &Form) -> Vec<u8> {
    let mut b = vec![form.wave64 as u8];
    for s in [&form.name, &form.why] {
        b.extend_from_slice(&(s.len() as u32).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    }
    b
}

fn parse(mut r: &[u8]) -> Option<Form> {
    let (&wave64, rest) = r.split_first()?;
    r = rest;
    let mut text = || -> Option<String> {
        let (len, rest) = r.split_first_chunk::<4>()?;
        let (s, rest) = rest.split_at_checked(u32::from_le_bytes(*len) as usize)?;
        r = rest;
        String::from_utf8(s.to_vec()).ok()
    };
    let (name, why) = (text()?, text()?);
    r.is_empty().then_some(Form { wave64: wave64 != 0, name, why })
}

/// The form kept beside the translated cache entry at `entry` (None: an entry written before
/// forms were kept, or by a build that does not keep them).
pub(super) fn read(entry: &std::path::Path) -> Option<Form> {
    parse(&std::fs::read(entry.with_extension("form")).ok()?)
}

/// The compute programs given a pipeline (record → wave64), and when the census was last logged.
static MADE: Mutex<Option<(HashMap<u64, bool>, Option<Instant>)>> = Mutex::new(None);

/// Console compute program `blob` (`record`) has a pipeline: counted in the census, which is
/// logged when a new program comes `CENSUS_EVERY` after the last time.
pub fn made(record: u64, blob: &[u8]) {
    let mut g = MADE.lock().unwrap();
    let (made, logged) = g.get_or_insert_with(|| (HashMap::new(), None));
    if made.contains_key(&record) {
        return;
    }
    let wave64 = of(record).map_or_else(|| super::compute_shape(blob).is_some_and(|(_, w, _)| w), |f| f.wave64);
    made.insert(record, wave64);
    if logged.is_none_or(|t| t.elapsed() >= CENSUS_EVERY) {
        *logged = Some(Instant::now());
        let line = census_of(made);
        drop(g);
        crate::xlog_info!("D3D12.X: compute forms: {line}");
    }
}

/// The census of the compute programs given a pipeline so far (the report's `compute_forms`).
pub fn census_now() -> String {
    MADE.lock().unwrap().as_ref().map_or_else(|| census(std::iter::empty()), |(m, _)| census_of(m))
}

fn census_of(made: &HashMap<u64, bool>) -> String {
    let forms: Vec<(bool, Option<Arc<Form>>)> = made.iter().map(|(&r, &w)| (w, of(r))).collect();
    census(forms.iter().map(|(w, f)| (Some(f.as_ref().map_or(*w, |f| f.wave64)), f.as_ref().map(|f| f.name.as_str()))))
}

/// Cache entries (record, form) as programs for `census`: one each, with the form its entries
/// agree on.
pub fn programs<'a>(entries: impl IntoIterator<Item = (u64, Option<&'a Form>)>) -> Vec<(Option<bool>, Option<&'a str>)> {
    let mut by: BTreeMap<u64, Option<(bool, &str)>> = BTreeMap::new();
    for (record, form) in entries {
        let seen = by.entry(record).or_default();
        if let Some(f) = form {
            *seen = Some(match *seen {
                Some((_, name)) if name != f.name => (f.wave64, MIXED),
                _ => (f.wave64, f.name.as_str()),
            });
        }
    }
    by.into_values().map(|p| (p.map(|p| p.0), p.map(|p| p.1))).collect()
}

/// Programs (wave64 if known, form if known) counted: wave32 ones together, wave64 ones by
/// form, most first, and those whose form is not known.
pub fn census<'a>(programs: impl IntoIterator<Item = (Option<bool>, Option<&'a str>)>) -> String {
    let (mut all, mut wave32, mut unknown) = (0, 0, 0);
    let mut by: BTreeMap<&str, u32> = BTreeMap::new();
    for p in programs {
        all += 1;
        match p {
            (Some(false), _) => wave32 += 1,
            (Some(true), Some(name)) => *by.entry(name).or_default() += 1,
            _ => unknown += 1,
        }
    }
    let mut by: Vec<(&str, u32)> = by.into_iter().collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let wave64: u32 = by.iter().map(|b| b.1).sum();
    let mut out = format!("{all} compute programs: {wave32} wave32, {wave64} wave64");
    if !by.is_empty() {
        out.push_str(&format!(" ({})", by.iter().map(|(n, c)| format!("{c} {n}")).collect::<Vec<_>>().join("; ")));
    }
    if unknown > 0 {
        out.push_str(&format!(", {unknown} {UNKNOWN}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split() -> Form {
        Form { wave64: true, name: "split, HLSL".into(), why: "split for device waves 32-32, [256, 1, 1] threads a group; direct DXIL refused: unsupported opcode".into() }
    }

    #[test]
    fn a_form_comes_back_from_its_bytes_and_a_cut_one_does_not() {
        assert_eq!(parse(&encode(&split())), Some(split()));
        let b = encode(&split());
        for len in 0..b.len() {
            assert_eq!(parse(&b[..len]), None, "cut at {len}");
        }
    }

    #[test]
    fn a_form_names_its_waves_and_path() {
        assert_eq!(name(true, true, "direct DXIL"), "split, direct DXIL");
        assert_eq!(name(true, false, "HLSL"), "whole waves, HLSL");
        assert_eq!(name(false, true, "per lane"), "per lane");
        assert_eq!(split().label(), "wave64 split in halves");
        assert_eq!(split().text(), "wave64, split, HLSL; split for device waves 32-32, [256, 1, 1] threads a group; direct DXIL refused: unsupported opcode");
    }

    #[test]
    fn the_census_counts_wave64_programs_by_form() {
        let programs = [
            (Some(false), None),
            (Some(true), Some("split, direct DXIL")),
            (Some(true), Some("split, HLSL")),
            (Some(true), Some("split, direct DXIL")),
            (Some(true), None),
            (None, None),
            (Some(false), Some("HLSL")),
        ];
        assert_eq!(census(programs), format!("7 compute programs: 2 wave32, 3 wave64 (2 split, direct DXIL; 1 split, HLSL), 2 {UNKNOWN}"));
        assert_eq!(census(std::iter::empty()), "0 compute programs: 0 wave32, 0 wave64");
    }

    #[test]
    fn the_census_of_cache_entries_counts_each_program_once() {
        let (split, whole) = (split(), Form { name: "whole waves, HLSL".into(), why: String::new(), ..split() });
        let entries = [(1, Some(&whole)), (1, Some(&split)), (2, None), (2, Some(&whole)), (2, None), (3, Some(&whole)), (3, Some(&whole)), (4, None)];
        assert_eq!(
            census(programs(entries)),
            format!("4 compute programs: 0 wave32, 3 wave64 (2 whole waves, HLSL; 1 {MIXED}), 1 {UNKNOWN}")
        );
    }
}
