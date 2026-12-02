//! The form each console compute program got from the translator (`Kernel::form`, the per-lane
//! form or the HLSL path), kept beside its translated cache entry so a run from a warm cache
//! can say it too: `XCL_PSO_TRACE=1`'s translation line, the census of the programs the
//! title has pipelines for, the GPU-times ranking and `xcl cache forms`.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const CENSUS_EVERY: Duration = Duration::from_secs(30);
pub const UNKNOWN: &str = "form unknown (cached before the form was kept)";
const MIXED: &str = "forms differ between its entries";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Form {
    pub wave64: bool,
    /// `Kernel::form`, "per lane" or "HLSL"
    pub name: String,
    /// the trace's account of the translation: wave size, form, sizes, chain, exchange sites
    pub line: String,
    /// what kept the program from the other forms
    pub why: String,
}

impl Form {
    pub fn text(&self) -> String {
        if self.why.is_empty() { self.line.clone() } else { format!("{}; {}", self.line, self.why) }
    }

    /// The form as the GPU-times table names a program's wave.
    pub fn label(&self) -> &'static str {
        match (self.wave64, self.name.as_str()) {
            (false, _) => "wave32",
            (true, "whole waves") => "wave64",
            (true, "split") => "wave64 split in halves",
            (true, "lone halves") => "wave64 as lone halves",
            (true, "folded") => "wave64 folded",
            (true, "lane loop") => "wave64 in a lane loop",
            (true, "per lane") => "wave64 per lane",
            (true, "HLSL") => "wave64 through HLSL",
            _ => "wave64 in another form",
        }
    }
}

static FORMS: Mutex<Option<HashMap<u64, Arc<Form>>>> = Mutex::new(None);

pub(super) fn note(record: u64, form: Form) {
    FORMS.lock().unwrap().get_or_insert_with(HashMap::new).insert(record, Arc::new(form));
}

/// The form of console compute program `record`, translated or loaded in this process.
pub fn of(record: u64) -> Option<Arc<Form>> {
    FORMS.lock().unwrap().as_ref()?.get(&record).cloned()
}

/// What kept a direct translation of `code` (`threads` a group) from lone halves, and what
/// the fold and the lane loop said when they refused it (`said`: the lines logged meanwhile).
pub(super) fn why(code: &[u8], threads: u32, split: bool, name: &str, said: &[String]) -> String {
    let mut parts = Vec::new();
    if split && threads > 32 && name != "lone halves" {
        if let Ok(cfg) = crate::gpu::dxil::cfg::Cfg::build(code) {
            let r: Vec<&str> = crate::gpu::dxil::kernel::split_reasons(&cfg.insts, threads, true).into_iter().collect();
            parts.push(format!("kept by: {}", if r.is_empty() { "XCL_NATIVE_WAVE32=0".to_string() } else { r.join(", ") }));
        }
    }
    parts.extend(refusals(said));
    let words = code.len() / 4;
    if name == "split" && crate::gpu::dxil::lane_loop::mode().is_none() && words > crate::gpu::dxil::lane_loop::MAX_WORDS {
        parts.push(format!("lane loop: {words} dwords, over {}", crate::gpu::dxil::lane_loop::MAX_WORDS));
    }
    parts.join("; ")
}

fn refusals(said: &[String]) -> Vec<String> {
    said.iter()
        .filter_map(|l| {
            let (what, rest) = [("fold", "[SHADER] wave64 fold: "), ("lane loop", "[SHADER] lane loop refused: ")]
                .into_iter()
                .find_map(|(what, prefix)| l.strip_prefix(prefix).map(|r| (what, r)))?;
            Some(format!("{what} refused: {}", rest.rsplit_once(" – ").map_or(rest, |(r, _)| r)))
        })
        .collect()
}

/// `XCL_PSO_TRACE=1`'s line for console compute program `record`.
pub(super) fn trace(record: u64, from_cache: bool) {
    let from = if from_cache { " (from cache)" } else { "" };
    match of(record) {
        Some(f) => crate::xlog_info!("[SHADER] compute {record:016x} translated: {}{from}", f.text()),
        None => crate::xlog_info!("[SHADER] compute {record:016x} translated: {UNKNOWN}{from}"),
    }
}

/// `form` as the file beside a translated cache entry.
pub(super) fn encode(form: &Form) -> Vec<u8> {
    let mut b = vec![form.wave64 as u8];
    for s in [&form.name, &form.line, &form.why] {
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
    let (name, line, why) = (text()?, text()?, text()?);
    r.is_empty().then_some(Form { wave64: wave64 != 0, name, line, why })
}

/// The form kept beside the translated cache entry at `entry` (None: an entry written before
/// forms were kept, or by a build that does not keep them).
pub(super) fn read(entry: &std::path::Path) -> Option<Form> {
    parse(&std::fs::read(entry.with_extension("form")).ok()?)
}

/// The compute programs given a pipeline: record → wave64, and when the census was last logged.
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

/// Programs (wave64 if known, form if known) counted by form: wave32 ones together, wave64
/// ones by form, most first, and those whose form is not known.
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
        out.push_str(&format!(" ({})", by.iter().map(|(n, c)| format!("{c} {n}")).collect::<Vec<_>>().join(", ")));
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
        Form {
            wave64: true,
            name: "split".into(),
            line: "wave64, split, 4096 B console code, [256, 1, 1] threads a group, 30000 B DXIL, the halves meet at 7 places".into(),
            why: "kept by: barrier; fold refused: v_readlane of a lane in the other half".into(),
        }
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
    fn refusals_are_read_from_the_translators_lines() {
        let said = [
            "[SHADER] direct DXIL compact form: 12 blocks of 3 kinds".to_string(),
            "[SHADER] wave64 fold: v_readlane of a lane in the other half – the lane loop or the split form".to_string(),
            "[SHADER] lane loop refused: too many registers – split form".to_string(),
        ];
        assert_eq!(refusals(&said), ["fold refused: v_readlane of a lane in the other half", "lane loop refused: too many registers"]);
    }

    #[test]
    fn the_census_counts_wave64_programs_by_form() {
        let programs = [
            (Some(false), None),
            (Some(true), Some("folded")),
            (Some(true), Some("split")),
            (Some(true), Some("folded")),
            (Some(true), None),
            (None, None),
            (Some(false), Some("whole waves")),
        ];
        assert_eq!(census(programs), format!("7 compute programs: 2 wave32, 3 wave64 (2 folded, 1 split), 2 {UNKNOWN}"));
        assert_eq!(census(std::iter::empty()), "0 compute programs: 0 wave32, 0 wave64");
    }

    #[test]
    fn the_census_of_cache_entries_counts_each_program_once() {
        let (split, folded) = (split(), Form { name: "folded".into(), why: String::new(), ..split() });
        let entries = [(1, Some(&folded)), (1, Some(&split)), (2, None), (2, Some(&folded)), (2, None), (3, Some(&folded)), (3, Some(&folded)), (4, None)];
        assert_eq!(census(programs(entries)), format!("4 compute programs: 0 wave32, 3 wave64 (2 folded, 1 {MIXED}), 1 {UNKNOWN}"));
    }
}
