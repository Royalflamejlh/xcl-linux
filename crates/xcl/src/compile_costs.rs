//! What each driver compile cost, kept beside the caches (`compile-costs.txt`).
//!
//! A line for each compile, appended when it ends: the name of its driver blob (the pipeline's
//! identity in `driver_cache`), its DXIL bytes, its milliseconds in the driver and the bytes the
//! process's working set grew by while it ran. Compiles of one process that run together divide
//! that growth by what each was expected to take. A line an interrupted pass cut short is passed
//! by, and of a name seen twice the larger memory and time count.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cost {
    pub(crate) dxil: u64,
    pub(crate) ms: u64,
    pub(crate) bytes: u64,
}

pub(crate) fn path() -> PathBuf {
    crate::gpu::recomp::dxc::cache_dir().join("compile-costs.txt")
}

fn line(name: &str, cost: Cost) -> String {
    format!("{name} {} {} {}\n", cost.dxil, cost.ms, cost.bytes)
}

fn parse(text: &str) -> HashMap<String, Cost> {
    let mut known: HashMap<String, Cost> = HashMap::new();
    // (a last line without its line feed was cut short)
    let whole = text.rfind('\n').map_or("", |end| &text[..end]);
    for line in whole.lines() {
        let fields: Vec<&str> = line.split(' ').collect();
        let [name, dxil, ms, bytes] = fields[..] else { continue };
        let (Ok(dxil), Ok(ms), Ok(bytes)) = (dxil.parse(), ms.parse::<u64>(), bytes.parse::<u64>()) else { continue };
        let cost = known.entry(name.to_string()).or_insert(Cost { dxil, ms: 0, bytes: 0 });
        cost.ms = cost.ms.max(ms);
        cost.bytes = cost.bytes.max(bytes);
    }
    known
}

pub(crate) fn load(path: &Path) -> HashMap<String, Cost> {
    parse(&String::from_utf8_lossy(&std::fs::read(path).unwrap_or_default()))
}

fn append(path: &Path, name: &str, cost: Cost) {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(line(name, cost).as_bytes());
    }
}

fn working_set() -> u64 {
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) == 0 {
            return 0;
        }
        c.WorkingSetSize as u64
    }
}

/// The compiles of this process that run: the working set when the first started, and for each
/// its number, what it was expected to take and the most of the growth that was its share.
struct Running {
    base: u64,
    next: u64,
    compiles: Vec<(u64, u64, u64)>,
    sampled: bool,
}

impl Running {
    fn start(&mut self, working_set: u64, expected: u64) -> u64 {
        if self.compiles.is_empty() {
            self.base = working_set;
        }
        self.next += 1;
        self.compiles.push((self.next, expected.max(1), 0));
        self.next
    }

    fn sample(&mut self, working_set: u64) {
        let growth = working_set.saturating_sub(self.base) as u128;
        let expected: u128 = self.compiles.iter().map(|c| c.1 as u128).sum();
        for (_, share, most) in &mut self.compiles {
            *most = (*most).max((growth * *share as u128 / expected) as u64);
        }
    }

    fn end(&mut self, id: u64) -> u64 {
        let i = self.compiles.iter().position(|c| c.0 == id).unwrap();
        self.compiles.swap_remove(i).2
    }
}

static RUNNING: Mutex<Running> = Mutex::new(Running { base: 0, next: 0, compiles: Vec::new(), sampled: false });

/// A driver compile whose time and memory are recorded under `name` when this drops.
pub(crate) struct Measured {
    id: u64,
    record: Option<(PathBuf, String)>,
    dxil: usize,
    started: Instant,
}

pub(crate) fn measure(record: Option<(PathBuf, String)>, dxil: usize, expected: u64) -> Measured {
    let mut running = RUNNING.lock().unwrap();
    let id = running.start(working_set(), expected);
    if !std::mem::replace(&mut running.sampled, true) {
        std::thread::spawn(|| loop {
            std::thread::sleep(Duration::from_millis(50));
            let mut running = RUNNING.lock().unwrap();
            if running.compiles.is_empty() {
                running.sampled = false;
                break;
            }
            running.sample(working_set());
        });
    }
    Measured { id, record, dxil, started: Instant::now() }
}

impl Drop for Measured {
    fn drop(&mut self) {
        let bytes = {
            let mut running = RUNNING.lock().unwrap();
            running.sample(working_set());
            running.end(self.id)
        };
        if let Some((path, name)) = &self.record {
            append(path, name, Cost { dxil: self.dxil as u64, ms: self.started.elapsed().as_millis() as u64, bytes });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Cost = Cost { dxil: 4096, ms: 250, bytes: 3 << 20 };

    #[test]
    fn a_record_is_read_back_as_written() {
        let path = std::env::temp_dir().join(format!("xcl-compile-costs-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&path);
        append(&path, "00ff-1000-0.pso", A);
        append(&path, "0a0a-20-0.chain.pso", Cost { dxil: 32, ms: 1, bytes: 0 });
        let known = load(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(known.len(), 2);
        assert_eq!(known["00ff-1000-0.pso"], A);
        assert_eq!(known["0a0a-20-0.chain.pso"], Cost { dxil: 32, ms: 1, bytes: 0 });
    }

    #[test]
    fn a_line_cut_short_is_passed_by_and_the_next_pass_appends_after_it() {
        let whole = line("a.pso", A);
        let cut = format!("{whole}b.pso 4096 250 31");
        assert_eq!(parse(&cut).len(), 1, "31 may be the start of 3145728");
        let appended = format!("{cut}{}", line("c.pso", A));
        let known = parse(&appended);
        assert_eq!(known.len(), 1, "the line glued to the cut one has too many fields");
        assert_eq!(known["a.pso"], A);
        assert!(parse("a.pso 4096 many 1\n\na.pso 1 2\n").is_empty());
    }

    #[test]
    fn a_name_seen_twice_keeps_the_larger_memory_and_time() {
        let text = [line("a.pso", A), line("a.pso", Cost { ms: 100, bytes: 9 << 20, ..A }), line("a.pso", Cost { ms: 900, bytes: 1, ..A })].concat();
        assert_eq!(parse(&text)["a.pso"], Cost { dxil: 4096, ms: 900, bytes: 9 << 20 });
    }

    #[test]
    fn compiles_that_run_together_divide_the_growth_by_what_each_expects() {
        let mut running = Running { base: 0, next: 0, compiles: Vec::new(), sampled: false };
        let big = running.start(1000, 300);
        running.sample(1300);
        let small = running.start(1300, 100);
        running.sample(1800);
        running.sample(1400);
        assert_eq!(running.end(big), 600);
        assert_eq!(running.end(small), 200);
        let next = running.start(5000, 1);
        running.sample(5040);
        assert_eq!(running.end(next), 40, "the growth counts from the first of those that run");
    }
}
