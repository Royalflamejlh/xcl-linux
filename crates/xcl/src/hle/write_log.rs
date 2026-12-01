//! XCL's own CPU writes into the title's memory (page copies, file and DirectStorage data, texture
//! downloads, the writes after the GPU), the last `KEEP` of them in a ring without a lock, oldest
//! overwritten first: for a crash where the title finds its memory overwritten, `writers_of` names
//! what XCL wrote there.

use std::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

const KEEP: usize = 1 << 14;

struct Slot {
    /// the write's number + 1 once its fields are in; 0 while they are written
    seq: AtomicU64,
    start: AtomicUsize,
    len: AtomicUsize,
    why: AtomicUsize,
    why_len: AtomicUsize,
    at_us: AtomicU64,
    thread: AtomicU32,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Slot = Slot {
    seq: AtomicU64::new(0),
    start: AtomicUsize::new(0),
    len: AtomicUsize::new(0),
    why: AtomicUsize::new(0),
    why_len: AtomicUsize::new(0),
    at_us: AtomicU64::new(0),
    thread: AtomicU32::new(0),
};

static RING: [Slot; KEEP] = [EMPTY; KEEP];
static NEXT: AtomicU64 = AtomicU64::new(0);

fn now_us() -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// XCL writes (or a kernel call it routes writes) `[start, start + len)` of the title's memory.
pub fn record(why: &'static str, start: usize, len: usize) {
    if len == 0 {
        return;
    }
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let s = &RING[n as usize % KEEP];
    s.seq.store(0, Ordering::Relaxed);
    fence(Ordering::Release);
    s.start.store(start, Ordering::Relaxed);
    s.len.store(len, Ordering::Relaxed);
    s.why.store(why.as_ptr() as usize, Ordering::Relaxed);
    s.why_len.store(why.len(), Ordering::Relaxed);
    s.at_us.store(now_us(), Ordering::Relaxed);
    s.thread.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Relaxed);
    s.seq.store(n + 1, Ordering::Release);
}

#[derive(Debug, Clone, PartialEq)]
pub struct Write {
    pub start: usize,
    pub len: usize,
    pub why: &'static str,
    pub us_ago: u64,
    pub thread: u32,
}

/// The writes kept that overlap `[start, start + len)`, newest first.
pub fn overlapping(start: usize, len: usize) -> Vec<Write> {
    let (now, end) = (now_us(), start.saturating_add(len.max(1)));
    let mut out: Vec<(u64, Write)> = Vec::new();
    for s in RING.iter() {
        let seq = s.seq.load(Ordering::Acquire);
        if seq == 0 {
            continue;
        }
        let (a, n) = (s.start.load(Ordering::Relaxed), s.len.load(Ordering::Relaxed));
        let (why, why_len) = (s.why.load(Ordering::Relaxed), s.why_len.load(Ordering::Relaxed));
        let (at, thread) = (s.at_us.load(Ordering::Relaxed), s.thread.load(Ordering::Relaxed));
        fence(Ordering::Acquire);
        if s.seq.load(Ordering::Relaxed) != seq || a >= end || a.saturating_add(n) <= start {
            continue;
        }
        // (a `&'static str` taken apart by `record`, whole: the sequence did not change meanwhile)
        let why = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(why as *const u8, why_len)) };
        out.push((seq, Write { start: a, len: n, why, us_ago: now.saturating_sub(at), thread }));
    }
    out.sort_by(|a, b| b.0.cmp(&a.0));
    out.into_iter().map(|(_, w)| w).collect()
}

/// What wrote `[start, start + len)` of the title's memory, newest first, a line each: XCL's
/// writes, then the programs that stored there last (`d3d12x::shader_mem::writers`).
pub fn writers_of(start: usize, len: usize) -> Vec<String> {
    let mut out: Vec<String> = overlapping(start, len).iter().map(line).collect();
    out.extend(crate::hle::d3d12x::shader_mem::writers(start, len));
    out
}

fn line(w: &Write) -> String {
    format!("XCL wrote {:#x}..{:#x} ({} B) {}.{:03} ms ago on thread {}: {}", w.start, w.start + w.len, w.len, w.us_ago / 1000, w.us_ago % 1000, w.thread, w.why)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_are_found_by_overlap_newest_first() {
        let base = 0x7e57_0000_0000usize;
        record("first", base, 0x1000);
        record("second", base + 0x800, 0x10);
        record("beside", base + 0x1000, 0x1000);
        let whys = |a, n| overlapping(a, n).iter().map(|w| w.why).collect::<Vec<_>>();
        assert_eq!(whys(base + 0x808, 8), ["second", "first"]);
        assert_eq!(whys(base + 0xFFF, 2), ["beside", "first"]);
        assert_eq!(whys(base + 0x2000, 0x1000), Vec::<&str>::new());
        assert_eq!(whys(base + 0x1FFF, 0), ["beside"]);
        let l = &writers_of(base + 0x808, 8)[0];
        assert!(l.starts_with("XCL wrote 0x7e5700000800..0x7e5700000810 (16 B) ") && l.ends_with(": second"), "{l}");
    }

    #[test]
    fn the_ring_keeps_the_last_writes() {
        let base = 0x7e58_0000_0000usize;
        for k in 0..KEEP + 5 {
            record("wrap", base + 16 * k, 16);
        }
        let kept = overlapping(base, 16 * (KEEP + 5));
        assert!(kept.len() <= KEEP && kept.len() > KEEP - 64, "{}", kept.len());
        assert_eq!(kept[0].start, base + 16 * (KEEP + 4));
        assert!(overlapping(base, 16 * 5).is_empty(), "the oldest five were overwritten");
    }
}
