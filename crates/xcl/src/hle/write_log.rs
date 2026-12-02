//! XCL's own CPU writes into the title's memory (page copies, file and DirectStorage data, texture
//! downloads, the writes after the GPU), the last `KEEP` of them in a ring without a lock, oldest
//! overwritten first: for a crash where the title finds its memory overwritten, `writers_of` names
//! what XCL wrote there.

use std::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

const KEEP: usize = 1 << 14;
/// the newest writes listed for one range; the rest are counted
const SHOWN: usize = 32;
/// `Slot::seq` while one write's fields are written
const BUSY: u64 = u64::MAX;

struct Slot {
    /// the write's number + 1 once its fields are in; 0 before the first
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

struct Ring {
    slots: [Slot; KEEP],
    next: AtomicU64,
}

static RING: Ring = Ring { slots: [EMPTY; KEEP], next: AtomicU64::new(0) };

fn now_us() -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// XCL writes (or a kernel call it routes writes) `[start, start + len)` of the title's memory.
pub fn record(why: &'static str, start: usize, len: usize) {
    RING.record(why, start, len);
}

#[derive(Debug, Clone, PartialEq)]
pub struct Write {
    pub start: usize,
    pub len: usize,
    pub why: &'static str,
    pub us_ago: u64,
    pub thread: u32,
}

impl Ring {
    fn record(&self, why: &'static str, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        let n = self.next.fetch_add(1, Ordering::Relaxed);
        self.write(&self.slots[n as usize % KEEP], n, why, start, len);
    }

    /// Write `n` into `s`, unless a newer write has it or one is being written there.
    fn write(&self, s: &Slot, n: u64, why: &'static str, start: usize, len: usize) {
        let was = s.seq.load(Ordering::Relaxed);
        if was == BUSY || was > n || s.seq.compare_exchange(was, BUSY, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        fence(Ordering::Release);
        s.start.store(start, Ordering::Relaxed);
        s.len.store(len, Ordering::Relaxed);
        s.why.store(why.as_ptr() as usize, Ordering::Relaxed);
        s.why_len.store(why.len(), Ordering::Relaxed);
        s.at_us.store(now_us(), Ordering::Relaxed);
        s.thread.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Relaxed);
        s.seq.store(n + 1, Ordering::Release);
    }

    /// The writes kept that overlap `[start, start + len)`, newest first.
    fn overlapping(&self, start: usize, len: usize) -> Vec<Write> {
        let (now, end) = (now_us(), start.saturating_add(len.max(1)));
        let mut out: Vec<(u64, Write)> = Vec::new();
        for s in self.slots.iter() {
            let seq = s.seq.load(Ordering::Acquire);
            if seq == 0 || seq == BUSY {
                continue;
            }
            let (a, n) = (s.start.load(Ordering::Relaxed), s.len.load(Ordering::Relaxed));
            let (why, why_len) = (s.why.load(Ordering::Relaxed), s.why_len.load(Ordering::Relaxed));
            let (at, thread) = (s.at_us.load(Ordering::Relaxed), s.thread.load(Ordering::Relaxed));
            fence(Ordering::Acquire);
            if s.seq.load(Ordering::Relaxed) != seq || a >= end || a.saturating_add(n) <= start {
                continue;
            }
            // (one write's `&'static str` taken apart by `write`, whole: the sequence did not change meanwhile)
            let why = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(why as *const u8, why_len)) };
            out.push((seq, Write { start: a, len: n, why, us_ago: now.saturating_sub(at), thread }));
        }
        out.sort_by(|a, b| b.0.cmp(&a.0));
        out.into_iter().map(|(_, w)| w).collect()
    }

    fn writers_of(&self, start: usize, len: usize) -> Vec<String> {
        let all = self.overlapping(start, len);
        let mut out: Vec<String> = all.iter().take(SHOWN).map(line).collect();
        if all.len() > SHOWN {
            out.push(format!("and {} older writes", all.len() - SHOWN));
        }
        out
    }
}

#[cfg(test)]
pub fn overlapping(start: usize, len: usize) -> Vec<Write> {
    RING.overlapping(start, len)
}

/// What wrote `[start, start + len)` of the title's memory, a line each: XCL's newest `SHOWN`
/// writes, then the programs that stored there last (`d3d12x::shader_mem::writers`).
pub fn writers_of(start: usize, len: usize) -> Vec<String> {
    let mut out = RING.writers_of(start, len);
    out.extend(crate::hle::d3d12x::shader_mem::writers(start, len));
    out
}

fn line(w: &Write) -> String {
    format!("XCL wrote {:#x}..{:#x} ({} B) {}.{:03} ms ago on thread {}: {}", w.start, w.start + w.len, w.len, w.us_ago / 1000, w.us_ago % 1000, w.thread, w.why)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring() -> Box<Ring> {
        Box::new(Ring { slots: [EMPTY; KEEP], next: AtomicU64::new(0) })
    }

    #[test]
    fn writes_are_found_by_overlap_newest_first() {
        let r = ring();
        let base = 0x7e57_0000_0000usize;
        r.record("first", base, 0x1000);
        r.record("second", base + 0x800, 0x10);
        r.record("beside", base + 0x1000, 0x1000);
        let whys = |a, n| r.overlapping(a, n).iter().map(|w| w.why).collect::<Vec<_>>();
        assert_eq!(whys(base + 0x808, 8), ["second", "first"]);
        assert_eq!(whys(base + 0xFFF, 2), ["beside", "first"]);
        assert_eq!(whys(base + 0x2000, 0x1000), Vec::<&str>::new());
        assert_eq!(whys(base + 0x1FFF, 0), ["beside"]);
        let l = &r.writers_of(base + 0x808, 8)[0];
        assert!(l.starts_with("XCL wrote 0x7e5700000800..0x7e5700000810 (16 B) ") && l.ends_with(": second"), "{l}");
    }

    #[test]
    fn the_ring_keeps_the_last_writes() {
        let r = ring();
        let base = 0x7e58_0000_0000usize;
        for k in 0..KEEP + 5 {
            r.record("wrap", base + 16 * k, 16);
        }
        let kept = r.overlapping(base, 16 * (KEEP + 5));
        assert_eq!(kept.len(), KEEP);
        assert_eq!((kept[0].start, kept[1].start), (base + 16 * (KEEP + 4), base + 16 * (KEEP + 3)));
        assert!(r.overlapping(base, 16 * 5).is_empty(), "the oldest five were overwritten");
    }

    #[test]
    fn a_slot_taken_by_a_newer_write_or_being_written_is_left_alone() {
        let r = ring();
        let s = &r.slots[0];
        r.write(s, KEEP as u64, "newer", 0x2000, 16);
        r.write(s, 0, "older", 0x1000, 16);
        assert_eq!(r.overlapping(0, 0x10_0000).iter().map(|w| w.why).collect::<Vec<_>>(), ["newer"]);
        s.seq.store(BUSY, Ordering::Relaxed);
        r.write(s, 2 * KEEP as u64, "later", 0x3000, 16);
        assert_eq!(s.start.load(Ordering::Relaxed), 0x2000);
        assert!(r.overlapping(0, 0x10_0000).is_empty(), "nothing is read while a write is in the slot");
    }

    #[test]
    fn a_range_lists_its_newest_writes_and_counts_the_rest() {
        let r = ring();
        for k in 0..SHOWN + 3 {
            r.record("label", 0x5000 + 8 * (k % 4), 8);
        }
        let lines = r.writers_of(0x5000, 0x1000);
        assert_eq!(lines.len(), SHOWN + 1);
        assert_eq!(lines[SHOWN], "and 3 older writes");
    }
}
