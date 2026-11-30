//! Cold textures made for views by address (`real::resource_at`) give their pages of video
//! memory back when the card is nearly full (`vram::unmap_cold`: their tiles read as zeros from
//! then on), and get them again, with their texels, when a view of one is made or the title
//! writes its memory (`bring_back`). `XCL_TEXTURE_RELEASE=1`; off by default (#2743).
//!
//! Only a texture that can come back whole is taken: a sampled one kept in step with the title's
//! memory (`title_textures`), alone on its pages, never given an unordered access view.
//!
//! One a descriptor of the shared heap still names is used whenever a draw or dispatch is bound
//! with a descriptor table that shows that descriptor (`bound`): each index of the shared heap
//! has the time it was last written or shown (`USED`), and a texture goes once none of its
//! indexes was shown for the idle time and for three frames. The slots of a released texture
//! are marked, and the bind that shows one again brings the texture back before its list is
//! submitted. What a shader picks from a view heap by an index of its own is not seen: while
//! such root signatures are bound, named textures stay unless their memory is gone
//! (`XCL_TEXTURE_RELEASE_BY_INDEX=1` takes them all the same). A released texture that is
//! sampled reads zeros; all come back when there is room again.

use std::collections::HashMap;
use std::ffi::c_void;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::console_list::Layout;

const PAGE: usize = 0x1_0000;
/// textures one sweep looks at, and takes the pages of, at most
const LOOK: usize = 16384;
const TAKE: usize = 4096;
/// between sweeps, and while the last one left pages wanted
const EVERY_MS: u32 = 1000;
const EVERY_SHORT_MS: u32 = 250;
/// a table one thread read is not read again by it for this long
const RESCAN_MS: u32 = 100;
/// slots of one range of a table that are read; a longer range counts as indexed by the shader
const SCAN_SLOTS: usize = 1024;
/// a texture used again this soon after it went was a wrong guess, and then stays this long
const QUICK_MS: u32 = 5000;
const HOLD_MS: u32 = 60_000;
/// textures one sweep brings back when there is room again
const HEAL: usize = 256;
/// in `USED`: the descriptor names a texture without its pages
const GONE: u32 = u32::MAX;

struct Settings {
    idle_ms: u32,
    idle_frames: Option<u64>,
    below: u64,
    /// named textures go while shaders index a view heap themselves
    by_index: bool,
}

fn settings() -> Option<&'static Settings> {
    static SET: OnceLock<Option<Settings>> = OnceLock::new();
    SET.get_or_init(|| {
        if !std::env::var("XCL_TEXTURE_RELEASE").is_ok_and(|v| v.trim() == "1") {
            return None;
        }
        let number = |name: &str, default: u64| std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default);
        let idle_ms = number("XCL_TEXTURE_RELEASE_IDLE_MS", 4000).min(u32::MAX as u64 / 2) as u32;
        let idle_frames = std::env::var("XCL_TEXTURE_RELEASE_IDLE_FRAMES").ok().and_then(|v| v.trim().parse().ok());
        let below_mb = number("XCL_TEXTURE_RELEASE_BELOW_MB", 2048);
        crate::xlog_info!(
            "D3D12.X: XCL_TEXTURE_RELEASE=1 - by-address textures not used for {idle_ms} ms{} give their pages back while less than {below_mb} MB of the video memory budget is free",
            idle_frames.map_or(String::new(), |n: u64| format!(" and {n} frames"))
        );
        let by_index = std::env::var("XCL_TEXTURE_RELEASE_BY_INDEX").is_ok_and(|v| v.trim() == "1");
        if by_index {
            crate::xlog_info!("D3D12.X: XCL_TEXTURE_RELEASE_BY_INDEX=1 - textures a view heap names go while shaders index it themselves: one of them that is sampled reads zeros until there is room again");
        }
        Some(Settings { idle_ms, idle_frames, below: below_mb << 20, by_index })
    })
    .as_ref()
}

pub(super) fn enabled() -> bool {
    settings().is_some()
}

struct Seen {
    /// when a view of it was last made (`now_ms`), and in which frame
    last: u32,
    last_frame: u64,
    /// when a sweep last looked at it and left it
    looked: u32,
    /// it was given an unordered access view: the GPU may write it
    pinned: bool,
    /// it stays until then: it came back within `QUICK_MS` of going
    hold: u32,
}

struct Gone {
    /// when its pages went (0: they are going)
    at: u32,
    streamed_out: bool,
}

static SEEN: Mutex<Option<HashMap<usize, Seen>>> = Mutex::new(None);
/// the textures without pages now; uploads leave them out (`title_textures::refresh_parts`)
static RELEASED: Mutex<Option<HashMap<usize, Gone>>> = Mutex::new(None);
static RELEASED_NOW: AtomicUsize = AtomicUsize::new(0);
/// by index of the shared heap: when its descriptor was last written or shown by a bound table
static USED: OnceLock<Vec<AtomicU32>> = OnceLock::new();
/// when a root signature whose shaders index the view heap themselves was last bound
static BY_INDEX: AtomicU32 = AtomicU32::new(0);
const RELEASED_TEXTURES: usize = 0;
const STREAMED_TEXTURES: usize = 1;
/// pages returned by `Class`, three of them
const PAGES_BY_CLASS: usize = 2;
const BACK: usize = 5;
const BACK_QUICK: usize = 6;
const BACK_ROOM: usize = 7;
const SWEEP_US: usize = 8;
static TOTALS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// of the last sweep: named textures left because a table showed them lately, and because
/// shaders index a view heap themselves
static KEPT: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

fn stamps() -> Option<&'static [AtomicU32]> {
    if settings().is_none() && !super::mem_map::enabled() {
        return None;
    }
    Some(USED.get_or_init(|| (0..super::console_heap::GLOBAL_MAX).map(|_| AtomicU32::new(0)).collect()))
}

/// Milliseconds of this run, from 1.
fn now_ms() -> u32 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u32 + 1
}

/// Now, and when shaders that index a view heap themselves were last bound (0: never).
pub(super) fn clock() -> (u32, u32) {
    (now_ms(), BY_INDEX.load(Ordering::Relaxed))
}

fn frame() -> u64 {
    let (presents, boundaries) = super::present::counters();
    presents.max(boundaries)
}

/// Whether `res` is without its pages now.
pub(super) fn released(res: usize) -> bool {
    RELEASED_NOW.load(Ordering::Relaxed) != 0 && RELEASED.lock().unwrap().as_ref().is_some_and(|s| s.contains_key(&res))
}

/// `res` is not without its pages any more (`room`: it came back because there is room, not
/// because it is used): its slots say so, and a texture that was used soon after it went stays.
fn forget_released(res: usize, back: bool, room: bool) {
    let Some(gone) = RELEASED.lock().unwrap().as_mut().and_then(|s| s.remove(&res)) else { return };
    RELEASED_NOW.fetch_sub(1, Ordering::Relaxed);
    let now = now_ms();
    if let Some(used) = USED.get() {
        unmark(used, &super::console_heap::naming(res), now);
    }
    if !back || gone.at == 0 {
        return;
    }
    let quick = !room && came_back_soon(now, gone.at);
    for (k, counts) in [(BACK, !room), (BACK_QUICK, quick), (BACK_ROOM, room)] {
        TOTALS[k].fetch_add(counts as u64, Ordering::Relaxed);
    }
    if let Some(s) = SEEN.lock().unwrap().as_mut().and_then(|seen| seen.get_mut(&res)) {
        (s.last, s.last_frame) = (now, frame());
        if quick {
            s.hold = now.saturating_add(HOLD_MS);
        }
    }
}

fn came_back_soon(now: u32, went: u32) -> bool {
    now.saturating_sub(went) < QUICK_MS
}

/// The slots at `indexes` name a texture that goes, unless one was stamped after `before`.
fn mark(used: &[AtomicU32], indexes: &[u32], before: u32) -> bool {
    for (k, &i) in indexes.iter().enumerate() {
        let Some(s) = used.get(i as usize) else { continue };
        let was = s.load(Ordering::Relaxed);
        if was != GONE && (was > before || s.compare_exchange(was, GONE, Ordering::Relaxed, Ordering::Relaxed).is_err()) {
            unmark(used, &indexes[..k], before);
            return false;
        }
    }
    true
}

fn unmark(used: &[AtomicU32], indexes: &[u32], to: u32) {
    for s in indexes.iter().filter_map(|&i| used.get(i as usize)) {
        let _ = s.compare_exchange(GONE, to, Ordering::Relaxed, Ordering::Relaxed);
    }
}

/// The descriptor at `index` of the shared heap is written.
pub(super) fn named(index: u32) {
    if let Some(s) = stamps().and_then(|used| used.get(index as usize)) {
        s.store(now_ms(), Ordering::Relaxed);
    }
}

/// The descriptor at `index` is shown by a table bound at `now`: a texture it names that is
/// without its pages gets them back.
fn shown(used: &[AtomicU32], index: u32, now: u32) {
    let Some(s) = used.get(index as usize) else { return };
    super::mem_map::shown(index, now);
    if s.load(Ordering::Relaxed) == now || s.swap(now, Ordering::Relaxed) != GONE {
        return;
    }
    let res = super::console_heap::named_by_index(index);
    if released(res) {
        bring_back(res);
        if released(res) {
            s.store(GONE, Ordering::Relaxed);
        }
    }
}

/// The tables one thread read lately, by address and ranges, and when.
struct Scanned(Vec<(usize, usize, u32)>);

impl Scanned {
    /// Whether the table at `table` with the ranges at `ranges` is to be read at `now`.
    fn due(&mut self, table: usize, ranges: usize, now: u32) -> bool {
        if self.0.is_empty() {
            self.0.resize(1024, (0, 0, 0));
        }
        let k = (table >> 5 ^ ranges >> 4) % self.0.len();
        let e = &mut self.0[k];
        if (e.0, e.1) == (table, ranges) && now.saturating_sub(e.2) < RESCAN_MS {
            return false;
        }
        *e = (table, ranges, now);
        true
    }
}

thread_local! {
    static SCANNED: RefCell<Scanned> = const { RefCell::new(Scanned(Vec::new())) };
}

/// The slots of a range of `count` (None: no end declared) in a table with `heap_left` slots to
/// the end of its view heap (None: in no view heap). None: more than are read.
fn range_slots(count: Option<u32>, start: usize, heap_left: Option<usize>) -> Option<usize> {
    let n = match (heap_left, count) {
        (Some(left), Some(c)) => (c as usize).min(left.saturating_sub(start)),
        (Some(left), None) => left.saturating_sub(start),
        (None, Some(c)) => c as usize,
        (None, None) => return None,
    };
    (n <= SCAN_SLOTS).then_some(n)
}

/// The indexes in the shared heap of the texture and buffer views in console slots `bytes`
/// (as `bind::scan_superseded_in_tables_with` reads them).
fn slot_indexes(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes.chunks_exact(32).filter(|slot| slot[15] >> 4 >= 8).map(|slot| u32::from_le_bytes(slot[..4].try_into().unwrap())).filter(|&i| i != 0)
}

/// A draw or dispatch is bound with the root arguments `args` of `layout`: what its descriptor
/// tables show is used now.
pub(super) unsafe fn bound(u: &crate::gpu::uma::Uma, layout: Option<&Layout>, args: &[u8]) {
    let (Some(used), Some(layout)) = (stamps(), layout) else { return };
    let now = now_ms();
    if layout.heaps[0] {
        BY_INDEX.store(now, Ordering::Relaxed);
    }
    for (at, ranges) in &layout.table_ranges {
        let Some(word) = args.get(*at as usize..*at as usize + 4) else { continue };
        let offset = u32::from_le_bytes(word.try_into().unwrap()) as usize;
        let table = u.base() + offset;
        if offset == 0 || !SCANNED.with(|s| s.borrow_mut().due(table, ranges.as_ptr() as usize, now)) {
            continue;
        }
        let heap_left = super::console_heap::view_heap_remaining_slots(table);
        for range in ranges {
            let Some(n) = range_slots(range.count, range.start as usize, heap_left) else {
                BY_INDEX.store(now, Ordering::Relaxed);
                continue;
            };
            let (addr, bytes) = (table + range.start as usize * 32, n * 32);
            if u.in_committed_window(addr, bytes) {
                for index in slot_indexes(std::slice::from_raw_parts(addr as *const u8, bytes)) {
                    shown(used, index, now);
                }
            } else {
                let mut slots = vec![0u8; bytes];
                super::title_textures::read_committed_into(addr, &mut slots);
                for index in slot_indexes(&slots) {
                    shown(used, index, now);
                }
            }
        }
    }
}

/// A view by address of `res` is made (`uav`: an unordered access view).
pub(super) fn viewed(res: usize, uav: bool) {
    if res == 0 || !enabled() {
        return;
    }
    let (now, frame) = (now_ms(), frame());
    {
        let mut seen = SEEN.lock().unwrap();
        let s = seen.get_or_insert_with(HashMap::new).entry(res).or_insert(Seen { last: now, last_frame: frame, looked: 0, pinned: false, hold: 0 });
        (s.last, s.last_frame) = (now, frame);
        s.pinned |= uav;
    }
    if released(res) {
        bring_back(res);
    }
}

/// Views were copied (what each names: its SRV, its UAV): a released texture among them is used again.
pub(super) fn copied(names: &[(usize, usize)]) {
    if RELEASED_NOW.load(Ordering::Relaxed) == 0 {
        return;
    }
    for res in names.iter().flat_map(|&(srv, uav)| [srv, uav]) {
        if released(res) {
            bring_back(res);
        }
    }
}

/// Released texture `res` is used again: its pages are mapped back and all of it goes up from
/// the title's memory before the next submit (one that was superseded since stays as it is).
pub(super) fn bring_back(res: usize) {
    come_back(res, false);
}

fn come_back(res: usize, room: bool) {
    let p = res as *mut c_void;
    let Some(r) = (unsafe { ID3D12Resource::from_raw_borrowed(&p) }) else { return };
    let remap = super::title_textures::upload_again(res);
    // (no pages for it now: it stays released and is asked for again at its next use)
    if remap && !unsafe { super::vram::remap_if_unmapped(r) } {
        return;
    }
    forget_released(res, remap, room);
}

/// `res` got its pages back another way (`title_textures::forget`: what lay over it went).
pub(super) fn mapped_again(res: usize) {
    if released(res) {
        forget_released(res, true, false);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    StreamedOut,
    Unnamed,
    Named,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stays {
    NoPages,
    Used,
    /// a table showed it within three frames: a list not submitted yet may sample it
    Shown,
    /// shaders index a view heap themselves, and may pick it
    ByIndex,
}

/// What a sweep goes by.
#[derive(Clone, Copy)]
struct Clock {
    now: u32,
    idle: u32,
    /// when the frame two before this one began (0: not known)
    horizon: u32,
    /// a root signature whose shaders index the view heap themselves was bound lately
    by_index: bool,
}

fn used_lately(last: u32, now: u32, idle: u32) -> bool {
    last >= now || now - last < idle
}

/// Whether a table read at `last` (or up to `RESCAN_MS` later, unread) may be in a list of the
/// frames since `horizon`.
fn shown_lately(last: u32, horizon: u32) -> bool {
    horizon == 0 || last.saturating_add(RESCAN_MS) >= horizon
}

/// The frames a sweep saw begin: this one, the one before, the one before that.
struct Frames {
    frame: u64,
    began: [u32; 3],
}

impl Frames {
    fn at(&mut self, frame: u64, now: u32) -> u32 {
        if frame != self.frame {
            self.frame = frame;
            self.began = [now, self.began[0], self.began[1]];
        }
        self.began[2]
    }
}

#[derive(Clone, Copy)]
struct Cold {
    res: usize,
    /// `now_ms` of its last use
    last_use: u32,
    /// pages it alone holds
    pages: usize,
    /// the title's memory behind its first page is gone
    streamed_out: bool,
    /// a descriptor of the shared heap names it
    named: bool,
}

impl Cold {
    fn class(&self) -> Class {
        match (self.streamed_out, self.named) {
            (true, _) => Class::StreamedOut,
            (false, false) => Class::Unnamed,
            (false, true) => Class::Named,
        }
    }

    fn stays(&self, t: &Clock) -> Option<Stays> {
        if self.pages == 0 {
            Some(Stays::NoPages)
        } else if used_lately(self.last_use, t.now, t.idle) {
            Some(Stays::Used)
        } else if self.named && shown_lately(self.last_use, t.horizon) {
            Some(Stays::Shown)
        } else if self.named && !self.streamed_out && t.by_index {
            Some(Stays::ByIndex)
        } else {
            None
        }
    }
}

/// The textures of `cold` to take the pages of for `need` pages (at most `take` of them), none
/// that `stays`: the streamed-out ones first, then those no descriptor names, then the named
/// ones; in each the longest unused first.
fn pick(cold: &[Cold], t: &Clock, need: usize, take: usize) -> Vec<Cold> {
    let mut may: Vec<Cold> = cold.iter().filter(|c| c.stays(t).is_none()).copied().collect();
    may.sort_by_key(|c| (c.class(), c.last_use));
    let mut got = 0;
    may.into_iter()
        .take(take)
        .take_while(|c| {
            let more = got < need;
            got += c.pages;
            more
        })
        .collect()
}

/// Pages to give back so that `below` bytes of `budget` are free again (0: no budget known).
fn pages_wanted(usage: u64, budget: u64, below: u64, spare: usize) -> usize {
    if budget == 0 {
        return 0;
    }
    let over = usage.saturating_add(below).saturating_sub(budget);
    usize::try_from(over.div_ceil(PAGE as u64)).unwrap_or(usize::MAX).saturating_sub(spare)
}

/// Whether a sweep is due at `now`: one went at `last`, and left pages wanted (`short`) or not.
fn due(now: u32, last: u32, short: bool) -> bool {
    last == 0 || now.saturating_sub(last) >= if short { EVERY_SHORT_MS } else { EVERY_MS }
}

/// Once a second, before the title's GPU work: while the card is nearly full, cold textures
/// give their pages back (four times a second while a sweep did not find enough of them); with
/// room again, released ones get theirs.
pub(super) unsafe fn sweep() {
    let Some(set) = settings() else { return };
    static LAST: Mutex<(u32, bool, Frames)> = Mutex::new((0, false, Frames { frame: 0, began: [0; 3] }));
    let (now, frame) = (now_ms(), frame());
    let horizon = {
        let mut last = LAST.lock().unwrap();
        let horizon = last.2.at(frame, now);
        if !due(now, last.0, last.1) {
            return;
        }
        (last.0, last.1) = (now, false);
        horizon
    };
    note();
    let Some(video) = super::memory_report::local_segment() else { return };
    let spare = super::vram::spare_pages();
    let need = pages_wanted(video.usage, video.budget, set.below, spare);
    let started = Instant::now();
    if need == 0 {
        if RELEASED_NOW.load(Ordering::Relaxed) != 0 && pages_wanted(video.usage, video.budget, set.below + set.below / 2, spare) == 0 {
            heal();
            TOTALS[SWEEP_US].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        return;
    }
    let Some(used) = stamps().filter(|_| super::console_heap::all_views_shared()) else { return };
    let by_index = BY_INDEX.load(Ordering::Relaxed);
    let clock = Clock {
        now,
        idle: set.idle_ms,
        horizon,
        by_index: !set.by_index && by_index != 0 && (used_lately(by_index, now, set.idle_ms) || shown_lately(by_index, horizon)),
    };
    let mut old: Vec<(usize, u32, u32)> = SEEN
        .lock()
        .unwrap()
        .iter()
        .flatten()
        .filter(|(_, s)| {
            !s.pinned
                && now >= s.hold
                && now.saturating_sub(s.last.max(s.looked)) >= set.idle_ms
                && set.idle_frames.is_none_or(|n| frame.saturating_sub(s.last_frame) >= n)
        })
        .map(|(&res, s)| (res, s.last, s.last.max(s.looked)))
        .collect();
    old.sort_unstable_by_key(|o| o.2);
    old.truncate(LOOK);
    // by texture: when its last view was made, the indexes that name it
    let mut known: HashMap<usize, (u32, Vec<u32>)> = HashMap::new();
    let mut shown_kept = 0;
    let mut idle: Vec<(usize, u32, bool)> = Vec::new();
    for &(res, last, _) in &old {
        let indexes = super::console_heap::naming(res);
        let last_use = indexes.iter().filter_map(|&i| used.get(i as usize)).map(|s| s.load(Ordering::Relaxed)).fold(last, u32::max);
        if used_lately(last_use, now, set.idle_ms) {
            continue;
        }
        if !indexes.is_empty() && shown_lately(last_use, horizon) {
            shown_kept += 1;
            continue;
        }
        idle.push((res, last_use, !indexes.is_empty()));
        known.insert(res, (last, indexes));
    }
    let names: Vec<usize> = idle.iter().map(|c| c.0).collect();
    let states = super::title_textures::cold_states(&names);
    let pages = super::vram::sole_pages(&names);
    let cold: Vec<Cold> = idle
        .iter()
        .zip(states)
        .zip(pages)
        .filter_map(|((&(res, last_use, named), state), pages)| Some(Cold { res, last_use, pages, streamed_out: state?, named }))
        .collect();
    KEPT[0].store(shown_kept, Ordering::Relaxed);
    KEPT[1].store(cold.iter().filter(|c| c.stays(&clock) == Some(Stays::ByIndex)).count(), Ordering::Relaxed);
    let picked = pick(&cold, &clock, need, TAKE);
    LAST.lock().unwrap().1 = picked.iter().map(|c| c.pages).sum::<usize>() < need;
    let picked: Vec<(Cold, ID3D12Resource)> = {
        let mut seen = SEEN.lock().unwrap();
        let Some(seen) = seen.as_mut() else { return };
        for (res, ..) in &old {
            if let Some(s) = seen.get_mut(res) {
                s.looked = now;
            }
        }
        let picked: Vec<(Cold, ID3D12Resource)> = picked
            .into_iter()
            .filter(|c| seen.get(&c.res).is_some_and(|s| s.last == known[&c.res].0 && !s.pinned))
            .filter_map(|c| {
                let p = c.res as *mut c_void;
                Some((c, ID3D12Resource::from_raw_borrowed(&p)?.clone()))
            })
            .collect();
        RELEASED.lock().unwrap().get_or_insert_with(HashMap::new).extend(picked.iter().map(|(c, _)| (c.res, Gone { at: 0, streamed_out: c.streamed_out })));
        RELEASED_NOW.fetch_add(picked.len(), Ordering::Relaxed);
        picked
    };
    let picked: Vec<(Cold, ID3D12Resource)> = picked
        .into_iter()
        .filter(|(c, _)| {
            let marked = mark(used, &known[&c.res].1, c.last_use);
            if !marked {
                forget_released(c.res, false, false);
            }
            marked
        })
        .collect();
    let resources: Vec<ID3D12Resource> = picked.iter().map(|(_, r)| r.clone()).collect();
    let gave = super::vram::unmap_cold(&resources);
    let mut used_meanwhile = Vec::new();
    for ((c, _), gave) in picked.iter().zip(gave) {
        let (viewed, indexes) = &known[&c.res];
        if gave == 0 {
            unmark(used, indexes, c.last_use);
            forget_released(c.res, false, false);
            continue;
        }
        TOTALS[RELEASED_TEXTURES].fetch_add(1, Ordering::Relaxed);
        TOTALS[STREAMED_TEXTURES].fetch_add(c.streamed_out as u64, Ordering::Relaxed);
        TOTALS[PAGES_BY_CLASS + c.class() as usize].fetch_add(gave as u64, Ordering::Relaxed);
        // a view made or a table bound since the pick found it with its pages still mapped
        let went = RELEASED.lock().unwrap().as_mut().and_then(|s| s.get_mut(&c.res)).map(|g| g.at = now_ms()).is_some();
        if !went
            || indexes.iter().filter_map(|&i| used.get(i as usize)).any(|s| s.load(Ordering::Relaxed) != GONE)
            || SEEN.lock().unwrap().as_ref().is_some_and(|seen| seen.get(&c.res).is_some_and(|s| s.last != *viewed || s.pinned))
        {
            used_meanwhile.push((c.res, c.streamed_out));
        }
    }
    for (res, streamed_out) in used_meanwhile {
        if RELEASED.lock().unwrap().get_or_insert_with(HashMap::new).insert(res, Gone { at: now_ms(), streamed_out }).is_none() {
            RELEASED_NOW.fetch_add(1, Ordering::Relaxed);
        }
        bring_back(res);
    }
    TOTALS[SWEEP_US].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// There is room again: the textures that went longest ago with their memory there come back,
/// `HEAL` of them, so that one a shader samples unseen does not stay black.
fn heal() {
    let mut gone: Vec<(usize, u32)> =
        RELEASED.lock().unwrap().iter().flatten().filter(|(_, g)| g.at != 0 && !g.streamed_out).map(|(&res, g)| (res, g.at)).collect();
    gone.sort_unstable_by_key(|g| g.1);
    gone.truncate(HEAL);
    let names: Vec<usize> = gone.iter().map(|g| g.0).collect();
    for (res, state) in names.iter().zip(super::title_textures::cold_states(&names)) {
        if state == Some(false) {
            come_back(*res, true);
        }
    }
}

fn totals() -> [u64; 9] {
    TOTALS.each_ref().map(|t| t.load(Ordering::Relaxed))
}

/// Every 5 s in which a sweep looked for textures or brought some back: a line of what went
/// and came, and what the sweeps cost.
fn note() {
    static SAID: Mutex<Option<(Instant, [u64; 9])>> = Mutex::new(None);
    let mut said = SAID.lock().unwrap();
    let now = Instant::now();
    let (at, before) = *said.get_or_insert((now, [0; 9]));
    let t = totals();
    if t == before || now.duration_since(at) < Duration::from_secs(5) {
        return;
    }
    *said = Some((now, t));
    let since = |k: usize| t[k] - before[k];
    let mb = |class: Class| since(PAGES_BY_CLASS + class as usize) as usize * PAGE >> 20;
    crate::xlog_info!(
        "D3D12.X: texture release: {} cold by-address textures gave back {} MB ({} of them streamed out; {} MB streamed out, {} MB unnamed, {} MB named), {} brought back ({} within 5 s of going, {} more as there was room); {} so far, {} without pages now; left with theirs at the last look: {} a table showed lately, {} a view heap shaders index names; the sweeps took {} ms",
        since(RELEASED_TEXTURES),
        (0..3).map(|class| since(PAGES_BY_CLASS + class)).sum::<u64>() as usize * PAGE >> 20,
        since(STREAMED_TEXTURES),
        mb(Class::StreamedOut),
        mb(Class::Unnamed),
        mb(Class::Named),
        since(BACK),
        since(BACK_QUICK),
        since(BACK_ROOM),
        t[RELEASED_TEXTURES],
        RELEASED_NOW.load(Ordering::Relaxed),
        KEPT[0].load(Ordering::Relaxed),
        KEPT[1].load(Ordering::Relaxed),
        since(SWEEP_US) / 1000
    );
}

/// For `vram::page_owners`: what went and came so far (None: the switch is off).
pub(super) fn owners_note() -> Option<String> {
    enabled().then(|| {
        let t = totals();
        let pages: u64 = t[PAGES_BY_CLASS..PAGES_BY_CLASS + 3].iter().sum();
        format!("{} cold textures released ({} MB), {} brought back, {} without pages now", t[RELEASED_TEXTURES], pages as usize * PAGE >> 20, t[BACK] + t[BACK_ROOM], RELEASED_NOW.load(Ordering::Relaxed))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cold(res: usize, last_use: u32, pages: usize, streamed_out: bool, named: bool) -> Cold {
        Cold { res, last_use, pages, streamed_out, named }
    }

    fn clock(now: u32, idle: u32) -> Clock {
        Clock { now, idle, horizon: now, by_index: true }
    }

    fn picked(cold: &[Cold], now: u32, idle: u32, need: usize) -> Vec<usize> {
        pick(cold, &clock(now, idle), need, usize::MAX).iter().map(|c| c.res).collect()
    }

    #[test]
    fn nothing_goes_without_pressure() {
        assert!(picked(&[cold(1, 0, 4, true, false)], 1000, 600, 0).is_empty());
        assert_eq!(pages_wanted(15 << 30, 16 << 30, 1 << 30, 0), 0);
        assert_eq!(pages_wanted(15 << 30, 0, 1 << 30, 0), 0, "no budget known");
    }

    #[test]
    fn pressure_is_the_headroom_missing_less_the_spare_pages() {
        assert_eq!(pages_wanted((15 << 30) + (64 << 20), 16 << 30, 1 << 30, 0), 1024);
        assert_eq!(pages_wanted((15 << 30) + (64 << 20), 16 << 30, 1 << 30, 1000), 24);
        assert_eq!(pages_wanted(17 << 30, 16 << 30, 1 << 30, 1 << 20), 0);
    }

    #[test]
    fn streamed_out_textures_go_first_then_the_longest_unused() {
        let all = [cold(1, 100, 2, false, false), cold(2, 50, 2, false, false), cold(3, 300, 2, true, false), cold(4, 200, 2, true, true)];
        assert_eq!(picked(&all, 1000, 600, 2), [4]);
        assert_eq!(picked(&all, 1000, 600, 5), [4, 3, 2]);
        assert_eq!(picked(&all, 1000, 600, 100), [4, 3, 2, 1]);
    }

    #[test]
    fn a_texture_used_within_the_idle_time_or_just_now_stays() {
        let all = [cold(1, 401, 8, true, false), cold(2, 400, 8, false, false), cold(3, 1000, 8, true, false)];
        assert_eq!(picked(&all, 1000, 600, 100), [2]);
        assert!(picked(&all, 1000, 0, 100).iter().all(|&res| res != 3), "used just now");
        assert_eq!(picked(&all, 1000, 0, 100), [1, 2]);
    }

    #[test]
    fn a_named_texture_goes_only_once_streamed_out_while_shaders_index_the_heap() {
        let all = [cold(1, 0, 8, false, true), cold(2, 0, 8, true, true)];
        assert_eq!(picked(&all, 1000, 600, 100), [2]);
    }

    #[test]
    fn a_sweep_that_left_pages_wanted_is_followed_sooner() {
        assert!(due(5, 0, false), "the first");
        assert!(!due(1999, 1000, false) && due(2000, 1000, false));
        assert!(!due(1249, 1000, true) && due(1250, 1000, true));
    }

    #[test]
    fn a_texture_without_pages_of_its_own_stays() {
        assert!(picked(&[cold(1, 0, 0, true, false)], 1000, 600, 100).is_empty());
    }

    #[test]
    fn a_named_texture_goes_when_no_table_showed_it_for_the_idle_time_and_three_frames() {
        let all = [cold(1, 5000, 8, false, true), cold(2, 5901, 8, false, true), cold(3, 7000, 8, false, true)];
        let went = |horizon: u32, by_index: bool| -> Vec<usize> {
            pick(&all, &Clock { now: 10_000, idle: 4000, horizon, by_index }, 100, usize::MAX).iter().map(|c| c.res).collect()
        };
        assert_eq!(went(9000, false), [1, 2]);
        assert_eq!(went(6000, false), [1], "2 may have been shown up to 100 ms after its stamp, in the frame at 6000");
        assert!(went(0, false).is_empty(), "three frames were not seen yet");
        assert!(went(9000, true).is_empty(), "shaders index the heap themselves");
        assert_eq!(all[2].stays(&Clock { now: 10_000, idle: 4000, horizon: 9000, by_index: false }), Some(Stays::Used));
        assert_eq!(all[1].stays(&Clock { now: 10_000, idle: 4000, horizon: 6000, by_index: false }), Some(Stays::Shown));
        assert_eq!(all[0].stays(&Clock { now: 10_000, idle: 4000, horizon: 9000, by_index: true }), Some(Stays::ByIndex));
    }

    #[test]
    fn an_unnamed_texture_needs_no_frames() {
        let t = Clock { now: 10_000, idle: 4000, horizon: 0, by_index: true };
        assert_eq!(cold(1, 6000, 8, false, false).stays(&t), None);
        assert_eq!(cold(1, 6001, 8, false, false).stays(&t), Some(Stays::Used));
        assert_eq!(cold(1, 6000, 0, false, false).stays(&t), Some(Stays::NoPages));
    }

    #[test]
    fn streamed_out_go_before_unnamed_before_named() {
        let all = [cold(1, 10, 2, false, true), cold(2, 30, 2, false, false), cold(3, 20, 2, false, false), cold(4, 40, 2, true, true), cold(5, 50, 2, true, false)];
        let t = Clock { now: 10_000, idle: 4000, horizon: 9000, by_index: false };
        let went = |need: usize| -> Vec<usize> { pick(&all, &t, need, usize::MAX).iter().map(|c| c.res).collect() };
        assert_eq!(went(100), [4, 5, 3, 2, 1]);
        assert_eq!(went(5), [4, 5, 3], "as many as give the pages wanted");
        assert_eq!([all[0].class(), all[1].class(), all[3].class()], [Class::Named, Class::Unnamed, Class::StreamedOut]);
    }

    #[test]
    fn the_horizon_is_when_the_frame_two_before_began() {
        let mut f = Frames { frame: 0, began: [0; 3] };
        assert_eq!(f.at(0, 50), 0);
        assert_eq!(f.at(1, 100), 0);
        assert_eq!(f.at(2, 200), 0);
        assert_eq!(f.at(3, 300), 100);
        assert_eq!(f.at(3, 9000), 100, "it does not move while the title does not present");
        assert_eq!(f.at(4, 9100), 200);
    }

    #[test]
    fn idle_time_and_quick_returns() {
        assert!(used_lately(6001, 10_000, 4000) && !used_lately(6000, 10_000, 4000));
        assert!(used_lately(10_000, 10_000, 0), "used just now");
        assert!(used_lately(GONE, 10_000, 4000), "a slot that names a released texture");
        assert!(shown_lately(900, 1000) && !shown_lately(899, 1000) && shown_lately(1, 0));
        assert!(came_back_soon(14_999, 10_000) && !came_back_soon(15_000, 10_000));
    }

    #[test]
    fn enough_goes_to_have_the_headroom_again() {
        let need = pages_wanted(16 << 30, 16 << 30, 2 << 30, 0);
        assert_eq!(need, (2 << 30) / PAGE);
        let all: Vec<Cold> = (0..20_000).map(|k| cold(k, k as u32, 4, false, false)).collect();
        let t = Clock { now: 100_000, idle: 4000, horizon: 0, by_index: false };
        assert_eq!(pick(&all, &t, need, usize::MAX).len(), need / 4);
        assert_eq!(pick(&all, &t, need, TAKE).len(), TAKE, "the rest at the next sweep, 250 ms later");
        assert_eq!(pages_wanted(14 << 30, 16 << 30, 3 << 30, 0), (1 << 30) / PAGE, "room to bring textures back: none");
        assert_eq!(pages_wanted(13 << 30, 16 << 30, 3 << 30, 0), 0);
    }

    #[test]
    fn a_table_is_read_again_after_a_while_or_with_other_ranges() {
        let mut s = Scanned(Vec::new());
        assert!(s.due(0x2001_0000, 0x100, 1000));
        assert!(!s.due(0x2001_0000, 0x100, 1099));
        assert!(s.due(0x2001_0000, 0x200, 1099), "another root signature's ranges");
        assert!(s.due(0x2001_0000, 0x100, 1100));
        assert!(s.due(0x2001_0000 + 1024 * 32, 0x100, 1101), "another table in the same place");
        assert!(s.due(0x2001_0000, 0x100, 1102));
    }

    #[test]
    fn a_range_is_read_to_its_end_or_the_heaps_and_not_past_1024_slots() {
        assert_eq!(range_slots(Some(8), 2, Some(100)), Some(8));
        assert_eq!(range_slots(Some(8), 2, Some(5)), Some(3));
        assert_eq!(range_slots(Some(8), 2, None), Some(8));
        assert_eq!(range_slots(None, 2, Some(1026)), Some(1024));
        assert_eq!(range_slots(None, 2, Some(1027)), None);
        assert_eq!(range_slots(None, 0, None), None);
        assert_eq!(range_slots(Some(4096), 0, Some(1_245_184)), None);
    }

    #[test]
    fn views_in_slots_give_their_indexes() {
        let mut slots = [0u8; 4 * 32];
        let mut put = |k: usize, index: u32, kind: u8| {
            slots[k * 32..k * 32 + 4].copy_from_slice(&index.to_le_bytes());
            slots[k * 32 + 15] = kind << 4;
        };
        put(0, 7, 9);
        put(1, 8, 3);
        put(2, 0, 9);
        put(3, 900_000, 15);
        assert_eq!(slot_indexes(&slots).collect::<Vec<_>>(), [7, 900_000]);
        assert_eq!(slot_indexes(&slots[..40]).collect::<Vec<_>>(), [7], "a cut slot is not read");
    }

    #[test]
    fn slots_are_marked_unless_one_was_stamped_since() {
        let used: Vec<AtomicU32> = [100, 200, 300, 0].into_iter().map(AtomicU32::new).collect();
        let values = |used: &[AtomicU32]| used.iter().map(|s| s.load(Ordering::Relaxed)).collect::<Vec<_>>();
        assert!(!mark(&used, &[0, 1, 2], 250), "index 2 was stamped at 300");
        assert_eq!(values(&used), [250, 250, 300, 0]);
        assert!(mark(&used, &[0, 1, 2, 9], 300));
        assert_eq!(values(&used), [GONE, GONE, GONE, 0]);
        assert!(mark(&used, &[0, 0], 300), "an index twice");
        shown(&used, 3, 400);
        unmark(&used, &[0, 1], 500);
        assert_eq!(values(&used), [500, 500, GONE, 400]);
    }

    #[test]
    fn a_sweep_takes_no_more_textures_than_its_share() {
        let all: Vec<Cold> = (0..10).map(|k| cold(k, k as u32, 1, false, false)).collect();
        assert_eq!(pick(&all, &clock(1000, 600), 100, 3).iter().map(|c| c.res).collect::<Vec<_>>(), [0, 1, 2]);
    }
}
